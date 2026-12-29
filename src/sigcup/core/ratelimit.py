"""Rate limiting for the SIG API.

SIG limits (changelog 2026-10-01): 100 reads + 30 writes per minute per ACCOUNT, shared
by all of its keys (GET/HEAD = read, every other method = write; one batch or multi-leg
request = one write; ``POST /realtime/token`` = one write). ``AccountBudget`` (bottom of
this file) enforces that across every key in the process at 80%: 80 reads, 24 writes.

The per-key token buckets (``KeyRateLimiter``, with a 60 s penalty box after a 429 when
no account budget is attached) predate that change and stay in place as a second fence.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Any


class Kind(StrEnum):
    READ = "read"
    WRITE = "write"


class TokenBucket:
    """Classic token bucket. ``capacity`` tokens, refilled continuously at
    ``capacity / period_s`` per second. Starts full."""

    def __init__(
        self,
        capacity: float,
        period_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        burst: float | None = None,
    ) -> None:
        # Sustained rate is capacity/period_s; the bucket holds at most ``burst``
        # tokens (default: capacity). Worst 60 s window = burst + rate*60.
        self.rate = capacity / period_s
        self.capacity = min(capacity, burst) if burst is not None else capacity
        self._clock = clock
        self._tokens = capacity
        self._last = clock()
        self._blocked_until = 0.0

    def _refill(self) -> None:
        # Time spent in the penalty box earns no tokens: restart from empty afterwards.
        now = self._clock()
        start = max(self._last, self._blocked_until)
        if now > start:
            self._tokens = min(self.capacity, self._tokens + (now - start) * self.rate)
        self._last = max(self._last, now)

    def penalize(self, seconds: float) -> None:
        """After a 429: no tokens for ``seconds`` and drain the bucket."""
        self._blocked_until = max(self._blocked_until, self._clock() + seconds)
        self._tokens = 0.0
        self._last = self._clock()

    def try_acquire(self, n: float = 1.0) -> bool:
        if self._clock() < self._blocked_until:
            return False
        self._refill()
        if self._tokens >= n:
            self._tokens -= n
            return True
        return False

    def wait_time(self, n: float = 1.0) -> float:
        now = self._clock()
        if now < self._blocked_until:
            return self._blocked_until - now
        self._refill()
        if self._tokens >= n:
            return 0.0
        return (n - self._tokens) / self.rate

    @property
    def available(self) -> float:
        self._refill()
        return self._tokens

    @property
    def utilization(self) -> float:
        """Fraction of the bucket currently consumed (0 = idle, 1 = empty)."""
        return 1.0 - self.available / self.capacity


class KeyRateLimiter:
    """Read and write buckets for one API key."""

    def __init__(
        self,
        key_name: str,
        reads_per_min: float = 80,
        writes_per_min: float = 24,
        clock: Callable[[], float] = time.monotonic,
        read_burst: float = 10,
        write_burst: float = 5,
    ) -> None:
        # Small bursts keep every sliding minute under SIG's 100/30: worst window is
        # 80+10 = 90 reads and 24+5 = 29 writes.
        self.key_name = key_name
        self.buckets = {
            Kind.READ: TokenBucket(reads_per_min, 60.0, clock, burst=read_burst),
            Kind.WRITE: TokenBucket(writes_per_min, 60.0, clock, burst=write_burst),
        }

    def try_acquire(self, kind: Kind) -> bool:
        return self.buckets[kind].try_acquire()

    async def acquire(self, kind: Kind, max_wait_s: float | None = None) -> bool:
        """Wait for a token. Returns False if ``max_wait_s`` elapses first."""
        bucket = self.buckets[kind]
        clock = bucket._clock
        deadline = None if max_wait_s is None else clock() + max_wait_s
        while not bucket.try_acquire():
            wait = max(bucket.wait_time(), 0.01)
            if deadline is not None:
                remaining = deadline - clock()
                if remaining <= 0:
                    return False
                wait = min(wait, remaining)
            await asyncio.sleep(wait)
        return True

    def penalize(self, seconds: float = 60.0) -> None:
        """A 429 on this key blocks BOTH reads and writes for ``seconds``."""
        for b in self.buckets.values():
            b.penalize(seconds)

    @staticmethod
    def kind_for_method(method: str) -> Kind:
        return Kind.READ if method.upper() in ("GET", "HEAD") else Kind.WRITE


# --------------------------------------------------------------------------------------
# Account-wide budget (SIG changelog 2026-10-01: limits apply per ACCOUNT, not per key)
# --------------------------------------------------------------------------------------


class Priority(IntEnum):
    """Who gets the next account token. Lower = sooner.

    Writes: URGENT = cancels (cancel-all, cancel one order) and risk-reducing order
            placements (recycler sell-backs; ``sig_client.placement_priority``),
            HIGH = opening order placement, NORMAL = everything else (realtime token).
    Reads:  URGENT = reconciliation (positions, open orders, fills),
            HIGH = account balance / P&L, the fast position poll and the silent-feed
            fill poll (``ops/position_poll.py``), priority book refresh,
            NORMAL = order books and market data, LOW = leaderboard and analytics.
    """

    URGENT = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3


_PRIORITY: ContextVar[Priority | None] = ContextVar("sig_request_priority", default=None)


def current_priority() -> Priority | None:
    """Priority set by an enclosing ``sig_priority`` block (None = classify by path)."""
    return _PRIORITY.get()


@contextmanager
def sig_priority(priority: Priority) -> Iterator[None]:
    """Tag every SIG request made inside the block (this task only) with ``priority``::

        with sig_priority(Priority.LOW):
            await client.get_trades(...)
    """
    token = _PRIORITY.set(priority)
    try:
        yield
    finally:
        _PRIORITY.reset(token)


@dataclass
class _Waiter:
    seq: int
    priority: Priority
    key: str
    since: float


class AccountBudget:
    """ONE read bucket and ONE write bucket shared by every SIG key in this process.

    SIG gives the whole account 100 reads + 30 writes a minute; more keys add nothing. We
    target 80% (80 / 24) and subtract the fixed budgets of our OTHER processes
    (``external_*_per_min``: the account-snapshot container, CLIs), so the in-process
    sustained rate is ``target - external``. Bursts are small (10 reads, 5 writes): the
    worst 60 s window is ``rate + burst``.

    Order of service (per kind): strict by :class:`Priority`; inside one priority the key
    served least recently goes first (one chatty key cannot crowd out the others), then
    first come first served. Two things keep this honest:

    - Reserved tokens: a priority-``p`` request needs ``1 + p`` tokens in the bucket, so
      the last token is always kept for an URGENT request (a cancel / a reconciliation
      read goes out at once even while lower traffic has drained the bucket).
    - Aging: a waiter is promoted one level per ``aging_s`` waited, up to HIGH (never to
      URGENT), so background reads cannot starve forever.

    ``bypass=True`` (kill-switch cancel-all only) skips the soft target, the queue and
    every pause: it sends immediately and SIG's own limit is the only bound. The token is
    still charged (the bucket goes negative and everyone else pays it back). Only after a
    429 on a bypass request are bypass sends spaced out (2 s doubling to 10 s).

    429 (``on_429``), for that kind only: with ``Retry-After`` everyone except bypass
    waits that long; without it (trading-engine throttle) an adaptive pause of
    ``base_pause_s`` growing x``pause_growth`` on repeats up to ``max_pause_s`` (URGENT
    requests wait at most ``urgent_pause_s`` of it). Several keys reporting the same
    429 burst count once.
    """

    def __init__(
        self,
        *,
        reads_per_min: float = 80.0,
        writes_per_min: float = 24.0,
        external_reads_per_min: float = 0.0,
        external_writes_per_min: float = 0.0,
        read_burst: float = 10.0,
        write_burst: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        aging_s: float = 20.0,
        base_pause_s: float = 10.0,
        max_pause_s: float = 60.0,
        pause_growth: float = 1.5,
        pause_reset_s: float = 120.0,
        urgent_pause_s: float = 2.0,
        max_retry_after_s: float = 300.0,
        poll_s: float = 0.25,
    ) -> None:
        self.targets = {Kind.READ: reads_per_min, Kind.WRITE: writes_per_min}
        self.external = {Kind.READ: external_reads_per_min,
                         Kind.WRITE: external_writes_per_min}
        # Never below 1/min: a misconfigured external budget must not stop cancels.
        self.per_min = {k: max(1.0, self.targets[k] - self.external[k]) for k in Kind}
        self.burst = {Kind.READ: max(1.0, read_burst), Kind.WRITE: max(1.0, write_burst)}
        self._clock = clock
        self._sleep = sleep
        self.aging_s = aging_s
        self.base_pause_s = base_pause_s
        self.max_pause_s = max_pause_s
        self.pause_growth = pause_growth
        self.pause_reset_s = pause_reset_s
        self.urgent_pause_s = urgent_pause_s
        self.max_retry_after_s = max_retry_after_s
        self.poll_s = poll_s
        now = clock()
        self._tokens = dict(self.burst)
        self._last = {k: now for k in Kind}
        self._hard_until = {k: 0.0 for k in Kind}  # Retry-After: all but bypass
        self._soft_until = {k: 0.0 for k in Kind}  # adaptive: below URGENT
        self._urgent_until = {k: 0.0 for k in Kind}  # adaptive: URGENT (short)
        self._step = {k: 0.0 for k in Kind}
        self._bypass_until = {k: 0.0 for k in Kind}
        self._bypass_step = {k: 0.0 for k in Kind}
        self._waiters: dict[Kind, list[_Waiter]] = {k: [] for k in Kind}
        self._seq = 0
        self._served = 0
        self._served_at: dict[str, int] = {}
        self._sent: dict[Kind, deque[tuple[float, str]]] = {k: deque() for k in Kind}
        self._429s: dict[Kind, deque[float]] = {k: deque() for k in Kind}
        self.total_429 = 0
        self.total_bypass = 0
        self.total_timeouts = 0

    # ------------------------------------------------------------------ internals

    def _refill(self, kind: Kind, now: float) -> None:
        dt = now - self._last[kind]
        if dt > 0:
            self._tokens[kind] = min(self.burst[kind],
                                     self._tokens[kind] + dt * self.per_min[kind] / 60.0)
            self._last[kind] = now

    def _reserve(self, kind: Kind, level: int) -> float:
        return float(min(level, max(0.0, self.burst[kind] - 1.0)))

    def _level(self, w: _Waiter, now: float) -> int:
        if w.priority <= Priority.HIGH or self.aging_s <= 0:
            return int(w.priority)
        return max(int(Priority.HIGH), int(w.priority) - int((now - w.since) / self.aging_s))

    def _order(self, kind: Kind, now: float) -> list[_Waiter]:
        return sorted(self._waiters[kind], key=lambda w: (
            self._level(w, now), self._served_at.get(w.key, 0), w.seq))

    def _pause_end(self, kind: Kind, level: int) -> float:
        soft = self._urgent_until[kind] if level == Priority.URGENT else self._soft_until[kind]
        return max(self._hard_until[kind], soft)

    def _wait_for(self, kind: Kind, w: _Waiter, now: float) -> float:
        """Seconds until ``w`` may send (0 = now). An estimate while others are ahead."""
        level = self._level(w, now)
        ahead = self._order(kind, now).index(w)
        need = 1.0 + self._reserve(kind, level) + ahead
        t_tokens = max(0.0, (need - self._tokens[kind]) * 60.0 / self.per_min[kind])
        wait = max(self._pause_end(kind, level) - now, t_tokens)
        if ahead > 0:
            return max(wait, 0.01)
        return max(wait, 0.0)

    def _take(self, kind: Kind, key: str, now: float) -> None:
        self._tokens[kind] -= 1.0
        self._served += 1
        self._served_at[key] = self._served
        self._sent[kind].append((now, key))
        self._trim(now)

    def _trim(self, now: float) -> None:
        cutoff = now - 60.0
        for kind in Kind:
            sent = self._sent[kind]
            while sent and sent[0][0] < cutoff:
                sent.popleft()
            hits = self._429s[kind]
            while hits and hits[0] < cutoff:
                hits.popleft()

    # ------------------------------------------------------------------ public

    async def acquire(
        self,
        kind: Kind,
        priority: Priority = Priority.NORMAL,
        *,
        key: str = "",
        timeout_s: float | None = None,
        bypass: bool = False,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> bool:
        """Wait for one account token. False if it cannot arrive within ``timeout_s``
        (checked up front from the queue position, and again while waiting)."""
        nap = sleep or self._sleep
        start = self._clock()
        deadline = None if timeout_s is None else start + timeout_s
        if bypass:
            while True:
                now = self._clock()
                wait = self._bypass_until[kind] - now
                if wait <= 0:
                    break
                if deadline is not None and now + wait > deadline:
                    self.total_timeouts += 1
                    return False
                await nap(min(wait, self.poll_s))
            self._refill(kind, now)
            self._take(kind, key, now)
            # Debt is bounded: at most one minute of budget to pay back.
            self._tokens[kind] = max(self._tokens[kind], -self.per_min[kind])
            self.total_bypass += 1
            return True
        self._seq += 1
        w = _Waiter(self._seq, priority, key, start)
        self._waiters[kind].append(w)
        try:
            while True:
                now = self._clock()
                self._refill(kind, now)
                wait = self._wait_for(kind, w, now)
                if wait <= 0:
                    self._take(kind, key, now)
                    return True
                if deadline is not None and now + wait > deadline + 1e-9:
                    self.total_timeouts += 1
                    return False
                await nap(min(max(wait, 0.01), self.poll_s))
        finally:
            self._waiters[kind].remove(w)

    def on_429(self, kind: Kind, retry_after: float | None = None, *,
               bypass: bool = False) -> float:
        """SIG answered 429 to a ``kind`` request. Returns the pause now in force (s)."""
        now = self._clock()
        self.total_429 += 1
        self._429s[kind].append(now)
        self._trim(now)
        if retry_after is not None and retry_after > 0:
            end = now + min(retry_after, self.max_retry_after_s)
            self._hard_until[kind] = max(self._hard_until[kind], end)
        elif now >= self._soft_until[kind]:
            # A new throttle (not another key reporting the one we are already pausing
            # for): start at the base, grow if the last pause ended recently.
            recent = (self._step[kind] > 0
                      and now - self._soft_until[kind] <= self.pause_reset_s)
            self._step[kind] = (min(self.max_pause_s, self._step[kind] * self.pause_growth)
                                if recent else self.base_pause_s)
            self._soft_until[kind] = now + self._step[kind]
            self._urgent_until[kind] = now + min(self._step[kind], self.urgent_pause_s)
        if bypass:
            self._bypass_step[kind] = min(10.0, max(2.0, self._bypass_step[kind] * 2.0))
            self._bypass_until[kind] = now + self._bypass_step[kind]
        return self.pause_remaining(kind)

    def on_bypass_ok(self, kind: Kind) -> None:
        """A bypass request was answered (not 429): drop the bypass spacing."""
        self._bypass_step[kind] = 0.0
        self._bypass_until[kind] = 0.0

    def pause_remaining(self, kind: Kind, priority: Priority = Priority.NORMAL) -> float:
        return max(0.0, self._pause_end(kind, int(priority)) - self._clock())

    def used_last_min(self, kind: Kind) -> int:
        self._trim(self._clock())
        return len(self._sent[kind])

    def snapshot(self) -> dict[str, Any]:
        """For ``/status``: usage in the last 60 s, 429s, and who is waiting."""
        now = self._clock()
        self._trim(now)
        out: dict[str, Any] = {
            "http_429_total": self.total_429,
            "bypass_sends_total": self.total_bypass,
            "local_timeouts_total": self.total_timeouts,
        }
        by_key: dict[str, dict[str, int]] = {}
        for kind in Kind:
            self._refill(kind, now)
            waiting = {p.name.lower(): 0 for p in Priority}
            for w in self._waiters[kind]:
                waiting[w.priority.name.lower()] += 1
            for _, key in self._sent[kind]:
                by_key.setdefault(key or "?", {"read": 0, "write": 0})[kind.value] += 1
            out[f"{kind.value}s"] = {
                "used_last_min": len(self._sent[kind]),
                "in_app_target_per_min": round(self.per_min[kind], 2),
                "account_target_per_min": self.targets[kind],
                "external_reserved_per_min": self.external[kind],
                "tokens_available": round(self._tokens[kind], 2),
                "burst": self.burst[kind],
                "http_429_last_min": len(self._429s[kind]),
                "paused_s": round(self.pause_remaining(kind), 1),
                "waiting": waiting,
                "waiting_total": len(self._waiters[kind]),
            }
        out["used_by_key_last_min"] = by_key
        return out
