"""Fast position poll + silent-feed fill poll (2026-10-03).

Why: SIG's Realtime feed is often connected but silent, and ``/portfolio/fills`` can
omit our fills for hours. Our own fills then only showed up through the 300 s
reconciliation timer, so a caught position could sit unknown (and un-offered by the
recycler) for minutes, and the recycler waited up to ~5 min after each expired cover
offer for a positions snapshot newer than the expiry.

``PositionPoller`` reads ``GET /tournaments/{slug}/portfolio/positions`` every
``interval_s`` (25 s: ~2.4 reads a minute) at HIGH read priority (above book reads,
below reconciliation), whatever the feed is doing. Each snapshot is compared with
what the ExposureBook expects (``expected_positions``). A mismatch that was not
already reported (new exchange or new quantity) publishes an account-level
``ResyncRequired(reason="account_position_change")``: the Reconciler then runs at once
(coalesced, >= its ``min_interval_s`` apart) and adopts SIG's positions through its
normal drift-checked path (``ExposureBook.load_positions``). The poller itself NEVER
writes into the ExposureBook: adoption without the drift checks could hide an oversell
or an unknown order, which is what the reconciliation kill exists for.

The latest snapshot is also offered to the recycler (``holding``): a snapshot taken
after one of its offers ended, that agrees with the book, re-confirms the position, so
the next offer goes out within one poll instead of one reconciliation interval.
``request_poll`` asks for an early read (at most once per ``min_spacing_s``).

``SilentFeedFillPoller`` reads ONE newest-first page of ``/portfolio/fills`` every
``interval_s`` while ``active()`` (the feed is connected but silent / lagging and the
realtime-failed fallback poller is not running) and publishes fills it has not seen as
``FillEvent`` (origin rest; the ExposureBook dedupes and ignores fills already in the
adopted snapshot). Fills executed before the poller was created are never published
(startup reconciliation already covered them).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import structlog

from sigcup.core.bus import EventBus
from sigcup.core.clock import Clock
from sigcup.core.models import Fill, FillEvent, Position, ResyncRequired
from sigcup.core.ratelimit import Priority, sig_priority

log = structlog.get_logger(__name__)

EPS = 1e-6
POSITION_CHANGE_REASON = "account_position_change"

ReadPositions = Callable[[], Awaitable[Sequence[Position]]]
ReadFills = Callable[[], Awaitable[Sequence[Fill]]]
Expected = Callable[[], Mapping[str, float]]


@dataclass(frozen=True)
class PositionPollConfig:
    enabled: bool = True
    interval_s: float = 25.0  # ~2.4 reads/min
    # Early reads on request (recycler: an offer just ended) at most this often.
    min_spacing_s: float = 10.0
    priority: Priority = Priority.HIGH  # above book reads (NORMAL), below recon (URGENT)
    # Silent-feed REST fill fallback (one page of newest-first fills per read).
    silent_fill_poll: bool = True
    silent_fill_interval_s: float = 30.0  # ~2 reads/min while the feed is silent
    silent_fill_page_size: int = 200


@dataclass(frozen=True)
class PositionSnapshot:
    as_of: datetime  # taken just BEFORE the request was sent (conservative)
    qty: dict[str, float]  # signed (+YES / -NO), flat exchanges absent


class PositionPoller:
    def __init__(
        self,
        *,
        read_positions: ReadPositions,
        expected_positions: Expected,
        clock: Clock,
        bus: EventBus | None = None,
        config: PositionPollConfig | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.cfg = config or PositionPollConfig()
        self._read = read_positions
        self._expected = expected_positions
        self._clock = clock
        self._bus = bus
        self._sleep = sleep
        self.snapshot: PositionSnapshot | None = None
        self._reported: set[tuple[str, float]] = set()
        self._wake = asyncio.Event()
        self._last_read: datetime | None = None
        self.polls = 0
        self.failures = 0
        self.triggers = 0
        self.last_error: str | None = None
        self.last_changed: list[str] = []

    # ------------------------------------------------------------------ queries

    def holding(self, exchange_id: str) -> tuple[datetime, float] | None:
        """(snapshot time, SIG's signed quantity there) from the latest successful
        poll, None before the first one. Flat = 0.0."""
        snap = self.snapshot
        if snap is None:
            return None
        return snap.as_of, snap.qty.get(exchange_id, 0.0)

    def request_poll(self) -> None:
        """Ask for an early read (served no sooner than ``min_spacing_s`` after the
        previous one)."""
        self._wake.set()

    def status(self) -> dict[str, Any]:
        snap = self.snapshot
        return {
            "enabled": self.cfg.enabled,
            "interval_s": self.cfg.interval_s,
            "polls": self.polls,
            "failures": self.failures,
            "recon_triggers": self.triggers,
            "last_as_of": None if snap is None else snap.as_of.isoformat(),
            "positions": None if snap is None else len(snap.qty),
            "last_changed": self.last_changed[:20],
            "last_error": self.last_error,
        }

    # ------------------------------------------------------------------ polling

    async def poll_once(self) -> list[str]:
        """One read. Returns the exchanges whose quantity changed since the previous
        snapshot (all of them on the first read). Raises on a failed read."""
        as_of = self._clock.now()
        self._last_read = as_of
        with sig_priority(self.cfg.priority):
            rows = await self._read()
        qty: dict[str, float] = {}
        for p in rows:
            q = float(p.quantity)
            if abs(q) > EPS:
                qty[p.exchange_id] = qty.get(p.exchange_id, 0.0) + q
        prev = self.snapshot
        self.snapshot = PositionSnapshot(as_of, qty)
        self.polls += 1
        old = prev.qty if prev is not None else {}
        changed = sorted(ex for ex in set(old) | set(qty)
                         if abs(old.get(ex, 0.0) - qty.get(ex, 0.0)) > EPS)
        self.last_changed = changed
        await self._check_against_book(qty, changed)
        return changed

    async def _check_against_book(self, qty: Mapping[str, float],
                                  changed: Sequence[str]) -> None:
        try:
            expected = dict(self._expected())
        except Exception:
            log.exception("position_poll.expected_failed")
            return
        mismatch = {(ex, round(qty.get(ex, 0.0), 4))
                    for ex in set(qty) | set(expected)
                    if abs(qty.get(ex, 0.0) - expected.get(ex, 0.0)) > EPS}
        fresh = mismatch - self._reported
        # Remember only current mismatches: one that clears and comes back re-triggers;
        # a persistent one (e.g. drift deferred by reconciliation) triggers once.
        self._reported = mismatch
        if not fresh:
            return
        exs = sorted(ex for ex, _ in fresh)
        log.info("position_poll.mismatch", exchanges=exs[:20],
                 sig={ex: qty.get(ex, 0.0) for ex in exs[:20]},
                 ours={ex: round(expected.get(ex, 0.0), 4) for ex in exs[:20]},
                 changed_since_last=[ex for ex in changed if ex in exs][:20])
        if self._bus is None:
            return
        self.triggers += 1
        await self._bus.publish(ResyncRequired(market_id=None, reason=POSITION_CHANGE_REASON))

    async def _wait_next(self) -> None:
        """Sleep until the interval passes or an early read is requested (but never
        sooner than ``min_spacing_s`` after the last read)."""
        cfg = self.cfg
        try:
            await asyncio.wait_for(self._wake.wait(), timeout=max(0.0, cfg.interval_s))
        except TimeoutError:
            pass
        self._wake.clear()
        last = self._last_read
        if last is not None:
            gap = cfg.min_spacing_s - (self._clock.now() - last).total_seconds()
            if gap > 0:
                await self._sleep(gap)

    async def run(self) -> None:
        if not self.cfg.enabled or self.cfg.interval_s <= 0:
            log.info("position_poll.disabled")
            return
        log.info("position_poll.start", interval_s=self.cfg.interval_s,
                 priority=self.cfg.priority.name)
        while True:
            try:
                await self.poll_once()
                self.last_error = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.failures += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                log.warning("position_poll.failed", error=self.last_error)
            await self._wait_next()


class SilentFeedFillPoller:
    """REST fill fallback while the realtime feed is connected but silent."""

    def __init__(
        self,
        *,
        read_fills: ReadFills,
        bus: EventBus,
        active: Callable[[], bool],
        clock: Clock,
        interval_s: float = 30.0,
        priority: Priority = Priority.HIGH,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        idle_check_s: float = 5.0,
    ) -> None:
        self._read = read_fills
        self._bus = bus
        self._active = active
        self._clock = clock
        self.interval_s = interval_s
        self.priority = priority
        self._sleep = sleep
        self.idle_check_s = idle_check_s
        self.started_at = clock.now()
        self._seen: set[str] = set()
        self.polls = 0
        self.published = 0
        self.failures = 0
        self.was_active = False

    def is_active(self) -> bool:
        try:
            return bool(self._active())
        except Exception:
            log.exception("silent_fill_poll.active_check_failed")
            return False

    async def poll_once(self) -> int:
        with sig_priority(self.priority):
            fills = await self._read()
        self.polls += 1
        floor = self.started_at - timedelta(seconds=1)
        n = 0
        for f in fills:
            if f.dedupe_key in self._seen:
                continue
            self._seen.add(f.dedupe_key)
            if f.executed_at < floor:
                continue
            await self._bus.publish(FillEvent(fill=f))
            n += 1
        if len(self._seen) > 50_000:
            self._seen = set(list(self._seen)[-20_000:])
        self.published += n
        if n:
            log.info("silent_fill_poll.published", fills=n)
        return n

    async def run(self) -> None:
        while True:
            active = self.is_active()
            if active != self.was_active:
                log.warning("silent_fill_poll.active" if active else "silent_fill_poll.idle")
                self.was_active = active
            if not active:
                await self._sleep(self.idle_check_s)
                continue
            try:
                await self.poll_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.failures += 1
                log.warning("silent_fill_poll.failed", error=f"{type(exc).__name__}: {exc}")
            await self._sleep(self.interval_s)

    def status(self) -> dict[str, Any]:
        return {"active": self.was_active, "interval_s": self.interval_s,
                "polls": self.polls, "published": self.published,
                "failures": self.failures}


__all__ = [
    "POSITION_CHANGE_REASON",
    "PositionPollConfig",
    "PositionPoller",
    "PositionSnapshot",
    "SilentFeedFillPoller",
]
