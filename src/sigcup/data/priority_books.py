"""Priority book refresh (Nate 2026-10-02 ~13:00 ET: the books of the markets where we
have manual deep buckets must be re-read "as often as possible").

SIG's Realtime feed is often silent or minutes late, and a feed that is healthy overall
can still be quiet for one market. This loop keeps a SMALL set of books current over
REST: the exchanges that have a manual deep bucket right now, plus an optional extra
list set live (``POST /tune`` target ``app``).

A market is re-read (one ``GET /markets/{id}/orderbook`` returns every exchange of that
market) when

- the feed is unhealthy: every covered market, round-robin, least recently read first;
- the feed is healthy: only a market where a covered exchange has had neither a pushed
  book nor one of our own reads in the last ``priority_book_max_age_s`` seconds.

Pacing: at most ``priority_book_reads_per_min`` reads a minute (start to start), one read
at a time, on top of the seeder's own pacing and the account budget. These reads are
tagged HIGH priority (``sig_priority``; same class as balance reads): ahead of the
generic NORMAL book reads (expiry resyncs, silent refresh), which otherwise queue up in
front of them while the feed is silent (10-02: 1 priority read a minute), and always
behind URGENT reconciliation reads.

The read goes through the app's normal single-market resync path (``BookSeeder``), so
the result is applied with ``BookCache.seed_from_rest``: a newer pushed book is never
overwritten. This module never places or cancels an order. ROLLBACK:
``priority_book_reads_per_min`` = 0 (live).
"""

from __future__ import annotations

import asyncio
import statistics
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timedelta
from typing import Any

import structlog
from pydantic import BaseModel, ConfigDict, Field

from sigcup.core.clock import Clock, SystemClock
from sigcup.core.ratelimit import Priority, sig_priority
from sigcup.data.trade_poller import BookSource

log = structlog.get_logger(__name__)


class AppTuning(BaseModel):
    """Live-tunable app settings (``POST /tune`` target ``app``)."""

    model_config = ConfigDict(extra="forbid")

    # Max REST book reads a minute for the priority set (0 = off).
    priority_book_reads_per_min: float = Field(default=30.0, ge=0.0, le=60.0)
    # Feed healthy: re-read a priority book with no push / read for this long.
    priority_book_max_age_s: float = Field(default=20.0, ge=2.0, le=3600.0)
    # Exchanges covered in addition to the ones with a manual bucket.
    priority_book_extra_exchanges: list[str] = Field(default_factory=list, max_length=100)
    # REST trade tape rate while the feed is unhealthy (LOW-priority reads). None = as
    # configured at startup.
    trade_poll_reads_per_min: float | None = Field(default=None, ge=0.0, le=60.0)


class PriorityBookRefresher:
    def __init__(
        self,
        *,
        bucket_exchanges: Callable[[], Sequence[str]],
        market_of: Callable[[str], str | None],
        books: BookSource,
        read_market: Callable[[str], Awaitable[Any]],
        feed_unhealthy: Callable[[], bool],
        clock: Clock | None = None,
        tuning: AppTuning | None = None,
        tick_s: float = 1.0,
    ) -> None:
        self._bucket_exchanges = bucket_exchanges
        self._market_of = market_of
        self._books = books
        self._read_market = read_market
        self._unhealthy = feed_unhealthy
        self._clock: Clock = clock or SystemClock()
        self.tuning = tuning or AppTuning()
        self._tick_s = tick_s
        self._read_at: dict[str, datetime] = {}  # market -> last successful read
        self._tried_at: dict[str, datetime] = {}  # market -> last attempt (round-robin)
        self._last_at: datetime | None = None  # start of the last read
        self._times: deque[datetime] = deque()
        self.reads = 0
        self.errors = 0
        self.last_error: str | None = None

    # -- the covered set ------------------------------------------------------------------

    def exchanges(self) -> list[str]:
        try:
            auto = [str(e) for e in self._bucket_exchanges()]
        except Exception:  # the bucket bot must never be able to stop this loop
            log.exception("priority_books.bucket_list_failed")
            auto = []
        return list(dict.fromkeys([*auto, *self.tuning.priority_book_extra_exchanges]))

    def _by_market(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for ex in self.exchanges():
            mid = self._market_of(ex)
            if mid is not None:
                out.setdefault(mid, []).append(ex)
        return out

    def enabled(self) -> bool:
        return self.tuning.priority_book_reads_per_min > 0

    def covered_markets(self) -> set[str]:
        """Markets this loop keeps current (the generic silent refresh skips them)."""
        return set(self._by_market()) if self.enabled() else set()

    def _seen_at(self, market_id: str, exchange_id: str) -> datetime | None:
        """When this exchange's book was last known current: the held book's arrival
        (push or REST) or our last successful read of its market, whichever is later."""
        book = self._books.get(exchange_id)
        cands = [t for t in (book.received_at if book is not None else None,
                             self._read_at.get(market_id)) if t is not None]
        return max(cands) if cands else None

    def _due(self, now: datetime) -> str | None:
        by_market = self._by_market()
        if not by_market:
            return None
        unhealthy = bool(self._unhealthy())
        max_age = timedelta(seconds=self.tuning.priority_book_max_age_s)
        due: list[str] = []
        for mid, exs in by_market.items():
            if unhealthy:
                due.append(mid)
                continue
            seen = [self._seen_at(mid, ex) for ex in exs]
            if any(s is None or now - s > max_age for s in seen):
                due.append(mid)
        if not due:
            return None
        return min(due, key=lambda m: (m in self._tried_at, self._tried_at.get(m)))

    # -- loop -----------------------------------------------------------------------------

    async def step(self) -> str | None:
        """At most one read. Returns the market read (None = nothing due / paced)."""
        rpm = self.tuning.priority_book_reads_per_min
        if rpm <= 0:
            return None
        now = self._clock.now()
        # The gap uses the rate in force NOW, so a live change applies at once.
        if self._last_at is not None and now - self._last_at < self._gap(rpm):
            return None
        mid = self._due(now)
        if mid is None:
            return None
        self._last_at = now
        self._tried_at[mid] = now
        self._times.append(now)
        self.reads += 1
        try:
            # The tag is a context variable: it reaches ``SigHttp.send`` because the
            # seeder awaits the read in THIS task (a read handed to another task would
            # not carry it).
            with sig_priority(Priority.HIGH):
                await self._read_market(mid)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"[:200]
            if self.errors == 1 or self.errors % 50 == 0:
                log.warning("priority_books.read_failed", market_id=mid, errors=self.errors,
                            error=self.last_error)
            return mid
        self._read_at[mid] = self._clock.now()
        return mid

    def _recent(self, now: datetime) -> deque[datetime]:
        minute = timedelta(seconds=60)
        while self._times and now - self._times[0] >= minute:
            self._times.popleft()
        return self._times

    @staticmethod
    def _gap(rpm: float) -> timedelta:
        return timedelta(seconds=60.0 / rpm)

    def _sleep_s(self) -> float:
        rpm = self.tuning.priority_book_reads_per_min
        if rpm <= 0 or self._last_at is None:
            return self._tick_s
        wait = (self._last_at + self._gap(rpm) - self._clock.now()).total_seconds()
        return min(self._tick_s, max(0.05, wait))

    async def run(self) -> None:
        while True:
            try:
                await self.step()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("priority_books.step_failed")
            await asyncio.sleep(self._sleep_s())

    # -- status ---------------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        now = self._clock.now()
        by_market = self._by_market()
        ages: list[float] = []
        unread = 0
        for mid, exs in by_market.items():
            for ex in exs:
                seen = self._seen_at(mid, ex)
                if seen is None:
                    unread += 1
                else:
                    ages.append(max(0.0, (now - seen).total_seconds()))
        return {
            "enabled": self.enabled(),
            "feed_unhealthy": bool(self._unhealthy()),
            "reads_per_min_cap": self.tuning.priority_book_reads_per_min,
            "max_age_s": self.tuning.priority_book_max_age_s,
            "exchanges": sum(len(v) for v in by_market.values()),
            "markets": len(by_market),
            "extra_exchanges": list(self.tuning.priority_book_extra_exchanges),
            "reads_last_min": len(self._recent(now)),
            "reads": self.reads,
            "oldest_book_age_s": round(max(ages), 1) if ages else None,
            "median_book_age_s": round(statistics.median(ages), 1) if ages else None,
            "books_never_read": unread,
            "errors": self.errors,
            "last_error": self.last_error,
        }
