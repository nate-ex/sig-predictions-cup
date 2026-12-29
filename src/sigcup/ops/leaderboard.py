"""Tournament leaderboard snapshotter.

Every ``interval_s`` (2 min) AND on ``LeaderboardTick`` events (debounced: at most one
snapshot per ``min_gap_s``), fetch the top ``pages * page_size`` (default 200) rows of
the tournament leaderboard for ``period=all`` and store them with one snapshot
timestamp. ``myRank`` comes from the first page.

Why a timer as well as the tick: the realtime ``leaderboard:all`` tick tracks GLOBAL
standings, not necessarily our tournament (decisions log, 2026-10-01).

Read budget: at most ``pages`` (2) GETs per snapshot, so <= 1 read/min on average.
Page 2 is skipped when page 1 already holds every row.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Protocol

import structlog

from sigcup.clients.sig_errors import RateLimited
from sigcup.clients.sig_parse import LeaderboardEntry, LeaderboardPage
from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import Clock, SystemClock
from sigcup.core.models import Event, LeaderboardTick

log = structlog.get_logger(__name__)

Period = Literal["1d", "7d", "30d", "all"]
RATE_LIMIT_BACKOFF_S = 60.0  # CLAUDE.md: on 429 back off 60 s on that key


class LeaderboardReader(Protocol):
    """Implemented by ``sigcup.clients.sig_client.SigClient`` (rate-limited, logged)."""

    async def get_tournament_leaderboard(
        self,
        slug: str | None = None,
        period: Period = "all",
        limit: int = 100,
        offset: int = 0,
    ) -> LeaderboardPage: ...


@dataclass(frozen=True)
class LeaderboardSnapshot:
    ts: datetime
    slug: str
    period: str
    total: int
    my_rank: int | None
    entries: Sequence[LeaderboardEntry]
    reads: int


class LeaderboardMeta(Event):
    """Per-snapshot metadata (our rank, field size). Stored in the ``events`` table
    (kind='leaderboard_meta') because ``leaderboard_snapshots`` has no column for it."""

    kind: Literal["leaderboard_meta"] = "leaderboard_meta"
    slug: str
    period: str
    my_rank: int | None
    total: int
    rows: int
    reads: int


class LeaderboardSink(Protocol):
    """Implemented by ``sigcup.data.storage.Storage`` / ``MemoryStorage``."""

    async def record_leaderboard(
        self,
        entries: Sequence[Mapping[str, Any]],
        *,
        ts: datetime | None = None,
        period: str = "all",
    ) -> None: ...

    async def record_event(self, event: Event) -> None: ...


class LeaderboardSnapshotter:
    def __init__(
        self,
        reader: LeaderboardReader,
        sink: LeaderboardSink,
        *,
        slug: str,
        bus: EventBus | None = None,
        clock: Clock | None = None,
        period: Period = "all",
        pages: int = 2,
        page_size: int = 100,
        interval_s: float = 120.0,
        min_gap_s: float = 120.0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._reader = reader
        self._sink = sink
        self.slug = slug
        self._clock = clock or SystemClock()
        self.period: Period = period
        self.pages = pages
        self.page_size = min(page_size, 100)  # API max is 100
        self.interval_s = interval_s
        self.min_gap_s = min_gap_s
        self._mono = monotonic
        self._last_attempt: float | None = None
        self._not_before: float | None = None  # 429: no attempt before this time
        self.rate_limited = 0
        self.latest: LeaderboardSnapshot | None = None
        self.snapshots = 0
        self.failures = 0
        self.skipped_ticks = 0
        self._lock = asyncio.Lock()
        self._sub: Subscription | None = (
            bus.subscribe(LeaderboardTick, name="leaderboard") if bus is not None else None
        )

    @property
    def my_rank(self) -> int | None:
        return self.latest.my_rank if self.latest else None

    def due(self) -> bool:
        if self._not_before is not None and self._mono() < self._not_before:
            return False
        return self._last_attempt is None or self._mono() - self._last_attempt >= self.min_gap_s

    async def snapshot(self) -> LeaderboardSnapshot | None:
        """Fetch up to ``pages`` pages and store them. Returns None on failure (the last
        good snapshot stays in ``latest``). One at a time (lock). The gap to the next
        attempt is measured from when this one FINISHED, so when SIG is slow (a call
        longer than ``interval_s``) attempts do not run back to back. After a 429 the
        next attempt waits at least 60 s."""
        async with self._lock:
            self._last_attempt = self._mono()
            try:
                return await self._snapshot()
            finally:
                self._last_attempt = self._mono()

    async def _snapshot(self) -> LeaderboardSnapshot | None:
        ts = self._clock.now()
        entries: list[LeaderboardEntry] = []
        my_rank: int | None = None
        total = 0
        reads = 0
        try:
            for page_no in range(self.pages):
                page = await self._reader.get_tournament_leaderboard(
                    self.slug, self.period, self.page_size, page_no * self.page_size
                )
                reads += 1
                if page_no == 0:
                    my_rank = page.my_rank
                total = page.total
                entries.extend(page.entries)
                if len(page.entries) < self.page_size or len(entries) >= total:
                    break
        except Exception as exc:
            self.failures += 1
            if isinstance(exc, RateLimited):
                self.rate_limited += 1
                self._not_before = self._mono() + RATE_LIMIT_BACKOFF_S
            log.warning("leaderboard.fetch_failed", error=type(exc).__name__,
                        detail=str(exc)[:200], reads=reads)
            return None
        snap = LeaderboardSnapshot(
            ts=ts, slug=self.slug, period=self.period, total=total, my_rank=my_rank,
            entries=entries, reads=reads,
        )
        try:
            await self._sink.record_leaderboard(
                [e.model_dump() for e in entries], ts=ts, period=self.period
            )
            await self._sink.record_event(
                LeaderboardMeta(ts=ts, slug=self.slug, period=self.period, my_rank=my_rank,
                                total=total, rows=len(entries), reads=reads)
            )
        except Exception as exc:
            self.failures += 1
            log.exception("leaderboard.store_failed", error=type(exc).__name__)
        self.latest = snap
        self.snapshots += 1
        log.info("leaderboard.snapshot", rows=len(entries), total=total, my_rank=my_rank,
                 reads=reads)
        return snap

    async def on_tick(self) -> LeaderboardSnapshot | None:
        """Debounced tick handler: snapshot only if ``min_gap_s`` has passed."""
        if not self.due():
            self.skipped_ticks += 1
            return None
        return await self.snapshot()

    def _seconds_until_timer(self) -> float:
        if self._last_attempt is None:
            return 0.0
        at = self._last_attempt + self.interval_s
        if self._not_before is not None:
            at = max(at, self._not_before)
        return max(0.0, at - self._mono())

    async def run(self) -> None:
        """Timer + tick loop. A tick that arrives early is ignored (the timer covers it)."""
        try:
            while True:
                wait = self._seconds_until_timer()
                if self._sub is None:
                    await asyncio.sleep(wait)
                    await self.snapshot()
                    continue
                try:
                    await asyncio.wait_for(self._sub.get(), timeout=wait if wait > 0 else 0.001)
                except TimeoutError:
                    await self.snapshot()
                else:
                    await self.on_tick()
        finally:
            if self._sub is not None:
                with contextlib.suppress(Exception):
                    self._sub.close()
