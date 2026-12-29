from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from sigcup.clients.sig_errors import RateLimited
from sigcup.clients.sig_parse import LeaderboardPage
from sigcup.core.bus import EventBus
from sigcup.core.clock import FakeClock
from sigcup.core.models import LeaderboardTick
from sigcup.data.storage import MemoryStorage
from sigcup.ops.leaderboard import LeaderboardSnapshotter


def page(total: int, offset: int, limit: int, my_rank: int | None = 7) -> LeaderboardPage:
    n = max(0, min(limit, total - offset))
    rows: list[dict[str, Any]] = [
        {"rank": offset + i + 1, "profileId": f"p{offset + i}", "username": f"u{offset + i}",
         "pnl": 1000.0 - offset - i, "tradesCount": 3, "volume": 10.0, "winRate": None,
         "roi": 1.0}
        for i in range(n)
    ]
    return LeaderboardPage.model_validate(
        {"leaderboard": rows, "total": total, "period": "all", "limit": limit,
         "offset": offset, "myRank": my_rank, "season": None, "boundGroups": [],
         "activeGroupId": None}
    )


class FakeReader:
    def __init__(self, total: int) -> None:
        self.total = total
        self.calls: list[tuple[str | None, str, int, int]] = []
        self.fail = False

    async def get_tournament_leaderboard(
        self, slug: str | None = None, period: str = "all", limit: int = 100, offset: int = 0
    ) -> LeaderboardPage:
        self.calls.append((slug, period, limit, offset))
        if self.fail:
            raise RuntimeError("502")
        return page(self.total, offset, limit)


class Mono:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def make(total: int) -> tuple[LeaderboardSnapshotter, FakeReader, MemoryStorage, Mono]:
    reader, store, mono = FakeReader(total), MemoryStorage(), Mono()
    snap = LeaderboardSnapshotter(
        reader, store, slug="midterm-elections", monotonic=mono,
        clock=FakeClock(datetime(2026, 10, 1, 16, 0, tzinfo=UTC)),
    )
    return snap, reader, store, mono


async def test_two_pages_top_200() -> None:
    snap, reader, store, _ = make(5000)
    s = await snap.snapshot()
    assert s is not None and s.reads == 2 and len(s.entries) == 200 and s.my_rank == 7
    assert reader.calls == [("midterm-elections", "all", 100, 0),
                            ("midterm-elections", "all", 100, 100)]
    rows = store.tables["leaderboard_snapshots"]
    assert len(rows) == 200 and rows[0]["profile_id"] == "p0" and rows[199]["rank"] == 200
    assert len({r["ts"] for r in rows}) == 1 and rows[0]["period"] == "all"
    meta = [e for e in store.tables["events"] if e["kind"] == "leaderboard_meta"]
    assert meta[0]["payload"]["my_rank"] == 7 and meta[0]["payload"]["total"] == 5000


async def test_small_field_uses_one_read() -> None:
    snap, _, _, _ = make(60)
    s = await snap.snapshot()
    assert s is not None and s.reads == 1 and len(s.entries) == 60
    snap2, _, _, _ = make(100)
    s2 = await snap2.snapshot()
    assert s2 is not None and s2.reads == 1


async def test_tick_debounce() -> None:
    snap, reader, _, mono = make(5000)
    assert await snap.on_tick() is not None
    mono.t = 60
    assert await snap.on_tick() is None
    assert snap.skipped_ticks == 1 and len(reader.calls) == 2
    mono.t = 121
    assert await snap.on_tick() is not None
    assert len(reader.calls) == 4  # <= 2 reads per snapshot


async def test_failure_is_contained_and_counts_as_attempt() -> None:
    snap, reader, store, mono = make(5000)
    reader.fail = True
    assert await snap.snapshot() is None
    assert snap.failures == 1 and not store.tables["leaderboard_snapshots"]
    assert not snap.due()  # no hammering on failure
    mono.t = 120
    reader.fail = False
    assert await snap.on_tick() is not None


async def test_run_loop_timer_and_ticks() -> None:
    bus = EventBus()
    reader, store = FakeReader(50), MemoryStorage()
    snap = LeaderboardSnapshotter(reader, store, slug="s", bus=bus, interval_s=0.1,
                                  min_gap_s=0.1)
    task = asyncio.create_task(snap.run())
    await asyncio.sleep(0.02)  # first snapshot immediately
    for _ in range(5):
        await bus.publish(LeaderboardTick())  # burst of ticks: debounced
    await asyncio.sleep(0.25)
    task.cancel()
    assert 2 <= snap.snapshots <= 4
    assert snap.skipped_ticks >= 4


async def test_gap_is_measured_from_the_end_of_a_slow_attempt() -> None:
    """SIG slow: a fetch that takes longer than the interval must not be followed at
    once by the next one (no back-to-back / piled-up requests)."""
    snap, reader, _, mono = make(50)
    snap.interval_s = snap.min_gap_s = 5.0
    orig = reader.get_tournament_leaderboard

    async def slow(*a: Any, **kw: Any) -> LeaderboardPage:
        mono.t += 40.0  # the call itself took 40 s
        return await orig(*a, **kw)

    reader.get_tournament_leaderboard = slow  # type: ignore[method-assign]
    assert await snap.snapshot() is not None
    assert mono.t == 40.0
    assert not snap.due() and snap._seconds_until_timer() == 5.0
    mono.t = 45.0
    assert snap.due() and snap._seconds_until_timer() == 0.0


async def test_concurrent_snapshots_do_not_overlap() -> None:
    snap, reader, _, _ = make(50)
    active = peak = 0
    orig = reader.get_tournament_leaderboard

    async def tracked(*a: Any, **kw: Any) -> LeaderboardPage:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return await orig(*a, **kw)

    reader.get_tournament_leaderboard = tracked  # type: ignore[method-assign]
    await asyncio.gather(snap.snapshot(), snap.snapshot(), snap.snapshot())
    assert peak == 1 and snap.snapshots == 3


async def test_429_backs_off_60s_and_keeps_last_good_value() -> None:
    snap, reader, store, mono = make(50)
    snap.interval_s = snap.min_gap_s = 5.0
    assert await snap.snapshot() is not None
    good = snap.latest
    rows = len(store.tables["leaderboard_snapshots"])

    async def limited(*a: Any, **kw: Any) -> LeaderboardPage:
        raise RateLimited(429, "RATE_LIMITED", "slow down")

    orig = reader.get_tournament_leaderboard
    reader.get_tournament_leaderboard = limited  # type: ignore[method-assign]
    mono.t = 10.0
    assert await snap.snapshot() is None
    assert snap.rate_limited == 1 and snap.failures == 1
    assert snap.latest is good and snap.my_rank == 7  # last good value kept
    assert len(store.tables["leaderboard_snapshots"]) == rows
    mono.t = 30.0  # well past the 5 s interval, still inside the 60 s penalty
    assert not snap.due() and snap._seconds_until_timer() == 40.0
    assert await snap.on_tick() is None
    mono.t = 70.0
    reader.get_tournament_leaderboard = orig  # type: ignore[method-assign]
    assert snap.due() and await snap.on_tick() is not None


async def test_run_loop_survives_timeouts() -> None:
    reader, store = FakeReader(50), MemoryStorage()
    reader.fail = True
    snap = LeaderboardSnapshotter(reader, store, slug="s", interval_s=0.02, min_gap_s=0.02)
    task = asyncio.create_task(snap.run())
    await asyncio.sleep(0.1)
    assert not task.done() and snap.failures >= 2 and snap.latest is None
    reader.fail = False
    await asyncio.sleep(0.1)
    assert not task.done() and snap.snapshots >= 1
    task.cancel()
