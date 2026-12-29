"""Fast position poll + silent-feed fill poll (ops/position_poll.py, 2026-10-03)."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.core.bus import EventBus
from sigcup.core.clock import FakeClock
from sigcup.core.models import Fill, FillEvent, Position, ResyncRequired, Side
from sigcup.core.ratelimit import Priority, current_priority
from sigcup.ops.position_poll import (
    POSITION_CHANGE_REASON,
    PositionPollConfig,
    PositionPoller,
    SilentFeedFillPoller,
)
from sigcup.ops.reconcile import Reconciler
from tests.ops.test_reconcile import FakeKill, FakeReader
from tests.risk.fakes import T0, make_env, position


class Reads:
    """Scripted positions reads that also record the account-budget priority."""

    def __init__(self, *snaps: list[Position]) -> None:
        self.snaps = list(snaps)
        self.priorities: list[Priority | None] = []
        self.fail: BaseException | None = None

    async def __call__(self) -> list[Position]:
        self.priorities.append(current_priority())
        if self.fail is not None:
            raise self.fail
        return self.snaps.pop(0) if len(self.snaps) > 1 else self.snaps[0]


def resyncs(sub: Any) -> list[str]:
    out = []
    while (e := sub.get_nowait()) is not None:
        assert isinstance(e, ResyncRequired)
        out.append(e.reason)
    return out


def make_poller(reads: Reads, expected: dict[str, float], bus: EventBus,
                clock: FakeClock, **cfg: Any) -> PositionPoller:
    return PositionPoller(read_positions=reads, expected_positions=lambda: expected,
                          clock=clock, bus=bus, config=PositionPollConfig(**cfg))


async def test_mismatch_triggers_account_resync_once_per_new_quantity() -> None:
    bus, clock = EventBus(), FakeClock(T0)
    sub = bus.subscribe(ResyncRequired)
    expected = {"100": 100.0}
    reads = Reads([position("100", 100, 40)])
    p = make_poller(reads, expected, bus, clock)

    assert await p.poll_once() == ["100"]  # first read: everything is "new"
    assert resyncs(sub) == []  # agrees with the book: no reconciliation
    assert p.holding("100") == (T0, 100.0) and p.holding("999") == (T0, 0.0)

    # A taker lifted 60 of our offer; the (silent) feed told us nothing.
    reads.snaps = [[position("100", 40, 16)]]
    clock.advance(25)
    assert await p.poll_once() == ["100"]
    assert resyncs(sub) == [POSITION_CHANGE_REASON]
    assert p.triggers == 1 and p.holding("100") == (clock.now(), 40.0)

    # Same mismatch again (reconciliation deferred it): no second trigger.
    clock.advance(25)
    assert await p.poll_once() == []
    assert resyncs(sub) == []

    # Another fill: new quantity -> triggers again.
    reads.snaps = [[position("100", 30, 12)]]
    clock.advance(25)
    await p.poll_once()
    assert resyncs(sub) == [POSITION_CHANGE_REASON]

    # Book caught up (reconciliation adopted): quiet. Position closed out entirely.
    expected["100"] = 30.0
    clock.advance(25)
    await p.poll_once()
    assert resyncs(sub) == []
    reads.snaps = [[]]
    clock.advance(25)
    assert await p.poll_once() == ["100"]
    assert resyncs(sub) == [POSITION_CHANGE_REASON]


async def test_book_already_knows_the_fill_no_trigger() -> None:
    """The feed delivered the fill: the book's expectation already matches SIG."""
    bus, clock = EventBus(), FakeClock(T0)
    sub = bus.subscribe(ResyncRequired)
    expected = {"100": 100.0}
    reads = Reads([position("100", 100, 40)], [position("100", 40, 16)])
    p = make_poller(reads, expected, bus, clock)
    await p.poll_once()
    expected["100"] = 40.0
    assert await p.poll_once() == ["100"]
    assert resyncs(sub) == []


async def test_reads_tagged_high_priority_and_failures_counted() -> None:
    bus, clock = EventBus(), FakeClock(T0)
    reads = Reads([])
    p = make_poller(reads, {}, bus, clock)
    await p.poll_once()
    assert reads.priorities == [Priority.HIGH]
    assert current_priority() is None  # the tag does not leak out
    reads.fail = RuntimeError("503")
    with pytest.raises(RuntimeError):
        await p.poll_once()
    assert p.snapshot is not None and p.polls == 1  # previous snapshot kept


async def test_run_loop_polls_on_interval_and_on_request() -> None:
    bus, clock = EventBus(), FakeClock(T0)
    reads = Reads([position("100", 10, 4)])
    slept: list[float] = []

    async def fake_sleep(s: float) -> None:
        slept.append(s)
        await asyncio.sleep(0)

    p = PositionPoller(read_positions=reads, expected_positions=dict, clock=clock,
                       bus=bus, config=PositionPollConfig(interval_s=3600.0,
                                                          min_spacing_s=10.0),
                       sleep=fake_sleep)
    task = asyncio.create_task(p.run())
    for _ in range(5):
        await asyncio.sleep(0)
    assert p.polls == 1  # first read at once; next one an hour away
    clock.advance(4)
    p.request_poll()
    for _ in range(10):
        await asyncio.sleep(0)
    assert p.polls == 2
    assert slept and slept[0] == pytest.approx(6.0)  # spaced >= 10 s from the last read
    reads.fail = RuntimeError("boom")
    p.request_poll()
    for _ in range(10):
        await asyncio.sleep(0)
    assert p.failures >= 1 and p.status()["last_error"] == "RuntimeError: boom"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_disabled_poller_returns_immediately() -> None:
    p = PositionPoller(read_positions=Reads([]), expected_positions=dict,
                       clock=FakeClock(T0), config=PositionPollConfig(enabled=False))
    await asyncio.wait_for(p.run(), 1.0)
    assert p.polls == 0


async def test_position_change_runs_reconciliation_and_adopts(tmp_path: Path) -> None:
    """End to end: poll sees SIG's position moved -> account resync -> the Reconciler
    runs at once and adopts SIG's positions (fills known within one poll)."""
    env = make_env(tmp_path)
    env.fv.set("100", 0.5)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 100, 40)])
    rec = Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock,
                     storage=env.storage, bus=env.bus, sleep=lambda s: asyncio.sleep(0))
    await rec.run("startup", bootstrap=True)
    assert env.book.position_qty("100") == pytest.approx(100)
    sub = env.bus.subscribe(ResyncRequired, name="reconcile")
    follower = asyncio.create_task(rec.follow_resyncs(sub))

    env.clock.advance(60)
    reader.positions = [[position("100", 40, 16)]]  # 60 sold, feed silent
    poll = PositionPoller(read_positions=reader.get_positions,
                          expected_positions=env.book.expected_positions,
                          clock=env.clock, bus=env.bus)
    await poll.poll_once()
    for _ in range(50):
        await asyncio.sleep(0)
        if rec.last_result is not None and rec.last_result.trigger.startswith("resync"):
            break
    assert rec.last_result is not None
    assert rec.last_result.trigger == f"resync:{POSITION_CHANGE_REASON}"
    assert env.book.position_qty("100") == pytest.approx(40)
    assert env.book.positions_as_of is not None and env.book.positions_as_of >= T0
    follower.cancel()


# ------------------------------------------------------------------ silent-feed fills


def fill(fid: str, at_s: float, qty: float = 5.0) -> Fill:
    return Fill(order_id="o1", fill_id=fid, exchange_id="100", market_id="m100",
                side=Side.YES, price=0.5, quantity=qty,
                executed_at=T0 + timedelta(seconds=at_s), origin="rest")


async def test_silent_fill_poller_reads_only_while_feed_is_silent() -> None:
    bus, clock = EventBus(), FakeClock(T0)
    sub = bus.subscribe(FillEvent)
    silent = {"v": False}
    calls: list[Priority | None] = []
    page = [fill("old", -60), fill("a", 5)]

    async def read() -> list[Fill]:
        calls.append(current_priority())
        return list(page)

    naps: list[float] = []

    async def nap(s: float) -> None:
        naps.append(s)
        await asyncio.sleep(0)

    fp = SilentFeedFillPoller(read_fills=read, bus=bus, active=lambda: silent["v"],
                              clock=clock, interval_s=30.0, sleep=nap)
    task = asyncio.create_task(fp.run())
    for _ in range(5):
        await asyncio.sleep(0)
    assert calls == []  # healthy feed: no reads at all
    silent["v"] = True  # connected but silent
    for _ in range(5):
        await asyncio.sleep(0)
    assert calls and calls[0] is Priority.HIGH
    got = []
    while (e := sub.get_nowait()) is not None:
        assert isinstance(e, FillEvent)
        got.append(e.fill.fill_id)
    assert got == ["a"]  # fills before the poller started are not re-published
    page.append(fill("b", 40))
    for _ in range(5):
        await asyncio.sleep(0)
    got = []
    while (e := sub.get_nowait()) is not None:
        assert isinstance(e, FillEvent)
        got.append(e.fill.fill_id)
    assert got == ["b"]  # deduped
    assert 30.0 in naps and fp.status()["active"] is True
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_silent_fill_poller_active_check_failure_is_inactive() -> None:
    def boom() -> bool:
        raise RuntimeError("x")

    async def read() -> list[Fill]:
        raise AssertionError("must not read")

    fp = SilentFeedFillPoller(read_fills=read, bus=EventBus(), active=boom,
                              clock=FakeClock(T0))
    assert fp.is_active() is False
