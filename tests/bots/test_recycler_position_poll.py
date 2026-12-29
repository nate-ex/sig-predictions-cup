"""Recycler + fast position poll (2026-10-03): no ~5 min offer gap after a cover offer
expires, and the oversell guard (incident 2026-10-02, 507 shares) still holds."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.bots.recycler import Recycler, RecyclerConfig
from sigcup.core.models import Fill, FillEvent, Side
from tests.bots.test_recycler import LIVE as RLIVE
from tests.bots.test_recycler import Harness, auto_ack
from tests.risk.fakes import make_env, position

SKIP = "awaiting_position_reconfirm"


class FakePoll:
    """Stands in for ``PositionPoller``: SIG's true position, read on request (at the
    next ``serve``) or every ``interval_s`` like the real loop."""

    def __init__(self, h: Harness, interval_s: float = 25.0) -> None:
        self.h = h
        self.sig: dict[str, float] = {}
        self.snap: tuple[datetime, dict[str, float]] | None = None
        self.requested = 0
        self.pending = False
        self.interval_s = interval_s
        self.reads = 0

    def holding(self, exchange_id: str) -> tuple[datetime, float] | None:
        if self.snap is None:
            return None
        return self.snap[0], self.snap[1].get(exchange_id, 0.0)

    def request_poll(self) -> None:
        self.requested += 1
        self.pending = True

    def read(self) -> None:
        self.reads += 1
        self.snap = (self.h.env.clock.now(), dict(self.sig))
        self.pending = False

    def due(self) -> bool:
        return self.pending or self.snap is None or (
            self.h.env.clock.now() - self.snap[0] >= timedelta(seconds=self.interval_s))


def make(tmp_path: Path, **cfg: Any) -> tuple[Harness, FakePoll]:
    env = make_env(tmp_path, live_strategies=RLIVE)
    auto_ack(env)
    base: dict[str, Any] = dict(max_order_cost=env.config.limits.max_order_cost,
                                mode="premium")
    base.update(cfg)
    rec = Recycler(gateway=env.gateway, fair_values=env.fv, mappings=env.mapping,
                   holdings=env.book, clock=env.clock, config=RecyclerConfig(**base),
                   bus=env.bus)
    h = Harness(env, rec)
    poll = FakePoll(h)
    rec._poll = poll
    return h, poll


async def run(h: Harness, poll: FakePoll, seconds: float, *, spacing_s: float = 10.0,
              tick: float = 0.5) -> list[datetime]:
    """Run the bot; the poll serves a request no sooner than ``spacing_s`` after its
    last read (the real poller's ``min_spacing_s``). Returns the send times."""
    end = h.env.clock.now() + timedelta(seconds=seconds)
    sent_at: list[datetime] = []
    while h.env.clock.now() < end:
        for ex, p in h.fresh.items():
            h.env.fv.set(ex, p, confidence=0.9, age_s=0.5)
        if poll.due() and (poll.snap is None or h.env.clock.now() - poll.snap[0]
                           >= timedelta(seconds=spacing_s)):
            poll.read()
        n = len(h.sent)
        await h.rec.step()
        if len(h.sent) > n:
            sent_at.append(h.env.clock.now())
        h.env.clock.advance(tick)
    return sent_at


async def test_expired_unfilled_offer_reposted_within_seconds(tmp_path: Path) -> None:
    h, poll = make(tmp_path)
    h.hold(("100", 100, 40.0))
    poll.sig = {"100": 100.0}
    h.fv("100", 0.50)
    sent_at = await run(h, poll, 400)
    # ttl 300 s (+3.5 s grace): re-posted by the poll, not after a 300 s recon timer.
    assert len(sent_at) == 2 and [p.quantity for p in h.sent] == [100, 100]
    expiry = sent_at[0] + timedelta(seconds=300)
    gap = (sent_at[1] - expiry).total_seconds()
    assert gap <= 30.0, gap
    assert poll.requested >= 1 and h.rec.poll_reconfirms == 1


async def test_late_fill_seen_by_poll_blocks_repost_no_oversell(tmp_path: Path) -> None:
    """The offer filled 60 on SIG before expiring; the silent feed never told us. The
    poll shows 40 while the book still expects 100: no re-confirmation (the poller
    triggers reconciliation instead); after adoption only the real 40 is offered."""
    h, poll = make(tmp_path)
    h.hold(("100", 100, 40.0))
    poll.sig = {"100": 100.0}
    h.fv("100", 0.50)
    await run(h, poll, 200)
    oid = h.live()[0].record.order_id
    filled_at = h.env.clock.now()
    poll.sig = {"100": 40.0}  # SIG truth after the unseen fill
    await run(h, poll, 200)
    assert [p.quantity for p in h.sent] == [100]
    assert [s.reason for s in h.rec.last_skips if s.exchange_id == "100"] == [SKIP]
    # Reconciliation (triggered by the poll's mismatch) adopts SIG's 40.
    h.env.book.load_positions([position("100", 40, 16.0)], as_of=h.env.clock.now())
    await run(h, poll, 15)
    assert [p.quantity for p in h.sent] == [100, 40]
    late = Fill(order_id=oid, exchange_id="100", market_id="m100", side=Side.YES,
                price=0.50, quantity=60, executed_at=filled_at, origin="realtime")
    h.env.book.apply_fill(late)
    h.env.bus.publish_nowait(FillEvent(fill=late))
    await run(h, poll, 120)
    assert h.env.book.position_qty("100") == pytest.approx(40)
    assert sum(o.remaining() for o in h.live()) <= 40


async def test_poll_older_than_the_end_confirms_nothing(tmp_path: Path) -> None:
    h, poll = make(tmp_path)
    h.hold(("100", 100, 40.0))
    poll.sig = {"100": 100.0}
    h.fv("100", 0.50)
    await h.rec.step()
    poll.read()  # taken while the order is live
    h.env.clock.advance(320)
    h.fv("100", 0.50)
    await h.rec.step()
    assert len(h.sent) == 1 and poll.requested == 1  # asked for a fresh read
    assert [s.reason for s in h.rec.last_skips] == [SKIP]


async def test_poll_off_restores_the_old_wait(tmp_path: Path) -> None:
    h, poll = make(tmp_path, use_position_poll=False)
    h.hold(("100", 100, 40.0))
    poll.sig = {"100": 100.0}
    h.fv("100", 0.50)
    await run(h, poll, 400)
    assert len(h.sent) == 1 and poll.requested == 0


async def test_cap_uses_newer_poll_snapshot_and_never_oversells(tmp_path: Path) -> None:
    h, poll = make(tmp_path)
    h.hold(("100", 100, 40.0))  # adopted snapshot one minute ago: 100
    rec = h.rec
    # Newer poll shows 70 (30 sold somewhere we did not hear about): cap 70.
    poll.snap = (h.env.clock.now(), {"100": 70.0})
    assert rec.confirmed_holding("100", Side.YES, 100.0) == pytest.approx(70.0)
    # Our own sale of 20 logged after the poll counts against it.
    rec.sales.append(("100", h.env.clock.now() + timedelta(seconds=1), 20.0))
    assert rec.confirmed_holding("100", Side.YES, 100.0) == pytest.approx(50.0)
    # Poll shows the other side / flat: nothing to sell.
    poll.snap = (h.env.clock.now(), {"100": -5.0})
    assert rec.confirmed_holding("100", Side.YES, 100.0) == 0.0
    # A poll OLDER than the adopted snapshot is ignored (adopted 100 minus sales).
    poll.snap = (h.env.clock.now() - timedelta(hours=1), {"100": 1.0})
    assert rec.confirmed_holding("100", Side.YES, 100.0) == pytest.approx(80.0)
    # Never above the book's own holding.
    poll.snap = (h.env.clock.now(), {"100": 500.0})
    rec.sales.clear()
    assert rec.confirmed_holding("100", Side.YES, 100.0) == pytest.approx(100.0)


async def test_broken_poll_view_falls_back(tmp_path: Path) -> None:
    h, _ = make(tmp_path)

    class Broken:
        def holding(self, exchange_id: str) -> tuple[datetime, float] | None:
            raise RuntimeError("x")

        def request_poll(self) -> None:
            raise RuntimeError("y")

    h.rec._poll = Broken()
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.run_for(320)
    assert len(h.sent) == 1  # old rule: waits for a reconciliation snapshot
    h.resnap()
    await h.run_for(5)
    assert len(h.sent) == 2
