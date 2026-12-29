"""Recycler: no re-post until the position is re-confirmed (incident 2026-10-02).

A cover offer expired, had in fact filled on SIG, the fill was late (silent realtime
feed), and the bot re-posted the same shares: oversold 507 -> kill switch. After a sell
that had an order id ends by expiry or by our own cancel, the exchange waits for a REST
positions snapshot taken after the order ended (or SIG's own closing order update),
capped at ``reconfirm_max_wait_s``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import structlog

from sigcup.core.models import Fill, FillEvent, OrderUpdateEvent, Side
from tests.bots.test_recycler import Harness, make
from tests.risk.fakes import position

SKIP = "awaiting_position_reconfirm"


def skip_reasons(h: Harness, ex: str = "100") -> list[str]:
    return [s.reason for s in h.rec.last_skips if s.exchange_id == ex]


def open_qty(h: Harness) -> float:
    return float(sum(o.remaining() for o in h.live()))


async def test_expired_filled_order_with_late_fill_is_not_reposted(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.rec.step()
    oid = h.live()[0].record.order_id
    assert [p.quantity for p in h.sent] == [100]
    h.env.clock.advance(200)
    filled_at = h.env.clock.now()  # a taker lifts 60 on SIG; we are NOT told (late feed)
    with structlog.testing.capture_logs() as logs:
        await h.run_for(420)  # expired (300 s + grace) long ago: the old rule re-posted 100
    assert [p.quantity for p in h.sent] == [100]
    assert skip_reasons(h) == [SKIP]
    assert [e for e in logs if e["event"] == "recycler.skip"] == [
        {"event": "recycler.skip", "log_level": "info", "exchange_id": "100",
         "reason": SKIP}]  # once
    # Reconciliation: SIG's REST positions, read after the order ended, show 40 left.
    h.env.book.load_positions([position("100", 40, 16.0)], as_of=h.env.clock.now())
    await h.run_for(5)
    assert [p.quantity for p in h.sent] == [100, 40]  # only what is really left
    # The late fill finally arrives: nothing more is sold, nothing is double counted.
    late = Fill(order_id=oid, exchange_id="100", market_id="m100", side=Side.YES,
                price=0.50, quantity=60, executed_at=filled_at, origin="realtime")
    h.env.book.apply_fill(late)
    h.env.bus.publish_nowait(FillEvent(fill=late))
    await h.run_for(120)
    assert h.env.book.position_qty("100") == pytest.approx(40)
    assert [p.quantity for p in h.sent] == [100, 40]
    assert open_qty(h) <= 40


async def test_guard_off_reproduces_the_incident(tmp_path: Path) -> None:
    """``reconfirm_max_wait_s`` = 0 is the rollback: the old rule re-posts all 100 while
    60 of them are already sold on SIG."""
    h = make(tmp_path, reconfirm_max_wait_s=0.0)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.run_for(320)
    assert [p.quantity for p in h.sent] == [100, 100]


async def test_expired_unfilled_order_is_reposted_after_the_next_snapshot(
        tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.run_for(299)
    # A snapshot taken BEFORE the order ended confirms nothing.
    h.resnap()
    await h.run_for(60)
    assert len(h.sent) == 1 and skip_reasons(h) == [SKIP]
    h.resnap()
    await h.run_for(5)
    assert [p.quantity for p in h.sent] == [100, 100]
    assert skip_reasons(h) == []


async def test_snapshot_must_be_newer_than_our_own_cancel(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.run_for(15)
    oid = h.live()[0].record.order_id
    h.resnap()  # before the cancel
    h.fv("100", 0.52)  # fair moved: our own cancel
    await h.run_for(60)
    assert h.cancels == [oid] and len(h.sent) == 1 and skip_reasons(h) == [SKIP]
    h.resnap()
    await h.run_for(11)
    assert [p.price for p in h.sent] == [0.50, 0.52]


async def test_sig_order_update_stating_traded_quantity_confirms(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.rec.step()
    oid = h.live()[0].record.order_id
    await h.run_for(310)
    assert len(h.sent) == 1 and skip_reasons(h) == [SKIP]
    # SIG's own order update: closed, nothing traded. No snapshot needed.
    h.env.bus.publish_nowait(OrderUpdateEvent(
        order_id=oid, exchange_id="100", market_id="m100", open=False,
        quantity_traded=0.0, total_cost=0.0))
    await h.run_for(5)
    assert [p.quantity for p in h.sent] == [100, 100]


async def test_wait_is_capped(tmp_path: Path) -> None:
    h = make(tmp_path, reconfirm_max_wait_s=120.0)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.rec.step()
    with structlog.testing.capture_logs() as logs:
        await h.run_for(415)  # no snapshot at all
        assert len(h.sent) == 1
        await h.run_for(10)  # 300 s ttl + 120 s cap
    assert len(h.sent) == 2
    capped = [e for e in logs if e["event"] == "recycler.reconfirm_wait_capped"]
    assert len(capped) == 1 and capped[0]["exchange_id"] == "100"


async def test_other_exchanges_are_not_blocked(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0), ("101", 100, 40.0))
    h.fv("100", 0.50)
    await h.run_for(320)
    assert skip_reasons(h) == [SKIP]
    h.fv("101", 0.50)
    await h.run_for(15)
    assert [(p.exchange_id, p.quantity) for p in h.sent] == [("100", 100), ("101", 100)]
