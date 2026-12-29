"""False daily-loss kill (Montana, 10-02): the loss stops' SIG-cash cross-check valued
positions from OUR book; a 64k catch the book missed (SIG's fills list lagged) looked
like losing its whole cost (> the 60k daily stop) -> KILL. Positions are now valued from
SIG's latest REST positions snapshot (+ fills applied since)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from sigcup.core.models import Fill, Side
from sigcup.risk.loss import CASH_CHECK_SETTLE_S, LossGuard, LossStatus
from tests.risk.fakes import REFORM_LIMITS, position
from tests.risk.test_risk_reform import _guard, _Kill, _setup

LIMITS = REFORM_LIMITS.model_copy(update={"daily_loss_stop": -60_000,
                                          "hourly_loss_stop": -30_000})
EX = "100"


async def _montana(tmp_path: Path, *, snapshot: bool) -> tuple[LossGuard, _Kill, LossStatus]:
    env, clock = _setup(tmp_path)
    g, _, kill, _ = _guard(env, clock, LIMITS)
    env.fv.set(EX, 0.5)
    env.book.load_positions([], clock.now() - timedelta(minutes=10))
    env.book.set_cash_balance(100_000, clock.now() - timedelta(minutes=10))
    assert (await g.tick()).daily_pnl == pytest.approx(0)
    # Our 128,000 NO @0.50 catch fills on SIG (64,000); the book never sees the fill.
    # Reconciliation reads SIG's positions (drift deferred/quarantined or not: the
    # snapshot is kept either way); SIG's cash is read right after.
    clock.advance(60)
    if snapshot:
        env.book.load_positions([position(EX, -128_000, 64_000.0)], clock.now(),
                                keep={EX})
    env.book.set_cash_balance(36_000, clock.now())
    assert env.book.position_qty(EX) == 0  # the book still does not have it
    clock.advance(CASH_CHECK_SETTLE_S)
    env.fv.set(EX, 0.5)
    st = await g.tick()
    return g, kill, st


async def test_missed_64k_fill_does_not_trip_daily_loss_stop(tmp_path: Path) -> None:
    g, kill, st = await _montana(tmp_path, snapshot=True)
    assert not kill.calls
    assert st.daily_pnl == pytest.approx(0)
    assert g.last_cash_total == pytest.approx(0)


async def test_without_snapshot_book_fallback_is_the_old_rule(tmp_path: Path) -> None:
    """No REST snapshot of the position: the old book-based valuation (it would kill)."""
    g, kill, _ = await _montana(tmp_path, snapshot=False)
    assert g.last_cash_total == pytest.approx(-64_000)
    assert kill.calls


async def test_fills_after_snapshot_count_once(tmp_path: Path) -> None:
    """A fill the book applied AFTER the snapshot is in SIG's later cash read (and
    the book's flows) and is valued on top of the snapshot: no double count, no loss."""
    env, clock = _setup(tmp_path)
    g, _, kill, _ = _guard(env, clock, LIMITS)
    env.fv.set(EX, 0.5)
    env.book.load_positions([position(EX, 10_000, 5_000.0)], clock.now())
    env.book.set_cash_balance(95_000, clock.now())
    clock.advance(5)
    env.book.apply_fill(Fill(fill_id="f1", order_id=None, exchange_id=EX, market_id="m100",
                             side=Side.YES, price=0.5, quantity=20_000,
                             executed_at=clock.now()))
    clock.advance(1)
    env.book.set_cash_balance(85_000, clock.now())  # SIG's cash includes the 10k buy
    clock.advance(CASH_CHECK_SETTLE_S)
    env.fv.set(EX, 0.5)
    await g.tick()
    assert g.last_cash_total == pytest.approx(0)
    assert env.book.rest_position_value(lambda ex: 0.5) == pytest.approx(15_000)
    # A sale after the snapshot reduces the value (signed flows; NO side at 1 - mark).
    env.book.apply_fill(Fill(fill_id="f2", order_id=None, exchange_id="101",
                             market_id="m101", side=Side.NO, price=0.25, quantity=4_000,
                             executed_at=clock.now()))
    assert env.book.rest_position_value(lambda ex: 0.25) == pytest.approx(
        30_000 * 0.25 + 4_000 * 0.75)
    assert not kill.calls


def test_rest_value_falls_back_to_sig_mark_then_cost(tmp_path: Path) -> None:
    env, clock = _setup(tmp_path)
    p = position(EX, -1_000, 300.0).model_copy(update={"current_price": 0.6})
    env.book.load_positions([p, position("101", 500, 100.0)], clock.now())
    # 100: NO at SIG mark 0.6 -> 0.4 x 1,000; 101: no mark at all -> cost 100.
    assert env.book.rest_position_value(lambda ex: None) == pytest.approx(400 + 100)
    env.book.rest_snapshot_as_of = None
    assert env.book.rest_position_value(lambda ex: 0.5) is None
