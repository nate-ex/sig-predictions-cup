"""Bankroll-relative limits: the 80% package (Nate 16:00) mechanism, pinned, plus the
AGGRESSIVE defaults (Nate ~17:45 ET 10-01)."""

from __future__ import annotations

import pytest

from sigcup.core.config import RiskLimits
from sigcup.risk.autoscale import scale_limits

# The 80% package (Nate 16:00), pinned explicitly so the bankroll mechanism and the
# rollback values stay covered after the AGGRESSIVE defaults (Nate ~17:45 ET 10-01).
PACKAGE_80 = RiskLimits(max_order_cost=5_000, deep_order_cost_cap=5_000,
                        hourly_loss_stop=-10_000, daily_loss_stop=-25_000,
                        cash_floor=25_000, bankroll_car_frac=0.80,
                        bankroll_d_tail_frac=0.40, bankroll_exchange_frac=0.15)


# AGGRESSIVE profile (Nate ~17:45 ET 10-01), pinned: on 10-02 ~10:45 ET Nate removed all
# caps and risk limits (defaults below), these are the ROLLBACK values.
AGGR = RiskLimits(max_order_cost=15_000, deep_order_cost_cap=15_000, bankroll_car_frac=1.0)


def test_defaults_caps_removed() -> None:
    """Nate 10-02 ~10:45 ET: all caps and risk limits removed; loss stops kept."""
    lim = RiskLimits()
    assert lim.max_order_cost == 10_000_000 and lim.deep_order_cost_cap == 10_000_000
    assert lim.bankroll_car_frac == 1_000 and lim.car_resting_weight == 0.0
    assert lim.bankroll_race_frac == 1_000 and lim.max_race_cost == 10_000_000
    assert lim.hourly_loss_stop == -30_000 and lim.daily_loss_stop == -60_000
    s = lim.scaled(110_000)
    assert s.max_capital_at_risk >= 110_000_000 and s.max_race_cost >= 110_000_000


def test_defaults_match_aggressive_profile() -> None:
    lim = AGGR
    assert lim.max_order_cost == 15_000
    assert lim.deep_order_cost_cap == 15_000
    assert lim.hourly_loss_stop == -30_000
    assert lim.daily_loss_stop == -60_000
    assert lim.cash_floor == 0.0
    assert lim.sniper_budget >= 10_000_000 and lim.sniper_exchange_cap >= 10_000_000
    assert lim.bankroll_mode
    assert lim.bankroll_car_frac == 1.0
    # swing and per-market caps effectively off (1,000x bankroll)
    assert lim.bankroll_d_tail_frac >= 1_000 and lim.bankroll_exchange_frac >= 1_000


def test_scaled_follows_bankroll() -> None:
    s = PACKAGE_80.scaled(110_000)
    assert s.max_capital_at_risk == pytest.approx(88_000)
    assert s.max_d_swing_tail == pytest.approx(44_000)
    assert s.max_d_swing_1s == pytest.approx(44_000)
    assert s.max_exchange_position_cost == pytest.approx(16_500)
    assert s.exchange_cap_for("catcher") == pytest.approx(16_500)
    assert s.max_order_cost == 5_000  # per-order cap never scales
    assert s.hourly_loss_stop == -10_000 and s.daily_loss_stop == -25_000


def test_scaled_defaults_aggressive() -> None:
    s = AGGR.scaled(110_000)
    assert s.max_capital_at_risk == pytest.approx(110_000)  # 100% of account value
    assert s.max_d_swing_tail >= 110_000_000 and s.max_d_swing_1s >= 110_000_000
    assert s.max_exchange_position_cost >= 110_000_000
    assert s.max_order_cost == 15_000  # per-order cap never scales
    assert s.hourly_loss_stop == -30_000 and s.daily_loss_stop == -60_000


@pytest.mark.parametrize("bankroll", [None, 0.0, -5.0])
def test_unknown_bankroll_keeps_static(bankroll: float | None) -> None:
    lim = RiskLimits()
    assert lim.scaled(bankroll) is lim


def test_rollback_switch() -> None:
    lim = RiskLimits(bankroll_mode=False)
    assert lim.scaled(200_000) is lim


def test_autoscale_never_raises_order_cap() -> None:
    lim = AGGR
    scaled = scale_limits(lim, 2.0)
    assert scaled.max_order_cost == 15_000
    assert (scaled.hourly_loss_stop, scaled.daily_loss_stop) == (-30_000, -60_000)
    assert scale_limits(PACKAGE_80, 2.0).max_order_cost == 5_000
    assert scale_limits(AGGR.model_copy(update={"bankroll_mode": False}),
                        2.0).max_order_cost == 30_000


def test_manager_enforces_bankroll_caps(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from tests.risk.fakes import REFORM_LIMITS, intent
    from tests.risk.test_risk_reform import menv, rest

    lim = REFORM_LIMITS.model_copy(update={
        "bankroll_mode": True, "cash_floor": 0.0, "bankroll_car_frac": 0.80,
        "bankroll_d_tail_frac": 0.40, "bankroll_exchange_frac": 0.15})
    env = menv(tmp_path, lim, cash=20_000)  # bankroll 20k -> 3k per exchange, 16k total
    for ex in ("100", "101", "102", "103"):
        env.fv.set(ex, 0.5)
    assert env.manager.exchange_cap_for("catcher") == pytest.approx(3_000)
    rest(env, intent("100", qty=3_500, price=0.40))  # 1,400
    assert env.manager.decide(intent("100", qty=3_500, price=0.40)).approved  # 2,800
    rest(env, intent("100", qty=3_500, price=0.40))
    d = env.manager.decide(intent("100", qty=3_500, price=0.40))  # 4,200 > 3,000
    assert not d.approved and "exchange cost" in d.detail
    # unknown bankroll (no cash read) -> static limits
    env2 = menv(tmp_path / "b", lim, cash=None)
    assert env2.manager.exchange_cap_for("catcher") == lim.max_exchange_position_cost


def test_aggressive_defaults_keep_order_cap_and_loss_stops(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Bug breakers under the AGGRESSIVE defaults: the 15k per-order cap still rejects
    and the -30k hourly / -60k daily loss stops still trigger."""
    from datetime import timedelta

    from sigcup.core.clock import OPEN_AT
    from sigcup.core.models import RejectReason as R
    from sigcup.risk.loss import LossMonitor, PnlPoint
    from tests.risk.fakes import intent
    from tests.risk.test_risk_reform import menv

    lim = AGGR
    env = menv(tmp_path, lim, cash=1_000_000)
    env.fv.set("100", 0.5)
    assert env.manager.decide(intent("100", qty=37_500, price=0.40), reserve=False).approved
    d = env.manager.decide(intent("100", qty=37_501, price=0.40), reserve=False)  # 15,000.40
    assert not d.approved and R.MAX_ORDER_COST in d.reasons

    def drop(pnl: float) -> tuple[bool, bool]:
        m = LossMonitor(lim, open_at=OPEN_AT - timedelta(days=1))
        start = OPEN_AT.replace(hour=0, minute=30)
        m.observe(PnlPoint(start, 0.0, 0.0, 0.0))
        st = m.observe(PnlPoint(start + timedelta(minutes=30), 0.0, pnl, 0.0))
        return st.hourly_breached, st.daily_breached

    assert drop(-29_999.99) == (False, False)
    assert drop(-30_000.0) == (True, False)
    assert drop(-59_999.99) == (True, False)
    assert drop(-60_000.0) == (True, True)
