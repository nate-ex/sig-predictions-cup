"""Exposure view CPU (2026-10-02): per-exchange metrics are memoized on every input
they read, and only the D measures in force are computed. Every view must equal a view
computed from scratch after every kind of change."""

from __future__ import annotations

import math
import uuid
from datetime import timedelta
from pathlib import Path

import pytest

from sigcup.core.config import RiskLimits
from sigcup.core.models import Fill, OrderStatus, Side
from sigcup.risk.exposure import (
    D_COST,
    D_SWING,
    D_TAIL,
    EXPIRY_GRACE_S,
    ExposureBook,
    ExposureView,
    computed_d_measures,
)
from tests.risk.fakes import REFORM_LIMITS, T0, Env, intent, make_env, position


def _env(tmp_path: Path, limits: RiskLimits = REFORM_LIMITS) -> Env:
    env = make_env(tmp_path, limits=limits)
    env.book.configure(limits)
    for ex, p in (("100", 0.30), ("101", 0.70), ("200", 0.55), ("201", 0.10)):
        env.fv.set(ex, p)
    env.book.load_positions([position("100", 500, 150), position("200", -400, 180)], T0)
    return env


def _reserve(env: Env, ex: str, side: Side, price: float, qty: int,
             minutes: float = 30) -> uuid.UUID:
    key = uuid.uuid4()
    env.book.reserve(intent(ex, side=side, price=price, qty=qty, strategy="catcher",
                            expiration=env.clock.now() + timedelta(minutes=minutes)),
                     key, family="catcher", bucket="catcher", risk_reducing=False,
                     paper=False)
    return key


def _fresh(book: ExposureBook) -> ExposureView:
    memo = dict(book._metrics_memo)
    book._metrics_memo.clear()
    try:
        return book.view()
    finally:
        book._metrics_memo.update(memo)


def _same(a: ExposureView, b: ExposureView) -> None:
    assert a.capital_at_risk == pytest.approx(b.capital_at_risk)
    assert a.capital_at_risk_full == pytest.approx(b.capital_at_risk_full)
    assert a.d_delta == pytest.approx(b.d_delta)
    assert a.abs_d == pytest.approx(b.abs_d)
    assert a.d_scenarios.keys() == b.d_scenarios.keys()
    for k in a.d_scenarios:
        assert a.d_scenarios[k] == pytest.approx(b.d_scenarios[k])
    assert a.exchange_worst_cost == pytest.approx(b.exchange_worst_cost)
    assert a.race_exposure.keys() == b.race_exposure.keys()
    assert a.unknown_party_cost == pytest.approx(b.unknown_party_cost)
    assert a.bucket_spend == pytest.approx(b.bucket_spend)


def test_memo_hits_unchanged_exchanges_and_matches_fresh(tmp_path: Path) -> None:
    env = _env(tmp_path)
    k1 = _reserve(env, "100", Side.NO, 0.6, 300)
    _reserve(env, "201", Side.YES, 0.05, 2_000)
    v1 = env.book.view()
    hits = env.book.metrics_memo_hits
    v2 = env.book.view()
    assert env.book.metrics_memo_hits > hits  # nothing changed: all exchanges hit
    _same(v1, v2)
    _same(v2, _fresh(env.book))

    # Every kind of change -> the cached view equals one computed from scratch.
    steps = []
    k2 = _reserve(env, "101", Side.YES, 0.65, 100)  # reserve
    steps.append("reserve")
    env.book.update_from_response(k2, order_id="o-2", open_=True, traded=40.0,
                                  remaining=60.0, status=OrderStatus.PARTIAL)
    steps.append("ack with pending traded")
    env.book.apply_fill(Fill(fill_id="f1", order_id="o-2", exchange_id="101",
                             market_id="m101", side=Side.YES, price=0.65, quantity=40,
                             executed_at=env.clock.now()))
    steps.append("fill")
    env.book.close_entry(k1, OrderStatus.CANCELLED)
    steps.append("close")
    env.fv.set("200", 0.80)
    steps.append("fair value")
    env.book.load_positions([position("100", 900, 300), position("200", -400, 180)],
                            env.clock.now())
    steps.append("position load")
    env.book.configure(REFORM_LIMITS.model_copy(update={"d_swing_sigma": 5.0}))
    steps.append("config swap")
    assert len(steps) == 7
    _same(env.book.view(), _fresh(env.book))
    with_intent = env.book.with_intent(intent("201", price=0.05, qty=500,
                                              strategy="catcher"), bucket="catcher")
    env.book._metrics_memo.clear()
    _same(with_intent, env.book.with_intent(intent("201", price=0.05, qty=500,
                                                   strategy="catcher"), bucket="catcher"))


@pytest.mark.parametrize("change", ["reserve", "ack", "fill", "close", "fv", "positions",
                                    "config", "expiry"])
def test_each_change_invalidates(tmp_path: Path, change: str) -> None:
    env = _env(tmp_path)
    key = _reserve(env, "101", Side.YES, 0.3, 300, minutes=1)  # uncovered
    before = env.book.view()
    if change == "reserve":
        _reserve(env, "100", Side.YES, 0.2, 1_000)
    elif change == "ack":
        env.book.update_from_response(key, order_id="o-1", open_=True, traded=100.0,
                                      remaining=100.0, status=OrderStatus.PARTIAL)
    elif change == "fill":
        env.book.update_from_response(key, order_id="o-1", open_=True, traded=0.0,
                                      remaining=300.0, status=OrderStatus.RESTING)
        env.clock.advance(10)  # after the position snapshot's ambiguity window
        env.book.apply_fill(Fill(fill_id="f", order_id="o-1", exchange_id="101",
                                 market_id="m101", side=Side.YES, price=0.3, quantity=300,
                                 executed_at=env.clock.now()))
    elif change == "close":
        env.book.close_entry(key, OrderStatus.CANCELLED)
    elif change == "fv":
        env.fv.set("101", 0.9)
    elif change == "positions":
        env.book.load_positions([position("100", 2_000, 900)], env.clock.now())
    elif change == "config":
        env.book.configure(REFORM_LIMITS.model_copy(update={"d_swing_scale_senate": 2.0}))
    elif change == "expiry":
        env.clock.advance(60 + EXPIRY_GRACE_S + 1)
    after = env.book.view()
    _same(after, _fresh(env.book))
    if change == "fill":  # resting order -> position: same totals, different inputs
        assert env.book.positions["101"].qty == pytest.approx(300)
    else:
        assert (after.abs_d != before.abs_d
                or after.capital_at_risk_full != before.capital_at_risk_full)


def test_computed_measures_follow_the_limits_in_force() -> None:
    assert computed_d_measures(RiskLimits(d_delta_mode="cost")) == (D_COST,)
    assert computed_d_measures(RiskLimits()) == (D_COST, D_SWING, D_TAIL)
    off_tail = RiskLimits(max_d_swing_tail=math.inf, bankroll_mode=False)
    assert computed_d_measures(off_tail) == (D_COST, D_SWING)  # primary always kept


def test_cost_mode_view_runs_no_swing_math(tmp_path: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    limits = REFORM_LIMITS.model_copy(update={"d_delta_mode": "cost"})
    env = _env(tmp_path, limits)
    _reserve(env, "101", Side.YES, 0.65, 100)

    def boom(*a: object, **k: object) -> float:
        raise AssertionError("swing math in cost mode")

    import sigcup.risk.exposure as exposure_mod
    monkeypatch.setattr(exposure_mod, "leg_charge", boom)
    monkeypatch.setattr(exposure_mod, "hedge_credit", boom)
    v = env.book.view()
    assert set(v.abs_d) == {D_COST} and set(v.d_limits) == {D_COST}
    assert v.abs_d_delta == pytest.approx(v.abs_d[D_COST])
