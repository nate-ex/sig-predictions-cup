"""Per-race exposure cap (Nate ~21:00 ET 10-01, risk-REDUCING).

Rhode Island Senate grew to ~73k (two-thirds of the account) through two exchanges that
are the SAME bet: 1077 "R wins RI Senate" NO and 1076 "D wins RI Senate" YES. The race
measure sums same-direction legs of a race (risk/exposure.py "race exposure"); the risk
manager rejects opening intents that push a direction above ``bankroll_race_frac x
bankroll`` (``max_race_cost`` while the bankroll is unknown).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from sigcup.core.config import RiskLimits
from sigcup.core.models import Action, Office, Party, RejectReason, Side
from sigcup.risk.limits import DEFAULT_STRATEGIES
from tests.risk.fakes import BASELINE_LIMITS, Env, intent, make_env, position

R = RejectReason
CAP = 25_000.0

# Every other limit out of the way: only the race cap binds.
RACE_LIMITS = BASELINE_LIMITS.model_copy(update={
    "max_order_cost": 1e7, "max_exchange_position_cost": 1e7, "max_capital_at_risk": 1e7,
    "max_abs_d_delta": 1e7, "max_race_cost": CAP, "bankroll_race_frac": 0.20,
})
STRATS = {
    **DEFAULT_STRATEGIES,
    "sniper": DEFAULT_STRATEGIES["sniper"].model_copy(
        update={"budget": None, "exchange_cap": None, "min_edge": 0.0}),
}


def _env(tmp_path: Path, limits: RiskLimits = RACE_LIMITS) -> Env:
    e = make_env(tmp_path, limits=limits, strategies=STRATS,
                 live_strategies=frozenset({"sniper", "recycler"}))
    e.mapping.add("1076", Party.DEM, state="RI")  # "D wins RI Senate"
    e.mapping.add("1077", Party.REP, state="RI")  # "R wins RI Senate"
    e.mapping.add("2000", Party.DEM, state="ME")  # another race
    e.mapping.add("h1", Party.DEM, office=Office.HOUSE, state="CA")  # no district: no race
    for ex in ("1076", "1077", "2000", "h1"):
        e.fv.set(ex, 0.5)
    return e


def _hold_1077_no(e: Env, cost: float) -> None:
    """Pro-D holding: NO on the R market at 0.40/share."""
    e.book.load_positions([position("1077", -cost / 0.40, cost)], e.clock.now())


def test_measure_sums_same_direction_legs_only(tmp_path: Path) -> None:
    e = _env(tmp_path)
    e.book.load_positions([position("1077", -50_000, 20_000),  # NO on R: pro-D
                           position("1076", 10_000, 4_000),  # YES on D: pro-D
                           position("2000", 1_000, 400)], e.clock.now())
    v = e.book.view()
    assert v.race_exposure["RI senate"] == pytest.approx((24_000, 0.0))
    assert v.race_exposure["ME senate"] == pytest.approx((400, 0.0))
    # A resting pro-R bid (NO on the D market beyond the YES holding) does not offset the
    # pro-D side, and pro-D open buys add to it (expected-scenario endpoint).
    e.manager.decide(intent("1076", side=Side.NO, qty=15_000, price=0.40))  # 10k nets
    e.manager.decide(intent("1077", side=Side.NO, qty=1_000, price=0.40))
    v = e.book.view()
    pro_d, pro_r = v.race_exposure["RI senate"]
    assert pro_d == pytest.approx(24_400)
    assert pro_r == pytest.approx(5_000 * 0.40)  # only the uncovered 5k NO shares
    assert v.top_races(1)[0]["race"] == "RI senate"


def test_opening_yes_1076_blocked_when_1077_no_fills_the_cap(tmp_path: Path) -> None:
    e = _env(tmp_path)
    _hold_1077_no(e, CAP)  # exactly at the cap
    d = e.manager.decide(intent("1076", side=Side.YES, qty=10, price=0.40), reserve=False)
    assert not d.approved and d.reasons == [R.MAX_RACE_EXPOSURE], d.detail
    assert "RI senate" in d.detail and "Republican wins" in d.detail
    # The same bet via the R market's NO is blocked too.
    d = e.manager.decide(intent("1077", side=Side.NO, qty=10, price=0.40), reserve=False)
    assert R.MAX_RACE_EXPOSURE in d.reasons
    # Other races are unaffected.
    assert e.manager.decide(intent("2000", qty=10, price=0.40), reserve=False).approved


def test_boundary_just_under_cap(tmp_path: Path) -> None:
    e = _env(tmp_path)
    _hold_1077_no(e, CAP - 100)
    assert e.manager.decide(intent("1076", qty=250, price=0.40), reserve=False).approved
    d = e.manager.decide(intent("1076", qty=251, price=0.40), reserve=False)
    assert d.reasons == [R.MAX_RACE_EXPOSURE]


def test_resting_orders_count_toward_the_race(tmp_path: Path) -> None:
    e = _env(tmp_path)
    _hold_1077_no(e, CAP - 1_000)
    assert e.manager.decide(intent("1076", qty=2_000, price=0.40)).approved  # 800 resting
    d = e.manager.decide(intent("1077", side=Side.NO, qty=600, price=0.40))  # +240
    assert d.reasons == [R.MAX_RACE_EXPOSURE]


def test_hedge_opposite_direction_allowed_while_over(tmp_path: Path) -> None:
    e = _env(tmp_path)
    _hold_1077_no(e, 30_000)  # pro-D 30k: over the 25k cap
    # Pro-R legs: NO on the D market, YES on the R market (beyond netting) -- allowed.
    d = e.manager.decide(intent("1076", side=Side.NO, qty=1_000, price=0.40), reserve=False)
    assert d.approved, d.detail
    # ...but not past the cap on the pro-R side.
    d = e.manager.decide(intent("1076", side=Side.NO, qty=70_000, price=0.40),
                         reserve=False)
    assert d.reasons == [R.MAX_RACE_EXPOSURE] and "Democrat wins" in d.detail


def test_recycler_sells_allowed_while_over(tmp_path: Path) -> None:
    e = _env(tmp_path)
    _hold_1077_no(e, 30_000)  # 75,000 NO shares, pro-D 30k
    e.fv.set("1077", 0.60)  # NO fair 0.40 = cost
    sell = intent("1077", side=Side.NO, action=Action.SELL, qty=5_000, price=0.40,
                  risk_reducing=True, strategy="recycler")
    d = e.manager.decide(sell, reserve=False)
    assert d.approved and d.detail == "risk_reducing", d.detail
    # A verified closing buy (YES on 1077 nets the NO holding) is allowed too.
    close = intent("1077", side=Side.YES, qty=5_000, price=0.60, risk_reducing=True,
                   strategy="recycler")
    assert e.manager.decide(close, reserve=False).approved
    # Opening pro-D is still blocked.
    d = e.manager.decide(intent("1076", qty=10, price=0.40), reserve=False)
    assert d.reasons == [R.MAX_RACE_EXPOSURE]


def test_unknown_bankroll_falls_back_to_static_cap(tmp_path: Path) -> None:
    lim = RACE_LIMITS.model_copy(update={"bankroll_mode": True})
    e = _env(tmp_path, lim)
    _hold_1077_no(e, 24_000)
    assert e.book.bankroll() is None
    d = e.manager.decide(intent("1076", qty=5_000, price=0.40), reserve=False)  # +2,000
    assert d.reasons == [R.MAX_RACE_EXPOSURE] and "cap 25000" in d.detail
    assert e.book.view().race_cap == pytest.approx(25_000)
    # Bankroll known: cap = 20% of it.
    e.book.set_cash_balance(200_000, e.clock.now())
    bankroll = e.book.bankroll()
    assert bankroll is not None
    assert e.book.view().race_cap == pytest.approx(0.20 * bankroll)
    assert e.manager.decide(intent("1076", qty=5_000, price=0.40), reserve=False).approved
    # ...and 20% of a small bankroll is tighter than the static fallback.
    e.book.set_cash_balance(10_000, e.clock.now())
    d = e.manager.decide(intent("1076", qty=10, price=0.40), reserve=False)
    assert d.reasons == [R.MAX_RACE_EXPOSURE]


def test_rollback_frac_1000_disables(tmp_path: Path) -> None:
    lim = RACE_LIMITS.model_copy(update={"bankroll_mode": True, "bankroll_race_frac": 1_000.0})
    e = _env(tmp_path, lim)
    _hold_1077_no(e, 60_000)
    e.book.set_cash_balance(50_000, e.clock.now())
    assert e.manager.decide(intent("1076", qty=10, price=0.40), reserve=False).approved


def test_unmapped_exchange_skips_the_check(tmp_path: Path) -> None:
    e = _env(tmp_path, RACE_LIMITS.model_copy(update={"max_race_cost": 10.0}))
    d = e.manager.decide(intent("h1", qty=1_000, price=0.40), reserve=False)
    assert d.approved, d.detail
    v = e.book.view()
    assert all("CA" not in k for k in v.race_exposure)
    assert math.isinf(v.race_room("h1", Side.YES))


def test_race_room_for_bot_prefilters(tmp_path: Path) -> None:
    e = _env(tmp_path)
    _hold_1077_no(e, CAP - 400)
    v = e.book.view()
    assert v.race_room("1076", Side.YES) == pytest.approx(400)  # pro-D
    assert v.race_room("1077", Side.NO) == pytest.approx(400)  # same direction
    assert v.race_room("1076", Side.NO) == pytest.approx(CAP)  # pro-R: untouched
    assert v.race_room("2000", Side.YES) == pytest.approx(CAP)
    room = v.race_rooms()
    assert room.max_qty("1076", Side.YES, 0.40) == 1_000
    assert room.take("1076", Side.YES, 0.40, 600)  # 240
    assert room.room("1077", Side.NO) == pytest.approx(160)
    assert not room.take("1077", Side.NO, 0.40, 401)
    assert room.take("1077", Side.NO, 0.40, 400)
    assert room.room("1076", Side.YES) == pytest.approx(0)
    # Over the cap: zero room, never negative.
    _hold_1077_no(e, 40_000)
    assert e.book.view().race_room("1076", Side.YES) == 0.0


def test_independent_leg_counts_in_both_directions(tmp_path: Path) -> None:
    e = _env(tmp_path)
    e.mapping.add("1078", None, state="RI")  # independent / unknown party
    e.book.load_positions([position("1078", 10_000, 4_000)], e.clock.now())
    assert e.book.view().race_exposure["RI senate"] == pytest.approx((4_000, 4_000))
    assert e.book.view().race_room("1078", Side.YES) == pytest.approx(CAP - 4_000)


def test_defaults_and_scaling() -> None:
    # Nate 10-02 ~10:45 ET: per-race cap off in the defaults (1000 x bankroll / 10M).
    live = RiskLimits()
    assert live.bankroll_race_frac == pytest.approx(1_000)
    assert live.max_race_cost == pytest.approx(10_000_000)
    # The cap as approved on 10-01 (the ROLLBACK values), pinned.
    lim = RiskLimits(bankroll_race_frac=0.20, max_race_cost=25_000)
    assert lim.bankroll_race_frac == pytest.approx(0.20)
    assert lim.max_race_cost == pytest.approx(25_000)
    assert lim.scaled(110_000).max_race_cost == pytest.approx(22_000)
    assert lim.scaled(None).max_race_cost == pytest.approx(25_000)
    assert lim.model_copy(update={"bankroll_mode": False}).scaled(110_000).max_race_cost == (
        pytest.approx(25_000))


def test_dashboard_sentence() -> None:
    from sigcup.ops.dashboard_queries import reject_sentence

    assert "race" in reject_sentence("max_race_exposure")
    assert "20%" in reject_sentence("max_race_exposure")
