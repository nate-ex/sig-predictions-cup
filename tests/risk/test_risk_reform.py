"""Risk reform (Nate 15:35 "yes to all"): D-delta v1 swing sensitivity, FV-marked loss
stops, expected capital at risk + cash floor, catcher 15k per exchange, deep order cap.

Every change has a rollback switch in ``RiskLimits``; the rollback paths are tested here
too. Most other risk tests pin the pre-reform semantics (``tests.risk.fakes.BASELINE_LIMITS``).
"""

from __future__ import annotations

import itertools
import random
import uuid
from datetime import timedelta
from pathlib import Path
from statistics import NormalDist

import pytest

from sigcup.core.bus import EventBus
from sigcup.core.clock import OPEN_AT, FakeClock
from sigcup.core.config import RiskLimits
from sigcup.core.models import (
    Action,
    AlertEvent,
    AlertLevel,
    Fill,
    KeyName,
    Office,
    OrderIntent,
    OrderStatus,
    Party,
    Side,
)
from sigcup.core.models import RejectReason as R
from sigcup.risk.exposure import (
    D_COST,
    D_SWING,
    D_TAIL,
    EPS,
    LEGACY_LIMITS,
    ExposureBook,
    apply_buy,
)
from sigcup.risk.limits import DEFAULT_STRATEGIES, StrategyConfig
from sigcup.risk.loss import CASH_CHECK_SETTLE_S, LossGuard, LossMonitor
from sigcup.risk.swing import leg_charge, office_scale, swing_loss_per_share
from tests.risk.fakes import BASELINE_LIMITS, REFORM_LIMITS, Env, intent, make_env, position

N = NormalDist()
LIM = RiskLimits()  # production swing parameters


def ref_loss(v: float, n: float, s: float) -> float:
    """Independent reference: v clamped to [0.02, 0.98], loss under n x 3.4 / s."""
    vc = min(max(v, 0.02), 0.98)
    return vc - N.cdf(N.inv_cdf(vc) - n * 3.4 / s)


def menv(tmp_path: Path, limits: RiskLimits = REFORM_LIMITS, *, cash: float | None = 1e6,
         **kw: object) -> Env:
    strats = {**DEFAULT_STRATEGIES, "mm": StrategyConfig(name="mm")}
    strats["sniper"] = strats["sniper"].model_copy(update={"budget": None,
                                                           "exchange_cap": None})
    e = make_env(tmp_path, limits=limits, strategies=strats,
                 live_strategies=frozenset({"sniper", "probe", "mm", "catcher"}), **kw)
    if cash is not None:
        e.book.set_cash_balance(cash, e.clock.now())
    return e


def rest(env: Env, it: OrderIntent, *, rr: bool = False) -> None:
    env.book.reserve(it, uuid.uuid4(), family="catcher", bucket="catcher", risk_reducing=rr,
                     paper=False)


# ============================================================ 1. probit sensitivity


@pytest.mark.parametrize(("v", "s", "expected"), [
    # Plan table (reports/plan-new-strategies-2026-10-01.md Part 1b(d))
    (0.02, 6, 0.016), (0.05, 6, 0.037), (0.10, 6, 0.068), (0.30, 6, 0.162),
    (0.50, 6, 0.215), (0.70, 6, 0.217), (0.90, 6, 0.137), (0.95, 6, 0.090),
    (0.98, 6, 0.048),
    (0.50, 7, 0.186), (0.90, 7, 0.113), (0.98, 7, 0.038),
    (0.50, 4, 0.302), (0.70, 4, 0.328), (0.98, 4, 0.094),
])
def test_swing_loss_matches_plan_table(v: float, s: float, expected: float) -> None:
    assert swing_loss_per_share(v, 1.0, s) == pytest.approx(expected, abs=0.0015)
    assert swing_loss_per_share(v, 1.0, s) == pytest.approx(ref_loss(v, 1.0, s), abs=1e-12)


def test_decided_race_95c_no_charged_about_0048_per_share() -> None:
    """Buying NO at 0.95 on a ~99%-decided race: FV of NO 0.99 is clamped to 0.98."""
    per = leg_charge(1.0, 0.95, 0.99, 1.0, 6.0, LIM)
    assert per == pytest.approx(0.0485, abs=0.0005)
    assert 0.95 / per > 19  # ~20x less than the cost-based charge


def test_coin_flip_is_cost_level() -> None:
    """At a coin flip the 1-sigma charge is ~43% of cost, so the 20k limit is about the
    old 50k cost limit (0.215 / 0.5 x 50k ~= 21.5k)."""
    per = leg_charge(1.0, 0.5, 0.5, 1.0, 6.0, LIM)
    assert per == pytest.approx(0.2146, abs=0.0005)
    assert per / 0.5 * 50_000 == pytest.approx(21_460, rel=0.01)


def test_floor_five_percent_of_cost_and_missing_fv_full_cost() -> None:
    # Deep longshot bought at 0.40 that is ~0 fair: swing loss ~0.016 < 5% x 0.40 = 0.02.
    assert leg_charge(1_000, 400, 0.01, 1.0, 6.0, LIM) == pytest.approx(20.0)
    assert leg_charge(1_000, 400, None, 1.0, 6.0, LIM) == 400  # no FV: conservative
    assert leg_charge(1_000, 400, float("nan"), 1.0, 6.0, LIM) == 400


def test_tail_bigger_than_one_sigma_and_monotone_in_sigmas() -> None:
    for v in (0.05, 0.3, 0.5, 0.8, 0.98):
        one = swing_loss_per_share(v, 1.0, 6.0)
        tail = swing_loss_per_share(v, 2.5, 6.0)
        assert tail > one > 0
        assert tail == pytest.approx(ref_loss(v, 2.5, 6.0), abs=1e-12)


def test_office_scales() -> None:
    assert office_scale(Office.SENATE, LIM) == 6.0
    assert office_scale(Office.GOVERNOR, LIM) == 6.0
    assert office_scale(Office.HOUSE, LIM) == 7.0
    assert office_scale(Office.CHAMBER, LIM) == 4.0
    assert office_scale(None, LIM) == 4.0  # unknown -> most sensitive


def test_deep_catch_on_mid_race_charged_at_most_cost() -> None:
    """YES at 0.10 on a 0.87 race: 0.10 of cost, ~0.16 of 1-sigma swing loss. Capped at
    cost (d_swing_cap_at_cost); the rollback charges the full swing loss."""
    assert leg_charge(1.0, 0.10, 0.87, 1.0, 6.0, LIM) == pytest.approx(0.10)
    old = LIM.model_copy(update={"d_swing_cap_at_cost": False})
    assert leg_charge(1.0, 0.10, 0.87, 1.0, 6.0, old) == pytest.approx(0.155, abs=0.01)


# ============================================================ 2. book: swing D-delta


def test_book_swing_values_for_positions(tmp_path: Path) -> None:
    env = make_env(tmp_path, limits=REFORM_LIMITS)
    env.book.configure(REFORM_LIMITS)
    env.fv.set("100", 0.5)  # D market, senate
    env.fv.set("200", 0.01)  # R market: R very unlikely
    env.book.load_positions([position("100", 10_000, 5_000),  # YES on D: pro-D
                             position("200", -10_000, 9_500)],  # NO on R @0.95: pro-D
                            env.clock.now())
    v = env.book.view()
    exp1 = 10_000 * ref_loss(0.5, 1, 6) + 10_000 * ref_loss(0.99, 1, 6)
    exp_tail = 10_000 * ref_loss(0.5, 2.5, 6) + 10_000 * ref_loss(0.99, 2.5, 6)
    assert v.abs_d[D_SWING] == pytest.approx(exp1)
    assert v.abs_d[D_TAIL] == pytest.approx(exp_tail)
    assert v.abs_d[D_COST] == pytest.approx(14_500)
    # Primary (swing mode) fields follow the 1-sigma measure.
    assert v.abs_d_delta == pytest.approx(exp1) and v.d_delta == pytest.approx(exp1)
    assert v.d_pro_d == pytest.approx(exp1)


def test_offsetting_directions_net(tmp_path: Path) -> None:
    env = make_env(tmp_path, limits=REFORM_LIMITS)
    env.book.configure(REFORM_LIMITS)
    env.fv.set("100", 0.5)
    env.fv.set("101", 0.5)
    env.book.load_positions([position("100", 10_000, 5_000),
                             position("101", -10_000, 5_000)], env.clock.now())
    assert env.book.view().abs_d[D_SWING] == pytest.approx(0.0, abs=1e-6)


def test_office_from_mapping_changes_charge(tmp_path: Path) -> None:
    env = make_env(tmp_path, limits=REFORM_LIMITS)
    env.book.configure(REFORM_LIMITS)
    env.mapping.add("h1", Party.DEM, office=Office.HOUSE)
    env.mapping.add("c1", Party.DEM, office=Office.CHAMBER)
    for ex in ("h1", "c1"):
        env.fv.set(ex, 0.5)
    env.book.load_positions([position("h1", 1_000, 500)], env.clock.now())
    assert env.book.view().abs_d[D_SWING] == pytest.approx(1_000 * ref_loss(0.5, 1, 7))
    env.book.load_positions([position("c1", 1_000, 500)], env.clock.now())
    assert env.book.view().abs_d[D_SWING] == pytest.approx(1_000 * ref_loss(0.5, 1, 4))


def test_missing_fv_uses_sig_rest_mark_then_cost(tmp_path: Path) -> None:
    env = make_env(tmp_path, limits=REFORM_LIMITS)
    env.book.configure(REFORM_LIMITS)
    p = position("100", 1_000, 500).model_copy(update={"current_price": 0.5})
    env.book.load_positions([p], env.clock.now())
    assert env.book.view().abs_d[D_SWING] == pytest.approx(1_000 * ref_loss(0.5, 1, 6))
    env.book.load_positions([position("100", 1_000, 500)], env.clock.now())  # no mark
    assert env.book.view().abs_d[D_SWING] == pytest.approx(500)  # full cost


def test_unknown_party_full_cost_in_every_measure(tmp_path: Path) -> None:
    env = make_env(tmp_path, limits=REFORM_LIMITS)
    env.book.configure(REFORM_LIMITS)
    env.mapping.add("u1", None)
    env.fv.set("u1", 0.98)
    env.book.load_positions([position("u1", 1_000, 900)], env.clock.now())
    v = env.book.view()
    assert v.unknown_party_cost == pytest.approx(900)
    for k in (D_COST, D_SWING, D_TAIL):
        assert v.abs_d[k] == pytest.approx(900)


def test_unconfigured_book_keeps_legacy_semantics(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    book = ExposureBook(env.mapping, env.clock)
    assert book.limits is LEGACY_LIMITS
    book.load_positions([position("100", 1_000, 500)], env.clock.now())
    assert book.view().abs_d_delta == pytest.approx(500)


def test_manager_configures_its_book_and_follows_config_swaps(tmp_path: Path) -> None:
    env = menv(tmp_path)
    assert env.book.limits is env.config.limits
    new_cfg = env.config.model_copy(update={"limits": BASELINE_LIMITS})
    env.manager.config = new_cfg
    env.fv.set("100", 0.5)
    env.manager.decide(intent("100"), reserve=False)
    assert env.book.limits is BASELINE_LIMITS


# ----------------------------------------------------- scenario soundness (brute force)


def swing_d_of(book: ExposureBook, ex: str, q: float, c: float, n: float) -> float:
    if abs(q) <= EPS:
        return 0.0
    s = 1.0 if book._mapping.party(ex) is Party.DEM else -1.0
    held = Side.YES if q > 0 else Side.NO
    direction = s if held is Side.YES else -s
    v = book.side_fair_value(ex, held)
    return direction * leg_charge(q, c, v, n, book.swing_scale(ex), book.limits)


def brute_force_swing(book: ExposureBook, n: float) -> float:
    """Max |D_n| over every per-exchange outcome where ANY SUBSET of one side's open buys
    fills (partial fills included; one directional move fills at most one side of one
    exchange), positions netted exactly as the engine does."""
    now = book._clock.now()
    exs = sorted(set(book.positions) | {e.exchange_id for e in book.orders.values()})
    outcomes: list[list[float]] = []
    for ex in exs:
        st = book.positions.get(ex)
        qty, cost = (st.qty, st.cost) if st else (0.0, 0.0)
        opts = [swing_d_of(book, ex, qty, cost, n)]
        for side in (Side.YES, Side.NO):
            orders = [e for e in book.orders.values()
                      if e.exchange_id == ex and e.side is side and e.live_remaining(now) > EPS]
            for k in range(1, len(orders) + 1):
                for subset in itertools.combinations(orders, k):
                    q, c = qty, cost
                    for e in subset:
                        q, c, _, _ = apply_buy(q, c, side, e.live_remaining(now), e.price)
                    opts.append(swing_d_of(book, ex, q, c, n))
            for e in orders:  # half-filled single orders too (partial fills)
                q, c, _, _ = apply_buy(qty, cost, side, e.live_remaining(now) / 2, e.price)
                opts.append(swing_d_of(book, ex, q, c, n))
        outcomes.append(opts)
    return max(abs(sum(combo)) for combo in itertools.product(*outcomes))


@pytest.mark.parametrize("seed", range(40))
def test_swing_matches_brute_force(tmp_path: Path, seed: int) -> None:
    """Sound (>= every reachable outcome, incl. partial fills) and tight (== the worst
    reachable outcome) for both swing measures, with mixed offices and fair values."""
    rng = random.Random(seed)
    env = make_env(tmp_path, limits=REFORM_LIMITS)
    env.book.configure(REFORM_LIMITS)
    exs = ["100", "101", "102", "200", "201", "103"]
    for ex in exs:
        party = Party.DEM if ex.startswith("1") else Party.REP
        env.mapping.add(ex, party, office=rng.choice(list(Office)))
        env.fv.set(ex, rng.choice([0.01, 0.1, 0.3, 0.5, 0.75, 0.97]))
    env.book.load_positions(
        [position(ex, rng.choice([-1, 1]) * rng.randint(100, 4_000), rng.uniform(50, 1_500))
         for ex in rng.sample(exs, 3)], env.clock.now())
    for ex in exs:
        for side in (Side.YES, Side.NO):
            for _ in range(rng.randint(0, 2)):
                price = rng.choice([0.05, 0.2, 0.35, 0.5, 0.65, 0.9])
                qty = max(1, int(rng.uniform(100, 2_000) / price))
                rest(env, intent(ex, side=side, qty=qty, price=price, strategy="catcher",
                                 bot=KeyName.PROBES))
    v = env.book.view()
    assert v.abs_d[D_SWING] == pytest.approx(brute_force_swing(env.book, 1.0), abs=1e-6)
    assert v.abs_d[D_TAIL] == pytest.approx(brute_force_swing(env.book, 2.5), abs=1e-6)


# ============================================================ manager: D-delta limits


def test_decided_race_trade_rejected_by_cost_rule_approved_by_swing(tmp_path: Path) -> None:
    """24,000 of NO@0.80 on a decided R race (FV NO 0.98) + a 1,500 NO@0.95 sniper
    buy: cost-based D 25,499 > 25,000; swing 1-sigma ~1.5k and tail ~7.6k."""
    for limits, ok in ((REFORM_LIMITS, True),
                       (REFORM_LIMITS.model_copy(update={"d_delta_mode": "cost"}), False)):
        env = menv(tmp_path / str(ok), limits)
        env.fv.set("201", 0.02)
        env.fv.set("200", 0.01)
        env.book.load_positions([position("201", -30_000, 24_000)], env.clock.now())
        it = intent("200", side=Side.NO, qty=1_578, price=0.95)
        d = env.manager.decide(it)
        assert d.approved is ok, d.detail
        if not ok:
            assert R.MAX_D_DELTA in d.reasons


def test_one_sigma_limit_binds_on_coin_flips(tmp_path: Path) -> None:
    env = menv(tmp_path, REFORM_LIMITS.model_copy(update={"max_capital_at_risk": 1e9}))
    for ex in ("100", "101"):
        env.fv.set(ex, 0.5)
    env.book.load_positions([position("100", 90_000, 45_000)], env.clock.now())
    d = env.manager.decide(intent("101", qty=3_333, price=0.45))
    assert not d.approved and d.reasons == [R.MAX_D_DELTA]
    assert "1-sigma" in d.detail and "2.5-sigma" not in d.detail
    env.book.load_positions([position("100", 85_000, 42_500)], env.clock.now())
    assert env.manager.decide(intent("101", qty=3_333, price=0.45)).approved


def test_tail_limit_binds_on_decided_races(tmp_path: Path) -> None:
    env = menv(tmp_path, REFORM_LIMITS.model_copy(update={"max_capital_at_risk": 1e9}))
    env.fv.set("201", 0.02)
    env.fv.set("200", 0.01)
    env.book.load_positions([position("201", -185_000, 170_000)], env.clock.now())
    d = env.manager.decide(intent("200", side=Side.NO, qty=1_578, price=0.95))
    assert not d.approved and d.reasons == [R.MAX_D_DELTA]
    assert "2.5-sigma" in d.detail
    v = env.book.view()
    assert v.abs_d[D_SWING] < 20_000 < v.abs_d[D_TAIL]


def test_risk_reducing_close_allowed_while_over_swing_limit(tmp_path: Path) -> None:
    env = menv(tmp_path, REFORM_LIMITS.model_copy(update={"max_capital_at_risk": 1e9}))
    env.fv.set("100", 0.5)
    env.book.load_positions([position("100", 100_000, 50_000)], env.clock.now())
    close = intent("100", side=Side.YES, action=Action.SELL, qty=2_000, price=0.5,
                   risk_reducing=True)
    assert env.manager.decide(close).approved


# ------------------------------------------------------------------- DRoom API


def test_d_room_covers_both_measures(tmp_path: Path) -> None:
    env = menv(tmp_path)
    env.fv.set("100", 0.5)
    env.fv.set("201", 0.02)
    env.book.load_positions([position("100", 40_000, 20_000)], env.clock.now())
    v = env.book.view()
    room = v.d_room(1)
    assert room.remaining[D_SWING] == pytest.approx(20_000 - v.abs_d[D_SWING])
    assert room.remaining[D_TAIL] == pytest.approx(45_000 - v.abs_d[D_TAIL])
    half = v.d_room(1, share=0.5)
    assert half.remaining[D_SWING] == pytest.approx(10_000 - v.abs_d[D_SWING])
    # pro-R room: limit - |pro-R scenario| (the pro-D holding still counts there)
    assert v.d_room(-1).remaining[D_SWING] == pytest.approx(
        20_000 - abs(v.d_scenarios[D_SWING][1]))
    # A pro-D leg on the decided R race (NO on R): its charge comes from the book.
    need = room.need("201", Side.NO, 0.95, 10_000)
    assert need[D_SWING] == pytest.approx(10_000 * ref_loss(0.98, 1, 6))
    r2 = room.copy()
    assert r2.take("201", Side.NO, 0.95, 10_000)
    assert r2.remaining[D_SWING] == pytest.approx(room.remaining[D_SWING] - need[D_SWING])
    assert room.remaining[D_SWING] == pytest.approx(20_000 - v.abs_d[D_SWING])  # untouched
    # A leg that fits the 1-sigma room but not the tail room is refused, nothing deducted.
    big = 1.01 * r2.remaining[D_TAIL] / ref_loss(0.98, 2.5, 6)
    need_big = r2.need("201", Side.NO, 0.95, big)
    assert need_big[D_SWING] <= r2.remaining[D_SWING] and need_big[D_TAIL] > r2.remaining[D_TAIL]
    before = dict(r2.remaining)
    assert not r2.fits("201", Side.NO, 0.95, big)
    assert not r2.take("201", Side.NO, 0.95, big)
    assert r2.remaining == before


def test_d_room_cost_mode_matches_legacy_formula(tmp_path: Path) -> None:
    env = menv(tmp_path, BASELINE_LIMITS)
    env.book.load_positions([position("100", 10_000, 4_000)], env.clock.now())
    room = env.book.view().d_room(1, 0.7)
    assert room.remaining == {D_COST: pytest.approx(25_000 * 0.7 - 4_000)}
    assert room.need("101", Side.YES, 0.4, 1_000) == {D_COST: pytest.approx(400)}


# ============================================================ 3. capital at risk + cash


def test_capital_at_risk_counts_worse_side_only(tmp_path: Path) -> None:
    env = menv(tmp_path)
    env.book.load_positions([position("100", 1_000, 400)], env.clock.now())
    rest(env, intent("101", side=Side.YES, qty=2_000, price=0.40))  # 800
    rest(env, intent("101", side=Side.NO, qty=2_000, price=0.50))  # 1,000
    v = env.book.view()
    assert v.capital_at_risk_full == pytest.approx(400 + 800 + 1_000)
    assert v.capital_at_risk_expected == pytest.approx(400 + 1_000)
    assert v.capital_at_risk == pytest.approx(v.capital_at_risk_expected)
    assert v.opening_cost_worst_side == pytest.approx(1_000)
    assert v.opening_cost_both_sides == pytest.approx(1_800)


def test_capital_at_risk_resting_weight_quarter(tmp_path: Path) -> None:
    """Nate 10-01: resting buys count at 25%; a taker intent under check counts in full,
    a catcher (resting) intent at 25%."""
    lim = REFORM_LIMITS.model_copy(update={"car_resting_weight": 0.25})
    env = menv(tmp_path, lim)
    env.book.load_positions([position("100", 1_000, 400)], env.clock.now())
    rest(env, intent("101", side=Side.YES, qty=2_000, price=0.40))  # 800
    rest(env, intent("101", side=Side.NO, qty=2_000, price=0.50))  # 1,000 (worse side)
    v = env.book.view()
    assert v.capital_at_risk_expected == pytest.approx(400 + 0.25 * 1_000)
    assert v.capital_at_risk_full == pytest.approx(400 + 800 + 1_000)  # unchanged
    taker = intent("102", side=Side.YES, qty=1_000, price=0.50, strategy="sniper")
    vt = env.book.with_intent(taker)
    assert vt.capital_at_risk_expected == pytest.approx(400 + 250 + 500)
    resting = intent("102", side=Side.YES, qty=1_000, price=0.50, strategy="catcher")
    vr = env.book.with_intent(resting)
    assert vr.capital_at_risk_expected == pytest.approx(400 + 250 + 125)


def test_capital_at_risk_limit_uses_expected_measure(tmp_path: Path) -> None:
    lim = REFORM_LIMITS.model_copy(update={"max_capital_at_risk": 3_000})
    env = menv(tmp_path, lim)
    env.fv.set("100", 0.5)
    rest(env, intent("100", side=Side.YES, qty=3_000, price=0.40))  # 1,200
    # NO bid on the same exchange: worse side 1,400 <= 3,000 (full rule would be 2,600)
    assert env.manager.decide(intent("100", side=Side.NO, qty=3_500, price=0.40)).approved
    env2 = menv(tmp_path / "full", lim.model_copy(update={"car_mode": "full"}))
    env2.fv.set("100", 0.5)
    rest(env2, intent("100", side=Side.YES, qty=3_000, price=0.40))
    rest(env2, intent("100", side=Side.NO, qty=3_500, price=0.40))
    env2.fv.set("101", 0.5)
    # full rule: 1,200 + 1,400 + 400 = 3,000 is at the limit; one more share is over
    assert env2.manager.decide(intent("101", qty=1_000, price=0.40), reserve=False).approved
    assert R.MAX_CAPITAL_AT_RISK in env2.manager.decide(
        intent("101", qty=1_001, price=0.40)).reasons


def test_cash_floor_rejects_opening_intents(tmp_path: Path) -> None:
    env = menv(tmp_path, cash=28_000)
    for ex in ("100", "101"):
        env.fv.set(ex, 0.5)
    rest(env, intent("100", side=Side.YES, qty=2_500, price=0.40))  # 1,000
    rest(env, intent("100", side=Side.NO, qty=3_000, price=0.40))  # 1,200 (worse side)
    # 28,000 - 1,200 - 1,400 (new) = 25,400 >= 25,000
    assert env.manager.decide(intent("101", qty=3_500, price=0.40)).approved
    # now open opening = 1,200 + 1,400; another 1,400 -> 23,999 < 25,000
    d = env.manager.decide(intent("102", qty=3_500, price=0.40))
    env.fv.set("102", 0.5)
    d = env.manager.decide(intent("102", qty=3_500, price=0.40))
    assert not d.approved and d.reasons == [R.MAX_CAPITAL_AT_RISK] and "cash floor" in d.detail


def test_cash_floor_counts_both_sides_when_configured(tmp_path: Path) -> None:
    env = menv(tmp_path, REFORM_LIMITS.model_copy(update={"cash_floor_both_sides": True}),
               cash=27_000)
    for ex in ("100", "101"):
        env.fv.set(ex, 0.5)
    rest(env, intent("100", side=Side.YES, qty=2_500, price=0.40))  # 1,000
    rest(env, intent("100", side=Side.NO, qty=3_000, price=0.40))  # 1,200
    # both sides: 27,000 - 2,200 - 400 = 24,400 < 25,000
    d = env.manager.decide(intent("101", qty=1_000, price=0.40))
    assert "cash floor" in d.detail


def test_cash_unknown_or_stale_blocks_opening_not_closing(tmp_path: Path) -> None:
    env = menv(tmp_path, cash=None)
    env.fv.set("100", 0.5)
    d = env.manager.decide(intent("100"))
    assert not d.approved and "cash" in d.detail and "unknown" in d.detail
    env.book.load_positions([position("100", 1_000, 400)], env.clock.now())
    close = intent("100", side=Side.YES, action=Action.SELL, qty=500, price=0.5,
                   risk_reducing=True)
    assert env.manager.decide(close).approved  # risk-reducing: never blocked by the floor
    env.book.set_cash_balance(1e6, env.clock.now())
    assert env.manager.decide(intent("100")).approved
    env.clock.advance(REFORM_LIMITS.cash_snapshot_max_age_s + 1)
    env.fv.set("100", 0.5)
    assert "unknown or stale" in env.manager.decide(intent("100")).detail


def test_cash_floor_disabled_at_zero(tmp_path: Path) -> None:
    env = menv(tmp_path, REFORM_LIMITS.model_copy(update={"cash_floor": 0.0}), cash=None)
    env.fv.set("100", 0.5)
    assert env.manager.decide(intent("100")).approved


def test_cash_estimate_tracks_fills_after_the_read(tmp_path: Path) -> None:
    env = menv(tmp_path, cash=None)
    t0 = env.clock.now()
    # A fill BEFORE the read is already in SIG's balance.
    env.book.apply_fill(Fill(fill_id="f0", order_id=None, exchange_id="100", market_id="m100",
                             side=Side.YES, price=0.5, quantity=1_000,
                             executed_at=t0 - timedelta(seconds=5)))
    env.book.set_cash_balance(50_000, t0)
    assert env.book.cash_estimate() == pytest.approx(50_000)
    env.clock.advance(10)
    env.book.apply_fill(Fill(fill_id="f1", order_id=None, exchange_id="101", market_id="m101",
                             side=Side.YES, price=0.4, quantity=2_000,
                             executed_at=env.clock.now()))
    assert env.book.cash_estimate() == pytest.approx(49_200)
    # A NO fill on 100 nets 600 pairs: pays 600 x 0.45 = 270, receives 600.
    env.book.apply_fill(Fill(fill_id="f2", order_id=None, exchange_id="100", market_id="m100",
                             side=Side.NO, price=0.55, quantity=600,
                             executed_at=env.clock.now()))
    # Net +330 for that fill: ignored by the conservative estimate (floor), counted by the
    # exact one (loss-stop cross-check).
    assert env.book.cash_estimate() == pytest.approx(49_200)
    assert env.book.cash_estimate(conservative=False) == pytest.approx(49_200 - 270 + 600)


def test_pending_trades_reduce_free_cash(tmp_path: Path) -> None:
    env = menv(tmp_path, cash=26_000)
    env.fv.set("100", 0.5)
    key = uuid.uuid4()
    env.book.reserve(intent("101", qty=2_500, price=0.40), key, family="sniper",
                     bucket="sniper", risk_reducing=False, paper=False)
    env.book.update_from_response(key, order_id="o1", open_=False, traded=2_500,
                                  remaining=0.0, status=OrderStatus.FILLED)
    v = env.book.view()
    assert v.pending_trade_cost == pytest.approx(1_000)
    # 26,000 - 1,000 pending - 400 new = 24,600 < 25,000
    assert "cash floor" in env.manager.decide(intent("100", qty=1_000, price=0.4)).detail


# ============================================================ 4. per-family exchange caps


def test_catcher_and_sniper_strategy_exchange_caps_off_by_default() -> None:
    # AGGRESSIVE (Nate ~17:45 ET 10-01): no per-exchange strategy cap; the static account
    # per-exchange limit is unchanged (bankroll mode replaces it when the bankroll is known).
    assert DEFAULT_STRATEGIES["catcher"].exchange_cap is None
    assert DEFAULT_STRATEGIES["sniper"].exchange_cap is None
    assert RiskLimits().max_exchange_position_cost == 15_000


def test_per_family_exchange_position_override(tmp_path: Path) -> None:
    lim = REFORM_LIMITS.model_copy(update={
        "max_exchange_position_cost": 15_000, "max_order_cost": 5_000,
        "exchange_position_cost_by_family": {"sniper": 5_000}})
    env = menv(tmp_path, lim)
    env.fv.set("100", 0.5)
    env.book.load_positions([position("100", 10_000, 4_000)], env.clock.now())
    sn = intent("100", qty=5_000, price=0.40)  # -> 6,000 worst cost
    d = env.manager.decide(sn)
    assert R.MAX_EXCHANGE_POSITION in d.reasons and "> 5000" in d.detail
    cat = intent("100", qty=5_000, price=0.40, strategy="catcher", bot=KeyName.PROBES)
    assert env.manager.decide(cat).approved
    assert lim.exchange_cap_for("catcher") == 15_000 and lim.exchange_cap_for("sniper") == 5_000


def test_catcher_spend_cap_15k_enforced(tmp_path: Path) -> None:
    lim = REFORM_LIMITS.model_copy(update={"max_exchange_position_cost": 1e9,
                                           "max_order_cost": 1e9})
    # Explicit 15k catcher cap (the pre-AGGRESSIVE value): the mechanism stays covered.
    strats = {**DEFAULT_STRATEGIES, "catcher": DEFAULT_STRATEGIES["catcher"].model_copy(
        update={"exchange_cap": 15_000})}
    env = make_env(tmp_path, limits=lim, strategies=strats,
                   live_strategies=frozenset({"catcher"}))
    env.book.set_cash_balance(1e6, env.clock.now())
    env.fv.set("100", 0.5)
    ok = intent("100", qty=37_500, price=0.40, strategy="catcher", bot=KeyName.PROBES)
    assert env.manager.decide(ok, reserve=False).approved  # 15,000
    over = intent("100", qty=37_513, price=0.40, strategy="catcher", bot=KeyName.PROBES)
    assert R.STRATEGY_EXCHANGE_CAP in env.manager.decide(over).reasons


# ============================================================ 5. deep order cost cap


def _cat(qty: int, price: float, strategy: str = "catcher") -> OrderIntent:
    bot = KeyName.PROBES if strategy.startswith("catcher") else KeyName.SNIPER
    return intent("100", qty=qty, price=price, strategy=strategy, bot=bot)


def test_deep_catcher_order_may_cost_3000(tmp_path: Path) -> None:
    env = menv(tmp_path)  # baseline max_order_cost 1,500; deep cap 3,000
    env.fv.set("100", 0.5)
    assert env.manager.decide(_cat(25_000, 0.10), reserve=False).approved  # 40 pts, 2,500
    assert env.manager.decide(_cat(30_000, 0.10), reserve=False).approved  # 3,000
    d = env.manager.decide(_cat(30_010, 0.10), reserve=False)
    assert R.MAX_ORDER_COST in d.reasons and "> 3000" in d.detail
    assert env.manager.decide(_cat(25_000, 0.10, "catcher:deep"), reserve=False).approved


def test_shallower_than_40_pts_keeps_order_cap(tmp_path: Path) -> None:
    env = menv(tmp_path)
    env.fv.set("100", 0.5)
    d = env.manager.decide(_cat(25_000, 0.105), reserve=False)  # 39.5 pts, 2,625
    assert R.MAX_ORDER_COST in d.reasons and "> 1500" in d.detail


def test_deep_cap_only_for_deep_families(tmp_path: Path) -> None:
    env = menv(tmp_path)
    env.fv.set("100", 0.5)
    d = env.manager.decide(_cat(25_000, 0.10, "sniper"), reserve=False)
    assert R.MAX_ORDER_COST in d.reasons and "> 1500" in d.detail


def test_deep_cap_rollback(tmp_path: Path) -> None:
    env = menv(tmp_path, REFORM_LIMITS.model_copy(update={"deep_order_cost_cap": 0.0}))
    env.fv.set("100", 0.5)
    assert R.MAX_ORDER_COST in env.manager.decide(_cat(25_000, 0.10)).reasons


def test_deep_cap_needs_fair_value(tmp_path: Path) -> None:
    env = menv(tmp_path)
    d = env.manager.decide(_cat(25_000, 0.10))  # no FV: cap stays 1,500 (and FV_MISSING)
    assert R.MAX_ORDER_COST in d.reasons and R.FV_MISSING in d.reasons


# ============================================================ 2. loss stops on OUR FV


class _Marks:
    def __init__(self) -> None:
        self.m: dict[str, float | None] = {}

    def mark(self, exchange_id: str) -> float | None:
        return self.m.get(exchange_id)


class _Kill:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def trigger(self, reason: str, actor: str) -> object:
        self.calls.append((reason, actor))
        return None


def _guard(env: Env, clock: FakeClock, limits: RiskLimits = REFORM_LIMITS,
           initial: float | None = 100_000) -> tuple[LossGuard, _Marks, _Kill,
                                                     list[AlertEvent]]:
    marks, kill, alerts = _Marks(), _Kill(), []

    async def on_alert(e: AlertEvent) -> None:
        alerts.append(e)

    g = LossGuard(monitor=LossMonitor(limits, open_at=OPEN_AT, ledger=env.ledger),
                  book=env.book, marks=marks, state=env.state, kill=kill, clock=clock,
                  bus=EventBus(), on_alert=on_alert, initial_balance=initial)
    return g, marks, kill, alerts


def _fill_20k_at_half(env: Env, clock: FakeClock) -> None:
    env.book.apply_fill(Fill(fill_id="f1", order_id=None, exchange_id="100", market_id="m100",
                             side=Side.YES, price=0.5, quantity=20_000,
                             executed_at=clock.now()))


def _setup(tmp_path: Path) -> tuple[Env, FakeClock]:
    env = make_env(tmp_path, limits=REFORM_LIMITS)
    clock = FakeClock(OPEN_AT + timedelta(hours=3))
    env.book._clock = clock
    env.fv._clock = clock
    return env, clock


async def test_manipulated_sig_mark_does_not_pause(tmp_path: Path) -> None:
    env, clock = _setup(tmp_path)
    g, marks, kill, _ = _guard(env, clock)
    _fill_20k_at_half(env, clock)
    env.fv.set("100", 0.5)
    marks.m["100"] = 0.5
    assert not (await g.tick()).hourly_breached
    marks.m["100"] = 0.05  # SIG's mark dumped by a VWAP print: -9,000 at SIG marks
    clock.advance(60)
    env.fv.set("100", 0.5)
    st = await g.tick()
    assert st.hourly_pnl == pytest.approx(0) and not env.state.paused and not kill.calls


async def test_fv_drop_pauses_and_kills(tmp_path: Path) -> None:
    env, clock = _setup(tmp_path)
    g, marks, kill, _ = _guard(env, clock)
    _fill_20k_at_half(env, clock)
    env.fv.set("100", 0.5)
    marks.m["100"] = 0.9  # SIG optimistic: irrelevant
    await g.tick()
    clock.advance(60)
    env.fv.set("100", 0.3)  # -4,000 at our FV
    st = await g.tick()
    assert st.hourly_breached and env.state.paused
    clock.advance(60)
    env.fv.set("100", 0.0)
    st = await g.tick()
    assert st.daily_breached and kill.calls[0][1] == "auto:daily_loss"


async def test_missing_or_stale_fv_falls_back_to_sig_mark(tmp_path: Path) -> None:
    env, clock = _setup(tmp_path)
    g, marks, _, _ = _guard(env, clock)
    _fill_20k_at_half(env, clock)
    marks.m["100"] = 0.5
    assert (await g.tick()).hourly_pnl == pytest.approx(0)  # no FV: SIG mark 0.5
    clock.advance(60)
    marks.m["100"] = 0.45
    env.fv.set("100", 0.6, age_s=REFORM_LIMITS.loss_fv_max_age_s + 1)  # stale FV ignored
    st = await g.tick()
    assert st.hourly_pnl == pytest.approx(-1_000)
    clock.advance(60)
    env.fv.set("100", 0.6)  # fresh FV wins
    assert g.last_point is not None
    st = await g.tick()
    assert g.last_point.total() == pytest.approx(2_000)


async def test_sig_pnl_drop_is_alert_only(tmp_path: Path) -> None:
    env, clock = _setup(tmp_path)
    g, _, kill, alerts = _guard(env, clock)
    g.set_external_total(0)
    await g.tick()
    clock.advance(300)
    g.set_external_total(-12_000)  # SIG's VWAP P&L collapses
    st = await g.tick()
    assert st.daily_pnl == pytest.approx(0) and not env.state.paused and not kill.calls
    warns = [a for a in alerts if a.level is AlertLevel.WARN]
    assert len(warns) == 1 and "alert only" in warns[0].title
    assert g.last_sig_drop == pytest.approx(-12_000)
    clock.advance(30)
    await g.tick()
    assert len([a for a in alerts if a.level is AlertLevel.WARN]) == 1  # once per episode


async def test_sig_cash_cross_check_counts_missed_realized_loss(tmp_path: Path) -> None:
    env, clock = _setup(tmp_path)
    g, _, kill, _ = _guard(env, clock)
    _fill_20k_at_half(env, clock)  # cost 10,000; our cash would be 90,000
    env.fv.set("100", 0.5)
    await g.tick()
    clock.advance(1)
    env.book.set_cash_balance(84_000, clock.now())  # SIG: 6,000 less cash than we think
    st = await g.tick()
    assert st.hourly_pnl == pytest.approx(0)  # not settled yet
    clock.advance(CASH_CHECK_SETTLE_S)
    env.fv.set("100", 0.5)
    st = await g.tick()
    assert g.last_cash_total == pytest.approx(-6_000)
    assert st.daily_pnl == pytest.approx(-6_000) and st.hourly_breached and env.state.paused
    assert not kill.calls
    # SIG cash HIGHER than ours never improves the stops.
    env.book.set_cash_balance(99_000, clock.now())
    clock.advance(CASH_CHECK_SETTLE_S)
    env.fv.set("100", 0.5)
    assert (await g.tick()).daily_pnl == pytest.approx(0)


async def test_sig_basis_rollback_uses_sig_marks_and_worse_total(tmp_path: Path) -> None:
    env, clock = _setup(tmp_path)
    lim = REFORM_LIMITS.model_copy(update={"loss_mark_basis": "sig"})
    g, marks, _, _ = _guard(env, clock, lim)
    _fill_20k_at_half(env, clock)
    env.fv.set("100", 0.5)
    marks.m["100"] = 0.5
    await g.tick()
    clock.advance(60)
    marks.m["100"] = 0.3
    env.fv.set("100", 0.5)
    st = await g.tick()
    assert st.hourly_breached  # SIG marks drive the stops again
    clock.advance(60)
    g.set_external_total(-11_000)
    assert (await g.tick()).daily_breached


async def test_sniper_entry_spread_exclusion_unchanged_on_fv_basis(tmp_path: Path) -> None:
    """D3 still excludes the frozen sniper entry spread (now measured at FV)."""
    env, clock = _setup(tmp_path)
    g, _, _, _ = _guard(env, clock)
    key = uuid.uuid4()
    env.fv.set("100", 0.5)
    env.book.reserve(intent("100", qty=20_000, price=0.45), key, family="sniper",
                     bucket="sniper", risk_reducing=False, paper=False)
    env.book.bind_order_id(key, "o1")
    env.book.apply_fill(Fill(fill_id="f1", order_id="o1", exchange_id="100", market_id="m100",
                             side=Side.YES, price=0.45, quantity=20_000,
                             executed_at=clock.now()))
    await g.tick()
    pt = g.last_point
    assert pt is not None and pt.sniper_unrealized == pytest.approx(1_000)  # FV - entry
