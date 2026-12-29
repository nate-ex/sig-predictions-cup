"""Swing charge capped at cost (``RiskLimits.d_swing_cap_at_cost``, Nate 2026-10-01
"size by worst-case loss"), plus the recycler-sell investigation: why closing a holding
can raise the D-delta tail measure."""

from __future__ import annotations

import itertools
import random
import uuid
from pathlib import Path

import pytest

from sigcup.core.config import RiskLimits
from sigcup.core.models import Action, KeyName, Office, OrderIntent, Party, Side
from sigcup.core.models import RejectReason as R
from sigcup.risk.exposure import D_SWING, D_TAIL, EPS, ExposureBook, apply_buy
from sigcup.risk.limits import DEFAULT_STRATEGIES, StrategyConfig
from sigcup.risk.swing import (
    hedge_credit,
    leg_charge,
    swing_gain_per_share,
    swing_loss_per_share,
)
from tests.risk.fakes import REFORM_LIMITS, Env, intent, make_env, position

LIM = RiskLimits()
UNCAPPED = LIM.model_copy(update={"d_swing_cap_at_cost": False})
TAIL = LIM.d_swing_tail_sigmas

# Live deep catcher bids (2026-10-01): (shares, price, count). Held-side FV 0.985.
DEEP_BIDS = [(87_260, 0.015, 1), (50_000, 0.015, 1), (40_000, 0.03, 1), (30_000, 0.025, 1),
             (18_750, 0.04, 3), (21_428, 0.035, 2)]


def test_flag_defaults_on_and_is_not_scaled() -> None:
    assert LIM.d_swing_cap_at_cost is True
    assert LIM.scaled(1_000_000).d_swing_cap_at_cost is True


def test_deep_bid_capped_at_cost() -> None:
    cost = 87_260 * 0.015
    uncapped = leg_charge(87_260, cost, 0.985, TAIL, 6.0, UNCAPPED)
    assert uncapped == pytest.approx(21_120, abs=5)  # ~16x the money at stake
    assert leg_charge(87_260, cost, 0.985, TAIL, 6.0, LIM) == pytest.approx(cost)


def test_live_deep_bid_set_before_after() -> None:
    before = sum(n * leg_charge(q, q * p, 0.985, TAIL, 6.0, UNCAPPED) for q, p, n in DEEP_BIDS)
    after = sum(n * leg_charge(q, q * p, 0.985, TAIL, 6.0, LIM) for q, p, n in DEEP_BIDS)
    assert before == pytest.approx(74_151, abs=10)
    assert after == pytest.approx(sum(n * q * p for q, p, n in DEEP_BIDS))  # 7,759
    assert after == pytest.approx(7_759, abs=2)


@pytest.mark.parametrize(("q", "c", "v"), [(10_000, 5_000, 0.5), (10_000, 9_500, 0.99),
                                           (1.0, 0.95, 0.99), (30_000, 3_000, 0.1)])
def test_normal_leg_unchanged(q: float, c: float, v: float) -> None:
    for n in (1.0, TAIL):
        assert leg_charge(q, c, v, n, 6.0, LIM) == pytest.approx(
            leg_charge(q, c, v, n, 6.0, UNCAPPED))
        assert leg_charge(q, c, v, n, 6.0, LIM) < c


def test_floor_and_missing_fv_unchanged_by_cap() -> None:
    assert leg_charge(1_000, 400, 0.01, 1.0, 6.0, LIM) == pytest.approx(20.0)  # 5% floor
    assert leg_charge(1_000, 400, None, 1.0, 6.0, LIM) == 400


def test_flag_false_restores_uncapped_charge() -> None:
    q, c = 50_000, 750.0
    expected = q * swing_loss_per_share(0.985, TAIL, 6.0)
    assert leg_charge(q, c, 0.985, TAIL, 6.0, UNCAPPED) == pytest.approx(expected)
    assert leg_charge(q, c, 0.985, TAIL, 6.0, LIM) == pytest.approx(c)


def test_charge_non_decreasing_in_shares_and_cost() -> None:
    """exposure.py's scenario endpoints rely on this: min(qL, c) keeps it."""
    prev = -1.0
    for q in range(0, 200_001, 5_000):
        ch = leg_charge(q, q * 0.03, 0.97, TAIL, 6.0, LIM)
        assert ch >= prev - 1e-9
        prev = ch
    prev = -1.0
    for i in range(0, 101):
        ch = leg_charge(40_000, i * 100.0, 0.97, TAIL, 6.0, LIM)
        assert ch >= prev - 1e-9
        prev = ch


# ------------------------------------------------------------------ end to end


def _env(tmp_path: Path, limits: RiskLimits) -> Env:
    strats = {**DEFAULT_STRATEGIES, "mm": StrategyConfig(name="mm")}
    e = make_env(tmp_path, limits=limits, strategies=strats,
                 live_strategies=frozenset({"sniper", "probe", "mm", "catcher"}))
    e.book.set_cash_balance(1e6, e.clock.now())
    return e


def _deep_catcher_bid() -> OrderIntent:
    # NO on an R market at 0.015 with NO fair ~0.985 (pro-D, 97 pts through fair).
    return intent("200", side=Side.NO, qty=87_260, price=0.015, strategy="catcher",
                  bot=KeyName.PROBES)


@pytest.mark.parametrize("cap", [True, False])
def test_deep_catcher_bid_no_longer_blows_tail_limit(tmp_path: Path, cap: bool) -> None:
    limits = REFORM_LIMITS.model_copy(update={"max_d_swing_tail": 40_000,
                                              "d_swing_cap_at_cost": cap})
    env = _env(tmp_path, limits)
    env.fv.set("100", 0.5)
    env.fv.set("200", 0.015)
    env.book.load_positions([position("100", 80_000, 40_000)], env.clock.now())  # pro-D
    pre = env.book.view().abs_d[D_TAIL]
    it = _deep_catcher_bid()
    post = env.book.with_intent(it, bucket="catcher").abs_d[D_TAIL]
    d = env.manager.decide(it, reserve=False)
    if cap:
        assert post - pre == pytest.approx(87_260 * 0.015)
        assert d.approved, d.detail
    else:
        assert post - pre == pytest.approx(21_120, abs=5)
        assert not d.approved and R.MAX_D_DELTA in d.reasons


# ------------------------------------------- recycler sell: over-credited hedge removal


def _hedged_env(tmp_path: Path, credit: str = "loss") -> Env:
    limits = REFORM_LIMITS.model_copy(update={"max_capital_at_risk": 1e9,
                                              "d_swing_hedge_credit": credit})
    env = _env(tmp_path, limits)
    env.fv.set("100", 0.015)  # D market; NO (pro-R) fair 0.985
    env.fv.set("101", 0.5)
    env.book.load_positions([position("100", -20_000, 19_000),  # pro-R hedge
                             position("101", 100_000, 50_000)],  # pro-D, dominant
                            env.clock.now())
    return env


def _recycler_sell() -> OrderIntent:
    return intent("100", side=Side.NO, action=Action.SELL, qty=16_052, price=0.995,
                  risk_reducing=True, strategy="catcher", bot=KeyName.PROBES)


def test_closing_a_hedge_raises_tail_by_the_hedge_charge(tmp_path: Path) -> None:
    """Recycler sell of 16,052 NO @0.995 on exchange 1077 raised the tail ~80.3k ->
    83.6k. Reproduced: the sell's canonical BUY YES @0.005 nets entirely against the NO
    holding (no new YES leg, intent_uncovered = 0); it removes a pro-R hedge from an
    account whose worst scenario is pro-D, so under the "loss" hedge credit the pro-D
    scenario grows by the closed shares' credit (16,052 x L_2.5(0.98 clamped) ~= 3.9k)."""
    env = _hedged_env(tmp_path)
    sell = _recycler_sell()
    assert env.book.is_risk_reducing(sell)
    pre = env.book.view()
    post = env.book.with_intent(sell, risk_reducing=True)
    assert post.intent_uncovered == pytest.approx(0.0)
    hedge_per_share = swing_loss_per_share(0.985, TAIL, 6.0)  # clamped to 0.98
    assert hedge_per_share > 0.2
    assert post.abs_d[D_TAIL] - pre.abs_d[D_TAIL] == pytest.approx(16_052 * hedge_per_share)
    assert post.d_pro_r == pytest.approx(pre.d_pro_r)  # pro-R scenario untouched
    assert post.capital_at_risk <= pre.capital_at_risk  # covered: adds no capital


def test_gain_credit_values_a_decided_hedge_at_its_real_gain(tmp_path: Path) -> None:
    """With d_swing_hedge_credit="gain" the same NO@0.985 hedge is credited only what it
    can gain in a 2.5-sigma swing toward it (<= 0.015/share), so closing it moves the
    tail by ~240 instead of ~3.9k, and the account tail is larger (less false offset)."""
    loss_env = _hedged_env(tmp_path / "loss")
    env = _hedged_env(tmp_path / "gain", "gain")
    g = swing_gain_per_share(0.985, TAIL, 6.0)
    assert 0.0 < g < 0.015
    pre = env.book.view()
    post = env.book.with_intent(_recycler_sell(), risk_reducing=True)
    assert post.abs_d[D_TAIL] - pre.abs_d[D_TAIL] == pytest.approx(16_052 * g)
    dominant = 100_000 * swing_loss_per_share(0.5, TAIL, 6.0)
    assert pre.abs_d[D_TAIL] == pytest.approx(dominant - 20_000 * g)
    assert pre.abs_d[D_TAIL] > loss_env.book.view().abs_d[D_TAIL]


def test_gain_credit_never_exceeds_loss_credit() -> None:
    for v in (0.001, 0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.985, 0.999):
        for n in (1.0, TAIL):
            for q, c in ((10_000, 10_000 * v), (10_000, 150.0)):
                assert hedge_credit(q, c, v, n, 6.0, LIM) <= leg_charge(q, c, v, n, 6.0,
                                                                        LIM) + 1e-9
    assert hedge_credit(1_000, 400, None, TAIL, 6.0, LIM) == 0.0  # no FV: no credit
    assert swing_gain_per_share(1.0, TAIL, 6.0) == 0.0


def test_resting_close_of_the_dominant_side_never_raises_tail(tmp_path: Path) -> None:
    """An unfilled close can't lower the worst case (it may not fill), but never adds."""
    env = _hedged_env(tmp_path)
    sell = intent("101", side=Side.YES, action=Action.SELL, qty=10_000, price=0.5,
                  risk_reducing=True, strategy="catcher", bot=KeyName.PROBES)
    pre = env.book.view().abs_d[D_TAIL]
    post = env.book.with_intent(sell, risk_reducing=True).abs_d[D_TAIL]
    assert post == pytest.approx(pre)


# ------------------------------------------------ gain mode: brute-force soundness


def _weight(book: ExposureBook, ex: str, q: float, c: float, n: float, scen: int) -> float:
    if abs(q) <= EPS:
        return 0.0
    s = 1.0 if book._mapping.party(ex) is Party.DEM else -1.0
    held = Side.YES if q > 0 else Side.NO
    direction = s if held is Side.YES else -s
    v = book.side_fair_value(ex, held)
    sc = book.swing_scale(ex)
    if direction != scen:
        return direction * hedge_credit(q, c, v, n, sc, book.limits)
    return direction * leg_charge(q, c, v, n, sc, book.limits)


def _brute_gain(book: ExposureBook, n: float) -> float:
    now = book._clock.now()
    exs = sorted(set(book.positions) | {e.exchange_id for e in book.orders.values()})
    states: list[list[tuple[float, float]]] = []
    for ex in exs:
        st = book.positions.get(ex)
        qty, cost = (st.qty, st.cost) if st else (0.0, 0.0)
        opts = [(qty, cost)]
        for side in (Side.YES, Side.NO):
            orders = [e for e in book.orders.values()
                      if e.exchange_id == ex and e.side is side and e.live_remaining(now) > EPS]
            for k in range(1, len(orders) + 1):
                for subset in itertools.combinations(orders, k):
                    q, c = qty, cost
                    for e in subset:
                        q, c, _, _ = apply_buy(q, c, side, e.live_remaining(now), e.price)
                    opts.append((q, c))
        states.append(opts)
    worst = 0.0
    for combo in itertools.product(*states):
        hi = sum(_weight(book, ex, q, c, n, +1) for ex, (q, c) in zip(exs, combo, strict=True))
        lo = sum(_weight(book, ex, q, c, n, -1) for ex, (q, c) in zip(exs, combo, strict=True))
        worst = max(worst, hi, -lo)
    return worst


@pytest.mark.parametrize("seed", range(25))
def test_gain_mode_matches_brute_force(tmp_path: Path, seed: int) -> None:
    rng = random.Random(seed)
    limits = REFORM_LIMITS.model_copy(update={"d_swing_hedge_credit": "gain"})
    env = make_env(tmp_path, limits=limits)
    env.book.configure(limits)
    exs = ["100", "101", "200", "201"]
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
                env.book.reserve(intent(ex, side=side, qty=qty, price=price,
                                        strategy="catcher", bot=KeyName.PROBES),
                                 uuid.uuid4(), family="catcher", bucket="catcher",
                                 risk_reducing=False, paper=False)
    v = env.book.view()
    assert v.abs_d[D_SWING] == pytest.approx(_brute_gain(env.book, 1.0), abs=1e-6)
    assert v.abs_d[D_TAIL] == pytest.approx(_brute_gain(env.book, TAIL), abs=1e-6)
