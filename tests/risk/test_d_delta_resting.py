"""Worst-case D-delta for RESTING orders (catcher two-sided quotes), 2026-10-01 PM.

Pins the scenario rule in ``ExposureBook._metrics``:

* the YES bid and NO bid of ONE exchange land in opposite scenarios (never summed),
* same-signed legs of ONE race (YES on D + NO on R) are summed (one move fills both),
* covered (closing) orders move D in their own scenario (soundness fix),
* positions and unknown-party exchanges are counted exactly as before.

A brute force over every per-exchange outcome {nothing, all YES bids fill, all NO bids
fill} checks that the book's |D| is both sound (>=) and tight (==).
"""

from __future__ import annotations

import itertools
import random
import uuid
from datetime import timedelta
from pathlib import Path

import pytest

from sigcup.core.models import Action, KeyName, OrderIntent, Party, Side
from sigcup.core.models import RejectReason as R
from sigcup.risk.exposure import EPS, ExposureBook, apply_buy
from sigcup.risk.limits import DEFAULT_STRATEGIES, StrategyConfig
from tests.risk.fakes import Env, intent, make_env, position

LIMIT = 25_000.0


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return make_env(tmp_path)


@pytest.fixture
def menv(tmp_path: Path) -> Env:
    """Manager-path env: an unrestricted 'mm' strategy and fresh fair values at 0.5."""
    strats = {**DEFAULT_STRATEGIES, "mm": StrategyConfig(name="mm")}
    e = make_env(tmp_path, strategies=strats,
                 live_strategies=frozenset({"sniper", "probe", "mm"}))
    for ex in ("100", "101", "102", "103", "200", "201"):
        e.fv.set(ex, 0.5)
    return e


def rest(env: Env, it: OrderIntent, *, rr: bool = False) -> None:
    env.book.reserve(it, uuid.uuid4(), family="catcher", bucket="catcher", risk_reducing=rr,
                     paper=False)


def bid(ex: str, side: Side, price: float, notional: float) -> OrderIntent:
    """Buy of ``side`` at side-relative ``price`` (as the catcher sends its NO bids)
    worth ~``notional``."""
    qty = max(1, int(notional / price))
    return intent(ex, side=side, qty=qty, price=price, strategy="catcher",
                  bot=KeyName.PROBES)


# ----------------------------------------------------------------- references


def sign_of(book: ExposureBook, ex: str) -> float | None:
    p = book._mapping.party(ex)
    return 1.0 if p is Party.DEM else -1.0 if p is Party.REP else None


def d_of(s: float, q: float, c: float) -> float:
    return s * c if q > EPS else -s * c if q < -EPS else 0.0


def legacy_abs_d(book: ExposureBook) -> float:
    """The pre-fix formula: D_pos + same-signed UNCOVERED notional; covered orders and
    their effect on the holding ignored. Known-party exchanges only."""
    now = book._clock.now()
    d_pos = up = down = 0.0
    for ex in set(book.positions) | {e.exchange_id for e in book.orders.values()}:
        s = sign_of(book, ex)
        assert s is not None
        st = book.positions.get(ex)
        qty, cost = (st.qty, st.cost) if st else (0.0, 0.0)
        d_pos += d_of(s, qty, cost)
        for side in (Side.YES, Side.NO):
            q, c, unc = qty, cost, 0.0
            for e in book.orders.values():
                if e.exchange_id == ex and e.side is side and e.live_remaining(now) > EPS:
                    r = e.live_remaining(now)
                    q, c, _, netted = apply_buy(q, c, side, r, e.price)
                    unc += (r - netted) * e.price
            contrib = (s if side is Side.YES else -s) * unc
            if contrib > 0:
                up += contrib
            else:
                down += contrib
    return max(abs(d_pos + up), abs(d_pos + down))


def naive_both_sides_abs_d(book: ExposureBook) -> float:
    """What a 'both legs count toward the same scenario' rule would give (the
    hypothesised over-count): |D_pos| + every open order's notional."""
    now = book._clock.now()
    d_pos = sum(d_of(sign_of(book, ex) or 0.0, st.qty, st.cost)
                for ex, st in book.positions.items())
    return abs(d_pos) + sum(e.live_remaining(now) * e.price for e in book.orders.values())


def brute_force_abs_d(book: ExposureBook) -> float:
    """Max |D| over EVERY combination of per-exchange outcomes (none / all YES bids fill
    / all NO bids fill), positions netted exactly as the engine does."""
    now = book._clock.now()
    exs = sorted(set(book.positions) | {e.exchange_id for e in book.orders.values()})
    outcomes: list[list[float]] = []
    for ex in exs:
        s = sign_of(book, ex)
        assert s is not None
        st = book.positions.get(ex)
        qty, cost = (st.qty, st.cost) if st else (0.0, 0.0)
        opts = [d_of(s, qty, cost)]
        for side in (Side.YES, Side.NO):
            q, c = qty, cost
            for e in book.orders.values():
                if e.exchange_id == ex and e.side is side and e.live_remaining(now) > EPS:
                    q, c, _, _ = apply_buy(q, c, side, e.live_remaining(now), e.price)
            opts.append(d_of(s, q, c))
        outcomes.append(opts)
    return max(abs(sum(combo)) for combo in itertools.product(*outcomes))


# ------------------------------------------------------------ same exchange


@pytest.mark.parametrize("ex", ["100", "200"])  # D market, R market
def test_same_exchange_two_sided_counts_one_side_only(env: Env, ex: str) -> None:
    rest(env, bid(ex, Side.YES, 0.40, 2_000))
    rest(env, bid(ex, Side.NO, 0.50, 1_500))
    v = env.book.view()
    # The YES bid and NO bid are in opposite scenarios: |D| = max(2000, 1500), not 3500.
    assert v.abs_d_delta == pytest.approx(2_000)
    pro_d, pro_r = (2_000, -1_500) if ex == "100" else (1_500, -2_000)
    assert v.d_pro_d == pytest.approx(pro_d) and v.d_pro_r == pytest.approx(pro_r)
    assert v.abs_d_delta == pytest.approx(brute_force_abs_d(env.book))
    # Capital at risk is unchanged (policy section 3 sums all open buy notional).
    assert v.capital_at_risk == pytest.approx(3_500)


# ---------------------------------------------------------------- same race


def test_same_race_d_and_r_legs(env: Env) -> None:
    # One race: "100" = D market, "200" = R market; catcher bids both sides of each.
    rest(env, bid("100", Side.YES, 0.40, 2_000))  # pro-D
    rest(env, bid("200", Side.NO, 0.40, 2_000))  # pro-D
    rest(env, bid("100", Side.NO, 0.40, 1_000))  # pro-R
    rest(env, bid("200", Side.YES, 0.40, 1_000))  # pro-R
    v = env.book.view()
    # A swing toward R (D falls, R rises) fills BOTH pro-D legs: they are summed (sound),
    # and the pro-R legs never add to that scenario.
    assert v.d_pro_d == pytest.approx(4_000)
    assert v.d_pro_r == pytest.approx(-2_000)
    assert v.abs_d_delta == pytest.approx(4_000)
    assert v.abs_d_delta == pytest.approx(brute_force_abs_d(env.book))
    assert naive_both_sides_abs_d(env.book) == pytest.approx(6_000)


# ------------------------------------------------- covered orders (soundness fix)


def test_covered_close_counts_in_its_scenario(env: Env) -> None:
    # +10,000 pro-D holding (YES on D), a NO bid that fully closes it (pro-R, covered),
    # and 20,000 of other pro-R bids. In the pro-R scenario the holding is closed AND the
    # other pro-R bids fill: D = -20,000 (old formula: +10,000 - 20,000 = -10,000).
    env.book.load_positions([position("100", 25_000, 10_000)], env.clock.now())
    rest(env, intent("100", action=Action.SELL, qty=25_000, price=0.60), rr=True)
    for ex in ("101", "102"):
        rest(env, bid(ex, Side.NO, 0.50, 10_000))
    v = env.book.view()
    assert v.d_pro_r == pytest.approx(-20_000)
    assert v.abs_d_delta == pytest.approx(20_000)
    assert v.abs_d_delta == pytest.approx(brute_force_abs_d(env.book))
    assert legacy_abs_d(env.book) == pytest.approx(10_000)  # old code under-counted
    assert v.capital_at_risk == pytest.approx(30_000)  # unchanged: covered adds nothing


def test_covered_close_blocks_breach_the_old_code_allowed(menv: Env) -> None:
    env = menv
    env.book.load_positions([position("100", 25_000, 10_000)], env.clock.now())
    rest(env, intent("100", action=Action.SELL, qty=25_000, price=0.60), rr=True)
    for ex in ("101", "102"):
        rest(env, bid(ex, Side.NO, 0.50, 10_000))
    rest(env, bid("103", Side.NO, 0.50, 4_000))
    # +1,001 more pro-R (YES on an R market): true worst case -25,001; the old formula
    # saw +10,000 - 24,000 - 1,001 = -15,001 and would have approved it.
    it = intent("201", qty=2_002, price=0.50, strategy="mm", bot=KeyName.OPS)
    assert legacy_abs_d(env.book) == pytest.approx(14_000)
    d = env.manager.decide(it)
    assert not d.approved and d.reasons == [R.MAX_D_DELTA]
    ok = intent("201", qty=2_000, price=0.50, strategy="mm", bot=KeyName.OPS)
    assert env.manager.decide(ok).approved  # exactly -25,000


# ------------------------------------------------------------ boundary 25,000


@pytest.mark.parametrize(("qty", "ok"), [(2_500, True), (2_501, False)])
def test_boundary_exactly_25000_with_two_sided_resting(menv: Env, qty: int, ok: bool) -> None:
    env = menv
    # 20,000 pro-D AND 20,000 pro-R resting on the same two D exchanges: the pro-R legs
    # must not eat the pro-D headroom.
    for ex in ("100", "101"):
        rest(env, bid(ex, Side.YES, 0.50, 10_000))
        rest(env, bid(ex, Side.NO, 0.50, 10_000))
    assert env.book.view().abs_d_delta == pytest.approx(20_000)
    # Three pro-D intents of 1,250 each (YES on D, NO on R) -> 23,750.
    for ex, side in (("102", Side.YES), ("103", Side.YES), ("200", Side.NO)):
        assert env.manager.decide(intent(ex, side=side, qty=2_500, price=0.50,
                                         strategy="mm", bot=KeyName.OPS)).approved
    it = intent("201", side=Side.NO, qty=qty, price=0.50, strategy="mm", bot=KeyName.OPS)
    d = env.manager.decide(it)
    assert d.approved is ok  # exactly 25,000 passes, 25,000.50 does not
    if ok:
        assert env.book.view().abs_d_delta == pytest.approx(LIMIT)
    else:
        assert d.reasons == [R.MAX_D_DELTA]


# ------------------------------------------------ unchanged: unknown, positions


def test_unknown_party_unchanged(env: Env) -> None:
    env.mapping.add("300", party=None)
    env.book.load_positions([position("300", 100, 40)], env.clock.now())
    rest(env, bid("300", Side.YES, 0.40, 400))
    rest(env, bid("300", Side.NO, 0.50, 500))
    v = env.book.view()
    # Conservative as before: position + BOTH sides' uncovered notional (100 of the NO
    # bid's 1,000 shares net against the YES holding): 40 + 400 + 900 x 0.50.
    assert v.unknown_party_cost == pytest.approx(890)
    assert v.abs_d_delta == pytest.approx(890)


def test_positions_counted_as_before(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40), position("200", -50, 30),
                             position("101", -200, 120), position("201", 300, 90)],
                            env.clock.now())
    v = env.book.view()
    # +40 (D YES) +30 (R NO) -120 (D NO) -90 (R YES) = -140
    assert v.d_delta == pytest.approx(-140)
    assert v.abs_d_delta == pytest.approx(140)
    assert v.d_pro_d == pytest.approx(-140) and v.d_pro_r == pytest.approx(-140)
    assert legacy_abs_d(env.book) == pytest.approx(140)


def test_uncovered_only_matches_legacy_formula(env: Env) -> None:
    """With no closing orders, the new rule equals the old one exactly."""
    env.book.load_positions([position("100", 1_000, 400), position("200", 1_000, 300)],
                            env.clock.now())
    for ex in ("101", "102", "201"):
        rest(env, bid(ex, Side.YES, 0.30, 900))
        rest(env, bid(ex, Side.NO, 0.30, 600))
    assert env.book.view().abs_d_delta == pytest.approx(legacy_abs_d(env.book))


# --------------------------------------------- property: sound and tight vs brute force


@pytest.mark.parametrize("seed", range(40))
def test_matches_brute_force(tmp_path: Path, seed: int) -> None:
    env = make_env(tmp_path)
    rng = random.Random(seed)
    exs = ["100", "101", "102", "200", "201", "103"]
    env.book.load_positions(
        [position(ex, rng.choice([-1, 1]) * rng.randint(100, 4_000),
                  rng.uniform(50, 1_500)) for ex in rng.sample(exs, 3)],
        env.clock.now())
    for ex in exs:
        for side in (Side.YES, Side.NO):
            for _ in range(rng.randint(0, 2)):
                rest(env, bid(ex, side, rng.choice([0.2, 0.35, 0.5, 0.65]),
                              rng.uniform(100, 2_000)))
    assert env.book.view().abs_d_delta == pytest.approx(brute_force_abs_d(env.book), abs=1e-6)


# ---------------------------------------------------------- live-like reproduction


def _live_like(env: Env, rng: random.Random) -> list[OrderIntent]:
    """60 races x (D market, R market) = 120 exchanges; catcher YES + NO bids ~10 pts
    through fair on each; ~90,000 total resting; existing positions on 30 exchanges,
    half of them carrying a catcher closing bid (as after earlier catcher fills)."""
    pairs = []
    for i in range(60):
        d_ex, r_ex = f"d{i}", f"r{i}"
        env.mapping.add(d_ex, Party.DEM)
        env.mapping.add(r_ex, Party.REP)
        pairs.append((d_ex, r_ex))
    exs = [x for p in pairs for x in p]
    held = rng.sample(exs, 30)
    env.book.load_positions(
        [position(ex, rng.choice([-1, 1]) * rng.randint(1_000, 6_000), rng.uniform(300, 2_000))
         for ex in held], env.clock.now())
    legs: list[OrderIntent] = []
    for ex in exs:
        fair = rng.uniform(0.2, 0.8)
        for side in (Side.YES, Side.NO):
            fs = fair if side is Side.YES else 1 - fair
            price = round(max(0.05, fs - 0.10), 2)
            legs.append(bid(ex, side, price, rng.uniform(100, 650)))
    for ex in held[:15]:  # a closing bid against each of these holdings
        q = env.book.position_qty(ex)
        legs.append(intent(ex, side=Side.NO if q > 0 else Side.YES, qty=int(abs(q)),
                           price=0.5, strategy="catcher", bot=KeyName.PROBES))
    return legs


def test_live_like_reproduction(env: Env) -> None:
    rng = random.Random(20261001)
    legs = _live_like(env, rng)
    for it in legs:
        rest(env, it, rr=env.book.is_risk_reducing(it))
    v = env.book.view()
    new = v.abs_d_delta
    old = legacy_abs_d(env.book)
    naive = naive_both_sides_abs_d(env.book)
    resting = sum(e.remaining * e.price for e in env.book.orders.values())
    print(f"\nlive-like: open notional {resting:,.0f}"
          f" pro-D {v.d_pro_d:,.0f} pro-R {v.d_pro_r:,.0f}"
          f" | |D| new {new:,.0f} old {old:,.0f} naive-both-sides {naive:,.0f}"
          f" | limit {LIMIT:,.0f}")
    # The current rule never sums one exchange's two legs: it is far below the
    # hypothesised "both sides" count, and new >= old (the fix only adds soundness).
    assert new < naive
    assert new >= old - 1e-6
    # Each scenario alone (about half the ~90k resting) is well over 25,000: the
    # MAX_D_DELTA rejections are real, not an artefact of double counting.
    assert min(abs(v.d_pro_d), abs(v.d_pro_r)) > LIMIT


def test_live_like_decisions(env: Env) -> None:
    """Sequential risk decisions over the live-like catcher legs: how many hit
    MAX_D_DELTA (both rules count the same here: no closing orders in this run)."""
    rng = random.Random(7)
    legs = _live_like(env, rng)[:240]  # quote legs only
    rng.shuffle(legs)
    for ex in {it.exchange_id for it in legs}:
        env.fv.set(ex, 0.5)
    rejected = approved = 0
    for it in legs:
        # Exposure-only check (FV/edge/rate limits are not the subject here).
        view = env.book.with_intent(it)
        if view.abs_d_delta > LIMIT + EPS:
            rejected += 1
            continue
        rest(env, it)
        approved += 1
    v = env.book.view()
    print(f"\nlive-like decisions: approved {approved}, MAX_D_DELTA {rejected} of {len(legs)};"
          f" final pro-D {v.d_pro_d:,.0f} pro-R {v.d_pro_r:,.0f}")
    assert rejected > 0
    assert v.abs_d_delta <= LIMIT + EPS


def test_expired_resting_orders_drop_out(env: Env) -> None:
    rest(env, intent("100", qty=10_000, price=0.50, strategy="catcher", bot=KeyName.PROBES,
                     expiration=env.clock.now() + timedelta(seconds=60)))
    assert env.book.view().d_pro_d == pytest.approx(5_000)
    env.clock.advance(120)
    assert env.book.view().abs_d_delta == pytest.approx(0)


# ------------------- closing orders claim the holding first (recycler vs catcher bid)


def _hold_and_catcher_bid(env: Env) -> None:
    """100 YES @ 0.40 on D market "100"; an EARLIER catcher NO bid (opening, 70 @ 0.40)."""
    env.book.load_positions([position("100", 100, 40)], env.clock.now())
    rest(env, bid("100", Side.NO, 0.40, 28))  # 70 shares, risk_reducing=False


def recycler_sell(qty: int, price: float = 0.50) -> OrderIntent:
    return intent("100", side=Side.YES, action=Action.SELL, qty=qty, price=price,
                  risk_reducing=True, strategy="recycler")


def test_recycler_sell_claims_holding_ahead_of_earlier_catcher_bid(env: Env) -> None:
    _hold_and_catcher_bid(env)
    it = recycler_sell(100)
    assert env.book.is_risk_reducing(it)  # before the fix: only 30 were "closable"
    assert env.book.with_intent(it, risk_reducing=True).intent_uncovered == pytest.approx(0)
    rest(env, it, rr=True)
    v = env.book.view()
    # The catcher bid is now UNcovered: capital at risk = 40 (holding) + 70 x 0.40.
    assert v.capital_at_risk == pytest.approx(68)
    # Pro-R scenario (every NO buy fills): the recycler closes the 100 YES, the catcher
    # bid then opens 70 NO @ 0.40 -> D = -28. Pro-D: the holding stays (+40).
    assert v.d_pro_r == pytest.approx(-28)
    assert v.d_pro_d == pytest.approx(40)
    assert v.abs_d_delta == pytest.approx(40)
    assert v.abs_d_delta == pytest.approx(rr_first_brute_force_abs_d(env.book))


def test_catcher_bid_after_closing_order_is_uncovered(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40)], env.clock.now())
    rest(env, recycler_sell(100), rr=True)
    later = bid("100", Side.NO, 0.40, 28)
    assert not env.book.is_risk_reducing(later)
    assert env.book.with_intent(later).intent_uncovered == pytest.approx(28)


def test_false_risk_reducing_claim_still_rejected(env: Env) -> None:
    _hold_and_catcher_bid(env)
    assert not env.book.is_risk_reducing(recycler_sell(101))  # more than we hold
    rest(env, recycler_sell(60), rr=True)
    # Holding 100 - 60 already claimed by another close = 40: 41 is a false claim even
    # though the catcher bid no longer counts against the holding.
    assert env.book.is_risk_reducing(recycler_sell(40))
    assert not env.book.is_risk_reducing(recycler_sell(41))


def test_false_risk_reducing_claim_rejected_by_manager(menv: Env) -> None:
    menv.book.load_positions([position("100", 100, 40)], menv.clock.now())
    rest(menv, bid("100", Side.NO, 0.40, 28))
    d = menv.manager.decide(
        intent("100", side=Side.YES, action=Action.SELL, qty=101, price=0.50,
               risk_reducing=True, strategy="mm", bot=KeyName.OPS), reserve=False)
    assert not d.approved and R.OTHER in d.reasons
    ok = menv.manager.decide(
        intent("100", side=Side.YES, action=Action.SELL, qty=100, price=0.50,
               risk_reducing=True, strategy="mm", bot=KeyName.OPS), reserve=False)
    assert ok.approved and ok.detail == "risk_reducing"


def test_opening_intent_still_netted_after_everything(env: Env) -> None:
    """A non-risk-reducing evaluation (opening order) still goes last."""
    env.book.load_positions([position("100", 100, 40)], env.clock.now())
    rest(env, recycler_sell(60), rr=True)
    later = bid("100", Side.NO, 0.40, 40)  # 100 shares, 40 left to net
    assert env.book.with_intent(later).intent_uncovered == pytest.approx(60 * 0.40)


def rr_first_brute_force_abs_d(book: ExposureBook) -> float:
    """``brute_force_abs_d`` with the documented netting order: risk-reducing entries
    first, then the rest, each in insertion order."""
    now = book._clock.now()
    exs = sorted(set(book.positions) | {e.exchange_id for e in book.orders.values()})
    ordered = sorted(book.orders.values(), key=lambda e: not e.risk_reducing)
    outcomes: list[list[float]] = []
    for ex in exs:
        s = sign_of(book, ex)
        assert s is not None
        st = book.positions.get(ex)
        qty, cost = (st.qty, st.cost) if st else (0.0, 0.0)
        opts = [d_of(s, qty, cost)]
        for side in (Side.YES, Side.NO):
            q, c = qty, cost
            for e in ordered:
                if e.exchange_id == ex and e.side is side and e.live_remaining(now) > EPS:
                    q, c, _, _ = apply_buy(q, c, side, e.live_remaining(now), e.price)
            opts.append(d_of(s, q, c))
        outcomes.append(opts)
    return max(abs(sum(combo)) for combo in itertools.product(*outcomes))


@pytest.mark.parametrize("seed", range(40))
def test_matches_brute_force_with_closing_orders_after_bids(tmp_path: Path, seed: int) -> None:
    """Random books where opening bids are placed FIRST and verified closing orders
    after them: |D| still equals the brute force (sound and tight), and every closing
    order is fully backed by holdings after the earlier closes."""
    env = make_env(tmp_path)
    rng = random.Random(1000 + seed)
    exs = ["100", "101", "102", "200", "201", "103"]
    env.book.load_positions(
        [position(ex, rng.choice([-1, 1]) * rng.randint(100, 4_000),
                  rng.uniform(50, 1_500)) for ex in rng.sample(exs, 4)],
        env.clock.now())
    for ex in exs:
        for side in (Side.YES, Side.NO):
            for _ in range(rng.randint(0, 2)):
                rest(env, bid(ex, side, rng.choice([0.2, 0.35, 0.5, 0.65]),
                              rng.uniform(100, 2_000)))
    for ex in list(env.book.positions):
        q = env.book.position_qty(ex)
        for _ in range(rng.randint(1, 3)):
            it = intent(ex, side=Side.YES if q > 0 else Side.NO, action=Action.SELL,
                        qty=rng.randint(1, int(abs(q))), price=rng.choice([0.3, 0.5, 0.7]),
                        risk_reducing=True, strategy="recycler")
            if env.book.is_risk_reducing(it):
                rest(env, it, rr=True)
    v = env.book.view()
    assert v.abs_d_delta == pytest.approx(rr_first_brute_force_abs_d(env.book), abs=1e-6)
    # Closing orders never over-claim: per exchange, their total <= the holding.
    now = env.clock.now()
    for ex, st in env.book.positions.items():
        claimed = sum(e.live_remaining(now) for e in env.book.orders.values()
                      if e.exchange_id == ex and e.risk_reducing)
        assert claimed <= abs(st.qty) + EPS
