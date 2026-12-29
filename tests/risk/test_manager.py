"""RiskManager: one test per limit (pass at the boundary, fail just over) and every
RejectReason path."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from sigcup.core.models import (
    Action,
    DecisionEvent,
    ExecMode,
    KeyName,
    MultiLegIntent,
    Office,
    OrderIntent,
    RejectReason,
    Side,
    Speed,
)
from sigcup.core.ratelimit import Kind
from sigcup.risk.limits import (
    DEFAULT_STRATEGIES,
    P1_TAG,
    RiskConfig,
    StrategyConfig,
    risk_config_from_settings,
    strategy_family,
)
from tests.risk.fakes import BASELINE_LIMITS, Env, intent, make_env, position

R = RejectReason

# Pin the original sniper sizing (production defaults may be raised by Nate).
STRATS = {
    **DEFAULT_STRATEGIES,
    # min_edge: the legacy 4 pt floor (live is 15 pts since Nate ~19:30 ET 10-01; these
    # tests use ~10 pt edges as a generic opening order).
    "sniper": DEFAULT_STRATEGIES["sniper"].model_copy(update={"budget": 35_000,
                                                            "exchange_cap": 3_000,
                                                            "min_edge": 0.04}),
    "mm": StrategyConfig(name="mm"),
}


@pytest.fixture
def env(tmp_path: Path) -> Env:
    e = make_env(tmp_path, strategies=STRATS, live_strategies=frozenset({"sniper", "probe", "mm"}))
    for ex in ("100", "101", "102", "103", "200", "201"):
        e.fv.set(ex, 0.5)
    return e


def reasons(env: Env, it: OrderIntent) -> list[RejectReason]:
    return env.manager.decide(it).reasons


# --------------------------------------------------------------------------- basics


def test_approve_generates_key_and_reserves(env: Env) -> None:
    d = env.manager.decide(intent())
    assert d.approved and d.idempotency_key is not None and d.mode is ExecMode.LIVE
    assert d.idempotency_key in env.book.orders
    assert d.exposure_after is not None and d.exposure_after.capital_at_risk == pytest.approx(4.0)
    assert d.exposure_after.strategy_spent["sniper"] == pytest.approx(4.0)


def test_decide_without_reserve(env: Env) -> None:
    d = env.manager.decide(intent(), reserve=False)
    assert d.approved and not env.book.orders


async def test_evaluate_logs_to_storage_and_bus(env: Env) -> None:
    sub = env.bus.subscribe(DecisionEvent)
    d = await env.manager.evaluate(intent(price=0.6))
    assert not d.approved
    ev = sub.get_nowait()
    assert isinstance(ev, DecisionEvent) and ev.decision == d
    assert any(r["kind"] == "decision" for r in env.storage.tables["events"])


async def test_decision_logging_survives_storage_failure(env: Env) -> None:
    async def boom(_e: object) -> None:
        raise RuntimeError("db down")

    env.storage.record_event = boom  # type: ignore[method-assign]
    d = await env.manager.evaluate(intent())
    assert d.approved


def test_collects_all_reasons(env: Env) -> None:
    env.state.set_killed("x", "test")
    env.mapping.add("100", verified=False)
    env.fv.set("100", 0.5, age_s=120, confidence=0.3)
    rs = reasons(env, intent(qty=5000))
    for r in (R.KILL_SWITCH, R.MAPPING_NOT_VERIFIED, R.FV_STALE, R.FV_LOW_CONFIDENCE,
              R.MAX_ORDER_COST):
        assert r in rs


# ---------------------------------------------------------------- 1. kill/pause/bot


def test_kill_switch_blocks_everything_including_risk_reducing(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40)], env.clock.now() - timedelta(hours=1))
    env.state.set_killed("manual", "test")
    assert R.KILL_SWITCH in reasons(env, intent())
    rr = intent(side=Side.NO, price=0.6, risk_reducing=True)
    assert R.KILL_SWITCH in reasons(env, rr)


def test_pause_blocks_new_risk_but_not_risk_reducing(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40)], env.clock.now() - timedelta(hours=1))
    env.state.set_paused("hourly", "test")
    assert reasons(env, intent()) == [R.LOSS_STOP_PAUSED]
    env.fv.values.clear()  # risk-reducing also skips FV checks
    d = env.manager.decide(intent(side=Side.NO, price=0.6, risk_reducing=True))
    assert d.approved and d.detail == "risk_reducing"


def test_bot_disabled_by_config_and_at_runtime(tmp_path: Path) -> None:
    e = make_env(tmp_path, enabled_bots=frozenset({KeyName.PROBES}))
    e.fv.set("100", 0.5)
    assert R.BOT_DISABLED in reasons(e, intent())
    e2 = make_env(tmp_path / "b")
    e2.fv.set("100", 0.5)
    e2.state.disable_bot("sniper", "test", "test")
    assert R.BOT_DISABLED in reasons(e2, intent())


def test_strategy_not_configured_or_disabled_or_wrong_class(env: Env) -> None:
    assert R.STRATEGY_DISABLED in reasons(env, intent(strategy="leadlag"))
    env.state.disable_strategy("sniper", "test", "test")
    assert R.STRATEGY_DISABLED in reasons(env, intent())


def test_strategy_market_class(tmp_path: Path) -> None:
    strats = {"sniper": StrategyConfig(name="sniper", market_classes=frozenset({Office.HOUSE}))}
    e = make_env(tmp_path, strategies=strats)
    e.fv.set("100", 0.5)
    assert R.STRATEGY_DISABLED in reasons(e, intent())
    e.mapping.add("100", office=Office.HOUSE)
    assert e.manager.decide(intent()).approved


# ------------------------------------------------------------------- 2. mapping / FV


def test_mapping_not_verified_and_unmapped(env: Env) -> None:
    env.mapping.add("100", verified=False)
    assert R.MAPPING_NOT_VERIFIED in reasons(env, intent())
    env.fv.set("999", 0.5)
    assert R.MAPPING_NOT_VERIFIED in reasons(env, intent("999"))


def test_fv_missing(env: Env) -> None:
    env.fv.values.pop("100")
    assert reasons(env, intent()) == [R.FV_MISSING]


@pytest.mark.parametrize(("age", "ok"), [(60.0, True), (60.01, False)])
def test_fv_stale_fast_boundary(env: Env, age: float, ok: bool) -> None:
    env.fv.set("100", 0.5, age_s=age)
    assert env.manager.decide(intent()).approved is ok


@pytest.mark.parametrize(("age", "ok"), [(600.0, True), (600.01, False)])
def test_fv_stale_slow_boundary(env: Env, age: float, ok: bool) -> None:
    env.fv.set("100", 0.5, age_s=age)
    it = intent(strategy="mm", bot=KeyName.OPS, speed=Speed.SLOW)
    assert env.manager.decide(it).approved is ok


def test_strategy_speed_overrides_slow_label(env: Env) -> None:
    env.fv.set("100", 0.5, age_s=120)
    assert R.FV_STALE in reasons(env, intent(speed=Speed.SLOW))  # sniper is FAST


@pytest.mark.parametrize(("conf", "ok"), [(0.5, True), (0.4999, False)])
def test_fv_confidence_boundary(env: Env, conf: float, ok: bool) -> None:
    env.fv.set("100", 0.5, confidence=conf)
    assert env.manager.decide(intent()).approved is ok


# ----------------------------------------------------------------- 3. price / edge


def test_off_tick_defensive(env: Env) -> None:
    bad = OrderIntent.model_construct(**{**intent().model_dump(), "price": 0.4033})
    assert R.OFF_TICK in reasons(env, bad)


def test_wrong_side_of_fv(env: Env) -> None:
    env.fv.set("100", 0.39)
    assert reasons(env, intent()) == [R.WRONG_SIDE_OF_FV]


def test_edge_exactly_zero_allowed_when_min_edge_zero(env: Env) -> None:
    env.fv.set("100", 0.40)
    assert env.manager.decide(intent(strategy="mm", bot=KeyName.OPS)).approved


def test_edge_float_rounding_passes_tier(env: Env) -> None:
    env.fv.set("100", 0.645)
    assert env.manager.decide(intent(price=0.605)).approved  # 0.645-0.605 == 0.04 tier


def test_buy_at_fv_float_rounding_allowed(env: Env) -> None:
    env.fv.set("100", 0.1 + 0.2)  # 0.30000000000000004
    assert env.manager.decide(intent(strategy="mm", bot=KeyName.OPS, price=0.3)).approved
    env.fv.set("100", 0.3 - 1e-12)
    assert env.manager.decide(intent(strategy="mm", bot=KeyName.OPS, price=0.3)).approved


def test_edge_below_strategy_min(env: Env) -> None:
    env.fv.set("100", 0.435)
    assert reasons(env, intent()) == [R.EDGE_BELOW_MIN]  # 0.035 < sniper 0.04


def test_intent_min_edge_can_only_tighten(env: Env) -> None:
    assert reasons(env, intent(min_edge=0.12)) == [R.EDGE_BELOW_MIN]
    assert env.manager.decide(intent(min_edge=0.0)).approved  # floor 0.04 still applies


def test_edge_no_side_and_sell(env: Env) -> None:
    env.fv.set("100", 0.40)  # NO fair = 0.60
    assert env.manager.decide(intent(side=Side.NO, price=0.55)).approved
    assert reasons(env, intent(side=Side.NO, price=0.58)) == [R.EDGE_BELOW_MIN]
    # sell yes @0.65 == buy no @0.35 -> edge 0.25
    assert env.manager.decide(intent(action=Action.SELL, price=0.65)).approved
    assert reasons(env, intent(action=Action.SELL, price=0.35)) == [R.WRONG_SIDE_OF_FV]


# ------------------------------------------------------------- 4. exposure limits


@pytest.mark.parametrize(("qty", "ok"), [(3750, True), (3751, False)])
def test_max_order_cost_boundary(env: Env, qty: int, ok: bool) -> None:
    d = env.manager.decide(intent(qty=qty))  # 0.40 x 3750 = 1500
    assert d.approved is ok
    if not ok:
        assert d.reasons == [R.MAX_ORDER_COST]


def test_max_order_cost_uses_no_price(env: Env) -> None:
    env.fv.set("100", 0.1)
    # buy NO @0.80 x 1875 = 1500 (YES price would be 0.20)
    assert env.manager.decide(intent(side=Side.NO, price=0.80, qty=1875, strategy="mm",
                                     bot=KeyName.OPS)).approved
    assert R.MAX_ORDER_COST in reasons(env, intent(side=Side.NO, price=0.80, qty=1876,
                                                   strategy="mm", bot=KeyName.OPS))


@pytest.mark.parametrize(("qty", "ok"), [(3500, True), (3501, False)])
def test_max_exchange_position_boundary(env: Env, qty: int, ok: bool) -> None:
    env.book.load_positions([position("100", 9000, 3600), position("200", 9000, 3600)],
                            env.clock.now() - timedelta(hours=1))
    d = env.manager.decide(intent(qty=qty, strategy="mm", bot=KeyName.OPS))
    assert d.approved is ok
    if not ok:
        assert d.reasons == [R.MAX_EXCHANGE_POSITION]


def test_exchange_position_counts_open_orders_worst_case(env: Env) -> None:
    env.book.load_positions([position("100", 9000, 3600), position("200", 9000, 3600)],
                            env.clock.now() - timedelta(hours=1))
    assert env.manager.decide(intent(qty=2000, strategy="mm", bot=KeyName.OPS)).approved
    assert R.MAX_EXCHANGE_POSITION in reasons(env, intent(qty=1501, strategy="mm",
                                                          bot=KeyName.OPS))


@pytest.mark.parametrize(("qty", "ok"), [(3500, True), (3501, False)])
def test_max_capital_at_risk_boundary(env: Env, qty: int, ok: bool) -> None:
    # D +29,300 (D YES) and -29,300 (R YES) -> D-delta 0, capital 58,600
    env.book.load_positions([position("101", 50_000, 29_300), position("200", 50_000, 29_300)],
                            env.clock.now() - timedelta(hours=1))
    d = env.manager.decide(intent(qty=qty, strategy="mm", bot=KeyName.OPS))
    assert d.approved is ok
    if not ok:
        assert d.reasons == [R.MAX_CAPITAL_AT_RISK]


@pytest.mark.parametrize(("qty", "ok"), [(3500, True), (3501, False)])
def test_max_d_delta_boundary(env: Env, qty: int, ok: bool) -> None:
    env.book.load_positions([position("101", 50_000, 23_600)], env.clock.now() - timedelta(hours=1))
    d = env.manager.decide(intent(qty=qty, strategy="mm", bot=KeyName.OPS))
    assert d.approved is ok
    if not ok:
        assert d.reasons == [R.MAX_D_DELTA]


def test_d_delta_no_on_republican_counts_positive(env: Env) -> None:
    env.book.load_positions([position("101", 50_000, 23_600)], env.clock.now() - timedelta(hours=1))
    # NO on an R market is +1 (pro-D): 0.40 x 3501 = 1400.4 -> over
    assert R.MAX_D_DELTA in reasons(env, intent("200", side=Side.NO, qty=3501, strategy="mm",
                                                bot=KeyName.OPS))
    # YES on an R market is -1: reduces D-delta, allowed
    assert env.manager.decide(intent("200", qty=3501, strategy="mm", bot=KeyName.OPS)).approved


def test_party_unknown(env: Env) -> None:
    env.mapping.add("300", party=None)
    env.fv.set("300", 0.5)
    assert reasons(env, intent("300")) == [R.PARTY_UNKNOWN]


@pytest.mark.parametrize(("qty", "ok"), [(1000, True), (1001, False)])
def test_sniper_total_budget_boundary(env: Env, qty: int, ok: bool) -> None:
    env.ledger.add_spend("sniper", "150", 34_600)
    d = env.manager.decide(intent(qty=qty))
    assert d.approved is ok
    if not ok:
        assert d.reasons == [R.STRATEGY_BUDGET]


@pytest.mark.parametrize(("qty", "ok"), [(1000, True), (1001, False)])
def test_sniper_exchange_cap_boundary(env: Env, qty: int, ok: bool) -> None:
    env.ledger.add_spend("sniper", "100", 2_600)
    d = env.manager.decide(intent(qty=qty))
    assert d.approved is ok
    if not ok:
        assert d.reasons == [R.STRATEGY_EXCHANGE_CAP]


@pytest.mark.parametrize(("qty", "ok"), [(100, True), (101, False)])
def test_probe_budget_boundary(env: Env, qty: int, ok: bool) -> None:
    env.ledger.add_spend("probe", "101", 260)
    d = env.manager.decide(intent(qty=qty, strategy="probe:P4", bot=KeyName.PROBES))
    assert d.approved is ok
    if not ok:
        assert d.reasons == [R.STRATEGY_BUDGET]


def test_reservations_prevent_joint_breach(env: Env) -> None:
    assert env.manager.decide(intent(qty=3750)).approved  # 1500
    assert env.manager.decide(intent(qty=3750)).approved  # 3000 = cap
    assert reasons(env, intent(qty=1)) == [R.STRATEGY_EXCHANGE_CAP]


def test_risk_reducing_allowed_while_over_limit(env: Env) -> None:
    env.book.load_positions([position("101", 60_000, 30_000)], env.clock.now() - timedelta(hours=1))
    assert R.MAX_D_DELTA in reasons(env, intent())
    env.fv.values.clear()
    d = env.manager.decide(intent("101", side=Side.NO, price=0.5, qty=1000, risk_reducing=True))
    assert d.approved


def test_false_risk_reducing_claim_rejected(env: Env) -> None:
    rs = reasons(env, intent(risk_reducing=True))
    assert R.OTHER in rs


def test_risk_reducing_does_not_spend_budget(env: Env) -> None:
    env.ledger.add_spend("sniper", "100", 3_000)
    env.book.load_positions([position("100", 100, 40)], env.clock.now() - timedelta(hours=1))
    # at fair value: closing orders need no edge but may not cross a fresh FV
    d = env.manager.decide(intent(side=Side.NO, price=0.5, qty=100, risk_reducing=True))
    assert d.approved


# ---------------------------------------------------------- D2 P1 exception


def p1(env: Env, **kw: object) -> OrderIntent:
    base: dict[str, object] = dict(qty=10, price=0.005, strategy="probe:P1", bot=KeyName.PROBES,
                                   exception_tag=P1_TAG,
                                   expiration=env.clock.now() + timedelta(seconds=60))
    base.update(kw)
    return intent(**base)  # type: ignore[arg-type]


def test_p1_exception_passes_with_separate_allowance(env: Env) -> None:
    env.ledger.add_spend("probe", "101", 300)  # probe budget exhausted
    d = env.manager.decide(p1(env))
    assert d.approved
    assert R.STRATEGY_BUDGET in reasons(env, intent(qty=1, strategy="probe:P4", bot=KeyName.PROBES))


@pytest.mark.parametrize(("qty", "ok"), [(120_000, True), (120_001, False)])
def test_p1_notional_boundary(env: Env, qty: int, ok: bool) -> None:
    d = env.manager.decide(p1(env, qty=qty))  # 0.005 x 120,000 = 600
    assert d.approved is ok
    if not ok:
        assert d.reasons == [R.STRATEGY_BUDGET]


@pytest.mark.parametrize("kw", [
    {"expiration": None},
    {"side": Side.NO},
    {"price": 0.01},
    {"strategy": "sniper", "bot": KeyName.SNIPER},
    {"exception_tag": "SOMETHING_ELSE"},
])
def test_p1_rule_violations(env: Env, kw: dict[str, object]) -> None:
    env.fv.set("100", 0.5)
    assert R.OTHER in reasons(env, p1(env, **kw))


@pytest.mark.parametrize(("secs", "ok"), [(60, True), (60.5, False), (0, False)])
def test_p1_expiration_boundary(env: Env, secs: float, ok: bool) -> None:
    it = p1(env, expiration=env.clock.now() + timedelta(seconds=secs))
    assert env.manager.decide(it).approved is ok


# ---------------------------------------------------------------- 5. rate limit


def test_rate_limit_checked_not_consumed(env: Env) -> None:
    bucket = env.limiters["sniper"].buckets[Kind.WRITE]
    before = bucket.available
    assert env.manager.decide(intent()).approved
    assert bucket.available == before
    while bucket.try_acquire():
        pass
    assert reasons(env, intent()) == [R.RATE_LIMIT]


def test_rate_limit_missing_limiter(env: Env) -> None:
    env.manager._limiters.pop("sniper")
    assert reasons(env, intent()) == [R.RATE_LIMIT]


def test_paper_mode_ignores_rate_limit(tmp_path: Path) -> None:
    e = make_env(tmp_path, mode=ExecMode.PAPER)
    e.fv.set("100", 0.5)
    while e.limiters["sniper"].buckets[Kind.WRITE].try_acquire():
        pass
    d = e.manager.decide(intent())
    assert d.approved and d.mode is ExecMode.PAPER


# ------------------------------------------------------------------ modes/config


def test_mode_master_switch_and_live_set() -> None:
    cfg = RiskConfig(global_mode=ExecMode.PAPER)
    assert cfg.mode_for("sniper") is ExecMode.PAPER
    cfg = RiskConfig(global_mode=ExecMode.LIVE)
    assert cfg.mode_for("sniper") is ExecMode.LIVE
    assert cfg.mode_for("probe:P1") is ExecMode.LIVE
    assert cfg.mode_for("mm") is ExecMode.PAPER
    assert strategy_family(" Probe:P3 ") == "probe"


def test_config_from_settings() -> None:
    from sigcup.core.config import Settings

    s = Settings(_env_file=None, exec_mode=ExecMode.LIVE)  # type: ignore[call-arg]
    cfg = risk_config_from_settings(s, live_strategies=frozenset({"sniper"}))
    assert cfg.global_mode is ExecMode.LIVE and cfg.mode_for("probe") is ExecMode.PAPER


def test_custom_limits_respected(tmp_path: Path) -> None:
    e = make_env(tmp_path, limits=BASELINE_LIMITS.model_copy(update={"max_order_cost": 10}))
    e.fv.set("100", 0.5)
    assert e.manager.decide(intent(qty=25)).approved
    assert R.MAX_ORDER_COST in reasons(e, intent(qty=26))


# ------------------------------------------------------------------ multi-leg group


def test_group_all_pass(env: Env) -> None:
    ds = env.manager.decide_group([intent("100"), intent("101")])
    assert all(d.approved for d in ds) and len(env.book.orders) == 2


def test_group_combined_exposure_rejects_all(env: Env) -> None:
    env.book.load_positions([position("102", 50_000, 22_500)], env.clock.now() - timedelta(hours=1))
    legs = [intent("100", qty=3500, strategy="mm", bot=KeyName.OPS),
            intent("101", qty=3500, strategy="mm", bot=KeyName.OPS)]
    ds = env.manager.decide_group(legs)
    assert not any(d.approved for d in ds)
    assert ds[0].reasons == [R.OTHER] and R.MAX_D_DELTA in ds[1].reasons
    assert not env.book.orders  # reservations released


def test_group_structure_rules(env: Env) -> None:
    ds = env.manager.decide_group([intent("100"), intent("101", bot=KeyName.OPS)])
    assert not any(d.approved for d in ds)
    ds = env.manager.decide_group([intent("100"), intent("100")])
    assert all(R.OTHER in d.reasons for d in ds)
    env.fv.values.pop("101")
    ds = env.manager.decide_group([intent("100"), intent("100", qty=1), intent("101")])
    assert R.FV_MISSING in ds[2].reasons and R.OTHER in ds[2].reasons
    assert not env.book.orders


def test_multileg_model_limits() -> None:
    with pytest.raises(ValueError):
        MultiLegIntent(legs=[])


# ------------------------------------------------- exact strategy name before family


def test_strategy_lookup_exact_name_before_family() -> None:
    fade = StrategyConfig(name="sniper:fade", min_edge=0.20, exchange_cap=15_000)
    sniper = DEFAULT_STRATEGIES["sniper"].model_copy(update={"exchange_cap": 5_000})
    cfg = RiskConfig(strategies={**DEFAULT_STRATEGIES, "sniper": sniper, "sniper:fade": fade})
    assert cfg.strategy("sniper:fade") is fade
    assert cfg.strategy("Sniper:Fade") is fade
    assert cfg.strategy("sniper") is sniper
    assert cfg.strategy("sniper:other") is sniper  # no exact entry -> family
    assert cfg.strategy("catcher:deep") is DEFAULT_STRATEGIES["catcher"]


def test_fade_and_sniper_get_different_exchange_caps(tmp_path: Path) -> None:
    """sniper capped at 3,000 per exchange; sniper:fade at 6,000 on the same "sniper"
    spend bucket (sniper back to its own cap, fade keeps the larger one)."""
    fade = StrategyConfig(name="sniper:fade", min_edge=0.0, speed=Speed.FAST,
                          budget=35_000, exchange_cap=6_000)
    e = make_env(tmp_path, strategies={**STRATS, "sniper:fade": fade},
                 live_strategies=frozenset({"sniper"}))
    e.fv.set("100", 0.5)
    d = e.manager.decide(intent("100", qty=10_000, price=0.40), reserve=False)  # 4,000
    assert R.STRATEGY_EXCHANGE_CAP in d.reasons
    d = e.manager.decide(intent("100", qty=10_000, price=0.40, strategy="sniper:fade"),
                         reserve=False)
    assert R.STRATEGY_EXCHANGE_CAP not in d.reasons, d.detail
    assert e.manager.bucket_for(intent("100", strategy="sniper:fade")) == "sniper"
