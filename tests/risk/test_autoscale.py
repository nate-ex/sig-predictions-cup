"""Auto-scaler: rules, clamps, never-scaled limits, kill/pause reset, live application."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.bots.catcher import CatcherConfig, size_for
from sigcup.core.config import RiskLimits
from sigcup.core.models import (
    AlertEvent,
    Fill,
    KillEvent,
    PauseEvent,
    RejectReason,
    Side,
)
from sigcup.risk.autoscale import (
    BANKROLL_FIXED_FIELDS,
    HARD_MAX_CEILING,
    SCALED_LIMIT_FIELDS,
    AutoscaleConfig,
    AutoScaler,
    Metrics,
    StrategyStats,
    decide,
    load_autoscale_config,
    scale_catcher_config,
    scale_risk_config,
)
from tests.risk.fakes import Env, intent, make_env

R = RejectReason


# --------------------------------------------------------------------------- fakes


@dataclass
class _TC:  # catcher TrackedCatch shape
    fill: Fill
    side: Side
    ref_fv: float


@dataclass
class _TF:  # sniper TrackedFill shape
    fill: Fill
    fair_value: float | None


@dataclass
class _Marks:
    fills: list[Any] = field(default_factory=list)


class FakeCatcher:
    def __init__(self, cfg: CatcherConfig) -> None:
        self.cfg = cfg
        self.markouts = _Marks()

    def set_config(self, cfg: CatcherConfig) -> None:
        self.cfg = cfg


class FakeSniper:
    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits
        self.markouts = _Marks()

    def set_limits(self, limits: RiskLimits) -> None:
        self.limits = limits


def _fill(ex: str, at: datetime, n: int, side: Side = Side.YES) -> Fill:
    return Fill(fill_id=f"f{ex}-{n}-{at.timestamp()}", order_id=f"o{n}", exchange_id=ex,
                market_id=f"m{ex}", side=side, price=0.40, quantity=10, executed_at=at)


@dataclass
class Rig:
    env: Env
    scaler: AutoScaler
    catcher: FakeCatcher
    sniper: FakeSniper
    pnl: list[float]
    alerts: Any


def rig(tmp_path: Path, *, ceiling: float = 2.0, **cfg_kw: Any) -> Rig:
    env = make_env(tmp_path)
    env.fv.set("100", 0.5)
    catcher = FakeCatcher(CatcherConfig(capital_limit=env.config.limits.max_capital_at_risk))
    sniper = FakeSniper(env.config.limits)
    pnl = [0.0]
    alerts = env.bus.subscribe(AlertEvent)
    cfg = AutoscaleConfig(ceiling_multiplier=ceiling, audit_dir=tmp_path / "reports",
                          **cfg_kw)
    scaler = AutoScaler(cfg=cfg, manager=env.manager, state=env.state, clock=env.clock,
                        fair_values=env.fv, pnl_total=lambda: pnl[0], catcher=catcher,
                        sniper=sniper, bus=env.bus)
    return Rig(env, scaler, catcher, sniper, pnl, alerts)


def good_hour(r: Rig, *, fills: int = 24, fv_move: float = 0.03, pnl: float = 2_000.0) -> None:
    """Simulate an hour: ``fills`` catcher fills, FV moves ``fv_move`` in our favour,
    P&L rises by ``pnl``. Samples every 60 s like the live loop would (every 15 s)."""
    clock = r.env.clock
    start_pnl = r.pnl[0]
    start = clock.now()
    for i in range(fills):
        r.catcher.markouts.fills.append(_TC(_fill("100", start + timedelta(seconds=i), i),
                                            Side.YES, 0.5))
    for step in range(61):
        clock.set(start + timedelta(seconds=60 * step))
        if step == 1:  # before any 5-min markout is due
            r.env.fv.set("100", 0.5 + fv_move)
        else:
            r.env.fv.set("100", r.env.fv.values["100"].p)  # keep it fresh
        r.pnl[0] = start_pnl + pnl * step / 60
        r.scaler.sample(clock.now())


def metrics(fills: int, markout: float | None, pnl: float | None,
            cov: float = 3_600.0, **per: float | None) -> Metrics:
    stats = {"catcher": StrategyStats("catcher", fills, fills, markout)}
    for name, mk in per.items():
        stats[name] = StrategyStats(name, 0, 1 if mk is not None else 0, mk)
    return Metrics(stats, markout, pnl, cov)


# --------------------------------------------------------------------------- rules

CFG = AutoscaleConfig(ceiling_multiplier=2.0, audit_dir=None)


def test_rule_up() -> None:
    assert decide(metrics(20, 0.001, 1.0), CFG)[0] == 1.25


@pytest.mark.parametrize("m", [
    metrics(19, 0.03, 5_000),  # not enough fills
    metrics(40, 0.0, 5_000),  # markout not > 0
    metrics(40, 0.03, 0.0),  # P&L not > 0
    metrics(40, 0.03, None),  # no P&L data
    metrics(40, 0.03, 5_000, cov=600),  # only 10 min of P&L history (fresh restart)
    metrics(40, -0.005, -500),  # mildly negative: hold, not down
])
def test_rule_hold(m: Metrics) -> None:
    assert decide(m, CFG)[0] == 1.0


def test_rule_down_on_markout_of_any_strategy() -> None:
    f, why = decide(metrics(40, 0.03, 5_000, sniper=-0.02), CFG)
    assert f == 0.5 and "sniper" in why


def test_rule_down_on_pnl() -> None:
    f, why = decide(metrics(40, 0.03, -1_001), CFG)
    assert f == 0.5 and "P&L" in why


def test_rule_down_beats_up() -> None:
    assert decide(metrics(100, 0.05, -2_000), CFG)[0] == 0.5


# --------------------------------------------------------------------------- clamps


def test_default_ceiling_is_one_and_never_scales_above_baseline(tmp_path: Path) -> None:
    assert AutoscaleConfig().ceiling_multiplier == 1.0
    r = rig(tmp_path, ceiling=1.0)
    base = r.env.manager.config
    good_hour(r)
    m = r.scaler.metrics(r.env.clock.now())
    assert decide(m, r.scaler.cfg)[0] == 1.25  # rules say UP ...
    assert r.scaler.evaluate() == 1.0  # ... but the ceiling forbids it
    assert r.env.manager.config is base and not r.scaler.changes
    assert r.alerts.get_nowait() is None
    assert not (tmp_path / "reports").exists()


def test_scale_up_steps_and_ceiling_clamp(tmp_path: Path) -> None:
    r = rig(tmp_path, ceiling=2.0)
    seen = []
    for _ in range(5):
        good_hour(r)
        seen.append(r.scaler.evaluate())
    assert seen == pytest.approx([1.25, 1.5625, 1.953125, 2.0, 2.0])
    lim = r.env.manager.config.limits
    assert lim.max_order_cost == pytest.approx(1_500 * 2.0)
    assert lim.max_capital_at_risk == pytest.approx(60_000 * 2.0)
    assert len(r.scaler.changes) == 4  # the 5th was clamped: no change, no alert


def test_scale_down_and_floor(tmp_path: Path) -> None:
    r = rig(tmp_path, ceiling=2.0)
    for _ in range(4):
        good_hour(r)
        r.scaler.evaluate()
    assert r.scaler.multiplier == 2.0
    good_hour(r, pnl=-1_500)
    assert r.scaler.evaluate() == 1.0
    good_hour(r, pnl=-1_500)
    assert r.scaler.evaluate() == 1.0  # floor: never below baseline
    assert r.env.manager.config.limits.max_order_cost == pytest.approx(1_500)


def test_ceiling_validation() -> None:
    with pytest.raises(ValueError):
        AutoscaleConfig(ceiling_multiplier=HARD_MAX_CEILING + 0.5)
    with pytest.raises(ValueError):
        AutoscaleConfig(ceiling_multiplier=0.9)


def test_env_and_cli_ceiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SIGCUP_AUTOSCALE_CEILING", raising=False)
    monkeypatch.delenv("SIGCUP_AUTOSCALE_ENABLED", raising=False)
    env = tmp_path / ".env"
    assert load_autoscale_config(env_file=None).ceiling_multiplier == 1.0
    env.write_text("SIGCUP_AUTOSCALE_CEILING=2.0\n")
    assert load_autoscale_config(env_file=env).ceiling_multiplier == 2.0
    assert load_autoscale_config(env_file=env, cli_ceiling=1.5).ceiling_multiplier == 1.5
    assert not load_autoscale_config(env_file=env, cli_disabled=True).enabled
    env.write_text("SIGCUP_AUTOSCALE_CEILING=5\n")
    with pytest.raises(ValueError):
        load_autoscale_config(env_file=env)


# --------------------------------------------------------------------------- what scales


def test_never_scaled_fields(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    base = env.config
    scaled = scale_risk_config(base, 2.0)
    fixed = BANKROLL_FIXED_FIELDS if base.limits.bankroll_mode else frozenset()
    for name, value in base.limits.model_dump().items():
        if name in SCALED_LIMIT_FIELDS and name not in fixed:
            assert getattr(scaled.limits, name) == pytest.approx(value * 2.0)
        else:
            assert getattr(scaled.limits, name) == value, name
    assert scaled.limits.hourly_loss_stop == base.limits.hourly_loss_stop
    assert scaled.limits.daily_loss_stop == base.limits.daily_loss_stop
    assert scaled.limits.max_abs_d_delta == base.limits.max_abs_d_delta
    for name, strat in base.strategies.items():
        new = scaled.strategies[name]
        assert new.min_edge == strat.min_edge and new.speed == strat.speed
        if name in ("sniper", "sniper:sweep", "catcher"):
            assert new.budget == pytest.approx((strat.budget or 0) * 2.0)
        else:
            assert new == strat  # probe budget etc. unchanged
    assert scaled.global_mode == base.global_mode
    assert scaled.live_strategies == base.live_strategies


def test_catcher_config_scaling() -> None:
    base = CatcherConfig()
    lim = scale_risk_config(make_rc(), 1.5).limits
    new = scale_catcher_config(base, 1.5, lim)
    assert new.per_order_notional == pytest.approx(3_000)
    assert new.resting_budget == pytest.approx(135_000)
    assert new.strategy_budget == pytest.approx(135_000)
    assert new.exchange_cap == pytest.approx(7_500)
    assert new.exchange_cap <= lim.max_exchange_position_cost
    assert new.capital_limit == pytest.approx(lim.max_capital_at_risk)
    # never scaled
    assert (new.offset, new.min_confidence, new.max_shares, new.capital_reserve,
            new.markout_stop_below) == (base.offset, base.min_confidence, base.max_shares,
                                        base.capital_reserve, base.markout_stop_below)


def make_rc() -> Any:
    from sigcup.risk.limits import RiskConfig

    return RiskConfig()


def test_real_catcher_set_config_changes_new_sizes() -> None:
    from tests.bots.test_catcher import make_env as catcher_env

    e = catcher_env(CatcherConfig())
    base = e.cat.cfg
    before = size_for(0.40, 1.0, e.cat.cfg)
    e.cat.set_config(scale_catcher_config(base, 1.25, scale_risk_config(make_rc(), 1.25).limits))
    assert e.cat.planner.cfg is e.cat.cfg
    assert size_for(0.40, 1.0, e.cat.cfg) == pytest.approx(before * 1.25, abs=1)
    with pytest.raises(ValueError):
        from sigcup.core.models import KeyName

        e.cat.set_config(base.model_copy(update={"key": KeyName.SNIPER}))


def test_real_sniper_set_limits() -> None:
    from sigcup.bots.sniper import OpeningSniper, SniperConfig
    from sigcup.core.bus import EventBus
    from tests.bots.test_sniper import (
        T_PRE,
        FakeBooks,
        FakeFV,
        FakeGateway,
        FakeMappings,
        ScriptedClock,
    )

    clock = ScriptedClock(T_PRE)
    s = OpeningSniper(gateway=FakeGateway(clock), fair_values=FakeFV(clock),
                      mappings=FakeMappings(), books=FakeBooks(clock), clock=clock,
                      config=SniperConfig(), bus=EventBus(), report_path=None)
    new = s.limits.model_copy(update={"sniper_budget": 1.0})
    s.set_limits(new)
    assert s.limits is new and s.engine.limits is new


# --------------------------------------------------------------------------- live application


def test_live_application_affects_new_intents(tmp_path: Path) -> None:
    r = rig(tmp_path, ceiling=2.0)
    big = intent(qty=4_000, price=0.40)  # cost 1,600 > baseline max order 1,500
    d = r.env.manager.decide(big, reserve=False)
    assert R.MAX_ORDER_COST in d.reasons
    good_hour(r)
    assert r.scaler.evaluate() == 1.25  # max order 1,875
    assert r.env.manager.decide(intent(qty=4_000, price=0.40), reserve=False).approved
    assert r.sniper.limits.sniper_budget == pytest.approx(35_000 * 1.25)
    assert r.catcher.cfg.per_order_notional == pytest.approx(2_000 * 1.25)
    good_hour(r, pnl=-2_000)
    assert r.scaler.evaluate() == 1.0
    d = r.env.manager.decide(intent(qty=4_000, price=0.40), reserve=False)
    assert R.MAX_ORDER_COST in d.reasons
    assert r.sniper.limits == r.env.config.limits
    assert r.catcher.cfg.per_order_notional == pytest.approx(2_000)


def test_change_alert_and_audit_file(tmp_path: Path) -> None:
    r = rig(tmp_path, ceiling=2.0)
    good_hour(r)
    r.scaler.evaluate()
    ev = r.alerts.get_nowait()
    assert isinstance(ev, AlertEvent)
    assert "Auto-scaler: catcher/sniper size x1.25 -> now 1.25x baseline (ceiling 2.0x)" \
        in ev.title
    assert "24 fills" in ev.body and "markout +3.0c" in ev.body and "P&L +2,000" in ev.body
    logs = list((tmp_path / "reports").glob("autoscale-log-*.md"))
    assert len(logs) == 1
    text = logs[0].read_text()
    assert "1.0x -> 1.25x" in text and "capital at risk 75,000" in text


# --------------------------------------------------------------------------- kill / pause


def test_reset_on_kill_event(tmp_path: Path) -> None:
    r = rig(tmp_path, ceiling=2.0)
    good_hour(r)
    r.scaler.evaluate()
    assert r.scaler.multiplier == 1.25
    r.env.bus.publish_nowait(KillEvent(active=True, reason="test", actor="manual:cli"))
    r.scaler.poll()
    assert r.scaler.multiplier == 1.0
    assert r.env.manager.config.limits == r.env.config.limits


def test_reset_on_pause_event(tmp_path: Path) -> None:
    r = rig(tmp_path, ceiling=2.0)
    good_hour(r)
    r.scaler.evaluate()
    r.env.bus.publish_nowait(PauseEvent(active=True, scope="all", reason="hourly"))
    r.scaler.poll()
    assert r.scaler.multiplier == 1.0
    r.scaler.poll()  # the overdue evaluation must not scale straight back up
    assert r.scaler.multiplier == 1.0 and len(r.scaler.changes) == 2


def test_state_file_kill_resets_and_blocks_scaling(tmp_path: Path) -> None:
    r = rig(tmp_path, ceiling=2.0)
    good_hour(r)
    r.scaler.evaluate()
    r.env.state.set_killed("manual", "test")  # e.g. `sigcup kill` from another process
    good_hour(r)
    assert r.scaler.evaluate() == 1.0
    assert "blocked" in r.scaler.last_decision


def test_poll_resets_from_state_without_event(tmp_path: Path) -> None:
    r = rig(tmp_path, ceiling=2.0)
    good_hour(r)
    r.scaler.evaluate()
    r.env.state.set_paused("hourly", "test")
    r.env.clock.advance(r.scaler.cfg.sample_s + 1)
    r.scaler.poll()
    assert r.scaler.multiplier == 1.0


def test_sniper_fv_markout_measured(tmp_path: Path) -> None:
    r = rig(tmp_path, ceiling=2.0)
    t0 = r.env.clock.now()
    r.sniper.markouts.fills.append(_TF(_fill("100", t0, 1, Side.NO), 0.5))
    r.scaler.sample(t0)
    r.env.clock.advance(301)
    r.env.fv.set("100", 0.45)  # NO position: FV down = good for us
    r.scaler.sample(r.env.clock.now())
    st = r.scaler.sampler.stats(r.env.clock.now())["sniper"]
    assert st.fills == 1 and st.mean_markout == pytest.approx(0.05)
