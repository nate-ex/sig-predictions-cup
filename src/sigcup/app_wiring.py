"""Opt-in modules wired into the live app (own CLI flag each; all OFF by default except
hot-hours sizing, ON by default on the CLI since 2026-10-01 ~19:30 ET).

    --arb               bots/arb.py: within-race consistency arbitrage (multi-leg, atomic
                        placement) + chamber-vs-races monitor. Orders go through the
                        risk-gated executor; LIVE only if "arb" is in --live-strategies.
    --news-guard        bots/news_guard.py PROTECTIVE mode: on a Kalshi shock (or a poll
                        shock with --news-polls) cancels OUR adverse resting orders on that
                        race, one by one via ``RiskGatedExecutor.cancel_order`` (never
                        cancel-all). Risk-reducing only; directional mode stays OFF.
    --news-polls        also feed VoteHub polls (public, free API, >= 60 s polling).
    --flow-intel        ops/flow_intel.py: bus consumer (books, trades, fills) -> bucket
                        map, sweep detector, flow stats, VWAP marks; persisted to Postgres.
    --leader-intel      ops/leader_intel.py: leader holdings / sweep attribution from the
                        leaderboard snapshots + flow intel (implies --flow-intel); writes
                        reports/leader-intel-YYYY-MM-DD.md every 30 min (live only).
    --hot-hours-sizing  deep catcher ``size_multiplier`` from live sweep flow (hour-of-day
                        gift + hot exchanges), 1.0-2.0x (implies --flow-intel).

Write budget per SIG key: 30 writes/min, we plan to <= 24 (80%). Arb: <= 6 writes/min
(one multi-leg request = one write; legs expire on their own, no cancel writes). News
guard: <= 10 cancels/min per lane. Keys (first usable wins / every usable is a lane):
    arb          EXTRA3, else LOGGER   (both write buckets otherwise unused: EXTRA3 only
                                        seeds books = READS, LOGGER only reads)
    news guard   LOGGER + EXTRA3       (round-robin lanes)
Worst case EXTRA3: 6 (arb) + 10 (news) = 16 <= 24; LOGGER: 10 (news) <= 24 (if EXTRA3 is
missing, LOGGER carries arb + news = 16). Reads and writes are separate buckets.

The app calls: ``start_intel`` before the bots (the catcher needs the sizer),
``start_wired_bots`` after them, ``wired_status`` from ``App.status`` and
``with_wired_strategies`` on the risk config.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog

from sigcup.bots.arb import ArbBot, ArbConfig, build_arb_bot
from sigcup.bots.news_guard import (
    NewsGuard,
    NewsGuardConfig,
    build_news_guard,
    open_orders_from_exposure_book,
)
from sigcup.core.models import AlertLevel, ExecMode, KeyName, Speed
from sigcup.ops.flow_intel import FlowIntel, FlowIntelConfig, build_flow_intel
from sigcup.ops.leader_intel import (
    HotHoursConfig,
    HotHoursSizer,
    LeaderIntel,
    LeaderIntelConfig,
    build_leader_intel,
)
from sigcup.ops.thinness import ThinnessTracker
from sigcup.risk.limits import RiskConfig, StrategyConfig

if TYPE_CHECKING:  # pragma: no cover
    from sigcup.app import App

log = structlog.get_logger(__name__)

# Risk families for the new bots, added to the risk config ONLY if it does not define
# them already (the risk config wins). While the bankroll is known (80% package) positive
# budgets / per-exchange caps are replaced by the bankroll caps; these bind otherwise.
WIRED_STRATEGIES: dict[str, StrategyConfig] = {
    # Arb legs are priced at the observed book; the guaranteed margin is per GROUP, so no
    # per-leg edge floor (ArbConfig.respect_leg_fv keeps legs on the right side of FV).
    "arb": StrategyConfig(name="arb", min_edge=0.0, speed=Speed.FAST, budget=25_000.0,
                          exchange_cap=5_000.0),
    # News guard directional takes (OFF by default; needs Nate's go): >= 6 pts edge,
    # 2,000 per race in the bot.
    "news": StrategyConfig(name="news", min_edge=0.06, speed=Speed.FAST, budget=10_000.0,
                           exchange_cap=2_000.0),
    # Sweep buckets (bots/sweep_buckets.py, Nate ~19:40 ET 10-01): deep resting buckets
    # >= 20 pts through fair, sized from live cash. Budget binds only while the bankroll
    # is unknown.
    # 2026-10-02 (Nate ~04:00 ET overnight authorization, near-ladder / forecast-ladder
    # test; research reports/oracle-strategy-research-2026-10-02.md): family floor 0.20
    # -> 0.05. The floor is max(this, intent.min_edge): deep buckets still send
    # min_edge = BucketConfig.min_through (0.20), so only the bot's near-ladder and
    # forecast-ladder orders (min_edge 0.05) use the lower floor. ROLLBACK: min_edge=0.20
    # (and BucketConfig.near_ladder_enabled / forecast_ladder_enabled = False).
    "bucket": StrategyConfig(name="bucket", min_edge=0.05, speed=Speed.FAST,
                             # Nate 10-02 ~10:45 ET: all caps and risk limits removed
                             # (binds only while the bankroll is unknown). ROLLBACK: 150_000.0.
                             budget=10_000_000.0, exchange_cap=None),
}


def with_wired_strategies(cfg: RiskConfig) -> RiskConfig:
    missing = {k: v for k, v in WIRED_STRATEGIES.items() if k not in cfg.strategies}
    if not missing:
        return cfg
    return cfg.model_copy(update={"strategies": {**cfg.strategies, **missing}})


@dataclass(frozen=True)
class WiringOptions:
    arb: bool = False
    arb_config: ArbConfig | None = None
    arb_keys: tuple[KeyName, ...] = (KeyName.EXTRA3, KeyName.LOGGER)
    news_guard: bool = False
    news_guard_config: NewsGuardConfig | None = None
    news_polls: bool = False
    news_keys: tuple[KeyName, ...] = (KeyName.LOGGER, KeyName.EXTRA3)
    flow_intel: bool = False
    flow_config: FlowIntelConfig | None = None
    leader_intel: bool = False
    leader_config: LeaderIntelConfig | None = None
    leader_report_dir: Path | None = None  # None: reports/ (live) / state dir (mock)
    hot_hours: bool = False
    hot_hours_config: HotHoursConfig | None = None
    flow_bootstrap_h: float = 5.0  # seed VWAP marks from Postgres trades (SIG: ~5 h VWAP)

    @property
    def needs_flow(self) -> bool:
        return self.flow_intel or self.leader_intel or self.hot_hours


@dataclass
class WiredModules:
    arb: ArbBot | None = None
    news_guard: NewsGuard | None = None
    flow_intel: FlowIntel | None = None
    leader_intel: LeaderIntel | None = None
    hot_hours: HotHoursSizer | None = None
    thinness: ThinnessTracker | None = None


# --------------------------------------------------------------------------------------
# Startup hooks
# --------------------------------------------------------------------------------------


def flow_needed(app: App) -> bool:
    """Flow intel only when something consumes it: ``--flow-intel``, ``--leader-intel``,
    or hot-hours sizing WITH the catcher running (the sizer only scales the catcher's
    deep ladder). Hot-hours sizing is ON by default on the CLI, so without this a
    recycler/bucket-only start built flow intel and waited for its Postgres bootstrap
    (``flow_bootstrap_h`` of trades) before the bots, for nothing (2026-10-03)."""
    w = app.options.wiring
    return w.flow_intel or w.leader_intel or (w.hot_hours and "catcher" in app.options.bots)


async def start_intel(app: App) -> None:
    """Flow intel (+ leader intel, hot-hours sizer). Read-only; before the bots."""
    w, sup = app.options.wiring, app.supervisor
    assert sup is not None
    if not flow_needed(app):
        if w.hot_hours:
            log.info("app.flow_intel_skipped", reason="hot-hours sizing without the catcher")
        return
    exposure = app.exposure
    fi = build_flow_intel(
        bus=app.bus, books=app.books, fair_values=app.fv,
        exposure_view=exposure.open_entries if exposure is not None else None,
        storage=app.storage, clock=app.clock, config=w.flow_config, mappings=app.mapping,
    )
    if w.flow_bootstrap_h > 0 and app.storage is not None:
        try:
            n = await fi.bootstrap_marks(
                app.storage, app.clock.now() - timedelta(hours=w.flow_bootstrap_h))
            log.info("app.flow_intel_marks_seeded", exchanges=n)
        except Exception as exc:  # best effort
            log.warning("app.flow_intel_bootstrap_failed", error=type(exc).__name__)
    app.wired.flow_intel = fi
    sup.spawn("flow_intel", fi.run, restart=False)
    if w.leader_intel:
        if app.leaderboard is None:
            log.error("app.leader_intel_no_leaderboard")
            app.alert(AlertLevel.WARN, "Leader intel not started",
                      "The leaderboard snapshotter is off, so there is nothing to analyse.")
        else:
            report_dir = w.leader_report_dir
            if report_dir is None and app.options.target != "live":
                from sigcup.risk.state import resolve_state_path

                report_dir = resolve_state_path(
                    app.settings.kill_switch_state_file).parent / "reports"
            li = build_leader_intel(leaderboard=app.leaderboard, flow=fi, clock=app.clock,
                                    config=w.leader_config, mappings=app.mapping,
                                    report_dir=report_dir)
            app.wired.leader_intel = li
            sup.spawn("leader_intel", li.run)
    if w.hot_hours and "catcher" in app.options.bots:
        app.wired.hot_hours = HotHoursSizer(fi, w.hot_hours_config)


def _first(app: App, prefs: tuple[KeyName, ...]) -> KeyName | None:
    return next((k for k in prefs if k in app.gateways), None)


def start_wired_bots(app: App) -> None:
    """Arb + news guard. After the risk stack and the other bots."""
    w, sup = app.options.wiring, app.supervisor
    assert sup is not None
    if w.arb:
        _start_arb(app)
    if w.news_guard:
        _start_news_guard(app)


def _start_arb(app: App) -> None:
    w, sup = app.options.wiring, app.supervisor
    assert sup is not None and app.fv is not None and app.mapping is not None
    base = w.arb_config or ArbConfig()
    key = base.key if w.arb_config is not None and base.key in app.gateways else \
        _first(app, w.arb_keys)
    if key is None:
        log.error("app.arb_no_gateway", prefs=[k.value for k in w.arb_keys])
        app.alert(AlertLevel.WARN, "Arb bot not started", "none of its SIG keys is usable")
        return
    mgr = app.manager
    lim = mgr.config.limits if mgr is not None else app.settings.limits
    cfg = base.model_copy(update={
        "key": key,
        # one leg never above the account per-order cap (the risk manager re-checks)
        "max_leg_cost": min(base.max_leg_cost if w.arb_config is not None
                            else float(lim.max_order_cost), float(lim.max_order_cost)),
    })
    bot = build_arb_bot(gateway=app.gateways[key], fair_values=app.fv, mappings=app.mapping,
                        books=app.books, clock=app.clock, bus=app.bus, config=cfg)
    app.wired.arb = bot
    app.key_roles["arb"] = [key.value]
    sup.spawn("arb", bot.run, restart=False)


def _start_news_guard(app: App) -> None:
    w, sup = app.options.wiring, app.supervisor
    assert sup is not None and app.fv is not None and app.mapping is not None
    assert app.exposure is not None
    gws = {k: app.gateways[k] for k in w.news_keys if k in app.gateways}
    if not gws:
        log.error("app.news_guard_no_gateway", prefs=[k.value for k in w.news_keys])
        app.alert(AlertLevel.WARN, "News guard not started", "none of its SIG keys is usable")
        return
    cfg = w.news_guard_config or NewsGuardConfig()
    polls = None
    if w.news_polls:
        from sigcup.clients.polls_client import VoteHubPollsClient, default_directory
        from sigcup.core.config import PROJECT_ROOT

        polls = VoteHubPollsClient(directory=default_directory(PROJECT_ROOT), bus=app.bus,
                                   clock=app.clock)
        app._closers.append(polls.aclose)
    guard = build_news_guard(
        bus=app.bus, gateways=gws, fair_values=app.fv, mappings=app.mapping, books=app.books,
        open_orders_provider=open_orders_from_exposure_book(
            app.exposure, app.clock),  # type: ignore[arg-type]  # dict vs Mapping[Protocol]
        polls_client=polls, clock=app.clock, config=cfg,
    )
    app.wired.news_guard = guard
    app.key_roles["news_guard"] = [k.value for k in gws]
    sup.spawn("news_guard", guard.run, restart=False)


# --------------------------------------------------------------------------------------
# Status / CLI
# --------------------------------------------------------------------------------------


def start_thinness(app: App) -> None:
    """Thinness table (ops/thinness.py): read-only analytics over the in-memory books and
    fair values. Runs in every mode; no SIG calls, nothing in the order path."""
    sup = app.supervisor
    if sup is None or app.fv is None:
        return
    exposure = app.exposure
    tt = ThinnessTracker(
        books=app.books, fair_values=app.fv, mappings=app.mapping,
        our_orders=exposure.open_entries if exposure is not None else None,
        storage=app.storage, clock=app.clock,
        fresh_s=float(app.settings.limits.fv_stale_fast_s),
    )
    app.wired.thinness = tt
    sup.spawn("thinness", tt.run)


def thinness_table(app: App) -> dict[str, Any] | None:
    """Full table for ``GET /thinness`` (None until the tracker is started)."""
    tt = app.wired.thinness
    return tt.table() if tt is not None else None


def _mode(app: App, family: str) -> str | None:
    mgr = app.manager
    return mgr.config.mode_for(family).value if mgr is not None else None


def wired_status(app: App) -> dict[str, Any]:
    m = app.wired
    return {
        "arb": ({**m.arb.summary(), "status": m.arb.status(), "mode": _mode(app, "arb"),
                 "key": m.arb.cfg.key.value} if m.arb is not None else None),
        "news_guard": ({**m.news_guard.status(),
                        "cancel_mode": "live" if app.options.mode is ExecMode.LIVE
                        else "paper"} if m.news_guard is not None else None),
        "flow_intel": m.flow_intel.status() if m.flow_intel is not None else None,
        "leader_intel": m.leader_intel.status() if m.leader_intel is not None else None,
        "hot_hours": m.hot_hours.status() if m.hot_hours is not None else None,
        "thinness": m.thinness.summary() if m.thinness is not None else None,
    }


def add_wiring_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("opt-in modules (OFF by default except hot-hours sizing)")
    g.add_argument("--arb", action="store_true",
                   help="run the consistency-arb bot (LIVE only with 'arb' in "
                        "--live-strategies)")
    g.add_argument("--news-guard", action="store_true",
                   help="news guard: cancel our adverse orders on a Kalshi/poll shock")
    g.add_argument("--news-polls", action="store_true",
                   help="news guard also watches VoteHub polls")
    g.add_argument("--flow-intel", action="store_true",
                   help="sweep / bucket / flow tracker (read-only)")
    g.add_argument("--leader-intel", action="store_true",
                   help="leader inference + reports (implies --flow-intel)")
    # ON by default since Nate ~19:30 ET 2026-10-01; --no-hot-hours-sizing turns it off.
    g.add_argument("--hot-hours-sizing", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="deep catcher sizes up 1-2x in hot sweep hours/exchanges "
                        "(implies flow intel; DEFAULT ON, --no-hot-hours-sizing to disable)")


def wiring_from_args(a: argparse.Namespace) -> WiringOptions:
    return WiringOptions(
        arb=bool(getattr(a, "arb", False)),
        news_guard=bool(getattr(a, "news_guard", False)),
        news_polls=bool(getattr(a, "news_polls", False)),
        flow_intel=bool(getattr(a, "flow_intel", False)),
        leader_intel=bool(getattr(a, "leader_intel", False)),
        hot_hours=bool(getattr(a, "hot_hours_sizing", False)),
    )


__all__ = [
    "WIRED_STRATEGIES", "WiredModules", "WiringOptions", "add_wiring_args", "flow_needed",
    "start_intel",
    "start_wired_bots", "wired_status", "wiring_from_args", "with_wired_strategies",
]
