"""Opt-in modules wired into the app (sigcup.app_wiring): arb, news guard, flow intel,
leader intel, hot-hours catcher sizing. CLI flags, key assignment + fallback, /status,
risk families, and end-to-end runs against the in-process mock SIG server through the
REAL risk stack (paper arb multi-leg; LIVE news-guard cancel reaching the mock)."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from sigcup.app import App, AppOptions, mock_settings, options_from_args, parse_args
from sigcup.app_wiring import (
    WIRED_STRATEGIES,
    WiringOptions,
    with_wired_strategies,
)
from sigcup.bots.arb import ArbConfig
from sigcup.bots.news_guard import NewsGuardConfig
from sigcup.core.clock import ET
from sigcup.core.config import Settings
from sigcup.core.models import (
    EXTRA_KEYS,
    Action,
    ExecMode,
    ExternalQuote,
    ExternalQuoteEvent,
    KeyName,
    MappingRow,
    MappingStatus,
    OrderIntent,
    OrderStatus,
    Party,
    Semantics,
    Side,
    Source,
    Speed,
    utcnow,
)
from sigcup.data.mapping import MappingTable
from sigcup.data.storage import MemoryStorage
from sigcup.mock.fixtures import load_snapshot
from sigcup.mock.scenario import RACE_MAP, SNAPSHOT, build_scenario, mock_state_for
from sigcup.mock.server import ME, MockConfig, MockState, create_app
from sigcup.ops.flow_intel import FlowIntel, SweepRecord
from sigcup.ops.leader_intel import HotHoursConfig, HotHoursSizer
from sigcup.risk.limits import RiskConfig, StrategyConfig

BASE = "http://mock/api/v1"
ALL_ON = WiringOptions(arb=True, news_guard=True, flow_intel=True, leader_intel=True,
                       hot_hours=True)


# ----------------------------------------------------------------------------- CLI


def test_cli_modules_default_off() -> None:
    # Hot-hours sizing is ON by default (Nate ~19:30 ET 10-01); everything else is off.
    _, opts = options_from_args(parse_args(["--mock"]))
    assert opts.wiring == WiringOptions(hot_hours=True)
    assert opts.wiring.needs_flow and not opts.wiring.flow_intel
    _, off = options_from_args(parse_args(["--mock", "--no-hot-hours-sizing"]))
    assert off.wiring == WiringOptions()
    assert not off.wiring.needs_flow


def test_cli_flags_enable_each_module() -> None:
    _, opts = options_from_args(parse_args([
        "--mock", "--arb", "--news-guard", "--news-polls", "--flow-intel",
        "--leader-intel", "--hot-hours-sizing"]))
    w = opts.wiring
    assert (w.arb, w.news_guard, w.news_polls, w.flow_intel, w.leader_intel,
            w.hot_hours) == (True,) * 6
    _, o2 = options_from_args(parse_args(["--mock", "--hot-hours-sizing"]))
    assert o2.wiring.needs_flow and not o2.wiring.flow_intel


def test_cli_accepts_arb_as_live_strategy() -> None:
    _, opts = options_from_args(parse_args(
        ["--mock", "--live-trading", "--live-strategies", "sniper,arb", "--arb"]))
    assert opts.live_strategies == frozenset({"sniper", "arb"})
    with pytest.raises(SystemExit):
        options_from_args(parse_args(["--mock", "--live-trading", "--live-strategies", "arbs"]))


def test_wired_strategies_added_only_if_missing() -> None:
    cfg = with_wired_strategies(RiskConfig())
    assert cfg.strategy("arb") == WIRED_STRATEGIES["arb"]
    assert cfg.strategy("news:take") == WIRED_STRATEGIES["news"]
    assert cfg.strategy("catcher") is not None  # existing families kept
    own = StrategyConfig(name="arb", budget=1.0)
    cfg2 = with_wired_strategies(RiskConfig(strategies={"arb": own}))
    assert cfg2.strategy("arb") == own  # the risk config wins
    assert cfg2.strategy("news") == WIRED_STRATEGIES["news"]
    assert with_wired_strategies(cfg) is cfg  # idempotent


# ----------------------------------------------------------------------------- hot hours


def _sweep(ex: str, at: datetime, gift: float) -> SweepRecord:
    return SweepRecord(str(uuid.uuid4()), ex, "m", "buy", at, at, 10_000, 0.5, 0.9, 0.7, (),
                       0.5, gift, 0.0, 0.0)


def test_hot_hours_sizer_scales_hot_hours_and_exchanges() -> None:
    fi = FlowIntel(bus=None, books=None, fair_values=None, exposure_view=None, storage=None)
    sizer = HotHoursSizer(fi, HotHoursConfig(min_sweeps=10, min_hour_sweeps=3, cache_s=0,
                                             hot_top_n=1, hot_window_h=1.0))
    day = datetime(2026, 10, 1, tzinfo=ET)
    noon, three = day.replace(hour=12), day.replace(hour=15)
    assert sizer("A", noon) == 1.0  # no data yet -> configured size
    for i in range(10):  # hot noon hour: 3x the gift of 15:00
        fi.stats.add(_sweep("B", noon + timedelta(minutes=i), 3_000))
        fi.stats.add(_sweep("C", three + timedelta(minutes=i), 1_000))
    # mean per hour = 20k; noon 30k -> 1.5; 15:00 10k -> 0.5 -> floored at 1.0
    assert sizer("A", noon.replace(day=2)) == pytest.approx(1.5)
    assert sizer("A", three.replace(day=2, minute=30)) == 1.0
    # B is the hot exchange in the last hour at 12:30 -> 1.5 x 1.5 = 2.25 -> cap 2.0
    assert sizer("B", noon.replace(minute=30)) == pytest.approx(2.0)
    assert sizer("A", noon.replace(minute=30)) == pytest.approx(1.5)
    # 15:30: C is hot (x1.5) but the hour is cold (0.5) -> 0.75 -> floor 1.0
    assert sizer("C", three.replace(minute=30)) == 1.0
    # capped
    capped = HotHoursSizer(fi, HotHoursConfig(min_sweeps=10, cache_s=0, cap=1.2,
                                              hot_top_n=1, hot_window_h=1.0))
    assert capped("B", noon.replace(minute=30)) == pytest.approx(1.2)
    st = sizer.status()
    assert st["hour_mult"][12] == pytest.approx(1.5) and st["calls"] >= 4


# ----------------------------------------------------------------------------- app wiring


def _app(tmp_path: Path, wiring: WiringOptions, *, settings: Settings | None = None,
         mode: ExecMode = ExecMode.PAPER, live: frozenset[str] = frozenset(),
         bots: frozenset[str] = frozenset({"catcher"}), leaderboard: bool = True,
         sc: Any = None, state: MockState | None = None,
         mapping: MappingTable | None = None) -> tuple[App, MockState, Any]:
    sc = sc or build_scenario(open_in_s=-60.0, plan=((0.50, 0.50),))
    state = state or mock_state_for(sc)
    settings = settings or mock_settings(BASE, state_file=str(tmp_path / "kill_switch.json"))
    opts = AppOptions(
        target="mock", mode=mode, live_strategies=live, bots=bots, storage="memory",
        transport=httpx.ASGITransport(app=create_app(state)), control_api=False,
        telegram=False, heartbeat=False, leaderboard=leaderboard, reads_per_min=6_000,
        seed_reads_per_min=6_000, install_signal_handlers=False,
        mapping=mapping or sc.mapping, open_at=sc.open_at, sniper_report_path=None,
        rest_fill_poll_s=0, quote_refresh_s=0, force_bots=True, wiring=wiring)
    return App(settings=settings, options=opts), state, sc


async def test_app_default_runs_none_of_the_modules(tmp_path: Path) -> None:
    app, _, _ = _app(tmp_path, WiringOptions(), leaderboard=False)
    try:
        await app.start()
        w = app.wired
        assert (w.arb, w.news_guard, w.flow_intel, w.leader_intel, w.hot_hours) == (None,) * 5
        assert app.catcher is not None and app.catcher._size_multiplier is None
        st = app.status()
        for k in ("arb", "news_guard", "flow_intel", "leader_intel", "hot_hours"):
            assert k in st and st[k] is None
        tasks = app.supervisor.summary()  # type: ignore[union-attr]
        assert not {"arb", "news_guard", "flow_intel", "leader_intel"} & set(tasks)
        assert "arb" not in st["keys"]["roles"]
    finally:
        await app.shutdown()


async def test_app_wires_every_module_with_its_keys(tmp_path: Path) -> None:
    app, _, _ = _app(tmp_path, ALL_ON)
    try:
        await app.start()
        w = app.wired
        assert w.arb is not None and w.arb.cfg.key is KeyName.EXTRA3
        assert w.arb.gateway is app.gateways[KeyName.EXTRA3]
        # legs capped at the account per-order cap
        assert w.arb.cfg.max_leg_cost == app.manager.config.limits.max_order_cost  # type: ignore[union-attr]
        assert w.arb.cfg.writes_per_min <= 24
        assert w.news_guard is not None
        assert [ln.key for ln in w.news_guard.lanes] == [KeyName.LOGGER, KeyName.EXTRA3]
        assert all(ln.gateway is app.gateways[ln.key] for ln in w.news_guard.lanes)
        assert not w.news_guard.cfg.directional_enabled
        assert w.flow_intel is not None and w.leader_intel is not None
        assert w.leader_intel._flow is w.flow_intel
        assert w.leader_intel._report_dir == tmp_path / "reports"  # never reports/ in mock
        # the catcher's hot-hours hook is the sizer, fed by flow intel
        assert w.hot_hours is not None and w.hot_hours._flow is w.flow_intel
        assert app.catcher is not None and app.catcher._size_multiplier is w.hot_hours
        assert app.catcher.multiplier("x", app.clock.now()) == 1.0  # no flow yet
        # risk families present (risk config did not define them)
        assert app.manager is not None and app.manager.config.strategy("arb") is not None
        assert app.manager.config.mode_for("arb") is ExecMode.PAPER
        tasks = app.supervisor.summary()  # type: ignore[union-attr]
        assert {"arb", "news_guard", "flow_intel", "leader_intel"} <= set(tasks)
        st = app.status()
        assert st["arb"]["key"] == "extra3" and st["arb"]["mode"] == "paper"
        assert st["news_guard"]["protective"] is True
        assert st["news_guard"]["cancel_mode"] == "paper"
        assert "live_buckets" in st["flow_intel"]
        assert "snapshots" in st["leader_intel"]
        assert st["hot_hours"]["cap"] == 2.0
        assert st["keys"]["roles"]["arb"] == ["extra3"]
        assert st["keys"]["roles"]["news_guard"] == ["logger", "extra3"]
        json.dumps(st, default=str)  # the control API serves it as JSON
        # flow intel consumes the bus: a pushed book reaches it
        await asyncio.sleep(1.0)
        assert w.flow_intel.counts["books"] > 0
    finally:
        await app.shutdown()


async def test_app_modules_fall_back_without_extra_keys(tmp_path: Path) -> None:
    s = mock_settings(BASE, state_file=str(tmp_path / "kill_switch.json"))
    s = s.model_copy(update={f"sig_api_key_{k.value}": None for k in EXTRA_KEYS})
    app, _, _ = _app(tmp_path, ALL_ON, settings=s, leaderboard=False)
    try:
        await app.start()
        assert app.wired.arb is not None and app.wired.arb.cfg.key is KeyName.LOGGER
        assert app.wired.news_guard is not None
        assert [ln.key for ln in app.wired.news_guard.lanes] == [KeyName.LOGGER]
        assert app.wired.leader_intel is None  # leaderboard off -> not started
        assert app.wired.flow_intel is not None
    finally:
        await app.shutdown()


async def test_explicit_arb_key_is_respected(tmp_path: Path) -> None:
    w = WiringOptions(arb=True, arb_config=ArbConfig(key=KeyName.OPS, max_leg_cost=1_000.0))
    app, _, _ = _app(tmp_path, w, leaderboard=False, bots=frozenset())
    try:
        await app.start()
        assert app.wired.arb is not None and app.wired.arb.cfg.key is KeyName.OPS
        assert app.wired.arb.cfg.max_leg_cost == 1_000.0
    finally:
        await app.shutdown()


# ----------------------------------------------------------------------------- arb e2e


def _dr_race() -> tuple[Any, MappingTable, list[MappingRow]]:
    """A clean two-party race (D and R exchanges, party semantics, no flags)."""
    universe = load_snapshot(SNAPSHOT)
    table = MappingTable.load(RACE_MAP)
    single = {m.exchanges[0].exchange_id: m for m in universe.markets if len(m.exchanges) == 1}
    by_race: dict[tuple[Any, ...], list[MappingRow]] = {}
    for r in table.rows():
        if (r.sig_exchange_id not in single or r.party not in (Party.DEM, Party.REP)
                or r.kalshi_semantics is not Semantics.PARTY or r.kalshi_sign != 1
                or not r.kalshi_ticker or r.third_party_flag or r.rcv_flag
                or r.runoff_flag or r.fusion_flag):
            continue
        by_race.setdefault((r.office, r.state, r.district), []).append(r)
    for rows in by_race.values():
        parties = {r.party for r in rows}
        if len(rows) == 2 and parties == {Party.DEM, Party.REP}:
            break
    else:  # pragma: no cover
        pytest.skip("no clean D/R race in the snapshot")
    for r in rows:
        single[r.sig_exchange_id].exchanges[0].fair_value = 0.40  # mock asks 0.42 each
    verified = [r.model_copy(update={"status": MappingStatus.VERIFIED,
                                     "poly_token_id": None}) for r in rows]
    return universe, MappingTable(verified), verified


def _quote(ticker: str, p: float) -> ExternalQuote:
    ts = utcnow()
    return ExternalQuote(source=Source.KALSHI, external_id=ticker, bid=round(p - 0.005, 4),
                         ask=round(p + 0.005, 4), last=p, volume_24h=50_000,
                         last_trade_ts=ts, ts=ts)


async def _wait(cond: Any, limit_s: float = 15.0) -> None:
    end = asyncio.get_running_loop().time() + limit_s
    while not cond():
        if asyncio.get_running_loop().time() > end:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.1)


async def test_arb_sends_multi_leg_through_real_risk_stack_paper(tmp_path: Path) -> None:
    universe, mapping, rows = _dr_race()
    sc = build_scenario(open_in_s=-60.0, plan=((0.50, 0.50),))
    state = MockState(MockConfig(open_at=sc.open_at, read_limit=100_000,
                                 write_limit=100_000), universe=universe)
    app, _, _ = _app(tmp_path, WiringOptions(arb=True), leaderboard=False,
                     bots=frozenset(), sc=sc, state=state, mapping=mapping)
    try:
        await app.start()
        arb = app.wired.arb
        assert arb is not None and len(arb.races) == 1

        async def pump() -> None:
            for r in rows:  # FV 0.50 each; D+R asks 0.42 + 0.42 = 0.84 -> 0.16/share
                await app.bus.publish(ExternalQuoteEvent(quote=_quote(r.kalshi_ticker or "",
                                                                      0.50)))

        await pump()
        await _wait(lambda: all(app.fv.get(r.sig_exchange_id) for r in rows))  # type: ignore[union-attr]
        await _wait(lambda: all(app.books.get(r.sig_exchange_id) for r in rows))
        app._publish_books([app.books.get(r.sig_exchange_id) for r in rows])  # type: ignore[misc]
        await _wait(lambda: arb.arbs_sent >= 1 or bool(arb.rejections), limit_s=20)
        assert arb.arbs_sent == 1, (arb.rejections, arb.skips)
        g = arb.groups[0]
        assert {i.side for i in g.intents} == {Side.YES}
        assert all(i.bot is KeyName.EXTRA3 and i.strategy.startswith("arb") for i in g.intents)
        assert all(r.status is OrderStatus.PAPER for r in g.records)
        assert all(d.approved for d in g.decisions)
        storage = app.storage
        assert isinstance(storage, MemoryStorage)
        assert {r.exchange_id for r in storage.orders.values()} == {
            r.sig_exchange_id for r in rows}
        assert not state.engine.open_orders(ME)  # PAPER: nothing reached SIG
        assert app.status()["arb"]["arbs_sent"] == 1
    finally:
        await app.shutdown()


# ----------------------------------------------------------------------------- news e2e


async def test_news_guard_cancels_adverse_order_on_mock_live(tmp_path: Path) -> None:
    universe, mapping, rows = _dr_race()
    sc = build_scenario(open_in_s=-60.0, plan=((0.50, 0.50),))
    state = MockState(MockConfig(open_at=sc.open_at, read_limit=100_000,
                                 write_limit=100_000), universe=universe)
    w = WiringOptions(news_guard=True, news_guard_config=NewsGuardConfig(
        resweep_s=0.2, step_interval_s=0.05, poll_enabled=False))
    app, _, _ = _app(tmp_path, w, mode=ExecMode.LIVE, live=frozenset({"probe"}),
                     leaderboard=False, bots=frozenset(), sc=sc, state=state,
                     mapping=mapping)
    try:
        await app.start()
        guard = app.wired.news_guard
        assert guard is not None
        dem = next(r for r in rows if r.party is Party.DEM)
        for r in rows:
            await app.bus.publish(ExternalQuoteEvent(quote=_quote(r.kalshi_ticker or "", 0.50)))
        await _wait(lambda: app.fv.get(dem.sig_exchange_id) is not None)  # type: ignore[union-attr]
        fv = app.fv.get(dem.sig_exchange_id)  # type: ignore[union-attr]
        assert fv is not None
        # Two far-from-market resting bids on the D exchange: YES @0.05 and NO @0.05.
        recs = {}
        for side in (Side.YES, Side.NO):
            intent = OrderIntent(bot=KeyName.PROBES, strategy="probe:news-e2e",
                                 speed=Speed.SLOW, exchange_id=dem.sig_exchange_id,
                                 market_id=dem.sig_market_id, side=side, action=Action.BUY,
                                 quantity=10, price=0.05,
                                 fair_value=fv.p if side is Side.YES else 1 - fv.p,
                                 reason="news guard e2e resting order")
            d, rec = await app.gateways[KeyName.PROBES].submit(intent)
            assert d.approved, d
            assert rec is not None and rec.status is OrderStatus.RESTING
            recs[side] = rec
        assert len(state.engine.open_orders(ME)) == 2
        # Kalshi D mid jumps +8c in seconds -> D-ward shock -> NO bids on D are adverse.
        await asyncio.sleep(0.05)
        await app.bus.publish(ExternalQuoteEvent(quote=_quote(dem.kalshi_ticker or "", 0.58)))
        await _wait(lambda: len(state.engine.open_orders(ME)) == 1)
        left = state.engine.open_orders(ME)
        assert [str(o.order_id) for o in left] == [recs[Side.YES].order_id]  # YES kept
        assert left[0].side == "yes"
        assert guard.cancels_sent >= 1 and guard.cancel_all_calls == 0
        assert guard.shocks and guard.shocks[0].direction == 1
        st = app.status()["news_guard"]
        assert st["blocked_races"] and st["cancel_mode"] == "live"
    finally:
        await app.shutdown()


def test_leader_status_is_small() -> None:
    from sigcup.ops.leader_intel import LeaderIntel

    li = LeaderIntel()
    st = li.status()
    assert st == {"snapshots": 0, "sweeps": 0, "as_of": None, "top": [], "flags": 0,
                  "last_report": None}


async def test_news_polls_wires_votehub_client(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from sigcup.clients import polls_client

    async def no_network(self: Any) -> None:
        await asyncio.sleep(3600)

    monkeypatch.setattr(polls_client.VoteHubPollsClient, "run", no_network)
    w = WiringOptions(news_guard=True, news_polls=True)
    app, _, _ = _app(tmp_path, w, leaderboard=False, bots=frozenset())
    try:
        await app.start()
        guard = app.wired.news_guard
        assert guard is not None and guard.polls_client is not None
        assert guard.polls_client.directory.by_race  # discovery snapshots loaded
        assert guard.polls_client.has_known_races  # pointed at the guard's races
        assert app.status()["news_guard"]["polls"]["source"] == "votehub"
    finally:
        await app.shutdown()
