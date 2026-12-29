"""Unit tests for the app wiring: limiter window guarantee, supervisor, CLI options,
probe reader adapter (against the in-process mock), exposure routing."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from sigcup.app import AppOptions, Supervisor, mock_settings, options_from_args, parse_args
from sigcup.app_adapters import (
    BookMarkSource,
    ExposureFeeder,
    QuoteCache,
    SigProbeReader,
    book_mid,
    fetch_universe,
    make_limiter,
    relationship_view,
)
from sigcup.clients.sig_client import SigClient, SigHttp
from sigcup.core.bus import EventBus
from sigcup.core.models import (
    AlertLevel,
    BookLevel,
    ExecMode,
    Fill,
    FillEvent,
    KeyName,
    OrderBook,
    OrderUpdateEvent,
    Quote,
    Side,
)
from sigcup.core.ratelimit import Kind
from sigcup.mock.server import ME, MockConfig, MockState, create_app

# ----------------------------------------------------------------------------- limiter


@pytest.mark.parametrize(("kind", "rate", "hard"), [(Kind.READ, 80, 100), (Kind.WRITE, 24, 30)])
def test_limiter_worst_60s_window_stays_under_sig_limit(kind: Kind, rate: int, hard: int) -> None:
    t = [0.0]
    lim = make_limiter("k", clock=lambda: t[0])
    grants: list[float] = []
    while t[0] < 180.0:  # greedy client: take every token the moment it exists
        while lim.try_acquire(kind):
            grants.append(t[0])
        t[0] += 0.05
    worst = max(sum(1 for g in grants if s <= g < s + 60.0) for s in grants)
    assert worst < hard
    assert worst >= rate  # sustained rate unchanged


# ----------------------------------------------------------------------------- supervisor


async def test_supervisor_restarts_and_alerts_on_crash() -> None:
    alerts: list[tuple[AlertLevel, str]] = []
    paused: list[str] = []
    calls = {"n": 0}

    async def flaky() -> None:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("boom")
        await asyncio.sleep(3600)

    async def no_sleep(_s: float) -> None:
        await asyncio.sleep(0)

    sup = Supervisor(lambda lvl, title, body: alerts.append((lvl, title)),
                     on_risk_crash=lambda name, err: paused.append(name), sleep=no_sleep)
    sup.spawn("risky", flaky, risk=True)
    for _ in range(50):
        await asyncio.sleep(0)
    info = sup.tasks["risky"]
    assert info.crashes == 2 and info.starts == 3 and not info.finished
    assert [lvl for lvl, _ in alerts] == [AlertLevel.CRITICAL, AlertLevel.CRITICAL]
    assert paused == ["risky", "risky"]
    await sup.stop()


async def test_supervisor_oneshot_not_restarted_and_return_value_kept() -> None:
    alerts: list[str] = []
    sup = Supervisor(lambda lvl, title, body: alerts.append(title))

    async def bot() -> str:
        return "summary"

    async def bad() -> None:
        raise ValueError("x")

    sup.spawn("bot", bot, restart=False)
    sup.spawn("bad", bad, restart=False)
    assert await sup.wait("bot") == "summary"
    await sup.wait("bad")
    assert sup.tasks["bad"].finished and sup.tasks["bad"].starts == 1
    assert alerts == ["Component crashed: bad"]


async def test_supervisor_restarts_loop_that_returns() -> None:
    alerts: list[str] = []
    n = {"c": 0}

    async def loop() -> None:
        n["c"] += 1
        if n["c"] > 1:
            await asyncio.sleep(3600)

    async def no_sleep(_s: float) -> None:
        await asyncio.sleep(0)

    sup = Supervisor(lambda lvl, title, body: alerts.append(title), sleep=no_sleep)
    sup.spawn("loop", loop)
    for _ in range(20):
        await asyncio.sleep(0)
    assert sup.tasks["loop"].starts == 2 and sup.tasks["loop"].last_error == "returned unexpectedly"
    await sup.stop()


# ----------------------------------------------------------------------------- CLI


def test_cli_defaults_to_paper() -> None:
    settings, opts = options_from_args(parse_args(["--mock"]))
    assert opts.mode is ExecMode.PAPER and opts.live_strategies == frozenset()
    assert opts.target == "mock" and not opts.telegram
    assert settings.kill_switch_state_file == "data/mock/kill_switch.json"  # own ledger dir
    assert settings.sig_key(KeyName.SNIPER).get_secret_value() == "mock-sniper"


def test_cli_live_trading_requires_strategies() -> None:
    with pytest.raises(SystemExit):
        options_from_args(parse_args(["--mock", "--live-trading"]))
    with pytest.raises(SystemExit):
        options_from_args(parse_args(["--mock", "--live-strategies", "sniper"]))
    _, opts = options_from_args(parse_args(
        ["--mock", "--live-trading", "--live-strategies", "sniper,probe", "--bots", ""]))
    assert opts.mode is ExecMode.LIVE and opts.live_strategies == {"sniper", "probe"}
    assert opts.bots == frozenset()


def test_options_flags_default_by_target() -> None:
    assert AppOptions(target="live").flag(None) is True
    assert AppOptions(target="mock").flag(None) is False
    assert AppOptions(target="mock").flag(True) is True


def test_mock_settings_never_use_live_keys() -> None:
    s = mock_settings("http://x/api/v1")
    assert s.sig_base_url == "http://x/api/v1" and s.telegram_bot_token is None
    assert all(s.sig_key(k).get_secret_value().startswith("mock-") for k in KeyName)


# ----------------------------------------------------------------------------- adapters


def _client(state: MockState, key: KeyName = KeyName.PROBES) -> SigClient:
    http = SigHttp(key_name=key, api_key=SecretStr(f"mock-{key.value}"),
                   base_url="http://mock/api/v1",
                   transport=httpx.ASGITransport(app=create_app(state)))
    return SigClient(http, tournament_id=state.tournament_id, tournament_slug="midterm-elections")


async def test_probe_reader_over_mock() -> None:
    state = MockState(MockConfig())
    client = _client(state)
    try:
        universe = await fetch_universe(client)
        assert len(universe.markets) == 237
        ex = universe.markets[0].market.exchanges[0].exchange_id
        o = state.engine.place(ME, state.engine.parse_order(
            {"exchangeId": ex, "side": "yes", "action": "buy", "quantity": 10, "price": 0.01}),
            enforce_open=False)
        by_ex = universe.by_exchange()
        reader = SigProbeReader(client, lambda e: by_ex[e].market.market_id if e in by_ex else None)
        assert await reader.get_tournament_balance() > 0
        opens = await reader.list_open_orders()
        assert [v.exchange_id for v in opens] == [ex]
        oid = opens[0].order_id
        assert str(o.order_id) == oid
        view = await reader.get_order(oid)
        assert view is not None and view.open and view.side is Side.YES
        assert await reader.get_order("999999999") is None
        assert list(await reader.get_order_fills(oid)) == []
        assert list(await reader.get_positions()) == []
        assert list(await reader.get_collateral()) == []
        rels = await reader.list_relationships(universe.markets[0].market.market_id)
        assert all(len(r.exchange_ids) == 2 for r in rels)
        book = await reader.get_orderbook(ex)
        assert book is not None and book.bids
    finally:
        await client.aclose()


def test_relationship_view() -> None:
    v = relationship_view({"id": "r1", "type": "mutually_exclusive", "status": "active",
                           "isExhaustive": False, "label": "x",
                           "nodes": [{"exchangeId": 1}, {"exchangeId": "2"}]})
    assert v.exchange_ids == ["1", "2"] and v.type == "mutually_exclusive"


def test_mark_source_prefers_book_mid_then_quote() -> None:
    book = OrderBook(exchange_id="1", market_id="m", bids=[BookLevel(price=0.4, quantity=1)],
                     asks=[BookLevel(price=0.5, quantity=1)])
    qc = QuoteCache()
    qc.quotes["2"] = Quote(exchange_id="2", market_id="m", latest_price=0.3, best_bid=None,
                           best_ask=None, spread=None)
    books = {"1": book}
    src = BookMarkSource(books, qc)
    assert src.mark("1") == pytest.approx(0.45) == book_mid(book)
    assert src.mark("2") == pytest.approx(0.3)
    assert src.mark("3") is None


class _Book:
    def __init__(self) -> None:
        self.fills: list[Fill] = []
        self.updates: list[tuple[str, bool, float]] = []

    def apply_fill(self, fill: Fill) -> bool:
        if fill in self.fills:
            return False
        self.fills.append(fill)
        return True

    def on_order_update(self, order_id: str, *, open_: bool, quantity_traded: float) -> None:
        self.updates.append((order_id, open_, quantity_traded))


async def test_exposure_feeder_routes_and_ticks_loss_guard() -> None:
    bus = EventBus()
    book = _Book()
    ticks: list[int] = []

    async def tick() -> Any:
        ticks.append(1)

    feeder = ExposureFeeder(bus, book, after_fill=tick)
    task = asyncio.create_task(feeder.run())
    fill = Fill(order_id="o1", exchange_id="1", market_id="m", side=Side.YES, price=0.4,
                quantity=10, executed_at=datetime.now(UTC))
    await bus.publish(FillEvent(fill=fill))
    await bus.publish(FillEvent(fill=fill))  # duplicate: not re-applied
    await bus.publish(OrderUpdateEvent(order_id="o1", exchange_id="1", market_id="m",
                                       open=False, quantity_traded=10, total_cost=4))
    for _ in range(10):
        await asyncio.sleep(0)
    assert book.fills == [fill] and feeder.fills_applied == 1
    assert book.updates == [("o1", False, 10)]
    assert ticks == [1]
    task.cancel()


# ----------------------------------------------------------------------------- review fixes
# (wiring review 2026-10-01: each test pins one BLOCKER/MAJOR fix)


async def test_exposure_feeder_keeps_subscription_across_a_crash() -> None:
    """A crash in handle() must not close the subscription: the supervisor's restart
    has to keep applying fills (it used to read a dead queue forever)."""
    bus = EventBus()
    book = _Book()
    boom = {"n": 0}
    orig = book.apply_fill

    def flaky(fill: Fill) -> bool:
        boom["n"] += 1
        if boom["n"] == 1:
            raise RuntimeError("bad fill")
        return orig(fill)

    book.apply_fill = flaky  # type: ignore[method-assign]
    feeder = ExposureFeeder(bus, book)

    async def no_sleep(_s: float) -> None:
        await asyncio.sleep(0)

    sup = Supervisor(lambda lvl, title, body: None, sleep=no_sleep)
    sup.spawn("exposure_feeder", feeder.run, risk=True)
    f1 = Fill(order_id="o1", exchange_id="1", market_id="m", side=Side.YES, price=0.4,
              quantity=10, executed_at=datetime.now(UTC))
    f2 = f1.model_copy(update={"order_id": "o2"})
    await bus.publish(FillEvent(fill=f1))  # crashes the feeder
    for _ in range(10):
        await asyncio.sleep(0)
    await bus.publish(FillEvent(fill=f2))  # published AFTER the crash
    for _ in range(10):
        await asyncio.sleep(0)
    assert sup.tasks["exposure_feeder"].crashes == 1
    assert book.fills == [f2]
    await sup.stop()


def test_cli_rejects_unknown_live_strategy_family() -> None:
    with pytest.raises(SystemExit, match="probe"):
        options_from_args(parse_args(
            ["--mock", "--live-trading", "--live-strategies", "sniper,probes"]))


def test_paper_run_against_live_gets_its_own_state_file(tmp_path: Any) -> None:
    from sigcup.app import LIVE_STATE_FILE, effective_state_file
    from sigcup.core.config import Settings

    live = Settings(_env_file=None, kill_switch_state_file=LIVE_STATE_FILE)
    paper = effective_state_file(live, AppOptions(target="live", mode=ExecMode.PAPER))
    assert paper != LIVE_STATE_FILE and "/paper/" in paper
    assert effective_state_file(live, AppOptions(target="live", mode=ExecMode.LIVE)) == (
        LIVE_STATE_FILE)
    custom = Settings(_env_file=None, kill_switch_state_file=str(tmp_path / "k.json"))
    assert effective_state_file(custom, AppOptions(target="live", mode=ExecMode.PAPER)) == (
        str(tmp_path / "k.json"))


def test_instance_lock_refuses_a_second_process(tmp_path: Any) -> None:
    from sigcup.app import InstanceLock

    a, b = InstanceLock(tmp_path / "x.lock"), InstanceLock(tmp_path / "x.lock")
    a.acquire()
    with pytest.raises(RuntimeError, match="another sigcup app"):
        b.acquire()
    a.release()
    b.acquire()  # free again once released (or once the holder dies)
    b.release()


async def test_local_only_kill_blocks_this_process_but_never_cancels(tmp_path: Any) -> None:
    from sigcup.app import LocalOnlyKill
    from sigcup.core.models import AlertEvent, KillEvent
    from sigcup.ops.kill_switch import KillSwitch
    from sigcup.risk.state import RiskState

    calls: list[str] = []

    class Cancel:
        async def cancel_all(self, tournament_id: str | None = None, *,
                             exchange_id: str | None = None, market_id: str | None = None,
                             max_total_s: float = 120.0) -> int:
            calls.append("cancel")
            return 0

    bus = EventBus()
    sub = bus.subscribe(KillEvent, AlertEvent)
    state = RiskState(tmp_path / "kill.json")
    ks = KillSwitch(state=state, clients={"ops": Cancel()}, tournament_id="t", bus=bus)
    LocalOnlyKill(ks, bus).trigger("reconciliation: unknown open orders: 1", "auto:recon")
    for _ in range(5):
        await asyncio.sleep(0)
    assert ks.active and calls == []
    kinds = []
    while (ev := sub.get_nowait()) is not None:
        kinds.append(type(ev).__name__)
    assert kinds == ["KillEvent", "AlertEvent"]


async def test_startup_book_seed_defers_to_realtime_initial_resync() -> None:
    from types import SimpleNamespace

    from sigcup.app import App

    seeded: list[list[str]] = []

    class Seeder:
        async def seed_markets(self, mids: list[str]) -> int:
            seeded.append(list(mids))
            return len(mids)

    app = App(settings=mock_settings(), options=AppOptions(target="mock", realtime=True,
                                                           initial_seed_wait_s=2.0))
    app.seeder = Seeder()  # type: ignore[assignment]
    app.seed_order = lambda: ["m1", "m2"]  # type: ignore[method-assign]
    app.realtime = SimpleNamespace(  # type: ignore[assignment]
        resync_counts={"initial_subscribe": 1})
    assert await app._startup_book_seed() == 0 and seeded == []  # realtime does it
    app.realtime = None
    app.options.initial_seed_wait_s = 0.05
    assert await app._startup_book_seed() == 2 and seeded == [["m1", "m2"]]  # safety net
    app.options.realtime = False
    seeded.clear()
    assert await app._startup_book_seed() == 2  # no realtime: seed immediately


async def test_start_failure_is_alerted_before_exit(tmp_path: Any) -> None:
    from sigcup.app import App
    from sigcup.core.models import AlertEvent

    def deny(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"code": "INVALID_API_KEY"}})

    settings = mock_settings("http://mock/api/v1", state_file=str(tmp_path / "k.json"))
    opts = AppOptions(target="mock", storage="memory", telegram=False, control_api=False,
                      heartbeat=False, install_signal_handlers=False,
                      transport=httpx.MockTransport(deny))
    app = App(settings=settings, options=opts)
    sub = app.bus.subscribe(AlertEvent)
    with pytest.raises(Exception):  # noqa: B017 - any bootstrap failure
        await app.run()
    titles = []
    while (ev := sub.get_nowait()) is not None:
        assert isinstance(ev, AlertEvent)
        titles.append(ev.title)
    assert "sigcup FAILED TO START" in titles


def test_sniper_all_day_flags() -> None:
    from sigcup.app import sniper_config_from_args
    from sigcup.core.clock import OPEN_AT

    cfg = sniper_config_from_args(OPEN_AT, "23:59", 10)
    assert cfg.rescan_interval_s == 10
    assert cfg.rescan_until == OPEN_AT.replace(hour=23, minute=59)
    import pytest

    with pytest.raises(SystemExit):
        sniper_config_from_args(OPEN_AT, "11:00", None)
    with pytest.raises(SystemExit):
        sniper_config_from_args(OPEN_AT, None, 1)


def _feed(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "sockets_connected": True, "delivering": True, "lagging": False, "healthy": True,
        "silent_for_s": 2.0, "last_broadcast_age_s": 2.0, "last_trade_lag_s": 1.5,
        "topics": 240, "topics_joined": 240, "events_total": {"tournament:market_batch": 9},
        "events_recent": {"tournament:market_batch": 9}}
    base.update(over)
    return base


async def test_status_stops_reporting_a_silent_feed_as_connected() -> None:
    """2026-10-02: ``realtime_connected: true`` for hours while SIG delivered nothing.
    It now follows what the feed delivers, with a ``realtime`` block and one alert per
    state change (silent -> lagging -> recovered)."""
    from types import SimpleNamespace

    from sigcup.app import App
    from sigcup.core.models import AlertEvent

    app = App(settings=mock_settings(), options=AppOptions(target="mock", realtime=True,
                                                           telegram=False))
    sub = app.bus.subscribe(AlertEvent, name="t")
    feed = _feed()
    rt = SimpleNamespace(feed_health=lambda: feed, stats=lambda: {"connected": True})
    app.realtime = rt  # type: ignore[assignment]

    def titles() -> list[str]:
        out = []
        while (e := sub.get_nowait()) is not None:
            assert isinstance(e, AlertEvent)
            out.append(e.title)
        return out

    st = app.status()
    assert st["realtime_connected"] is True and st["realtime"]["healthy"] is True
    assert app.feed_unhealthy() is False
    app._check_feed_health(rt)  # type: ignore[arg-type]
    assert titles() == []

    feed = _feed(delivering=False, healthy=False, silent_for_s=301.0)
    st = app.status()
    assert st["realtime_connected"] is False
    assert st["realtime"]["sockets_connected"] is True and st["realtime"]["silent_for_s"] == 301.0
    assert st["realtime"]["events_recent"] == {"tournament:market_batch": 9}
    assert app.feed_unhealthy() is True
    app._check_feed_health(rt)  # type: ignore[arg-type]
    app._check_feed_health(rt)  # type: ignore[arg-type]
    assert titles() == ["SIG live feed is silent"]  # once, not every 5 s

    feed = _feed(lagging=True, healthy=False, last_trade_lag_s=3100.0)
    app._check_feed_health(rt)  # type: ignore[arg-type]
    feed = _feed()
    app._check_feed_health(rt)  # type: ignore[arg-type]
    assert titles() == ["SIG live feed is delivering late", "SIG live feed recovered"]

    app.realtime = None  # realtime never started: unhealthy, nothing to report
    assert app.feed_unhealthy() is True and app.status()["realtime_connected"] is None
    assert app.status()["realtime"] is None


def test_trade_poll_cli_flags() -> None:
    _, opts = options_from_args(parse_args(["--mock"]))
    assert opts.trade_poll is None  # defaults: on, 12 reads/min, no book refresh
    _, opts = options_from_args(parse_args(
        ["--mock", "--trade-poll-reads-per-min", "6",
         "--silent-book-refresh-per-min", "20"]))
    assert opts.trade_poll is not None
    assert opts.trade_poll.reads_per_min == 6 and opts.trade_poll.book_refresh_per_min == 20


async def test_trade_poller_wiring_storage_only_and_book_resync_reason() -> None:
    from types import SimpleNamespace

    from sigcup.app import App
    from sigcup.data.storage import MemoryStorage
    from sigcup.data.trade_poller import TradePollConfig

    app = App(settings=mock_settings(), options=AppOptions(
        target="mock", realtime=True, trade_poll=TradePollConfig(book_refresh_per_min=5)))
    spawned: list[str] = []
    app.supervisor = SimpleNamespace(  # type: ignore[assignment]
        spawn=lambda name, fn, **kw: spawned.append(name), summary=lambda: {})
    app.storage = MemoryStorage()
    app.universe = SimpleNamespace(markets=[])  # type: ignore[assignment]
    app._start_trade_poller(SimpleNamespace())  # type: ignore[arg-type]
    tp = app.trade_poller
    assert tp is not None and spawned == ["trade_poller"]
    assert tp.primed  # MemoryStorage has no table to prime from
    assert tp._active() is True  # realtime not running = feed unhealthy
    asked: list[tuple[str | None, str]] = []
    app.realtime = SimpleNamespace(  # type: ignore[assignment]
        request_resync=lambda mid, reason: asked.append((mid, str(reason))),
        feed_health=lambda: {"healthy": True})
    assert tp._active() is False
    assert tp._request_book is not None
    tp._request_book("388")
    assert asked == [("388", "feed_silent")]
    assert app.status()["realtime"]["trade_poll"]["enabled"] is True
    # reads_per_min 0 = off
    off = App(settings=mock_settings(), options=AppOptions(
        target="mock", realtime=True, trade_poll=TradePollConfig(reads_per_min=0)))
    off.supervisor = app.supervisor
    off._start_trade_poller(SimpleNamespace())  # type: ignore[arg-type]
    assert off.trade_poller is None and spawned == ["trade_poller"]


async def test_priority_books_wiring_status_and_live_tune(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from sigcup.app import App
    from sigcup.data.storage import MemoryStorage
    from sigcup.data.trade_poller import TradePollConfig
    from sigcup.ops.runtime_tuning import RuntimeTuner, TuneTarget

    app = App(settings=mock_settings(), options=AppOptions(
        target="mock", realtime=True, trade_poll=TradePollConfig(book_refresh_per_min=5)))
    spawned: list[str] = []
    app.supervisor = SimpleNamespace(  # type: ignore[assignment]
        spawn=lambda name, fn, **kw: spawned.append(name), summary=lambda: {})
    app.storage = MemoryStorage()
    um = SimpleNamespace(market=SimpleNamespace(market_id="m388"))
    app.universe = SimpleNamespace(  # type: ignore[assignment]
        markets=[], by_exchange=lambda: {"388": um})
    app.sweep_buckets = SimpleNamespace(  # type: ignore[assignment]
        manual_exchanges=lambda: ["388"], summary=lambda: {}, status=lambda: "ok")
    read: list[str] = []

    async def seed_market(mid: str) -> int:
        read.append(mid)
        return 1

    app.seeder = SimpleNamespace(seed_market=seed_market, stats=lambda: {})  # type: ignore[assignment]
    app._start_trade_poller(SimpleNamespace())  # type: ignore[arg-type]
    app._start_priority_books()
    pb, tp = app.priority_books, app.trade_poller
    assert pb is not None and tp is not None
    assert spawned == ["trade_poller", "priority_books"]
    assert await pb.step() == "m388" and read == ["m388"]  # realtime not running
    assert tp._skip_book_markets is not None and tp._skip_book_markets() == {"m388"}
    block = app.status()["realtime"]["priority_books"]
    assert block["enabled"] and block["exchanges"] == 1 and block["reads_last_min"] == 1
    assert block["oldest_book_age_s"] is not None and block["errors"] == 0

    # POST /tune target "app" (the same TuneTarget the app registers).
    from sigcup.data.priority_books import AppTuning
    tuner = RuntimeTuner(tmp_path / "o.json")
    tuner.register(TuneTarget("app", AppTuning, lambda: app.app_tuning,
                              app._apply_app_tuning))
    tuner.tune("app", {"priority_book_reads_per_min": 45, "trade_poll_reads_per_min": 3,
                       "priority_book_extra_exchanges": ["999"]}, reason="test")
    assert pb.tuning.priority_book_reads_per_min == 45 and tp.cfg.reads_per_min == 3
    assert pb.exchanges() == ["388", "999"]
    tuner.tune("app", {"trade_poll_reads_per_min": None}, reason="back to startup value")
    assert tp.cfg.reads_per_min == 12
