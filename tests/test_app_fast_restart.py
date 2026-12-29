"""Fast restart (2026-10-03): bounded bot wind-down + one cancel-all per key on a LIVE
stop, manual-bucket markets first in the book seed, flow intel only when consumed,
startup phase timings (incl. the first accepted order)."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sigcup.app import App, AppOptions, Supervisor, mock_settings, options_from_args, parse_args
from sigcup.app_wiring import WiringOptions, flow_needed, start_intel
from sigcup.bots.sweep_buckets import MANUAL_FILE
from sigcup.core.models import (
    Action,
    ExecMode,
    ExternalQuoteEvent,
    KeyName,
    MappingStatus,
    OrderIntent,
    OrderRecord,
    OrderRecordEvent,
    OrderStatus,
    Party,
    Side,
    Speed,
)
from sigcup.mock.scenario import build_scenario
from sigcup.mock.server import ME, MockConfig, MockState
from tests.test_app_wiring import _app, _dr_race, _quote, _wait

# ----------------------------------------------------------------------------- supervisor


async def test_supervisor_stop_grace_interrupts_a_long_wind_down() -> None:
    """A bot's ``finally`` wind-down (one paced cancel per order) used to run to the end
    on stop: ~700 orders outlasted compose's 150 s grace -> SIGKILL."""
    sup = Supervisor(lambda *a: None)
    wound: list[int] = []
    forever = asyncio.Event()

    async def bot() -> None:
        try:
            await forever.wait()
        finally:
            for i in range(10_000):  # paced wind-down
                await asyncio.sleep(0.01)
                wound.append(i)

    sup.spawn("bucket", bot, restart=False)
    await asyncio.sleep(0)
    t0 = asyncio.get_running_loop().time()
    await asyncio.wait_for(sup.stop(grace_s=0.05), 2)
    assert asyncio.get_running_loop().time() - t0 < 1.0
    assert 0 < len(wound) < 100  # it got the grace, then was stopped hard
    assert sup.tasks["bucket"].task is not None and sup.tasks["bucket"].task.done()


async def test_supervisor_stop_without_grace_waits_for_the_wind_down() -> None:
    sup = Supervisor(lambda *a: None)
    wound: list[int] = []

    async def bot() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            for i in range(5):
                await asyncio.sleep(0)
                wound.append(i)

    sup.spawn("bot", bot, restart=False)
    await asyncio.sleep(0)
    await sup.stop()
    assert wound == [0, 1, 2, 3, 4]


# ----------------------------------------------------------------------------- shutdown


class _KS:
    def __init__(self, fail: bool = False, hang: bool = False) -> None:
        self.calls = 0
        self.fail, self.hang = fail, hang

    async def cancel_all_keys(self) -> dict[str, int]:
        self.calls += 1
        if self.hang:
            await asyncio.sleep(3600)
        if self.fail:
            raise RuntimeError("SIG down")
        return {"ops": 700}


def _bare(mode: ExecMode = ExecMode.LIVE, **kw: Any) -> App:
    return App(settings=mock_settings(), options=AppOptions(target="mock", mode=mode, **kw))


@pytest.mark.parametrize(("mode", "kw", "calls"), [
    (ExecMode.LIVE, {}, 1),
    (ExecMode.LIVE, {"shutdown_cancel_all": False}, 0),
    (ExecMode.PAPER, {}, 0),  # a paper process never cancels real orders
    (ExecMode.PAPER, {"read_only": True}, 0),
])
async def test_shutdown_cancel_all_only_for_live(mode: ExecMode, kw: dict[str, Any],
                                                 calls: int) -> None:
    app = _bare(mode, **kw)
    ks = _KS()
    app.kill_switch = ks  # type: ignore[assignment]
    await app._shutdown_cancel_all()
    assert ks.calls == calls


async def test_shutdown_cancel_all_failure_or_timeout_never_blocks_the_stop() -> None:
    app = _bare(shutdown_cancel_timeout_s=0.05)
    app.kill_switch = _KS(fail=True)  # type: ignore[assignment]
    await app._shutdown_cancel_all()  # logged, not raised
    app.kill_switch = _KS(hang=True)  # type: ignore[assignment]
    await asyncio.wait_for(app._shutdown_cancel_all(), 2)


def test_shutdown_cli_flags() -> None:
    _, o = options_from_args(parse_args(["--mock"]))
    assert o.bot_stop_grace_s == 5.0 and o.shutdown_cancel_all is True
    _, o = options_from_args(parse_args(["--mock", "--bot-stop-grace-s", "2",
                                         "--no-shutdown-cancel-all"]))
    assert o.bot_stop_grace_s == 2.0 and o.shutdown_cancel_all is False


# ----------------------------------------------------------------------------- seed order


def _seed_app(tmp_path: Path, bots: frozenset[str]) -> App:
    settings = mock_settings(state_file=str(tmp_path / "kill_switch.json"))
    app = App(settings=settings, options=AppOptions(target="mock", bots=bots))
    mk = [SimpleNamespace(market=SimpleNamespace(
        market_id=f"m{i}", exchanges=[SimpleNamespace(exchange_id=f"e{i}")]))
        for i in range(1, 6)]
    app.universe = SimpleNamespace(markets=mk)  # type: ignore[assignment]
    verified = SimpleNamespace(sig_market_id="m2", status=MappingStatus.VERIFIED)
    app.mapping = SimpleNamespace(rows=lambda: [verified])  # type: ignore[assignment]
    app.exposure = SimpleNamespace(  # type: ignore[assignment]
        expected_positions=lambda: {"e5": 10.0}, open_entries=lambda: [])
    return app


def test_manual_bucket_markets_are_seeded_first_from_the_file(tmp_path: Path) -> None:
    (tmp_path / MANUAL_FILE).write_text(json.dumps([
        {"exchange_id": "e4", "done": False}, {"exchange_id": "e3", "done": True},
        {"exchange_id": "unknown"}]))
    app = _seed_app(tmp_path, frozenset({"bucket", "recycler"}))
    # tier 0: position (e5) + manual bucket (e4), universe order; then verified m2.
    assert app.seed_order() == ["m4", "m5", "m2", "m1", "m3"]
    # Once the bot is built, its own list is used (the file may be stale).
    app.sweep_buckets = SimpleNamespace(manual_exchanges=lambda: ["e1"])  # type: ignore[assignment]
    assert app.seed_order() == ["m1", "m5", "m2", "m3", "m4"]


def test_manual_bucket_priority_needs_the_bucket_bot_and_a_readable_file(
        tmp_path: Path) -> None:
    (tmp_path / MANUAL_FILE).write_text(json.dumps([{"exchange_id": "e4"}]))
    app = _seed_app(tmp_path, frozenset({"recycler"}))
    assert app.seed_order() == ["m5", "m2", "m1", "m3", "m4"]
    (tmp_path / MANUAL_FILE).write_text("{not json")
    app = _seed_app(tmp_path, frozenset({"bucket"}))
    assert app.seed_order() == ["m5", "m2", "m1", "m3", "m4"]  # unreadable: no priority
    (tmp_path / MANUAL_FILE).unlink()
    assert app._manual_bucket_exchanges() == []


# ----------------------------------------------------------------------------- flow intel


@pytest.mark.parametrize(("wiring", "bots", "needed"), [
    (WiringOptions(hot_hours=True), {"recycler", "bucket"}, False),  # live today
    (WiringOptions(hot_hours=True), {"catcher"}, True),
    (WiringOptions(flow_intel=True), set(), True),
    (WiringOptions(leader_intel=True), {"bucket"}, True),
    (WiringOptions(), {"catcher"}, False),
])
def test_flow_intel_only_when_something_consumes_it(wiring: WiringOptions, bots: set[str],
                                                    needed: bool) -> None:
    app = SimpleNamespace(options=SimpleNamespace(wiring=wiring, bots=frozenset(bots)))
    assert flow_needed(app) is needed  # type: ignore[arg-type]


async def test_start_intel_skips_flow_for_hot_hours_without_the_catcher(
        tmp_path: Path) -> None:
    app, _, _ = _app(tmp_path, WiringOptions(hot_hours=True), leaderboard=False,
                     bots=frozenset({"recycler"}))
    app.supervisor = Supervisor(lambda *a: None)
    await start_intel(app)
    assert app.wired.flow_intel is None and app.wired.hot_hours is None
    assert "flow_intel" not in app.supervisor.tasks


# ----------------------------------------------------------------------------- timings


def _rec(status: OrderStatus, key: KeyName = KeyName.EXTRA4) -> OrderRecord:
    return OrderRecord(idempotency_key=uuid.uuid4(), intent_id=uuid.uuid4(), key_name=key,
                       exchange_id="e1", status=status, side=Side.NO, action=Action.BUY,
                       price=0.4, quantity=10)


async def test_first_order_watch_marks_the_first_accepted_order_per_key() -> None:
    app = _bare()
    app._t0_mono = 0.0  # marks are seconds since this
    run = app._watch_first_orders(watch_s=5.0)
    task = asyncio.ensure_future(run())
    await asyncio.sleep(0)
    for rec in (_rec(OrderStatus.PENDING), _rec(OrderStatus.REJECTED),
                _rec(OrderStatus.RESTING), _rec(OrderStatus.RESTING),
                _rec(OrderStatus.FILLED, KeyName.EXTRA2)):
        app.bus.publish_nowait(OrderRecordEvent(record=rec))
    await _wait(lambda: "first_order:extra2" in app.startup_timings, 2)
    t = app.startup_timings
    assert {"first_order", "first_order:extra4", "first_order:extra2"} <= set(t)
    assert t["first_order"] == t["first_order:extra4"]
    first = dict(t)
    app.bus.publish_nowait(OrderRecordEvent(record=_rec(OrderStatus.RESTING)))
    await asyncio.sleep(0.01)
    assert app.startup_timings == first  # recorded once
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert all(s.name != "first_order_watch" for s in app.bus._subs)  # closed


async def test_first_order_watch_gives_up_after_the_window() -> None:
    app = _bare()
    app._t0_mono = 0.0
    await asyncio.wait_for(app._watch_first_orders(watch_s=0.05)(), 2)
    assert "first_order" not in app.startup_timings
    assert all(s.name != "first_order_watch" for s in app.bus._subs)


# ----------------------------------------------------------------------------- e2e (mock)


async def test_live_e2e_startup_timings_and_stop_cancels_resting_orders(
        tmp_path: Path) -> None:
    universe, mapping, rows = _dr_race()
    sc = build_scenario(open_in_s=-60.0, plan=((0.50, 0.50),))
    state = MockState(MockConfig(open_at=sc.open_at, read_limit=100_000,
                                 write_limit=100_000), universe=universe)
    app, _, _ = _app(tmp_path, WiringOptions(), mode=ExecMode.LIVE, live=frozenset({"probe"}),
                     leaderboard=False, bots=frozenset(), sc=sc, state=state,
                     mapping=mapping)
    try:
        await app.start()
        t = app.startup_timings
        assert {"alerts", "storage", "bootstrap", "universe", "seed_books", "risk", "bots",
                "started"} <= set(t)
        assert t["bootstrap"] <= t["risk"] <= t["bots"] <= t["started"]
        assert app.status()["startup"] == t
        dem = next(r for r in rows if r.party is Party.DEM)
        for r in rows:
            await app.bus.publish(ExternalQuoteEvent(quote=_quote(r.kalshi_ticker or "", 0.50)))
        await _wait(lambda: app.fv.get(dem.sig_exchange_id) is not None)  # type: ignore[union-attr]
        fv = app.fv.get(dem.sig_exchange_id)  # type: ignore[union-attr]
        assert fv is not None
        intent = OrderIntent(bot=KeyName.PROBES, strategy="probe:fast-restart",
                             speed=Speed.SLOW, exchange_id=dem.sig_exchange_id,
                             market_id=dem.sig_market_id, side=Side.YES, action=Action.BUY,
                             quantity=10, price=0.05, fair_value=fv.p,
                             reason="fast restart e2e resting order")
        d, rec = await app.gateways[KeyName.PROBES].submit(intent)
        assert d.approved and rec is not None and rec.status is OrderStatus.RESTING
        await _wait(lambda: "first_order:probes" in app.startup_timings)
        assert app.startup_timings["first_order"] >= t["started"]
        assert len(state.engine.open_orders(ME)) == 1
    finally:
        await app.shutdown()
    assert state.engine.open_orders(ME) == []  # one cancel-all per key on the stop


async def test_live_stop_can_leave_orders_resting(tmp_path: Path) -> None:
    universe, mapping, rows = _dr_race()
    sc = build_scenario(open_in_s=-60.0, plan=((0.50, 0.50),))
    state = MockState(MockConfig(open_at=sc.open_at, read_limit=100_000,
                                 write_limit=100_000), universe=universe)
    app, _, _ = _app(tmp_path, WiringOptions(), mode=ExecMode.LIVE, live=frozenset({"probe"}),
                     leaderboard=False, bots=frozenset(), sc=sc, state=state,
                     mapping=mapping)
    app.options.shutdown_cancel_all = False
    try:
        await app.start()
        dem = next(r for r in rows if r.party is Party.DEM)
        for r in rows:
            await app.bus.publish(ExternalQuoteEvent(quote=_quote(r.kalshi_ticker or "", 0.50)))
        await _wait(lambda: app.fv.get(dem.sig_exchange_id) is not None)  # type: ignore[union-attr]
        fv = app.fv.get(dem.sig_exchange_id)  # type: ignore[union-attr]
        assert fv is not None
        d, rec = await app.gateways[KeyName.PROBES].submit(OrderIntent(
            bot=KeyName.PROBES, strategy="probe:fast-restart", speed=Speed.SLOW,
            exchange_id=dem.sig_exchange_id, market_id=dem.sig_market_id, side=Side.YES,
            action=Action.BUY, quantity=10, price=0.05, fair_value=fv.p, reason="e2e"))
        assert d.approved and rec is not None
    finally:
        await app.shutdown()
    assert len(state.engine.open_orders(ME)) == 1


def test_probes_only_flag_adds_the_probes_bot_and_runs_now() -> None:
    from sigcup.app import options_from_args, parse_args

    _, o = options_from_args(parse_args(["--mock", "--probes-only", "P3", "--bots", "recycler"]))
    assert "probes" in o.bots and "recycler" in o.bots
    assert o.probe_config is not None and o.probe_config.only == ("P3",)
    assert o.probe_config.start_at is None and o.probe_config.write_report is False
