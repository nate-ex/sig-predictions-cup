"""End to end: the full app against the in-process mock SIG server.

Scenario (sigcup.mock.scenario): real 237-market snapshot, six verified exchanges with
fake Kalshi/Polymarket quotes on the bus (four with ~0.13 edges: two YES, two NO; two
without edge), mock opening ~12 s after start, sniper firing 1.5 s early so the
"not open yet" retry path runs.

- ``test_paper_run``: orders go through risk and are paper-logged; nothing reaches SIG.
- ``test_mock_live_run``: orders go to the MOCK; fills update exposure; reconciliation
  matches; the kill switch cancels every open order on the mock and blocks new intents.
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest

from sigcup.app import App, LocalOnlyKill
from sigcup.core.models import (
    Action,
    ExecMode,
    KeyName,
    OrderIntent,
    OrderStatus,
    RejectReason,
    Side,
    Speed,
)
from sigcup.data.storage import MemoryStorage
from sigcup.mock.scenario import Scenario, build_mock_app, build_scenario, mock_state_for
from sigcup.mock.server import ME, MockState, create_app

BASE = "http://mock/api/v1"


async def _run(mode: ExecMode, tmp_path: Path) -> tuple[App, MockState, Scenario, Any]:
    sc = build_scenario(open_in_s=10.0)
    state = mock_state_for(sc)
    transport = httpx.ASGITransport(app=create_app(state))
    app = build_mock_app(sc, mode=mode, base_url=BASE, state_dir=tmp_path,
                         transport=transport)
    # An order "orphaned" by a previous run: LIVE startup must cancel it, PAPER must not.
    orphan_ex = next(leg.exchange_id for leg in sc.legs if leg.expected == "none")
    state.engine.place(ME, state.engine.parse_order(
        {"exchangeId": orphan_ex, "side": "yes", "action": "buy", "quantity": 10,
         "price": 0.01}), enforce_open=False)
    sc.start_quotes(app.bus, every_s=1.0)
    await app.start()
    orphans_after_start = len(state.engine.open_orders(ME))
    app.errors.append(f"orphans_after_start={orphans_after_start}")
    assert app.supervisor is not None
    summary = await asyncio.wait_for(app.supervisor.wait("sniper"), timeout=60)
    await asyncio.sleep(1.2)  # let the REST fill poller + exposure feeder catch up
    return app, state, sc, summary


def _common_asserts(app: App, sc: Scenario) -> None:
    assert app.universe is not None and len(app.universe.markets) == 237
    assert len(app.books) == 237  # REST seed
    assert app.fv is not None
    fvs = app.fv.snapshot()
    assert set(fvs) == {leg.exchange_id for leg in sc.legs}
    for leg in sc.legs:
        assert fvs[leg.exchange_id].p == pytest.approx(leg.ext_fv, abs=0.01)
        assert fvs[leg.exchange_id].confidence >= 0.7
    # Full seeds/resyncs read the tradable (verified) markets first.
    verified = {leg.market_id for leg in sc.legs}
    assert set(app.seed_order()[: len(verified)]) == verified


async def test_paper_run(tmp_path: Path) -> None:
    app, state, sc, summary = await _run(ExecMode.PAPER, tmp_path)
    try:
        _common_asserts(app, sc)
        assert app.mode_label() == "paper"
        edged = {leg.exchange_id for leg in sc.legs if leg.expected != "none"}
        traded = {o.exchange_id for o in summary.orders}
        assert traded == edged
        assert all(o.status == "paper" for o in summary.orders)
        # Nothing reached the mock: paper never cancels real orders (the orphan stays)
        # and no orders or fills of ours were added.
        assert "orphans_after_start=1" in app.errors
        assert len(state.engine.open_orders(ME)) == 1
        assert not [f for f in state.engine.state.fills if f.profile_id == ME]
        assert not dict(state.engine.positions(ME))
        storage = app.storage
        assert isinstance(storage, MemoryStorage)
        recs = list(storage.orders.values())
        assert recs and all(r.status is OrderStatus.PAPER for r in recs)
        # Decisions are logged as "decision" events (risk manager); see report.
        assert any(r["kind"] == "decision" for r in storage.tables["events"])
        assert storage.tables["sniper_candidates"]
        assert storage.tables["fair_values"]

        # PAPER can never send: the executor holds no write clients at all.
        assert app.executor is not None and app.executor._clients == {}
        # A paper process next to the live one sees the live process's orders as
        # "unknown": its automatic kill blocks only itself and cancels NOTHING real.
        assert isinstance(app.auto_kill, LocalOnlyKill)
        state.engine.place(ME, state.engine.parse_order(
            {"exchangeId": sc.legs[0].exchange_id, "side": "yes", "action": "buy",
             "quantity": 10, "price": 0.01}), enforce_open=False)
        assert app.reconciler is not None and app.kill_switch is not None
        app.reconciler.confirm_delay_s = 0.0
        res = await app.reconciler.run("test-live-process-order")
        assert res.unknown_orders and res.killed
        await asyncio.sleep(0.2)
        assert app.kill_switch.active  # this paper process is blocked ...
        assert len(state.engine.open_orders(ME)) == 2  # ... and nothing was cancelled
    finally:
        await sc.stop_quotes()
        await app.shutdown()


async def test_mock_live_run(tmp_path: Path) -> None:
    app, state, sc, summary = await _run(ExecMode.LIVE, tmp_path)
    try:
        _common_asserts(app, sc)
        assert app.mode_label() == "live:probe,sniper"
        assert "orphans_after_start=0" in app.errors  # startup cancel-all ran
        assert app.loss_guard is not None and app.loss_guard._external_total is not None
        # not-open retries happened, then orders filled on the mock
        assert summary.not_open_attempts >= 1
        assert any(k.endswith("FORBIDDEN") for k in summary.rejections)
        assert summary.fills
        mock_pos = {ex: state.engine.net_quantity(ME, ex) for ex, _ in state.engine.positions(ME)}
        assert mock_pos
        for leg in sc.legs:
            if leg.expected == "yes":
                assert mock_pos.get(leg.exchange_id, 0) > 0
            elif leg.expected == "no":
                assert mock_pos.get(leg.exchange_id, 0) < 0
            else:
                assert leg.exchange_id not in mock_pos
        # fills updated exposure, and it matches SIG (the mock)
        assert app.exposure is not None
        ours = {k: v.qty for k, v in app.exposure.positions.items() if abs(v.qty) > 1e-9}
        assert ours == pytest.approx(mock_pos)
        snap = app.exposure.snapshot()
        assert snap.capital_at_risk > 0 and snap.strategy_spent.get("sniper", 0) > 0
        assert app.reconciler is not None
        res = await app.reconciler.run("test")
        assert res.ok and not res.drift and not res.unknown_orders
        assert not state.engine.open_orders(ME)

        # Rest one tiny far-from-market bid through the probes gateway, then kill.
        leg = next(lg for lg in sc.legs if lg.expected == "none")
        fv = app.fv.get(leg.exchange_id) if app.fv else None
        assert fv is not None
        intent = OrderIntent(bot=KeyName.PROBES, strategy="probe:e2e", speed=Speed.SLOW,
                             exchange_id=leg.exchange_id, market_id=leg.market_id,
                             side=Side.YES, action=Action.BUY, quantity=10, price=0.05,
                             fair_value=fv.p, reason="e2e resting order")
        decision, record = await app.gateways[KeyName.PROBES].submit(intent)
        assert decision.approved, decision
        assert record is not None and record.status is OrderStatus.RESTING
        assert state.engine.open_orders(ME)

        assert app.kill_switch is not None
        report = await app.kill_switch.engage("e2e test", "test")
        assert report.confirmed
        assert not state.engine.open_orders(ME)  # cancel-all reached the mock
        blocked, rec2 = await app.gateways[KeyName.PROBES].submit(
            intent.model_copy(update={"intent_id": uuid.uuid4()}))
        assert not blocked.approved and RejectReason.KILL_SWITCH in blocked.reasons
        assert rec2 is None
        res2 = await app.reconciler.run("after-kill")
        assert res2.ok and not res2.drift
    finally:
        await sc.stop_quotes()
        await app.shutdown()


async def test_realtime_start_failure_falls_back_to_rest(tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """Token mint failing at startup must not abort the app (in LIVE the startup
    cancel-all already ran): CRITICAL alert, REST fill polling, REST book seed, retry."""
    import sigcup.app as app_mod
    from sigcup.core.models import AlertEvent, AlertLevel

    def failing_minter(*_a: Any, **_k: Any) -> Any:
        async def mint() -> Any:
            raise httpx.ConnectError("realtime token endpoint down")
        return mint

    monkeypatch.setattr(app_mod, "realtime_token_minter", failing_minter)
    sc = build_scenario(open_in_s=600.0)
    state = mock_state_for(sc)
    app = build_mock_app(sc, mode=ExecMode.LIVE, base_url=BASE, state_dir=tmp_path,
                         transport=httpx.ASGITransport(app=create_app(state)),
                         bots=frozenset())
    app.options.realtime = True
    app.options.realtime_start_attempts = 1
    app.options.realtime_retry_s = 3600.0
    alerts = app.bus.subscribe(AlertEvent)
    try:
        await app.start()
        assert app.supervisor is not None
        assert app.fill_poller is not None and "rest_fill_poller" in app.supervisor.tasks
        assert "realtime_retry" in app.supervisor.tasks
        await asyncio.wait_for(app.supervisor.wait("book_seed"), timeout=30)
        assert len(app.books) == 237
        titles = []
        while (ev := alerts.get_nowait()) is not None:
            assert isinstance(ev, AlertEvent)
            titles.append((ev.level, ev.title))
        assert (AlertLevel.CRITICAL, "Realtime feed could not start") in titles
    finally:
        await app.shutdown()
