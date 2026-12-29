"""Kill switch: engage order of actions, cancel-all retried until 200 on every key,
persistence across restart, triggers, enable."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from sigcup.clients.sig_errors import CancelAllIncomplete, ServiceUnavailable, SigApiError
from sigcup.core.bus import EventBus
from sigcup.core.config import Settings
from sigcup.core.models import AlertEvent, AlertLevel, KillEvent, RejectReason
from sigcup.ops.kill_switch import (
    ConsecutiveUnknownMonitor,
    KillSwitch,
    build_cli_kill,
)
from sigcup.risk.state import RiskState
from tests.risk.fakes import EventLog, FakeWriteClient, intent, make_env, no_sleep


def make_ks(tmp_path: Path, clients: dict[str, Any], **kw: Any) -> tuple[KillSwitch, EventBus,
                                                                          list[float]]:
    bus = EventBus()
    sleeps: list[float] = []

    async def rec(s: float) -> None:
        sleeps.append(s)
        await asyncio.sleep(0)

    from sigcup.data.storage import MemoryStorage

    ks = KillSwitch(state=RiskState(tmp_path / "k.json"), clients=clients, tournament_id="t-1",
                    bus=bus, storage=kw.pop("storage", MemoryStorage()), sleep=rec, **kw)
    return ks, bus, sleeps


async def test_engage_blocks_cancels_every_key_publishes_snapshots_alerts(tmp_path: Path) -> None:
    a, b = FakeWriteClient(name="sniper"), FakeWriteClient(name="ops")
    a.script("cancel_all", 3)
    b.script("cancel_all", 2)
    from sigcup.data.storage import MemoryStorage

    storage = MemoryStorage()
    ks, bus, _ = make_ks(tmp_path, {"sniper": a, "ops": b}, storage=storage,
                         snapshot=lambda: {"capital": 1})
    sub = bus.subscribe(KillEvent, AlertEvent)
    rep = await ks.engage("manual test", "manual:cli")
    assert ks.active and rep.confirmed and rep.cancelled == {"sniper": 3, "ops": 2}
    assert a.calls["cancel_all"][0]["tournament_id"] == "t-1"
    assert b.calls["cancel_all"][0]["tournament_id"] == "t-1"
    first, second = sub.get_nowait(), sub.get_nowait()
    assert isinstance(first, KillEvent) and first.active
    assert isinstance(second, AlertEvent) and second.level is AlertLevel.CRITICAL
    assert storage.tables["kill_switch_log"]
    assert RiskState(tmp_path / "k.json").killed  # survives restart


async def test_cancel_retried_until_ok(tmp_path: Path) -> None:
    c = FakeWriteClient()
    c.script("cancel_all", CancelAllIncomplete(1, None),
             ServiceUnavailable(503, "SERVICE_UNAVAILABLE"),
             SigApiError(429, "RATE_LIMITED", retry_after=7.0),
             SigApiError(403, "FORBIDDEN"), RuntimeError("net"), 4)
    ks, bus, sleeps = make_ks(tmp_path, {"sniper": c})
    sub = bus.subscribe(AlertEvent)
    rep = await ks.engage("x", "t")
    assert rep.confirmed and rep.cancelled == {"sniper": 5}
    assert len(c.calls["cancel_all"]) == 6
    assert 7.0 in sleeps
    alerts = []
    while (e := sub.get_nowait()) is not None:
        alerts.append(e)
    assert any("failing" in getattr(a, "title", "") for a in alerts)


async def test_unconfirmed_cancel_still_alerts_then_confirms(tmp_path: Path) -> None:
    gate = asyncio.Event()

    class Slow:
        async def cancel_all(self, tournament_id: str | None = None, **kw: Any) -> int:
            await gate.wait()
            return 1

    ks, bus, _ = make_ks(tmp_path, {"sniper": Slow()}, confirm_wait_s=0.01)
    sub = bus.subscribe(AlertEvent)
    rep = await ks.engage("x", "t")
    assert not rep.confirmed
    gate.set()
    assert await ks.wait_cancels() == {"sniper": 1}
    for _ in range(3):
        await asyncio.sleep(0)
    titles = []
    while (e := sub.get_nowait()) is not None:
        titles.append(e.title)  # type: ignore[attr-defined]
    assert "Kill: cancel-all now confirmed on every key" in titles
    assert rep.confirmed


async def test_second_round_after_in_flight_orders(tmp_path: Path) -> None:
    c = FakeWriteClient()
    flights = [1, 1, 0, 0]
    ks, _, _ = make_ks(tmp_path, {"sniper": c},
                       in_flight=lambda: flights.pop(0) if flights else 0)
    rep = await ks.engage("x", "t")
    assert rep.confirmed and len(c.calls["cancel_all"]) == 2


async def test_trigger_blocks_immediately_and_shares_engagement(tmp_path: Path) -> None:
    c = FakeWriteClient()
    ks, _, _ = make_ks(tmp_path, {"sniper": c})
    t1 = ks.trigger("a", "auto:test")
    assert ks.state.killed  # before any await
    t2 = ks.trigger("b", "auto:test")
    assert t1 is t2
    await t1
    assert len(c.calls["cancel_all"]) == 1


async def test_kill_blocks_submit(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    env.fv.set("100", 0.5)
    await env.kill.engage("manual", "manual:cli")
    d, rec = await env.gateway.submit(intent())
    assert not d.approved and d.reasons == [RejectReason.KILL_SWITCH] and rec is None
    assert not env.client.calls["place_order"]


async def test_enable_records_reason_and_publishes(tmp_path: Path) -> None:
    ks, bus, _ = make_ks(tmp_path, {"sniper": FakeWriteClient()})
    await ks.engage("x", "t")
    sub = bus.subscribe(KillEvent)
    await ks.enable("Nate reviewed drift", "manual:cli")
    ev = sub.get_nowait()
    assert isinstance(ev, KillEvent) and not ev.active
    assert not ks.active
    assert ks.state.as_dict()["history"][-1]["reason"] == "Nate reviewed drift"
    with pytest.raises(ValueError):
        await ks.enable("", "x")


async def test_state_write_failure_reported(tmp_path: Path) -> None:
    f = tmp_path / "f"
    f.write_text("x")
    ks = KillSwitch(state=RiskState(tmp_path / "ok.json"), clients={}, tournament_id="t",
                    sleep=no_sleep)
    ks.state.path = f / "k.json"
    rep = await ks.engage("x", "t")
    assert ks.state.killed and not rep.state_persisted


@pytest.mark.parametrize(("drift", "kill"), [(2.0, False), (-2.0, False), (2.001, True),
                                             (-2.5, True)])
async def test_clock_drift_trigger(tmp_path: Path, drift: float, kill: bool) -> None:
    ks, _, _ = make_ks(tmp_path, {"sniper": FakeWriteClient()})
    assert ks.check_clock_drift(drift) is kill
    assert ks.state.killed is kill
    if ks._engage_task:
        await ks._engage_task


async def test_consecutive_unknown_threshold(tmp_path: Path) -> None:
    ks, _, _ = make_ks(tmp_path, {"sniper": FakeWriteClient()})
    m = ConsecutiveUnknownMonitor(ks, threshold=5)
    for _ in range(5):
        m.record_unknown("x")
    m.record_definitive()
    for _ in range(5):
        m.record_unknown("x")
    assert not ks.state.killed
    m.record_unknown("x")
    assert ks.state.killed and m.count == 6
    assert ks._engage_task is not None
    await ks._engage_task


async def test_consecutive_unknown_alert_only_when_kill_disabled(tmp_path: Path) -> None:
    """Nate 10-03: over the threshold, alert once per streak and never kill."""
    ks, _, _ = make_ks(tmp_path, {"sniper": FakeWriteClient()})
    sent: list[str] = []
    m = ConsecutiveUnknownMonitor(ks, threshold=2, kill_enabled=False, alert=sent.append)
    for _ in range(6):
        m.record_unknown("x")
    assert not ks.state.killed and ks._engage_task is None
    assert len(sent) == 1 and "kill disabled" in sent[0]
    m.record_definitive()
    for _ in range(3):
        m.record_unknown("y")
    assert len(sent) == 2 and not ks.state.killed


def test_lag_kill_triggers_default_off() -> None:
    from sigcup.core.config import LIMITS_RESTART_ONLY, RiskLimits

    lim = RiskLimits()
    assert lim.clock_drift_kill is False and lim.unknown_status_kill is False
    assert {"clock_drift_kill", "unknown_status_kill"} <= LIMITS_RESTART_ONLY


async def test_watch_state_file_reacts_to_cli(tmp_path: Path) -> None:
    c = FakeWriteClient()
    ks, bus, _ = make_ks(tmp_path, {"sniper": c})
    sub = bus.subscribe(KillEvent)
    cli_state = RiskState(tmp_path / "k.json")
    steps = 0

    async def stepper(_s: float) -> None:
        nonlocal steps
        steps += 1
        if steps == 1:
            cli_state.set_killed("from cli", "manual:cli")
        elif steps == 2:
            cli_state.enable_all("cli enable", "manual:cli")
        else:
            raise asyncio.CancelledError

    ks._sleep = stepper
    with pytest.raises(asyncio.CancelledError):
        await ks.watch_state_file(0.0)
    events = []
    while (e := sub.get_nowait()) is not None:
        events.append(e)
    assert [e.active for e in events if isinstance(e, KillEvent)] == [True, False]
    assert c.calls["cancel_all"]


# ----------------------------------------------------------------- CLI construction


def settings(tmp_path: Path, **kw: Any) -> Settings:
    base: dict[str, Any] = dict(
        _env_file=None, sig_api_key_sniper=SecretStr("k-sniper"),
        sig_api_key_ops=SecretStr("k-ops"), sig_base_url="https://mock.invalid/api/v1",
        kill_switch_state_file=str(tmp_path / "k.json"))
    base.update(kw)
    return Settings(**base)


async def test_build_cli_kill_cancels_all_keys(tmp_path: Path) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.headers["authorization"], json.loads(req.content or b"{}")))
        return httpx.Response(200, json={"cancelled": 1})

    cli = await build_cli_kill(settings(tmp_path, sig_tournament_id="t-9"),
                               transport=httpx.MockTransport(handler), sleep=no_sleep)
    rep = await cli.kill_switch.engage("cli", "manual:cli")
    await cli.aclose()
    assert rep.confirmed
    assert sorted(a for a, _ in seen) == ["Bearer k-ops", "Bearer k-sniper"]
    assert all(b == {"tournamentId": "t-9"} for _, b in seen)


async def test_build_cli_kill_falls_back_to_default_scope(tmp_path: Path) -> None:
    seen: list[tuple[str, Any]] = []
    attempts = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(500, json={"error": {"code": "INTERNAL_ERROR"}})
        attempts["n"] += 1
        seen.append((req.url.path, json.loads(req.content or b"null")))
        if attempts["n"] == 1:
            return httpx.Response(503, json={"error": {"code": "SERVICE_UNAVAILABLE",
                                                       "details": {"cancelled": 2}}})
        return httpx.Response(200, json={"cancelled": 1})

    s = settings(tmp_path, sig_api_key_ops=None)
    cli = await build_cli_kill(s, transport=httpx.MockTransport(handler), sleep=no_sleep)
    assert cli.kill_switch.tournament_id is None
    rep = await cli.kill_switch.engage("cli", "manual:cli")
    await cli.aclose()
    assert rep.confirmed and rep.cancelled == {"sniper": 3}
    assert all(p.endswith("/orders/cancel-all") and b == {} for p, b in seen)


async def test_default_scope_budget_exhausted(tmp_path: Path) -> None:
    from sigcup.clients.sig_client import SigHttp
    from sigcup.core.models import KeyName
    from sigcup.ops.kill_switch import _DefaultScopeCancel

    t = [0.0]

    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    async def adv(s: float) -> None:
        t[0] += 50

    http = SigHttp(key_name=KeyName.OPS, api_key=SecretStr("k"), base_url="https://m.invalid",
                   transport=httpx.MockTransport(handler), sleep=adv, monotonic=lambda: t[0])
    with pytest.raises(CancelAllIncomplete):
        await _DefaultScopeCancel(http).cancel_all(max_total_s=100)
    await http.aclose()


async def test_build_cli_kill_requires_keys(tmp_path: Path) -> None:
    s = settings(tmp_path, sig_api_key_sniper=None, sig_api_key_ops=None)
    with pytest.raises(RuntimeError):
        await build_cli_kill(s)


def test_event_log_helper() -> None:
    log = EventLog()
    log.add("a")
    assert log.kinds() == ["a"]


async def test_kill_clients_have_dedicated_limiters(tmp_path: Path) -> None:
    from sigcup.core.ratelimit import Kind
    from sigcup.ops.kill_switch import build_kill_clients

    s = settings(tmp_path)
    clients, https = build_kill_clients(s, tournament_id="t-1",
                                        transport=httpx.MockTransport(
                                            lambda r: httpx.Response(200, json={"cancelled": 0})))
    assert set(clients) == {"sniper", "ops"}
    limiters = {id(h.limiter) for h in https}
    assert len(limiters) == 2
    # 25/min sustained + burst 5: worst sliding minute = 30, SIG's real limit
    assert all(h.limiter.buckets[Kind.WRITE].capacity == 5 for h in https)
    assert all(h.limiter.buckets[Kind.WRITE].rate * 60 == pytest.approx(25) for h in https)
    for h in https:
        await h.aclose()


async def test_app_clock_drift_alerts_instead_of_killing() -> None:
    """Nate 10-03: the app's own drift measurement lags under load (05:49 ET, 7 h halted
    while chrony was in sync): alert only unless ``clock_drift_kill`` is set."""
    from types import SimpleNamespace

    from sigcup.app import App
    from sigcup.core.config import RiskLimits

    alerts: list[tuple[Any, str, str]] = []
    kills: list[tuple[str, str]] = []
    fake = SimpleNamespace(
        settings=SimpleNamespace(limits=RiskLimits()),
        alert=lambda level, title, body="": alerts.append((level, title, body)),
        auto_kill=SimpleNamespace(trigger=lambda r, a: kills.append((r, a))))
    await App._on_clock_kill(fake, 2.196, "3 NTP servers")  # type: ignore[arg-type]
    assert kills == [] and alerts and "no kill" in alerts[0][1]
    fake.settings.limits = RiskLimits(clock_drift_kill=True)
    await App._on_clock_kill(fake, 2.196, "3 NTP servers")  # type: ignore[arg-type]
    assert kills and kills[0][1] == "auto:clock_drift"
