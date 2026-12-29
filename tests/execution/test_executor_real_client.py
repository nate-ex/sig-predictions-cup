"""Executor wired to the REAL SigWriteClient over an httpx MockTransport (no network):
proves the wire format, same-key retries on 502, and persist-before-send end to end."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from pydantic import SecretStr

from sigcup.clients._sig_write import SigWriteClient
from sigcup.clients.sig_client import SigHttp
from sigcup.core.models import KeyName, OrderStatus, ResyncRequired
from sigcup.execution.executor import Executor
from sigcup.ops.kill_switch import ConsecutiveUnknownMonitor
from sigcup.risk.gateway import RiskGatedExecutor
from sigcup.risk.manager import RiskManager
from tests.risk.fakes import intent, make_env, no_sleep


def ack_body(body: dict[str, Any], order_id: int = 4242) -> dict[str, Any]:
    return {"orderId": order_id, "exchangeId": body["exchangeId"], "open": True,
            "remainingQuantity": body["quantity"], "action": body["action"],
            "side": body["side"], "price": body["price"], "quantity": body["quantity"],
            "terminalReasonCode": None, "quantityTraded": 0, "totalCost": 0,
            "fillPrice": None, "all": None}


async def test_502_retried_with_same_key_then_ok(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    env.fv.set("100", 0.5)
    seen: list[dict[str, Any]] = []
    persisted_at_send: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        persisted_at_send.append(str(body["idempotencyKey"]) in env.storage.orders)
        assert request.headers["authorization"] == "Bearer test-key"
        if len(seen) == 1:
            return httpx.Response(502, json={"error": {"code": "ORDER_STATUS_UNKNOWN",
                                                       "message": "unconfirmed"}})
        return httpx.Response(200, json=ack_body(body))

    http = SigHttp(key_name=KeyName.SNIPER, api_key=SecretStr("test-key"),
                   base_url="https://mock.invalid/api/v1",
                   transport=httpx.MockTransport(handler), sleep=no_sleep)
    client = SigWriteClient(http, "t-1")
    manager = RiskManager(config=env.config, state=env.state, book=env.book,
                          fair_values=env.fv, mapping=env.mapping, clock=env.clock,
                          limiters={"sniper": http.limiter}, storage=env.storage)
    executor = Executor(clients={"sniper": client}, storage=env.storage, book=env.book,
                        clock=env.clock, tournament_id="t-1", is_blocked=env.kill.is_blocked)
    sink = ConsecutiveUnknownMonitor(env.kill)
    executor.set_unknown_sink(sink)
    gw = RiskGatedExecutor(manager, executor, KeyName.SNIPER)

    d, rec = await gw.submit(intent(qty=10, price=0.40))
    assert d.approved and rec is not None
    assert rec.status is OrderStatus.RESTING and rec.order_id == "4242"
    assert len(seen) == 2 and seen[0] == seen[1]  # identical body, same key
    assert seen[0]["idempotencyKey"] == str(d.idempotency_key)
    assert seen[0]["tournamentId"] == "t-1" and seen[0]["price"] == 0.4
    assert all(persisted_at_send)
    assert sink.count == 0
    await http.aclose()


async def test_persistent_502_becomes_unknown(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    env.fv.set("100", 0.5)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["idempotencyKey"])
        return httpx.Response(502, json={"error": {"code": "ORDER_STATUS_UNKNOWN",
                                                   "message": "x"}})

    http = SigHttp(key_name=KeyName.SNIPER, api_key=SecretStr("test-key"),
                   base_url="https://mock.invalid/api/v1",
                   transport=httpx.MockTransport(handler), sleep=no_sleep)
    executor = Executor(clients={"sniper": SigWriteClient(http, "t-1")}, storage=env.storage,
                        book=env.book, clock=env.clock, tournament_id="t-1")
    sink = ConsecutiveUnknownMonitor(env.kill)
    executor.set_unknown_sink(sink)
    gw = RiskGatedExecutor(env.manager, executor, KeyName.SNIPER)
    _, rec = await gw.submit(intent())
    assert rec is not None and rec.status is OrderStatus.UNKNOWN
    assert len(set(calls)) == 1 and len(calls) >= 2 and sink.count == 1
    assert len(env.book.orders) == 1  # reservation kept
    await http.aclose()


def _wire(env: Any, handler: Any) -> tuple[SigHttp, RiskGatedExecutor, ConsecutiveUnknownMonitor]:
    http = SigHttp(key_name=KeyName.SNIPER, api_key=SecretStr("test-key"),
                   base_url="https://mock.invalid/api/v1",
                   transport=httpx.MockTransport(handler), sleep=no_sleep)
    executor = Executor(clients={"sniper": SigWriteClient(http, "t-1")}, storage=env.storage,
                        book=env.book, clock=env.clock, tournament_id="t-1", bus=env.bus,
                        sleep=no_sleep)
    sink = ConsecutiveUnknownMonitor(env.kill)
    executor.set_unknown_sink(sink)
    return http, RiskGatedExecutor(env.manager, executor, KeyName.SNIPER), sink


async def test_slow_write_timeout_in_flight_then_replay_resolves(tmp_path: Path) -> None:
    """Live failure chain: read timeout -> same-key retry hits the running original
    (409 REQUEST_IN_FLIGHT) -> next poll replays the stored ack. Same key throughout,
    resolved in seconds (was: 90 s sleep per 409)."""
    env = make_env(tmp_path)
    env.fv.set("100", 0.5)
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if len(seen) == 1:
            raise httpx.ReadTimeout("slow write", request=request)
        if len(seen) == 2:
            return httpx.Response(409, json={"error": {"code": "REQUEST_IN_FLIGHT",
                                                       "message": "lease held"}})
        return httpx.Response(200, json=ack_body(body))

    http, gw, sink = _wire(env, handler)
    _, rec = await gw.submit(intent(qty=10, price=0.40))
    assert rec is not None and rec.status is OrderStatus.RESTING and rec.order_id == "4242"
    assert len(seen) == 3 and all(b == seen[0] for b in seen)
    assert sink.count == 0
    await http.aclose()


async def test_connect_error_is_rejected_not_unknown(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    env.fv.set("100", 0.5)
    sub = env.bus.subscribe(ResyncRequired)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    http, gw, sink = _wire(env, handler)
    _, rec = await gw.submit(intent())
    assert rec is not None and rec.status is OrderStatus.REJECTED
    assert rec.error_code == "NETWORK_NOT_SENT"
    assert not env.book.orders and sink.count == 0  # no kill-counter noise
    assert sub.get_nowait() is None
    await http.aclose()


async def test_in_flight_exhausted_is_unknown_and_triggers_reconcile(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    env.fv.set("100", 0.5)
    sub = env.bus.subscribe(ResyncRequired)
    keys: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        keys.append(json.loads(request.content)["idempotencyKey"])
        return httpx.Response(409, json={"error": {"code": "REQUEST_IN_FLIGHT",
                                                   "message": "lease held"}})

    http, gw, sink = _wire(env, handler)
    _, rec = await gw.submit(intent())
    assert rec is not None and rec.status is OrderStatus.UNKNOWN
    assert len(keys) == 4 and len(set(keys)) == 1  # polled with the SAME key only
    assert len(env.book.orders) == 1 and sink.count == 1
    for _ in range(5):
        await asyncio.sleep(0)
    ev = sub.get_nowait()
    assert isinstance(ev, ResyncRequired) and ev.reason == "account_order_unknown"
    await http.aclose()
