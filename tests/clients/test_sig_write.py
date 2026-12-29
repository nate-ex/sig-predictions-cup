"""SigWriteClient tests. respx mocks ONLY: never hit live write endpoints."""

from __future__ import annotations

import json
import random
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
import respx
from pydantic import SecretStr, ValidationError

from sigcup.clients._sig_write import OrderPayload, SigWriteClient
from sigcup.clients.sig_client import DEFAULT_PLACE_TIMEOUT, DEFAULT_TIMEOUT, SigHttp
from sigcup.clients.sig_errors import (
    BadRequest,
    CancelAllIncomplete,
    Conflict,
    LocalRateLimited,
    OrderNotSent,
    OrderStatusUnknown,
    RateLimited,
    RelationshipViolation,
    RequestInFlight,
)
from sigcup.core.models import Action, KeyName, OrderIntent, Side
from sigcup.core.ratelimit import KeyRateLimiter, Kind

BASE = "https://sig.test/api/v1"
TID = "bda92870-621e-47b0-bc3c-3602c5c26f55"
SECRET = "sk_live_WRITE_SECRET_xyz"
KEY = uuid.UUID("11111111-2222-3333-4444-555555555555")


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.now += s


def make_writer(ft: FakeTime, rows: list[dict[str, Any]] | None = None,
                **kw: Any) -> SigWriteClient:
    async def hook(row: dict[str, Any]) -> None:
        if rows is not None:
            rows.append(row)

    http = SigHttp(
        key_name=KeyName.SNIPER,
        api_key=SecretStr(SECRET),
        base_url=BASE,
        limiter=KeyRateLimiter("sniper", clock=ft.clock),
        on_api_call=hook,
        sleep=ft.sleep,
        monotonic=ft.clock,
        rng=random.Random(1),
    )
    return SigWriteClient(http, TID, **kw)


def order(eid: str = "293", price: float = 0.42, **kw: Any) -> OrderPayload:
    return OrderPayload(exchange_id=eid, side=Side.YES, action=Action.BUY, quantity=100,
                        price=price, **kw)


ALL = {"fullNotionalCost": 42, "effectiveEntryCost": 40, "collateralSavings": 2,
       "relationshipIds": ["9e0f0c39-1e9b-4e0c-8a43-1d1b2c3d4e5f"], "componentId": "c1",
       "guaranteedPayoutFloorAfter": 5, "outstandingAdvanceAfter": 2,
       "collateralRepayment": 0, "netBuyingPowerImpact": -40}


def ack(eid: str = "293", **kw: Any) -> dict[str, Any]:
    base = {"orderId": 1001, "exchangeId": eid, "open": True, "remainingQuantity": 60,
            "action": "buy", "side": "yes", "price": 0.42, "quantity": 100,
            "terminalReasonCode": None, "quantityTraded": 40, "totalCost": 16.8,
            "fillPrice": 0.42, "all": ALL}
    return {**base, **kw}


def err(code: str, msg: str = "x", details: dict[str, Any] | None = None) -> dict[str, Any]:
    e: dict[str, Any] = {"code": code, "message": msg}
    if details is not None:
        e["details"] = details
    return {"error": e}


def bodies(route: respx.Route) -> list[dict[str, Any]]:
    return [json.loads(c.request.content) for c in route.calls]


# --------------------------------------------------------------------------------------
# Payload
# --------------------------------------------------------------------------------------


def test_payload_rejects_off_tick_and_market_prices() -> None:
    for bad in (0.421, 1.0, 0.0, 0.999):
        with pytest.raises(ValidationError):
            order(price=bad)
    with pytest.raises(ValidationError):
        order(expiration=datetime(2026, 10, 1, 12))  # naive
    with pytest.raises(ValidationError):
        OrderPayload(exchange_id="1", side=Side.YES, action=Action.BUY, quantity=0, price=0.5)


def test_payload_body_and_from_intent() -> None:
    exp = datetime(2026, 10, 1, 16, 5, tzinfo=UTC)
    body = order(expiration=exp).to_body(TID)
    assert body == {"exchangeId": "293", "side": "yes", "action": "buy", "quantity": 100,
                    "price": 0.42, "tournamentId": TID,
                    "expirationDate": "2026-10-01T16:05:00.000Z"}
    intent = OrderIntent(bot=KeyName.SNIPER, strategy="sniper", exchange_id="5", market_id="6",
                         side=Side.NO, action=Action.SELL, quantity=3, price=0.3)
    p = OrderPayload.from_intent(intent)
    assert (p.exchange_id, p.side, p.action, p.quantity, p.price) == ("5", Side.NO,
                                                                     Action.SELL, 3, 0.3)


# --------------------------------------------------------------------------------------
# Single order
# --------------------------------------------------------------------------------------


@respx.mock
async def test_place_order_success_parses_canonical_and_all() -> None:
    route = respx.post(f"{BASE}/orders").mock(
        return_value=httpx.Response(200, json=ack(action="buy", side="no", price=0.58))
    )
    a = await make_writer(FakeTime()).place_order(order(), KEY)
    (body,) = bodies(route)
    assert body["idempotencyKey"] == str(KEY) and body["tournamentId"] == TID
    assert body["price"] == 0.42 and "expirationDate" not in body
    assert a.order_id == "1001" and a.side is Side.NO and a.price == 0.58
    assert a.remaining_quantity == 60 and a.quantity_traded == 40
    assert a.all is not None and a.all.collateral_savings == 2
    assert a.all.relationship_ids == ["9e0f0c39-1e9b-4e0c-8a43-1d1b2c3d4e5f"]


@respx.mock
async def test_place_order_502_retries_with_same_key() -> None:
    ft = FakeTime()
    route = respx.post(f"{BASE}/orders").mock(side_effect=[
        httpx.Response(502, json=err("ORDER_STATUS_UNKNOWN")),
        httpx.Response(200, json=ack()),
    ])
    a = await make_writer(ft).place_order(order(), KEY)
    assert a.order_id == "1001"
    b = bodies(route)
    assert len(b) == 2 and b[0] == b[1] and b[0]["idempotencyKey"] == str(KEY)


@respx.mock
async def test_place_order_502_bounded_raises_unknown() -> None:
    respx.post(f"{BASE}/orders").mock(
        return_value=httpx.Response(502, json=err("ORDER_STATUS_UNKNOWN"))
    )
    with pytest.raises(OrderStatusUnknown):
        await make_writer(FakeTime()).place_order(order(), KEY)
    assert respx.calls.call_count == 4


@respx.mock
async def test_place_order_network_error_is_unknown_after_retries() -> None:
    route = respx.post(f"{BASE}/orders").mock(side_effect=httpx.ReadTimeout("t"))
    with pytest.raises(OrderStatusUnknown) as ei:
        await make_writer(FakeTime()).place_order(order(), KEY)
    assert ei.value.details["cause"] == "SigNetworkError"
    b = bodies(route)
    assert len(b) == 4 and all(x == b[0] for x in b)


@respx.mock
async def test_place_order_request_in_flight_polls_same_key_same_payload() -> None:
    ft = FakeTime()
    route = respx.post(f"{BASE}/orders").mock(side_effect=[
        httpx.Response(409, json=err("REQUEST_IN_FLIGHT")),
        httpx.Response(409, json=err("REQUEST_IN_FLIGHT")),
        httpx.Response(200, json=ack()),
    ])
    a = await make_writer(ft).place_order(order(), KEY)
    assert a.order_id == "1001"
    assert ft.sleeps == [1.5, 3.0]  # short polls, not SIG's full 90 s lease
    b = bodies(route)
    assert len(b) == 3 and all(x == b[0] for x in b)
    assert b[0]["idempotencyKey"] == str(KEY)  # never a new key


@respx.mock
async def test_place_order_request_in_flight_exhausted_is_unknown_quickly() -> None:
    ft = FakeTime()
    route = respx.post(f"{BASE}/orders").mock(
        return_value=httpx.Response(409, json=err("REQUEST_IN_FLIGHT")))
    with pytest.raises(OrderStatusUnknown) as ei:
        await make_writer(ft).place_order(order(), KEY)
    assert ei.value.details["cause"] == "RequestInFlight"
    assert ft.sleeps == [1.5, 3.0, 6.0] and sum(ft.sleeps) < 15
    b = bodies(route)
    assert len(b) == 4 and all(x == b[0] for x in b)


@respx.mock
async def test_place_order_network_then_in_flight_then_replay_same_key() -> None:
    """The live failure chain: a slow write times out client-side, the retry hits the
    still-running original (409), the next poll gets the stored response."""
    ft = FakeTime()
    route = respx.post(f"{BASE}/orders").mock(side_effect=[
        httpx.ReadTimeout("slow"),
        httpx.Response(409, json=err("REQUEST_IN_FLIGHT")),
        httpx.Response(200, json=ack()),
    ])
    a = await make_writer(ft).place_order(order(), KEY)
    assert a.order_id == "1001"
    b = bodies(route)
    assert len(b) == 3 and all(x == b[0] for x in b)
    assert sum(ft.sleeps) < 3


@respx.mock
async def test_place_order_connect_error_never_sent_is_definitive() -> None:
    route = respx.post(f"{BASE}/orders").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(OrderNotSent) as ei:
        await make_writer(FakeTime()).place_order(order(), KEY)
    assert not isinstance(ei.value, OrderStatusUnknown)
    assert ei.value.code == "NETWORK_NOT_SENT" and ei.value.details["cause"] == "ConnectError"
    b = bodies(route)
    assert len(b) == 3 and all(x == b[0] for x in b)


@respx.mock
async def test_place_order_pool_timeout_then_ok() -> None:
    route = respx.post(f"{BASE}/orders").mock(side_effect=[
        httpx.PoolTimeout("busy"), httpx.ConnectTimeout("slow dns"),
        httpx.Response(200, json=ack()),
    ])
    a = await make_writer(FakeTime()).place_order(order(), KEY)
    assert a.order_id == "1001" and route.call_count == 3


@respx.mock
async def test_place_order_connect_error_after_uncertain_attempt_is_unknown() -> None:
    respx.post(f"{BASE}/orders").mock(side_effect=[
        httpx.ReadTimeout("slow"),
        httpx.ConnectError("refused"), httpx.ConnectError("refused"),
        httpx.ConnectError("refused"),
    ])
    with pytest.raises(OrderStatusUnknown):  # the first attempt may have placed it
        await make_writer(FakeTime()).place_order(order(), KEY)


@respx.mock
async def test_place_order_write_budget_bounds_uncertain_retries() -> None:
    ft = FakeTime()

    def slow_502(_req: httpx.Request) -> httpx.Response:
        ft.now += 35.0  # each attempt takes 35 s
        return httpx.Response(502, json=err("ORDER_STATUS_UNKNOWN"))

    route = respx.post(f"{BASE}/orders").mock(side_effect=slow_502)
    with pytest.raises(OrderStatusUnknown):
        await make_writer(ft).place_order(order(), KEY)
    assert route.call_count == 2  # 70 s >= write_budget_s (60): stop, report UNKNOWN


@respx.mock
async def test_placements_use_long_read_timeout_cancels_default() -> None:
    seen: dict[str, Any] = {}

    def capture(req: httpx.Request) -> httpx.Response:
        seen[req.method] = req.extensions["timeout"]
        if req.method == "DELETE":
            return httpx.Response(200, json={"message": "ok"})
        return httpx.Response(200, json=ack())

    respx.post(f"{BASE}/orders").mock(side_effect=capture)
    respx.delete(f"{BASE}/orders/77").mock(side_effect=capture)
    w = make_writer(FakeTime())
    await w.place_order(order(), KEY)
    await w.cancel_order("77")
    assert seen["POST"]["read"] == DEFAULT_PLACE_TIMEOUT.read == 45.0
    assert seen["POST"]["connect"] == 5.0
    assert seen["DELETE"]["read"] == DEFAULT_TIMEOUT.read == 15.0


@respx.mock
async def test_place_order_409_conflict_not_retried() -> None:
    respx.post(f"{BASE}/orders").mock(return_value=httpx.Response(409, json=err("CONFLICT")))
    with pytest.raises(Conflict):
        await make_writer(FakeTime()).place_order(order(), KEY)
    assert respx.calls.call_count == 1


@respx.mock
async def test_place_order_429_penalizes_and_surfaces() -> None:
    w = make_writer(FakeTime())
    respx.post(f"{BASE}/orders").mock(
        return_value=httpx.Response(429, json=err("RATE_LIMITED"), headers={"Retry-After": "60"})
    )
    with pytest.raises(RateLimited) as ei:
        await w.place_order(order(), KEY)
    assert not isinstance(ei.value, OrderStatusUnknown)
    assert respx.calls.call_count == 1
    assert not w.http.limiter.try_acquire(Kind.WRITE)
    assert not w.http.limiter.try_acquire(Kind.READ)


@respx.mock
async def test_place_order_429_after_unknown_is_unknown() -> None:
    respx.post(f"{BASE}/orders").mock(side_effect=[
        httpx.Response(502, json=err("ORDER_STATUS_UNKNOWN")),
        httpx.Response(429, json=err("RATE_LIMITED")),
    ])
    with pytest.raises(OrderStatusUnknown):
        await make_writer(FakeTime()).place_order(order(), KEY)


@respx.mock
async def test_place_order_400_not_retried() -> None:
    respx.post(f"{BASE}/orders").mock(
        return_value=httpx.Response(400, json=err("VALIDATION_ERROR", "off tick"))
    )
    with pytest.raises(BadRequest) as ei:
        await make_writer(FakeTime()).place_order(order(), KEY)
    assert ei.value.code == "VALIDATION_ERROR" and respx.calls.call_count == 1


@respx.mock
async def test_place_order_503_backoff_then_success() -> None:
    ft = FakeTime()
    respx.post(f"{BASE}/orders").mock(side_effect=[
        httpx.Response(503, json=err("TX_CONFLICT")),
        httpx.Response(503, json=err("SERVICE_UNAVAILABLE")),
        httpx.Response(200, json=ack()),
    ])
    await make_writer(ft).place_order(order(), KEY)
    assert len(ft.sleeps) == 2 and ft.sleeps[0] < ft.sleeps[1] + 0.1


@respx.mock
async def test_place_order_local_rate_limit_sends_nothing() -> None:
    ft = FakeTime()
    w = make_writer(ft, acquire_timeout_s=1.0)
    w.http.limiter.penalize(60)
    route = respx.post(f"{BASE}/orders").mock(return_value=httpx.Response(200, json=ack()))
    with pytest.raises(LocalRateLimited):
        await w.place_order(order(), KEY)
    assert route.call_count == 0


# --------------------------------------------------------------------------------------
# Batch
# --------------------------------------------------------------------------------------


BATCH_207 = {"results": [
    {"index": 0, "ok": True, "status": 200, "data": ack("1")},
    {"index": 1, "ok": False, "status": 403,
     "data": {"error": {"code": "TERMS_NOT_ACKNOWLEDGED", "message": "accept",
                        "details": {"missingDocuments": []}}}},
    {"index": 2, "ok": False, "status": 429, "data": {"code": "RATE_LIMITED", "error": "slow"}},
    {"index": 3, "ok": False, "status": 400,
     "data": {"error": {"code": "VALIDATION_ERROR", "message": "insufficient balance"}}},
]}


@respx.mock
async def test_batch_207_parses_items() -> None:
    route = respx.post(f"{BASE}/orders/batch").mock(
        return_value=httpx.Response(207, json=BATCH_207, headers={"Retry-After": "12"})
    )
    res = await make_writer(FakeTime()).place_batch([order(str(i)) for i in range(4)], KEY)
    (body,) = bodies(route)
    assert body["idempotencyKey"] == str(KEY) and len(body["orders"]) == 4
    assert all(o["tournamentId"] == TID for o in body["orders"])
    assert res.complete and res.http_status == 207 and res.retry_after == 12
    ok, terms, rl, bad = res.items
    assert ok.ok and ok.ack is not None and ok.ack.exchange_id == "1"
    assert terms.error_code == "TERMS_NOT_ACKNOWLEDGED" and not terms.transient
    assert rl.error_code == "RATE_LIMITED" and rl.transient and rl.error_message == "slow"
    assert bad.error_code == "VALIDATION_ERROR" and bad.error_message == "insufficient balance"


@respx.mock
async def test_batch_503_resumes_with_same_key() -> None:
    ft = FakeTime()
    route = respx.post(f"{BASE}/orders/batch").mock(side_effect=[
        httpx.Response(503, json=err("SERVICE_UNAVAILABLE")),
        httpx.Response(200, json={"results": [
            {"index": 0, "ok": True, "status": 200, "data": ack("1")}]}),
    ])
    res = await make_writer(ft).place_batch([order("1")], KEY)
    assert res.complete and res.http_status == 200 and res.attempts == 2
    b = bodies(route)
    assert b[0] == b[1]


@respx.mock
async def test_batch_503_exhausted_returns_incomplete() -> None:
    respx.post(f"{BASE}/orders/batch").mock(
        return_value=httpx.Response(503, json={"results": [
            {"index": 0, "ok": False, "status": 503, "data": {"code": "X", "error": "y"}}]})
    )
    res = await make_writer(FakeTime()).place_batch([order("1")], KEY)
    assert not res.complete and res.http_status == 503 and res.items[0].transient


@respx.mock
async def test_batch_502_all_unknown_retries_then_incomplete() -> None:
    body = {"results": [{"index": 0, "ok": False, "status": 502,
                         "data": {"code": "ORDER_STATUS_UNKNOWN", "error": "?"}}]}
    route = respx.post(f"{BASE}/orders/batch").mock(return_value=httpx.Response(502, json=body))
    res = await make_writer(FakeTime()).place_batch([order("1")], KEY)
    assert not res.complete and res.error_code == "ORDER_STATUS_UNKNOWN"
    assert res.items[0].unknown and route.call_count == 4


@respx.mock
async def test_batch_key_429_raises_engine_429_returns() -> None:
    respx.post(f"{BASE}/orders/batch").mock(
        return_value=httpx.Response(429, json=err("RATE_LIMITED"))
    )
    with pytest.raises(RateLimited):
        await make_writer(FakeTime()).place_batch([order("1")], KEY)

    respx.post(f"{BASE}/orders/batch").mock(return_value=httpx.Response(429, json={"results": [
        {"index": 0, "ok": False, "status": 429, "data": {"code": "RATE_LIMITED", "error": "e"}}
    ]}))
    res = await make_writer(FakeTime()).place_batch([order("1")], KEY)
    assert not res.complete and res.http_status == 429


BATCH_OK = {"results": [{"index": 0, "ok": True, "status": 200, "data": ack("1")}]}


@respx.mock
async def test_batch_in_flight_polls_same_key_then_replays() -> None:
    ft = FakeTime()
    route = respx.post(f"{BASE}/orders/batch").mock(side_effect=[
        httpx.ReadTimeout("slow batch"),
        httpx.Response(409, json=err("REQUEST_IN_FLIGHT")),
        httpx.Response(200, json=BATCH_OK),
    ])
    res = await make_writer(ft).place_batch([order("1")], KEY)
    assert res.complete and res.items[0].ack is not None
    b = bodies(route)
    assert len(b) == 3 and all(x == b[0] for x in b)
    assert 90.0 not in ft.sleeps and sum(ft.sleeps) < 3


@respx.mock
async def test_batch_in_flight_exhausted_raises_after_short_schedule() -> None:
    ft = FakeTime()
    route = respx.post(f"{BASE}/orders/batch").mock(
        return_value=httpx.Response(409, json=err("REQUEST_IN_FLIGHT")))
    with pytest.raises(RequestInFlight):
        await make_writer(ft).place_batch([order("1")], KEY)
    assert ft.sleeps == [1.5, 3.0, 6.0] and route.call_count == 4


@respx.mock
async def test_batch_connect_error_never_sent_raises_not_sent() -> None:
    route = respx.post(f"{BASE}/orders/batch").mock(side_effect=httpx.ConnectError("x"))
    with pytest.raises(OrderNotSent):
        await make_writer(FakeTime()).place_batch([order("1")], KEY)
    assert route.call_count == 3


@respx.mock
async def test_batch_connect_error_after_uncertain_returns_incomplete() -> None:
    respx.post(f"{BASE}/orders/batch").mock(side_effect=[
        httpx.Response(503, json=err("SERVICE_UNAVAILABLE")),  # budget stop: some placed
        httpx.ConnectError("x"), httpx.ConnectError("x"), httpx.ConnectError("x"),
    ])
    res = await make_writer(FakeTime()).place_batch([order("1")], KEY)
    assert not res.complete and res.error_code == "NETWORK_ERROR"


@respx.mock
async def test_batch_uses_long_read_timeout() -> None:
    seen: list[Any] = []

    def capture(req: httpx.Request) -> httpx.Response:
        seen.append(req.extensions["timeout"])
        return httpx.Response(200, json=BATCH_OK)

    respx.post(f"{BASE}/orders/batch").mock(side_effect=capture)
    await make_writer(FakeTime()).place_batch([order("1")], KEY)
    assert seen[0]["read"] == 45.0


@respx.mock
async def test_batch_size_limits() -> None:
    w = make_writer(FakeTime())
    with pytest.raises(ValueError):
        await w.place_batch([order(str(i)) for i in range(51)], KEY)
    with pytest.raises(ValueError):
        await w.place_batch([], KEY)


# --------------------------------------------------------------------------------------
# Multi-leg
# --------------------------------------------------------------------------------------


@respx.mock
async def test_multi_leg_success_and_constraint() -> None:
    rc = uuid.uuid4()
    route = respx.post(f"{BASE}/orders/multi-leg").mock(return_value=httpx.Response(200, json={
        "results": [{"index": 1, "data": ack("2")}, {"index": 0, "data": ack("1")}]}))
    acks = await make_writer(FakeTime()).place_multi_leg([order("1"), order("2")], KEY, rc)
    assert [a.exchange_id for a in acks] == ["1", "2"]
    (body,) = bodies(route)
    assert body["relationshipConstraint"] == str(rc) and len(body["legs"]) == 2


@respx.mock
async def test_multi_leg_relationship_violation_and_limits() -> None:
    respx.post(f"{BASE}/orders/multi-leg").mock(
        return_value=httpx.Response(422, json=err("RELATIONSHIP_VIOLATION"))
    )
    w = make_writer(FakeTime())
    with pytest.raises(RelationshipViolation):
        await w.place_multi_leg([order("1"), order("2")], KEY)
    with pytest.raises(ValueError):
        await w.place_multi_leg([order(str(i)) for i in range(11)], KEY)
    with pytest.raises(ValueError):
        await w.place_multi_leg([order("1"), order("1")], KEY)


# --------------------------------------------------------------------------------------
# Cancels
# --------------------------------------------------------------------------------------


@respx.mock
async def test_cancel_order_ok_and_already_closed() -> None:
    respx.delete(f"{BASE}/orders/1").mock(return_value=httpx.Response(
        200, json={"orderId": 1, "tournamentId": TID, "message": "Order cancelled"}))
    respx.delete(f"{BASE}/orders/2").mock(return_value=httpx.Response(409, json=err("CONFLICT")))
    w = make_writer(FakeTime())
    r1 = await w.cancel_order("1")
    r2 = await w.cancel_order("2")
    assert r1.cancelled and not r1.already_closed
    assert r2.already_closed and not r2.cancelled


@respx.mock
async def test_cancel_order_503_then_ok() -> None:
    respx.delete(f"{BASE}/orders/1").mock(side_effect=[
        httpx.Response(503, json=err("SERVICE_UNAVAILABLE")),
        httpx.Response(200, json={"orderId": 1, "tournamentId": TID, "message": "ok"}),
    ])
    assert (await make_writer(FakeTime()).cancel_order("1")).cancelled


@respx.mock
async def test_cancel_all_loops_503_until_200_and_sums() -> None:
    ft = FakeTime()
    route = respx.post(f"{BASE}/orders/cancel-all").mock(side_effect=[
        httpx.Response(503, json=err("SERVICE_UNAVAILABLE", "paused", {"cancelled": 3})),
        httpx.Response(503, json=err("SERVICE_UNAVAILABLE", "paused", {"cancelled": 2})),
        httpx.Response(200, json={"cancelled": 1}),
    ])
    total = await make_writer(ft).cancel_all()
    assert total == 6 and route.call_count == 3
    assert all(b == {"tournamentId": TID} for b in bodies(route))


@respx.mock
async def test_cancel_all_scoped_body_and_429_keeps_going() -> None:
    ft = FakeTime()
    route = respx.post(f"{BASE}/orders/cancel-all").mock(side_effect=[
        httpx.Response(429, json=err("RATE_LIMITED")),
        httpx.Response(200, json={"cancelled": 4}),
    ])
    total = await make_writer(ft).cancel_all(exchange_id="36")
    assert total == 4
    assert bodies(route)[0] == {"tournamentId": TID, "exchangeId": "36"}
    assert sum(ft.sleeps) >= 60  # waited out the penalty box


@respx.mock
async def test_cancel_all_time_budget_exhausted() -> None:
    respx.post(f"{BASE}/orders/cancel-all").mock(
        return_value=httpx.Response(503, json=err("SERVICE_UNAVAILABLE", "p", {"cancelled": 1}))
    )
    with pytest.raises(CancelAllIncomplete) as ei:
        await make_writer(FakeTime()).cancel_all(max_total_s=10)
    assert ei.value.cancelled_so_far >= 2


@respx.mock
async def test_cancel_all_validation() -> None:
    w = make_writer(FakeTime())
    with pytest.raises(ValueError):
        await w.cancel_all(exchange_id="1", market_id="2")
    respx.post(f"{BASE}/orders/cancel-all").mock(
        return_value=httpx.Response(403, json=err("FORBIDDEN"))
    )
    with pytest.raises(Exception, match="FORBIDDEN"):
        await w.cancel_all()


@respx.mock
async def test_write_rows_redacted() -> None:
    rows: list[dict[str, Any]] = []
    respx.post(f"{BASE}/orders").mock(return_value=httpx.Response(200, json=ack()))
    await make_writer(FakeTime(), rows).place_order(order(), KEY)
    assert len(rows) == 1 and SECRET not in json.dumps(rows, default=str)
    assert rows[0]["request_body"]["idempotencyKey"] == str(KEY)
    assert rows[0]["method"] == "POST" and rows[0]["key_name"] == "sniper"


@respx.mock
async def test_place_order_409_after_unknown_is_unknown_not_rejected() -> None:
    """Review fix: a 409 following a 502 may mean the first attempt WAS placed (engine
    'duplicate command'); it must surface as OrderStatusUnknown, never a rejection."""
    respx.post(f"{BASE}/orders").mock(side_effect=[
        httpx.Response(502, json=err("ORDER_STATUS_UNKNOWN")),
        httpx.Response(409, json=err("CONFLICT")),
    ])
    with pytest.raises(OrderStatusUnknown):
        await make_writer(FakeTime()).place_order(order(), KEY)
    assert respx.calls.call_count == 2
