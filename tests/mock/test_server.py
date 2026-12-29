"""HTTP-level behaviour of the mock SIG API: auth, rate limits, idempotency, batch,
multi-leg, faults, cancel-all scoping, not-open mode, snapshots."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from sigcup.core.clock import FakeClock
from sigcup.mock import FaultKind, MockConfig, MockState, create_app
from sigcup.mock.fixtures import dump_snapshot, generate_universe

T0 = datetime(2026, 10, 1, 16, 0, tzinfo=UTC)
H = {"Authorization": "Bearer mock-sniper"}
EX, EX2, EX3 = "1010", "1011", "1012"  # 1010/1011 = Colorado Senate D/R (market 110/111)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(T0)


@pytest.fixture
def state(clock: FakeClock) -> MockState:
    return MockState(MockConfig(seed_market_maker=False), clock=clock.now)


@pytest.fixture
async def client(state: MockState) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=create_app(state))
    async with httpx.AsyncClient(transport=transport, base_url="http://mock/api/v1") as c:
        yield c


def order(
    ex: str = EX,
    side: str = "yes",
    action: str = "buy",
    qty: int = 10,
    price: float | None = 0.1,
    **kw: Any,
) -> dict[str, Any]:
    body: dict[str, Any] = {"exchangeId": ex, "side": side, "action": action, "quantity": qty}
    if price is not None:
        body["price"] = price
    return {**body, **kw}


def single(**kw: Any) -> dict[str, Any]:
    return {"idempotencyKey": str(uuid.uuid4()), **order(**kw)}


async def admin(c: httpx.AsyncClient, path: str, body: dict[str, Any]) -> httpx.Response:
    return await c.post(f"http://mock/_admin{path}", json=body)


# ---- auth, reads, pagination ----------------------------------------------------------


async def test_auth_required(client: httpx.AsyncClient) -> None:
    r = await client.get("/account")
    assert r.status_code == 401 and r.json()["error"]["code"] == "MISSING_API_KEY"
    r = await client.get("/account", headers={"X-API-Key": "nope"})
    assert r.json()["error"]["code"] == "INVALID_API_KEY"
    r = await client.get("/account", headers={"X-API-Key": "mock-ops"})
    assert r.status_code == 200 and r.json()["balance"] == 100_000


async def test_markets_cursor_pagination(client: httpx.AsyncClient) -> None:
    seen: list[str] = []
    cursor: str | None = None
    while True:
        params = {"limit": "100", **({"cursor": cursor} if cursor else {})}
        r = await client.get("/markets", params=params, headers=H)
        body = r.json()
        seen += [m["id"] for m in body["data"]]
        cursor = body["pagination"]["nextCursor"]
        if not body["pagination"]["hasMore"]:
            break
    assert len(seen) == len(set(seen)) == 237
    titles = {
        m["title"]
        for m in (await client.get("/markets?search=Texas%20Senate", headers=H)).json()["data"]
    }
    assert "Will the Democratic Party win the Texas Senate?" in titles


async def test_tournament_and_bad_tournament_id(
    client: httpx.AsyncClient, state: MockState
) -> None:
    r = await client.get("/tournaments/midterm-elections", headers=H)
    assert r.json()["id"] == state.tournament_id and r.json()["myBalance"] == 100_000
    r = await client.get("/markets", params={"tournamentId": str(uuid.uuid4())}, headers=H)
    assert r.status_code == 403
    r = await client.get("/tournaments/nope", headers=H)
    assert r.status_code == 404 and r.json()["error"]["code"] == "NOT_FOUND"


async def test_prices_limit(client: httpx.AsyncClient) -> None:
    ids = ",".join(str(1000 + i) for i in range(101))
    assert (
        await client.get("/exchanges/prices", params={"ids": ids}, headers=H)
    ).status_code == 400
    r = await client.get("/exchanges/prices", params={"ids": "1000,999999"}, headers=H)
    assert r.json()["missingIds"] == ["999999"] and r.json()["data"][0]["exchangeId"] == "1000"


# ---- orders ---------------------------------------------------------------------------


async def test_off_tick_is_400(client: httpx.AsyncClient) -> None:
    r = await client.post("/orders", json=single(price=0.503), headers=H)
    assert r.status_code == 400 and r.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_canonicalization_reported(client: httpx.AsyncClient) -> None:
    r = await client.post("/orders", json=single(side="yes", action="sell", price=0.7), headers=H)
    b = r.json()
    assert (b["action"], b["side"], b["price"], b["quantity"], b["open"]) == (
        "buy",
        "no",
        0.3,
        10,
        True,
    )


async def test_idempotent_replay_and_conflict(client: httpx.AsyncClient, state: MockState) -> None:
    body = single()
    r1 = await client.post("/orders", json=body, headers=H)
    r2 = await client.post("/orders", json=body, headers=H)
    assert r1.status_code == r2.status_code == 200 and r1.json() == r2.json()
    assert len(state.engine.open_orders()) == 1
    r3 = await client.post("/orders", json={**body, "quantity": 11}, headers=H)
    assert r3.status_code == 409 and r3.json()["error"]["code"] == "CONFLICT"


async def test_502_but_placed_then_same_key_retry(
    client: httpx.AsyncClient, state: MockState
) -> None:
    state.faults.inject(FaultKind.ORDER_STATUS_UNKNOWN, path="/orders")
    body = single()
    r1 = await client.post("/orders", json=body, headers=H)
    assert r1.status_code == 502 and r1.json()["error"]["code"] == "ORDER_STATUS_UNKNOWN"
    assert len(state.engine.open_orders()) == 1  # it WAS placed
    r2 = await client.post("/orders", json=body, headers=H)
    assert r2.status_code == 200 and r2.json()["orderId"] is not None
    assert len(state.engine.open_orders()) == 1  # no duplicate


async def test_pre_handler_faults_place_nothing(
    client: httpx.AsyncClient, state: MockState
) -> None:
    for kind, status, code in [
        (FaultKind.TX_CONFLICT, 503, "TX_CONFLICT"),
        (FaultKind.REQUEST_IN_FLIGHT, 409, "REQUEST_IN_FLIGHT"),
        (FaultKind.SERVICE_UNAVAILABLE, 503, "SERVICE_UNAVAILABLE"),
    ]:
        r = await admin(client, "/faults", {"kind": kind.value, "count": 1, "method": "POST"})
        assert r.status_code == 200
        body = single()
        r = await client.post("/orders", json=body, headers=H)
        assert (r.status_code, r.json()["error"]["code"]) == (status, code)
        assert not state.engine.open_orders()
        assert (await client.post("/orders", json=body, headers=H)).status_code == 200
        await client.post("/orders/cancel-all", json={}, headers=H)


async def test_latency_fault(client: httpx.AsyncClient, state: MockState) -> None:
    state.faults.inject(FaultKind.LATENCY, path="/account", ms=1)
    assert (await client.get("/account", headers=H)).status_code == 200
    assert not state.faults.active()


async def test_rate_limit_429(client: httpx.AsyncClient, clock: FakeClock) -> None:
    for _ in range(30):
        assert (await client.post("/orders/cancel-all", json={}, headers=H)).status_code == 200
    r = await client.post("/orders/cancel-all", json={}, headers=H)
    assert r.status_code == 429 and r.headers["Retry-After"] == "60"
    assert r.json()["error"]["code"] == "RATE_LIMITED"
    # reads are a separate budget, and other keys are independent
    assert (await client.get("/account", headers=H)).status_code == 200
    other = {"X-API-Key": "mock-ops"}
    assert (await client.post("/orders/cancel-all", json={}, headers=other)).status_code == 200
    clock.advance(61)
    assert (await client.post("/orders/cancel-all", json={}, headers=H)).status_code == 200


async def test_injected_429(client: httpx.AsyncClient, state: MockState) -> None:
    state.faults.inject(FaultKind.RATE_LIMIT, 2, path="/account")
    codes = [(await client.get("/account", headers=H)).status_code for _ in range(3)]
    assert codes == [429, 429, 200]


# ---- batch ----------------------------------------------------------------------------


async def test_batch_207_and_replay(client: httpx.AsyncClient, state: MockState) -> None:
    state.engine.ensure_account(state.config.api_keys["mock-sniper"]).balance = 5.0
    body = {
        "idempotencyKey": str(uuid.uuid4()),
        "orders": [order(EX, price=0.1, qty=10), order(EX2, price=0.5, qty=100)],
    }
    r = await client.post("/orders/batch", json=body, headers=H)
    assert r.status_code == 207
    res = r.json()["results"]
    assert res[0]["ok"] and not res[1]["ok"] and res[1]["status"] == 400
    assert res[1]["data"]["error"]["code"] == "INSUFFICIENT_BALANCE"
    r2 = await client.post("/orders/batch", json=body, headers=H)
    assert r2.status_code == 207 and r2.json() == r.json()
    assert len(state.engine.open_orders()) == 1


async def test_batch_all_fail_422_and_validation_400(client: httpx.AsyncClient) -> None:
    body = {"idempotencyKey": str(uuid.uuid4()), "orders": [order("999999")]}
    assert (await client.post("/orders/batch", json=body, headers=H)).status_code == 422
    body = {"idempotencyKey": str(uuid.uuid4()), "orders": [order(), order(price=0.333)]}
    r = await client.post("/orders/batch", json=body, headers=H)
    assert r.status_code == 400 and r.json()["error"]["details"]["index"] == 1


async def test_batch_partial_503_then_resume(client: httpx.AsyncClient, state: MockState) -> None:
    state.faults.inject(FaultKind.BATCH_PARTIAL, path="/orders/batch", after_items=2)
    body = {
        "idempotencyKey": str(uuid.uuid4()),
        "orders": [order(EX), order(EX2), order(EX3), order("1013")],
    }
    r = await client.post("/orders/batch", json=body, headers=H)
    assert r.status_code == 503 and len(state.engine.open_orders()) == 2
    r = await client.post("/orders/batch", json=body, headers=H)
    assert r.status_code == 200 and len(state.engine.open_orders()) == 4
    ids = [x["data"]["orderId"] for x in r.json()["results"]]
    assert len(set(ids)) == 4


async def test_batch_502_but_placed(client: httpx.AsyncClient, state: MockState) -> None:
    state.faults.inject(FaultKind.ORDER_STATUS_UNKNOWN, path="/orders/batch")
    body = {"idempotencyKey": str(uuid.uuid4()), "orders": [order(EX), order(EX2)]}
    r = await client.post("/orders/batch", json=body, headers=H)
    assert r.status_code == 502
    assert r.json()["results"][0]["data"]["code"] == "ORDER_STATUS_UNKNOWN"
    r = await client.post("/orders/batch", json=body, headers=H)
    assert r.status_code == 200 and len(state.engine.open_orders()) == 2


# ---- multi-leg --------------------------------------------------------------------------


async def test_multi_leg_atomic_rollback(client: httpx.AsyncClient, state: MockState) -> None:
    me = state.config.api_keys["mock-sniper"]
    state.engine.ensure_account(me).balance = 10.0
    body = {
        "idempotencyKey": str(uuid.uuid4()),
        "legs": [order(EX, price=0.5, qty=10), order(EX2, price=0.6, qty=10)],
    }
    r = await client.post("/orders/multi-leg", json=body, headers=H)
    assert r.status_code == 400 and r.json()["error"]["details"]["leg"] == 1
    assert not state.engine.open_orders() and state.engine.available(me) == 10.0
    body["idempotencyKey"] = str(uuid.uuid4())
    body["legs"][1]["price"] = 0.45
    r = await client.post("/orders/multi-leg", json=body, headers=H)
    assert r.status_code == 200 and len(r.json()["results"]) == 2


async def test_multi_leg_relationship_and_duplicates(client: httpx.AsyncClient) -> None:
    rels = (await client.get("/relationships", params={"exchangeId": EX}, headers=H)).json()
    rel = rels["data"][0]
    assert {n["exchangeId"] for n in rel["nodes"]} == {EX, EX2}
    body = {
        "idempotencyKey": str(uuid.uuid4()),
        "relationshipConstraint": rel["id"],
        "legs": [order(EX, side="no"), order(EX3, side="no")],
    }
    r = await client.post("/orders/multi-leg", json=body, headers=H)
    assert r.status_code == 422 and r.json()["error"]["code"] == "RELATIONSHIP_VIOLATION"
    body = {"idempotencyKey": str(uuid.uuid4()), "legs": [order(EX), order(EX)]}
    assert (await client.post("/orders/multi-leg", json=body, headers=H)).status_code == 400


# ---- cancel ---------------------------------------------------------------------------


async def test_cancel_all_scoping(client: httpx.AsyncClient, state: MockState) -> None:
    for ex in (EX, EX, EX2, EX3):
        assert (await client.post("/orders", json=single(ex=ex), headers=H)).status_code == 200
    await admin(client, "/counterparty/order", order(EX, price=0.05))  # someone else's
    r = await client.post("/orders/cancel-all", json={"exchangeId": EX}, headers=H)
    assert r.json() == {"cancelled": 2}
    r = await client.post("/orders/cancel-all", json={"marketId": "111"}, headers=H)  # EX2
    assert r.json() == {"cancelled": 1}
    r = await client.post(
        "/orders/cancel-all", json={"exchangeId": EX, "marketId": "110"}, headers=H
    )
    assert r.status_code == 400
    r = await client.post(
        "/orders/cancel-all", json={"tournamentId": state.tournament_id}, headers=H
    )
    assert r.json() == {"cancelled": 1}
    assert len(state.engine.open_orders()) == 1  # counterparty untouched


async def test_cancel_all_503_then_200(client: httpx.AsyncClient, state: MockState) -> None:
    for ex in (EX, EX2, EX3):
        await client.post("/orders", json=single(ex=ex), headers=H)
    state.faults.inject(FaultKind.CANCEL_ALL_PARTIAL, max_cancel=1)
    r = await client.post("/orders/cancel-all", headers=H)
    assert r.status_code == 503 and r.json()["error"]["details"]["cancelled"] == 1
    r = await client.post("/orders/cancel-all", headers=H)
    assert r.status_code == 200 and r.json()["cancelled"] == 2


async def test_delete_order_and_get(client: httpx.AsyncClient) -> None:
    oid = (await client.post("/orders", json=single(), headers=H)).json()["orderId"]
    assert (await client.get(f"/orders/{oid}", headers=H)).json()["open"] is True
    assert (await client.delete(f"/orders/{oid}", headers=H)).status_code == 200
    assert (await client.delete(f"/orders/{oid}", headers=H)).status_code == 409
    r = await client.get("/orders", params={"status": "closed"}, headers=H)
    assert [o["id"] for o in r.json()["data"]] == [oid]


# ---- not-open, counterparty fills, portfolio -----------------------------------------


async def test_not_open_mode(client: httpx.AsyncClient, clock: FakeClock) -> None:
    open_at = clock.now() + timedelta(seconds=30)
    await admin(client, "/open-time", {"openAt": open_at.isoformat()})
    r = await client.post("/orders", json=single(), headers=H)
    assert r.status_code == 403 and r.json()["error"]["code"] == "FORBIDDEN"
    assert "not started" in r.json()["error"]["message"]
    body = {"idempotencyKey": str(uuid.uuid4()), "orders": [order()]}
    assert (await client.post("/orders/batch", json=body, headers=H)).status_code == 403
    assert (await client.get(f"/exchanges/{EX}/orderbook", headers=H)).status_code == 200
    clock.advance(31)
    assert (await client.post("/orders", json=single(), headers=H)).status_code == 200


async def test_counterparty_fills_us_and_portfolio(client: httpx.AsyncClient) -> None:
    await client.post("/orders", json=single(price=0.4, qty=10), headers=H)
    r = await admin(
        client, "/counterparty/order", order(EX, side="yes", action="sell", price=0.4, qty=10)
    )
    assert r.json()["quantityTraded"] == 10
    pos = (
        await client.get("/tournaments/midterm-elections/portfolio/positions", headers=H)
    ).json()["positions"]
    assert pos[0]["exchangeId"] == EX and pos[0]["quantity"] == 10
    fills = (await client.get("/tournaments/midterm-elections/portfolio/fills", headers=H)).json()[
        "data"
    ]
    assert fills[0]["quantity"] == 10 and fills[0]["price"] == 0.4
    trades = (await client.get(f"/exchanges/{EX}/trades", headers=H)).json()["data"]
    assert trades[0]["size"] == 10
    lb = (await client.get("/tournaments/midterm-elections/leaderboard", headers=H)).json()
    assert lb["myRank"] is not None and lb["total"] == 2


async def test_mm_requote_admin(client: httpx.AsyncClient) -> None:
    r = await admin(
        client,
        "/mm/quotes",
        {"exchangeId": EX, "fairValue": 0.6, "spread": 0.02, "levels": 2, "depth": 100},
    )
    assert r.json()["bids"][0] == {"price": 0.59, "quantity": 100.0}
    book = (await client.get("/markets/110/orderbook", headers=H)).json()
    assert book["exchanges"][0]["asks"][0]["price"] == 0.61
    snap = (await client.get("http://mock/_admin/snapshot")).json()
    assert snap["openOrders"] == 4


async def test_realtime_token_dummy(client: httpx.AsyncClient) -> None:
    r = await client.post("/realtime/token", headers=H)
    assert r.status_code == 200 and r.json()["channels"]["user"].startswith("user:")


async def test_snapshot_round_trip(tmp_path: Path, clock: FakeClock) -> None:
    uni = generate_universe()
    uni.markets = uni.markets[:5]
    path = tmp_path / "snap.json"
    dump_snapshot(uni, path)
    st = MockState(MockConfig(snapshot_path=str(path)), clock=clock.now)
    transport = httpx.ASGITransport(app=create_app(st))
    async with httpx.AsyncClient(transport=transport, base_url="http://mock") as c:
        r = await c.get("/markets", params={"limit": 100}, headers=H)  # root path also served
        assert r.json()["pagination"]["total"] == 5
        assert (await c.get("/exchanges/1000/orderbook", headers=H)).json()["bestBid"] is not None


# ---- review regressions -----------------------------------------------------------------


async def test_order_fills_are_outcome_signed(client: httpx.AsyncClient) -> None:
    r = (await client.post("/orders", json=single(side="no", price=0.6, qty=10), headers=H)).json()
    await admin(client, "/counterparty/order", order(EX, side="yes", action="buy", price=0.4))
    body = (await client.get(f"/orders/{r['orderId']}/fills", headers=H)).json()
    assert body["data"][0]["side"] == "no" and body["data"][0]["quantity"] == -10
    assert body["totalQuantityFilled"] == -10
    pf = (await client.get("/tournaments/midterm-elections/portfolio/fills", headers=H)).json()
    assert pf["data"][0]["quantity"] == -10


async def test_closed_orders_include_expired(client: httpx.AsyncClient, clock: FakeClock) -> None:
    exp = (T0 + timedelta(seconds=30)).isoformat().replace("+00:00", "Z")
    r = (await client.post("/orders", json=single(expirationDate=exp), headers=H)).json()
    clock.advance(31)
    closed = (await client.get("/orders?status=closed", headers=H)).json()["data"]
    expired = (await client.get("/orders?status=expired", headers=H)).json()["data"]
    assert [o["id"] for o in closed] == [r["orderId"]]
    assert [o["id"] for o in expired] == [r["orderId"]]


async def test_net_buying_power_impact_positive_for_buy(client: httpx.AsyncClient) -> None:
    r = (await client.post("/orders", json=single(price=0.1, qty=10), headers=H)).json()
    assert r["all"]["netBuyingPowerImpact"] > 0  # resting buy consumes buying power
