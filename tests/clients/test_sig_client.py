"""SigHttp / SigClient / bootstrap tests (respx mocks; one opt-in live test)."""

from __future__ import annotations

import json
import os
import random
from typing import Any

import httpx
import pytest
import respx
from pydantic import SecretStr

from sigcup.clients.sig_client import (
    DEFAULT_LIMITS,
    RetryPolicy,
    SigClient,
    SigHttp,
    bootstrap,
    bootstrap_backoff_s,
    is_transient,
)
from sigcup.clients.sig_errors import (
    MissingTournamentValuation,
    NotFound,
    RateLimited,
    SigApiError,
    SigNetworkError,
    TxConflict,
)
from sigcup.core.config import Settings
from sigcup.core.models import KeyName
from sigcup.core.ratelimit import KeyRateLimiter, Kind

BASE = "https://sig.test/api/v1"
FALLBACK = "https://www.sig.test/api/v1"
TID = "bda92870-621e-47b0-bc3c-3602c5c26f55"
SLUG = "midterm-elections"
SECRET = "sk_live_SUPERSECRET_abc123"


class FakeTime:
    """Monotonic clock + sleep that advances it instantly."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.now += s


def make_http(ft: FakeTime, rows: list[dict[str, Any]] | None = None, **kw: Any) -> SigHttp:
    async def hook(row: dict[str, Any]) -> None:
        if rows is not None:
            rows.append(row)

    return SigHttp(
        key_name=KeyName.OPS,
        api_key=SecretStr(SECRET),
        base_url=BASE,
        limiter=KeyRateLimiter("ops", clock=ft.clock),
        on_api_call=hook,
        sleep=ft.sleep,
        monotonic=ft.clock,
        rng=random.Random(7),
        **kw,
    )


def make_client(ft: FakeTime, rows: list[dict[str, Any]] | None = None) -> SigClient:
    return SigClient(make_http(ft, rows), tournament_id=TID, tournament_slug=SLUG)


def market_json(mid: str, eid: str, ctx_price: float | None = None) -> dict[str, Any]:
    return {
        "id": mid,
        "title": f"Will the Democratic Party win the TX-{mid} House race?",
        "status": "open",
        "settlementDate": "2026-11-03T00:00:00.000Z",
        "settledWith": None,
        "categories": ["Election Outcome"],
        "isComposite": False,
        "isMultiOutcome": False,
        "exchanges": [{"id": eid, "option": "YES", "latestPrice": 0.9, "initialPrice": 0.5}],
        "contexts": [
            {
                "type": "tournament",
                "tournament": {"id": TID, "slug": SLUG, "name": "M", "currencyName": "S",
                               "isOngoingPlay": False},
                "exchanges": [{"id": eid, "latestPrice": ctx_price}],
            }
        ],
    }


def err(code: str, msg: str = "x", details: dict[str, Any] | None = None) -> dict[str, Any]:
    e: dict[str, Any] = {"code": code, "message": msg}
    if details is not None:
        e["details"] = details
    return {"error": e}


# --------------------------------------------------------------------------------------
# Reads
# --------------------------------------------------------------------------------------


@respx.mock
async def test_iter_markets_paginates_and_uses_tournament_context() -> None:
    route = respx.get(f"{BASE}/markets").mock(
        side_effect=[
            httpx.Response(200, json={
                "data": [market_json("1", "11", None), market_json("2", "12", 0.42)],
                "pagination": {"total": 3, "limit": 100, "hasMore": True, "nextCursor": "c2"},
            }),
            httpx.Response(200, json={
                "data": [market_json("3", "13")],
                "pagination": {"total": 3, "limit": 100, "hasMore": False, "nextCursor": None},
            }),
        ]
    )
    client = make_client(FakeTime())
    markets = await client.list_markets()
    assert [m.market_id for m in markets] == ["1", "2", "3"]
    first, second = route.calls[0].request.url.params, route.calls[1].request.url.params
    assert first["tournamentId"] == TID and first["limit"] == "100" and "cursor" not in first
    assert second["cursor"] == "c2"
    # tournament-context latestPrice wins over the public top-level price
    assert markets[0].exchanges[0].latest_price is None
    assert markets[1].exchanges[0].latest_price == 0.42
    assert markets[0].exchanges[0].initial_price == 0.5
    assert markets[0].settlement_date is not None


@respx.mock
async def test_pagination_stops_on_repeated_cursor() -> None:
    page = {"data": [market_json("1", "11")],
            "pagination": {"total": 9, "limit": 100, "hasMore": True, "nextCursor": "same"}}
    route = respx.get(f"{BASE}/markets").mock(return_value=httpx.Response(200, json=page))
    markets = await make_client(FakeTime()).list_markets()
    assert route.call_count == 2 and len(markets) == 2


@respx.mock
async def test_get_prices_chunks_by_100_and_collects_missing() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        ids = request.url.params["ids"].split(",")
        assert len(ids) <= 100
        assert request.url.params["tournamentId"] == TID
        data = [{"exchangeId": i, "marketId": "m" + i, "option": "YES", "latestPrice": None,
                 "bestBid": 0.4, "bestAsk": 0.45, "spread": 0.05} for i in ids if i != "7"]
        return httpx.Response(200, json={"data": data, "missingIds": ["7"] if "7" in ids else []})

    route = respx.get(f"{BASE}/exchanges/prices").mock(side_effect=respond)
    ids = [str(i) for i in range(250)] + ["5"]  # duplicate is dropped
    res = await make_client(FakeTime()).get_prices(ids)
    assert route.call_count == 3
    assert len(res.quotes) == 249 and res.missing_ids == ["7"]
    q = next(q for q in res.quotes if q.exchange_id == "5")
    assert (q.best_bid, q.best_ask, q.spread, q.market_id) == (0.4, 0.45, 0.05, "m5")


@respx.mock
async def test_get_prices_empty_makes_no_call() -> None:
    res = await make_client(FakeTime()).get_prices([])
    assert res.quotes == [] and res.missing_ids == []


@respx.mock
async def test_exchange_orderbook_parsing_sorted_and_versioned() -> None:
    respx.get(f"{BASE}/exchanges/36/orderbook").mock(return_value=httpx.Response(200, json={
        "exchangeId": "36", "marketId": "26",
        "asOf": {"sequence": 4817, "at": "2026-09-28T09:15:02.125+00:00"},
        "depth": 200,
        "bids": [{"price": 0.55, "quantity": 10}, {"price": 0.575, "quantity": 600}],
        "asks": [{"price": 0.7, "quantity": 5}, {"price": 0.655, "quantity": 300}],
        "bestBid": 0.575, "bestAsk": 0.655, "spread": 0.08,
        "nextExpiryAt": "2026-10-01T16:05:00Z",
    }))
    book = await make_client(FakeTime()).get_exchange_orderbook("36")
    assert book.best_bid == 0.575 and book.best_ask == 0.655
    assert book.as_of is not None and book.as_of.sequence == 4817
    assert book.next_expiry_at is not None
    req = respx.calls.last.request
    assert req.url.params["depth"] == "200" and req.url.params["tournamentId"] == TID


@respx.mock
async def test_market_orderbook_prefers_matching_context_and_null_asof() -> None:
    def ex(eid: str, bid: float) -> dict[str, Any]:
        return {"exchangeId": eid, "option": "YES", "asOf": None, "impliedProbability": None,
                "bids": [{"price": bid, "quantity": 1}], "asks": []}

    respx.get(f"{BASE}/markets/26/orderbook").mock(return_value=httpx.Response(200, json={
        "exchanges": [ex("36", 0.1)], "overround": None, "hasArbitrageOpportunity": False,
        "contexts": [{"type": "tournament",
                      "tournament": {"id": TID, "slug": SLUG, "name": "M", "currencyName": "S",
                                     "isOngoingPlay": False},
                      "orderbook": {"exchanges": [ex("36", 0.6)], "overround": None,
                                    "hasArbitrageOpportunity": False}}],
    }))
    books = await make_client(FakeTime()).get_market_orderbook("26")
    assert len(books) == 1 and books[0].best_bid == 0.6 and books[0].as_of is None
    assert books[0].market_id == "26"


@respx.mock
async def test_positions_missing_valuation_is_typed() -> None:
    respx.get(f"{BASE}/tournaments/{SLUG}/portfolio/positions").mock(
        return_value=httpx.Response(409, json=err(
            "CONFLICT", "no valuation",
            {"missingValuations": [{"exchangeId": "1", "marketId": "2", "marketTitle": "t",
                                    "settlementOption": None}]}))
    )
    with pytest.raises(MissingTournamentValuation) as ei:
        await make_client(FakeTime()).get_positions()
    assert ei.value.missing_valuations[0]["exchangeId"] == "1"
    assert respx.calls.call_count == 1


@respx.mock
async def test_positions_and_fills_parse() -> None:
    respx.get(f"{BASE}/tournaments/{SLUG}/portfolio/positions").mock(
        return_value=httpx.Response(200, json={
            "positions": [{"exchangeId": "1", "marketId": "2", "marketTitle": "t",
                           "option": "YES", "settled": False, "quantity": -10, "avgCost": 0.4,
                           "currentPrice": 0.55, "marketValue": 4.5, "costBasis": 4.0,
                           "unrealizedPnl": 0.5, "unrealizedPnlPct": 12.5, "moneyEarned": 0,
                           "lots": []}],
            "summary": {"totalMarketValue": 4.5, "totalCostBasis": 4, "totalUnrealizedPnl": 0.5},
        })
    )
    respx.get(f"{BASE}/tournaments/{SLUG}/portfolio/fills").mock(
        return_value=httpx.Response(200, json={
            "data": [{"id": 9, "orderId": 1001, "exchangeId": "1", "marketId": "2",
                      "price": 0.6, "quantity": 10, "side": "no",
                      "filledAt": "2026-10-01T16:00:01Z"},
                     {"id": 10, "orderId": None, "exchangeId": "1", "marketId": "2",
                      "price": None, "quantity": 1, "side": "yes",
                      "filledAt": "2026-10-01T16:00:02Z"}],
            "pagination": {"limit": 200, "hasMore": False, "nextCursor": None},
        })
    )
    client = make_client(FakeTime())
    (pos,) = await client.get_positions()
    assert pos.quantity == -10 and pos.cost_basis == 4.0 and pos.side is not None
    fills = await client.get_fills()
    assert len(fills) == 1  # null-price row skipped
    assert fills[0].order_id == "1001" and fills[0].fill_id == "9"
    assert abs(fills[0].cost - 6.0) < 1e-9  # REST NO price 0.6 is side-relative


@respx.mock
async def test_get_fills_max_pages_reads_one_newest_page() -> None:
    """Silent-feed fallback (2026-10-03): one newest-first page per poll, never the
    whole fill history."""
    route = respx.get(f"{BASE}/tournaments/{SLUG}/portfolio/fills").mock(
        return_value=httpx.Response(200, json={
            "data": [{"id": 9, "orderId": 1001, "exchangeId": "1", "marketId": "2",
                      "price": 0.6, "quantity": 10, "side": "no",
                      "filledAt": "2026-10-01T16:00:01Z"}],
            "pagination": {"limit": 50, "hasMore": True, "nextCursor": "c2"},
        }))
    client = make_client(FakeTime())
    fills = await client.get_fills(max_pages=1, limit=50)
    assert len(fills) == 1 and route.call_count == 1
    assert route.calls[0].request.url.params["limit"] == "50"
    assert await client.get_fills(max_pages=0) == [] and route.call_count == 1


# --------------------------------------------------------------------------------------
# Retry branches (reads)
# --------------------------------------------------------------------------------------


@respx.mock
async def test_read_429_penalizes_key_then_retries() -> None:
    ft = FakeTime()
    route = respx.get(f"{BASE}/account").mock(side_effect=[
        httpx.Response(429, json=err("RATE_LIMITED"), headers={"Retry-After": "90"}),
        httpx.Response(200, json={"id": "p1", "createdAt": "2026-09-01T00:00:00Z",
                                  "balance": 100000}),
    ])
    client = make_client(ft)
    acct = await client.get_account()
    assert acct.id == "p1" and route.call_count == 2
    # waited out the (longer) Retry-After penalty before retrying
    assert sum(ft.sleeps) >= 90
    # writes are blocked by the same penalty box
    assert client.http.limiter.buckets[Kind.WRITE].available < 1.0


@respx.mock
async def test_read_429_bounded() -> None:
    ft = FakeTime()
    respx.get(f"{BASE}/account").mock(
        return_value=httpx.Response(429, json=err("RATE_LIMITED"), headers={"Retry-After": "60"})
    )
    with pytest.raises(RateLimited):
        await make_client(ft).get_account()
    assert respx.calls.call_count == RetryPolicy().max_429_attempts


@respx.mock
async def test_read_503_backoff_then_success() -> None:
    ft = FakeTime()
    respx.get(f"{BASE}/account").mock(side_effect=[
        httpx.Response(503, json=err("TX_CONFLICT")),
        httpx.Response(503, json=err("SERVICE_UNAVAILABLE")),
        httpx.Response(200, json={"id": "p1"}),
    ])
    assert (await make_client(ft).get_account()).id == "p1"
    assert len(ft.sleeps) == 2
    assert 0.05 <= ft.sleeps[0] <= 0.1 and 0.1 <= ft.sleeps[1] <= 0.2


@respx.mock
async def test_read_503_exhausts_and_raises_typed() -> None:
    ft = FakeTime()
    respx.get(f"{BASE}/account").mock(return_value=httpx.Response(503, json=err("TX_CONFLICT")))
    with pytest.raises(TxConflict):
        await make_client(ft).get_account()
    assert respx.calls.call_count == 6
    assert max(ft.sleeps) <= 5.0


@respx.mock
async def test_read_non_retryable_4xx_raises_immediately() -> None:
    respx.get(f"{BASE}/markets/999").mock(return_value=httpx.Response(404, json=err("NOT_FOUND")))
    with pytest.raises(NotFound) as ei:
        await make_client(FakeTime()).get_market("999")
    assert ei.value.code == "NOT_FOUND" and respx.calls.call_count == 1


@respx.mock
async def test_read_network_error_retries() -> None:
    ft = FakeTime()
    respx.get(f"{BASE}/account").mock(side_effect=[
        httpx.ConnectError("boom"), httpx.Response(200, json={"id": "p1"}),
    ])
    assert (await make_client(ft).get_account()).id == "p1"
    assert len(ft.sleeps) == 1


@respx.mock
async def test_read_network_error_exhausts() -> None:
    respx.get(f"{BASE}/account").mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(SigNetworkError):
        await make_client(FakeTime()).get_account()


@respx.mock
@pytest.mark.parametrize(("exc", "maybe_sent"), [
    (httpx.ConnectError("refused"), False),
    (httpx.ConnectTimeout("dns"), False),
    (httpx.PoolTimeout("pool"), False),
    (httpx.ReadTimeout("slow"), True),
    (httpx.RemoteProtocolError("server disconnected"), True),
    (httpx.ReadError("reset"), True),
])
async def test_send_classifies_network_errors(exc: Exception, maybe_sent: bool) -> None:
    rows: list[dict[str, Any]] = []
    respx.post(f"{BASE}/orders").mock(side_effect=exc)
    http = make_http(FakeTime(), rows)
    with pytest.raises(SigNetworkError) as ei:
        await http.send("POST", "/orders", json_body={"x": 1})
    assert ei.value.maybe_sent is maybe_sent
    assert ei.value.exc_type == type(exc).__name__
    assert rows[0]["error_code"] == "NETWORK_ERROR"
    assert rows[0]["error_message"].endswith("(not sent)") is (not maybe_sent)


@respx.mock
async def test_send_per_request_timeout_override() -> None:
    seen: list[Any] = []

    def capture(req: httpx.Request) -> httpx.Response:
        seen.append(req.extensions["timeout"])
        return httpx.Response(200, json={})

    respx.get(f"{BASE}/account").mock(side_effect=capture)
    http = make_http(FakeTime())
    await http.send("GET", "/account")
    await http.send("GET", "/account", http_timeout=httpx.Timeout(3.0, read=44.0))
    assert seen[0]["read"] == 15.0 and seen[0]["connect"] == 5.0
    assert seen[1]["read"] == 44.0 and seen[1]["connect"] == 3.0


async def test_pool_keeps_connections_warm() -> None:
    http = make_http(FakeTime())
    pool = http._client._transport._pool  # type: ignore[attr-defined]
    assert pool._keepalive_expiry == DEFAULT_LIMITS.keepalive_expiry == 20.0
    assert pool._max_connections == 20 and pool._max_keepalive_connections == 10
    await http.aclose()


async def test_http2_falls_back_without_h2_package() -> None:
    import importlib.util

    http = make_http(FakeTime(), http2=True)
    assert http.http2 is (importlib.util.find_spec("h2") is not None)
    assert make_http(FakeTime()).http2 is False  # default: HTTP/1.1 keep-alive pool
    await http.aclose()


# --------------------------------------------------------------------------------------
# Logging and redaction
# --------------------------------------------------------------------------------------


@respx.mock
async def test_api_call_rows_are_redacted_and_complete() -> None:
    rows: list[dict[str, Any]] = []
    respx.get(f"{BASE}/account").mock(return_value=httpx.Response(200, json={
        "id": "p1", "token": "tok_abc", "bio": f"echo {SECRET}", "note": f"Bearer {SECRET}",
    }))
    respx.get(f"{BASE}/markets/1").mock(return_value=httpx.Response(404, json=err("NOT_FOUND")))
    client = make_client(FakeTime(), rows)
    await client.get_account()
    with pytest.raises(NotFound):
        await client.get_market("1")
    assert len(rows) == 2
    dumped = json.dumps(rows, default=str)
    assert SECRET not in dumped and "tok_abc" not in dumped
    ok, bad = rows
    assert ok["method"] == "GET" and ok["path"] == "/account" and ok["status"] == 200
    assert ok["key_name"] == "ops" and ok["latency_ms"] >= 0 and ok["error_code"] is None
    assert bad["status"] == 404 and bad["error_code"] == "NOT_FOUND"
    assert bad["query"] == {"tournamentId": TID}


@respx.mock
async def test_hook_failure_does_not_break_requests() -> None:
    async def bad_hook(_row: dict[str, Any]) -> None:
        raise RuntimeError("db down")

    ft = FakeTime()
    http = make_http(ft)
    http.on_api_call = bad_hook
    respx.get(f"{BASE}/account").mock(return_value=httpx.Response(200, json={"id": "p1"}))
    client = SigClient(http, tournament_id=TID, tournament_slug=SLUG)
    assert (await client.get_account()).id == "p1"


# --------------------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------------------


def _settings(**kw: Any) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        sig_base_url=BASE,
        sig_fallback_base_url=FALLBACK,
        sig_tournament_slug=SLUG,
        sig_api_key_ops=SecretStr(SECRET),
        **kw,
    )


TOURNAMENT = {
    "id": TID, "slug": SLUG, "name": "Midterm Elections", "description": None,
    "status": "draft", "startDate": "2026-10-01T16:00:00.000Z",
    "endDate": "2026-11-04T17:00:00.000Z", "initialBalance": 100000,
    "currencyName": "SUSQies", "memberCount": 10, "marketCount": 237,
    "myBalance": 100000, "isPendingEnrolment": False,
}


@respx.mock
async def test_bootstrap_falls_back_to_second_base_url() -> None:
    ft = FakeTime()
    respx.get(f"{BASE}/account").mock(side_effect=httpx.ConnectError("dns"))
    respx.get(f"{FALLBACK}/account").mock(
        return_value=httpx.Response(200, json={"id": "prof-1", "username": "nate"})
    )
    respx.get(f"{FALLBACK}/tournaments/{SLUG}").mock(
        return_value=httpx.Response(200, json=TOURNAMENT)
    )
    ctx = await bootstrap(_settings(), sleep=ft.sleep)
    assert ctx.base_url == FALLBACK and ctx.tournament_id == TID
    assert ctx.profile_id == "prof-1" and ctx.tournament_status == "draft"
    assert ctx.my_balance == 100000 and ctx.start_date is not None


@respx.mock
async def test_bootstrap_primary_ok() -> None:
    respx.get(f"{BASE}/account").mock(return_value=httpx.Response(200, json={"id": "prof-1"}))
    respx.get(f"{BASE}/tournaments/{SLUG}").mock(return_value=httpx.Response(200, json=TOURNAMENT))
    ctx = await bootstrap(_settings(), sleep=FakeTime().sleep)
    assert ctx.base_url == BASE


@respx.mock
async def test_bootstrap_rejects_tournament_id_mismatch() -> None:
    respx.get(f"{BASE}/account").mock(return_value=httpx.Response(200, json={"id": "prof-1"}))
    respx.get(f"{BASE}/tournaments/{SLUG}").mock(return_value=httpx.Response(200, json=TOURNAMENT))
    with pytest.raises(RuntimeError, match="mismatch"):
        await bootstrap(_settings(sig_tournament_id="other"), sleep=FakeTime().sleep)


@respx.mock
async def test_bootstrap_both_urls_fail() -> None:
    respx.get(f"{BASE}/account").mock(return_value=httpx.Response(401, json=err("INVALID_API_KEY")))
    respx.get(f"{FALLBACK}/account").mock(
        return_value=httpx.Response(401, json=err("INVALID_API_KEY"))
    )
    with pytest.raises(RuntimeError, match="no working SIG base URL"):
        await bootstrap(_settings(), sleep=FakeTime().sleep)


# ---- wait_for_sig: a slow / down SIG at startup is waited out, not a crash -------------


def _backoffs(ft: FakeTime) -> list[float]:
    """The waits between bootstrap passes (>= 5 s; SigHttp's own backoffs are < 1 s)."""
    return [s for s in ft.sleeps if s >= 5.0]


@respx.mock
async def test_bootstrap_default_still_raises_on_timeout() -> None:
    """Kill-switch CLI / go-live checks: one pass, then raise (no waiting)."""
    respx.get(f"{BASE}/account").mock(side_effect=httpx.ReadTimeout("slow"))
    respx.get(f"{FALLBACK}/account").mock(side_effect=httpx.ReadTimeout("slow"))
    ft = FakeTime()
    with pytest.raises(RuntimeError, match="no working SIG base URL"):
        await bootstrap(_settings(), sleep=ft.sleep)
    assert _backoffs(ft) == []


@respx.mock
async def test_bootstrap_waits_out_timeouts_with_backoff() -> None:
    ok = httpx.Response(200, json={"id": "prof-1", "username": "nate"})
    # 2 attempts per URL per pass (RetryPolicy max_attempts=2); 6 passes fail, 7th works
    primary = respx.get(f"{BASE}/account").mock(
        side_effect=[httpx.ReadTimeout("slow")] * 12 + [ok])
    fallback = respx.get(f"{FALLBACK}/account").mock(side_effect=httpx.ConnectTimeout("slow"))
    respx.get(f"{BASE}/tournaments/{SLUG}").mock(return_value=httpx.Response(200, json=TOURNAMENT))
    ft = FakeTime()
    ctx = await bootstrap(_settings(), sleep=ft.sleep, wait_for_sig=True)
    assert ctx.base_url == BASE and ctx.profile_id == "prof-1"
    assert _backoffs(ft) == [5.0, 10.0, 20.0, 40.0, 60.0, 60.0]  # capped at 60 s
    assert primary.call_count == 13 and fallback.call_count == 12  # both URLs each pass


@respx.mock
async def test_bootstrap_waits_out_5xx_and_429() -> None:
    ok = httpx.Response(200, json={"id": "prof-1"})
    respx.get(f"{BASE}/account").mock(side_effect=[
        httpx.Response(503, json=err("SERVICE_UNAVAILABLE")),
        httpx.Response(503, json=err("SERVICE_UNAVAILABLE")),
        httpx.Response(429, json=err("RATE_LIMITED")),
        ok,
    ])
    respx.get(f"{FALLBACK}/account").mock(
        return_value=httpx.Response(500, json=err("INTERNAL_ERROR")))
    respx.get(f"{BASE}/tournaments/{SLUG}").mock(return_value=httpx.Response(200, json=TOURNAMENT))
    ft = FakeTime()
    limiter = KeyRateLimiter("ops", clock=ft.clock)
    ctx = await bootstrap(_settings(), sleep=ft.sleep, limiter=limiter, wait_for_sig=True)
    assert ctx.base_url == BASE
    assert _backoffs(ft)[:1] == [5.0] and 10.0 in ft.sleeps
    assert ft.now >= 60.0  # the 429 put the key in the 60 s penalty box before the retry


@respx.mock
async def test_bootstrap_waits_out_tournament_timeout() -> None:
    respx.get(f"{BASE}/account").mock(return_value=httpx.Response(200, json={"id": "prof-1"}))
    respx.get(f"{FALLBACK}/account").mock(side_effect=httpx.ConnectError("dns"))
    respx.get(f"{BASE}/tournaments/{SLUG}").mock(side_effect=[
        httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow"),
        httpx.Response(200, json=TOURNAMENT)])
    ft = FakeTime()
    ctx = await bootstrap(_settings(), sleep=ft.sleep, wait_for_sig=True)
    assert ctx.tournament_id == TID and _backoffs(ft) == [5.0]


@respx.mock
@pytest.mark.parametrize(("status", "code"), [(401, "INVALID_API_KEY"), (403, "ACCOUNT_BANNED")])
async def test_bootstrap_wait_mode_raises_at_once_on_auth_failure(status: int, code: str) -> None:
    primary = respx.get(f"{BASE}/account").mock(side_effect=httpx.ReadTimeout("slow"))
    fallback = respx.get(f"{FALLBACK}/account").mock(
        return_value=httpx.Response(status, json=err(code)))
    ft = FakeTime()
    with pytest.raises(RuntimeError, match="no working SIG base URL") as ei:
        await bootstrap(_settings(), sleep=ft.sleep, wait_for_sig=True)
    assert isinstance(ei.value.__cause__, SigApiError) and ei.value.__cause__.status == status
    assert _backoffs(ft) == [] and primary.call_count == 2 and fallback.call_count == 1


@respx.mock
async def test_bootstrap_wait_mode_raises_at_once_on_validation_and_mismatch() -> None:
    bad = respx.get(f"{BASE}/account").mock(
        return_value=httpx.Response(400, json=err("VALIDATION_ERROR")))
    respx.get(f"{FALLBACK}/account").mock(return_value=httpx.Response(404, json=err("NOT_FOUND")))
    ft = FakeTime()
    with pytest.raises(RuntimeError, match="no working SIG base URL"):
        await bootstrap(_settings(), sleep=ft.sleep, wait_for_sig=True)
    assert _backoffs(ft) == [] and bad.call_count == 1

    respx.get(f"{BASE}/account").mock(return_value=httpx.Response(200, json={"id": "prof-1"}))
    respx.get(f"{BASE}/tournaments/{SLUG}").mock(return_value=httpx.Response(200, json=TOURNAMENT))
    with pytest.raises(RuntimeError, match="mismatch"):
        await bootstrap(_settings(sig_tournament_id="other"), sleep=ft.sleep, wait_for_sig=True)
    assert _backoffs(ft) == []


def test_is_transient_and_backoff_schedule() -> None:
    assert is_transient(SigNetworkError("x"))
    assert is_transient(RateLimited(429, "RATE_LIMITED"))
    assert is_transient(TxConflict(503, "TX_CONFLICT"))
    assert not is_transient(NotFound(404, "NOT_FOUND"))
    assert not is_transient(ValueError("bad body"))
    assert [bootstrap_backoff_s(n) for n in (1, 2, 3, 4, 5, 50)] == [5, 10, 20, 40, 60, 60]


# --------------------------------------------------------------------------------------
# Live (opt-in): SIGCUP_LIVE_TESTS=1, ops key, ~3 reads
# --------------------------------------------------------------------------------------


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("SIGCUP_LIVE_TESTS") != "1", reason="live tests disabled")
async def test_live_bootstrap_markets_prices() -> None:
    settings = Settings()
    ctx = await bootstrap(settings, KeyName.OPS)
    client = SigClient.from_context(settings, KeyName.OPS, ctx)
    try:
        body = await client.http.get(
            "/markets", {"tournamentId": ctx.tournament_id, "limit": 100}
        )
        from sigcup.clients.sig_parse import parse_market

        markets = [parse_market(m, ctx.tournament_id) for m in body["data"]]
        eids = [e.exchange_id for m in markets for e in m.exchanges]
        prices = await client.get_prices(eids)
        with_book = [q for q in prices.quotes if q.best_bid is not None or q.best_ask is not None]
        print(
            f"\nLIVE base={ctx.base_url} status={ctx.tournament_status} "
            f"balance={ctx.my_balance} total={body['pagination'].get('total')} "
            f"page_markets={len(markets)} exchanges={len(eids)} quotes={len(prices.quotes)} "
            f"with_bid_or_ask={len(with_book)} missing={len(prices.missing_ids)}"
        )
        for q in prices.quotes[:3]:
            print("  sample", q.exchange_id, q.best_bid, q.best_ask, q.latest_price)
        assert markets and eids
    finally:
        await client.aclose()


def test_book_version_parses_seven_fractional_digits() -> None:
    """Live SIG returns 7-digit fractional seconds in asOf.at (seen 2026-10-01)."""
    from sigcup.clients.sig_parse import parse_exchange_book

    book = parse_exchange_book({
        "exchangeId": "1075", "marketId": "1075", "depth": 5,
        "asOf": {"sequence": 1770764, "at": "2026-10-01T06:55:30.3456362+00:00"},
        "bids": [{"price": 0.08, "quantity": 1000}], "asks": [{"price": 0.16, "quantity": 1000}],
    })
    assert book.as_of is not None and book.as_of.at.microsecond == 345636


def test_rest_fill_signed_quantity_is_made_positive() -> None:
    """Review fix: REST fill quantity is outcome-signed (negative = NO). core Fill
    quantities are positive; a negative one made Fill.cost negative."""
    from sigcup.clients.sig_parse import parse_fill
    from sigcup.core.models import Side

    f = parse_fill({"id": 1, "orderId": 7, "exchangeId": "1", "marketId": "2",
                    "price": 0.6, "quantity": -10, "side": "no",
                    "filledAt": "2026-10-01T16:00:01Z"})
    assert f is not None and f.side is Side.NO and f.quantity == 10
    assert abs(f.cost - 6.0) < 1e-9  # REST NO price 0.6 is side-relative


def test_naive_timestamps_become_utc() -> None:
    from sigcup.clients.sig_parse import parse_fill

    f = parse_fill({"id": 1, "orderId": 7, "exchangeId": "1", "marketId": "2",
                    "price": 0.6, "quantity": 5, "side": "yes",
                    "filledAt": "2026-10-01T16:00:01"})
    assert f is not None and f.executed_at.utcoffset() is not None


def test_rest_no_fill_price_is_side_relative_and_normalized() -> None:
    # Live 2026-10-01: {'side': 'no', 'price': 0.025, 'quantity': -20000} = NO bought at 2.5c
    from sigcup.clients.sig_parse import parse_fill

    f = parse_fill({"id": 2236703, "orderId": 829582, "side": "no", "price": 0.025,
                    "quantity": -20000, "filledAt": "2026-10-01T17:24:24.469Z"},
                   market_id="m", exchange_id="979")
    assert f is not None and f.price == pytest.approx(0.975) and f.quantity == 20000
    assert f.cost == pytest.approx(500.0)
    y = parse_fill({"id": 1, "orderId": 2, "side": "yes", "price": 0.9, "quantity": 355,
                    "filledAt": "2026-10-01T16:25:33Z"}, market_id="m", exchange_id="956")
    assert y is not None and y.price == pytest.approx(0.9)
