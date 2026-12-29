"""SigHttp wired to the account-wide budget: every key shares it, requests are
prioritised by path, a 429 pauses the ACCOUNT, and the kill switch bypasses it."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from sigcup.app_adapters import realtime_token_minter
from sigcup.clients._sig_write import SigWriteClient
from sigcup.clients.sig_client import SigHttp, default_priority
from sigcup.clients.sig_errors import LocalRateLimited, RateLimited, SigApiError
from sigcup.core.config import Settings
from sigcup.core.models import KeyName
from sigcup.core.ratelimit import AccountBudget, KeyRateLimiter, Kind, Priority, sig_priority
from sigcup.ops.kill_switch import build_kill_clients

BASE = "https://sig.test/api/v1"
TID = "bda92870-621e-47b0-bc3c-3602c5c26f55"


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.now += s


Handler = Any


def http_for(ft: FakeTime, key: KeyName, account: AccountBudget | None, handler: Handler,
             **kw: Any) -> SigHttp:
    return SigHttp(
        key_name=key, api_key=SecretStr(f"sk-{key.value}"), base_url=BASE,
        limiter=KeyRateLimiter(key.value, clock=ft.clock), sleep=ft.sleep,
        monotonic=ft.clock, rng=random.Random(7), account=account,
        transport=httpx.MockTransport(handler), **kw)


def ok(_req: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"data": [], "cancelled": 0})


def rate_limited(retry_after: str | None = "60") -> httpx.Response:
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    return httpx.Response(429, json={"error": {"code": "RATE_LIMITED", "message": "slow"}},
                          headers=headers)


# ----------------------------------------------------------------------------- priorities


@pytest.mark.parametrize(("method", "path", "want"), [
    # writes: cancels first, then orders, then the rest
    ("POST", "/orders/cancel-all", Priority.URGENT),
    ("DELETE", "/orders/1001", Priority.URGENT),
    ("POST", "/orders", Priority.HIGH),
    ("POST", "/orders/batch", Priority.HIGH),
    ("POST", "/orders/multi-leg", Priority.HIGH),
    ("POST", "/realtime/token", Priority.NORMAL),
    # reads: reconciliation, balance, books, analytics
    ("GET", "/tournaments/midterm-elections/portfolio/positions", Priority.URGENT),
    ("GET", "/tournaments/midterm-elections/portfolio/fills", Priority.URGENT),
    ("GET", "/portfolio/positions", Priority.URGENT),
    ("GET", "/orders", Priority.URGENT),
    ("GET", "/orders/1001", Priority.URGENT),
    ("GET", "/orders/1001/fills", Priority.URGENT),
    ("GET", "/account", Priority.HIGH),
    ("GET", "/tournaments/midterm-elections", Priority.HIGH),
    ("GET", "/tournaments/midterm-elections/portfolio/pnl", Priority.HIGH),
    ("GET", "/portfolio/collateral", Priority.HIGH),
    ("GET", "/markets/26/orderbook", Priority.NORMAL),
    ("GET", "/exchanges/36/orderbook", Priority.NORMAL),
    ("GET", "/exchanges/prices", Priority.NORMAL),
    ("GET", "/markets", Priority.NORMAL),
    ("GET", "/tournaments/midterm-elections/leaderboard", Priority.LOW),
    ("GET", "/leaderboards", Priority.LOW),
    ("GET", "/exchanges/36/trades", Priority.LOW),
    ("GET", "/relationships", Priority.LOW),
    ("GET", "/tournaments/midterm-elections/portfolio/history", Priority.LOW),
])
def test_default_priority_by_method_and_path(method: str, path: str, want: Priority) -> None:
    assert default_priority(method, path) is want


async def test_send_tags_priority_from_path_context_or_argument() -> None:
    ft = FakeTime()
    seen: list[tuple[Kind, Priority, str]] = []

    class Spy(AccountBudget):
        async def acquire(self, kind: Kind, priority: Priority = Priority.NORMAL,
                          **kw: Any) -> bool:
            seen.append((kind, priority, kw["key"]))
            return await super().acquire(kind, priority, **kw)

    b = Spy(clock=ft.clock, sleep=ft.sleep)
    http = http_for(ft, KeyName.OPS, b, ok)
    await http.get("/tournaments/s/leaderboard")
    await http.get("/tournaments/s/portfolio/positions")
    with sig_priority(Priority.LOW):
        await http.get("/tournaments/s/portfolio/positions")
    await http.send("GET", "/markets/1/orderbook", priority=Priority.URGENT)
    await http.send("DELETE", "/orders/7")
    await http.aclose()
    assert seen == [
        (Kind.READ, Priority.LOW, "ops"), (Kind.READ, Priority.URGENT, "ops"),
        (Kind.READ, Priority.LOW, "ops"), (Kind.READ, Priority.URGENT, "ops"),
        (Kind.WRITE, Priority.URGENT, "ops"),
    ]


# ----------------------------------------------------------------------------- one budget


async def test_many_keys_share_one_account_budget() -> None:
    """Four keys, each with a fresh per-key bucket, still send at most the ACCOUNT's
    burst before waiting; then one request per token interval between them."""
    ft = FakeTime()
    b = AccountBudget(clock=ft.clock, sleep=ft.sleep, external_reads_per_min=18)
    keys = [KeyName.EXTRA3, KeyName.EXTRA6, KeyName.EXTRA7, KeyName.LOGGER]
    https = [http_for(ft, k, b, ok) for k in keys]
    sent_at: list[float] = []
    for i in range(40):
        await https[i % 4].get("/markets/1/orderbook")
        sent_at.append(ft.now)
    for h in https:
        await h.aclose()
    assert sum(1 for t in sent_at if t == 0.0) == 8  # burst 10 minus the 2 reserved
    # 62 reads/min in-app (80 - 18 external): ~0.97 s per read once the burst is gone
    assert ft.now == pytest.approx(32 * 60 / 62, rel=0.05)
    snap = b.snapshot()
    assert snap["reads"]["used_last_min"] == 40
    assert set(snap["used_by_key_last_min"]) == {k.value for k in keys}


async def test_write_times_out_locally_when_account_has_no_token() -> None:
    ft = FakeTime()
    b = AccountBudget(clock=ft.clock, sleep=ft.sleep)
    b._tokens[Kind.WRITE] = 0.0
    http = http_for(ft, KeyName.EXTRA4, b, ok)
    with pytest.raises(LocalRateLimited, match="account write token"):
        await http.send("POST", "/orders", json_body={}, acquire_timeout_s=1.0)
    raw = await http.send("POST", "/orders", json_body={}, acquire_timeout_s=6.0)
    assert raw.ok
    await http.aclose()


async def test_without_account_budget_nothing_changes() -> None:
    ft = FakeTime()
    http = http_for(ft, KeyName.OPS, None, lambda _r: rate_limited("90"))
    with pytest.raises(RateLimited):
        await http.get("/account")
    assert sum(ft.sleeps) >= 90  # the old per-key penalty box
    await http.aclose()


# ----------------------------------------------------------------------------- 429


async def test_429_pauses_the_account_not_the_key() -> None:
    ft = FakeTime()
    b = AccountBudget(clock=ft.clock, sleep=ft.sleep)
    replies = [rate_limited("7"), httpx.Response(200, json={"id": "p1"})]
    a = http_for(ft, KeyName.EXTRA3, b, lambda _r: replies.pop(0))
    other = http_for(ft, KeyName.EXTRA6, b, ok)
    assert (await a.get("/account")) == {"id": "p1"}
    assert sum(ft.sleeps) == pytest.approx(7.0, abs=0.3)  # Retry-After, not 60 s
    assert b.total_429 == 1
    # the key itself was NOT boxed for 60 s: its own buckets still hold tokens
    assert a.limiter.buckets[Kind.WRITE].wait_time() == 0.0
    assert a.limiter.buckets[Kind.READ].wait_time() == 0.0
    # another key on the same account is held by the same pause
    b.on_429(Kind.READ, 5.0)
    t0 = ft.now
    await other.get("/markets/1/orderbook")
    assert ft.now - t0 == pytest.approx(5.0, abs=0.3)
    # writes were never paused by a read 429
    assert b.pause_remaining(Kind.WRITE) == 0.0
    await a.aclose()
    await other.aclose()


async def test_engine_throttle_without_retry_after_backs_off_10s_then_raises() -> None:
    ft = FakeTime()
    b = AccountBudget(clock=ft.clock, sleep=ft.sleep)
    http = http_for(ft, KeyName.EXTRA4, b, lambda _r: rate_limited(None))
    raw = await http.send("POST", "/orders", json_body={})
    assert raw.status == 429 and raw.retry_after is None
    assert b.pause_remaining(Kind.WRITE) == pytest.approx(10.0)
    assert http.penalize(raw.retry_after) == pytest.approx(10.0)  # reports, does not box
    assert http.limiter.buckets[Kind.WRITE].wait_time() == 0.0
    await http.aclose()


async def test_realtime_token_mint_takes_an_account_write_and_reports_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ft = FakeTime()
    b = AccountBudget(clock=ft.clock, sleep=ft.sleep)
    http = http_for(ft, KeyName.LOGGER, b, ok)

    async def refused(base_url: str, api_key: str, **_kw: Any) -> Any:
        req = httpx.Request("POST", f"{base_url}/realtime/token")
        resp = httpx.Response(429, headers={"Retry-After": "12"}, request=req)
        raise httpx.HTTPStatusError("429", request=req, response=resp)

    monkeypatch.setattr("sigcup.app_adapters.mint_token_via_httpx", refused)
    mint = realtime_token_minter(http, SecretStr("sk-logger"))
    with pytest.raises(httpx.HTTPStatusError):
        await mint()
    assert b.used_last_min(Kind.WRITE) == 1  # SIG counts the mint as one write
    assert b.snapshot()["used_by_key_last_min"] == {"logger": {"read": 0, "write": 1}}
    assert b.pause_remaining(Kind.WRITE) == pytest.approx(12.0) and b.total_429 == 1
    await http.aclose()


# ----------------------------------------------------------------------------- kill switch


def kill_settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, sig_api_key_sniper=SecretStr("k-sniper"),
                    sig_api_key_ops=SecretStr("k-ops"), sig_base_url=BASE,
                    kill_switch_state_file=str(tmp_path / "k.json"))


async def test_kill_clients_bypass_an_exhausted_and_paused_account(tmp_path: Path) -> None:
    ft = FakeTime()
    b = AccountBudget(clock=ft.clock, sleep=ft.sleep)
    b._tokens[Kind.WRITE] = 0.0
    b.on_429(Kind.WRITE, 60.0)
    bodies: list[Any] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"cancelled": 3})

    clients, https = build_kill_clients(
        kill_settings(tmp_path), tournament_id=TID, transport=httpx.MockTransport(handler),
        sleep=ft.sleep, account=b)
    assert all(h.account is b and h.account_bypass for h in https)
    for c in clients.values():
        assert await c.cancel_all(TID) == 3
    for h in https:
        await h.aclose()
    assert ft.now == 0.0 and not ft.sleeps  # no waiting at all
    assert bodies == [{"tournamentId": TID}] * 2
    assert b.total_bypass == 2 and b.used_last_min(Kind.WRITE) == 2


async def test_kill_cancel_all_retries_a_429_without_spinning(tmp_path: Path) -> None:
    ft = FakeTime()
    b = AccountBudget(clock=ft.clock, sleep=ft.sleep)
    replies = [rate_limited("60"), rate_limited("60"),
               httpx.Response(200, json={"cancelled": 5})]
    calls: list[float] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        calls.append(ft.now)
        return replies.pop(0)

    clients, https = build_kill_clients(
        kill_settings(tmp_path), tournament_id=TID, transport=httpx.MockTransport(handler),
        sleep=ft.sleep, account=b, keys=[KeyName.OPS])
    assert await clients["ops"].cancel_all(TID) == 5
    await https[0].aclose()
    # retried after 2 s then 4 s: neither a hot loop nor a 60 s stall
    assert calls == pytest.approx([0.0, 2.0, 6.0], abs=0.3)


async def test_ordinary_scoped_cancel_all_does_not_bypass() -> None:
    """A bot's own (scoped) cancel-all is URGENT but still inside the budget."""
    ft = FakeTime()
    b = AccountBudget(clock=ft.clock, sleep=ft.sleep)
    b._tokens[Kind.WRITE] = 0.0
    http = http_for(ft, KeyName.SNIPER, b, ok)
    await SigWriteClient(http, TID).cancel_all(TID, exchange_id="36")
    assert ft.now == pytest.approx(2.5, abs=0.3) and b.total_bypass == 0
    await http.aclose()


# ----------------------------------------------------------------------------- cancel-all body


def _cancel_all_schema() -> dict[str, Any]:
    spec_path = Path(__file__).resolve().parents[2] / "docs" / "api-1.json"
    if not spec_path.exists():
        pytest.skip("SIG API spec not included in this repo")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    body = spec["paths"]["/orders/cancel-all"]["post"]["requestBody"]
    schema: dict[str, Any] = body["content"]["application/json"]["schema"]
    return schema


@pytest.mark.parametrize("kw", [{}, {"exchange_id": "36"}, {"market_id": "26"}])
async def test_cancel_all_body_matches_the_spec(kw: dict[str, str]) -> None:
    """SIG 2026-10-01: a cancel-all body that is not valid JSON matching the schema is
    rejected with 400 and cancels NOTHING. Ours must only use the documented fields,
    numeric-string ids, and never exchangeId together with marketId."""
    ft = FakeTime()
    sent: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(req)
        return httpx.Response(200, json={"cancelled": 0})

    http = http_for(ft, KeyName.OPS, None, handler)
    await SigWriteClient(http, TID).cancel_all(
        TID, exchange_id=kw.get("exchange_id"), market_id=kw.get("market_id"))
    await http.aclose()
    (req,) = sent
    assert req.method == "POST" and req.url.path.endswith("/orders/cancel-all")
    assert req.headers["content-type"] == "application/json"
    body = json.loads(req.content)  # valid JSON
    props = _cancel_all_schema()["properties"]
    assert isinstance(body, dict) and set(body) <= set(props)
    assert body["tournamentId"] == TID
    for field in ("exchangeId", "marketId"):
        if field in body:
            assert isinstance(body[field], str)
            assert re.fullmatch(props[field].get("pattern", r"\d+"), body[field])
    assert not ("exchangeId" in body and "marketId" in body)


async def test_cancel_all_rejects_both_scopes_locally() -> None:
    ft = FakeTime()
    http = http_for(ft, KeyName.OPS, None, ok)
    with pytest.raises(ValueError, match="mutually exclusive"):
        await SigWriteClient(http, TID).cancel_all(TID, exchange_id="36", market_id="26")
    await http.aclose()


async def test_cancel_all_400_is_not_retried() -> None:
    ft = FakeTime()
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": {"code": "INVALID_JSON", "message": "bad"}})

    http = http_for(ft, KeyName.OPS, None, handler)
    with pytest.raises(SigApiError, match="bad"):
        await SigWriteClient(http, TID).cancel_all(TID)
    await http.aclose()
    assert calls == 1
