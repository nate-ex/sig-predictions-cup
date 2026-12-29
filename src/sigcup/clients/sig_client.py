"""SIG REST client: shared transport (``SigHttp``), read-only ``SigClient``, and startup
``bootstrap``.

Write endpoints are NOT here. They live in the private ``_sig_write`` module, which only
the risk-gated executor and the kill switch may import (enforced by
tests/test_import_guard.py).

Source of truth: docs/api-1.json. All tournament-scoped reads pass ``tournamentId`` (or
use ``/tournaments/{slug}/...``) explicitly: the org-bound key's default tournament is
not guaranteed to be ours.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import random
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
import structlog
from pydantic import BaseModel, ConfigDict, SecretStr

from sigcup.clients.sig_errors import (
    Forbidden,
    LocalRateLimited,
    SigApiError,
    SigError,
    SigNetworkError,
    Unauthorized,
    error_from_response,
)
from sigcup.clients.sig_parse import (
    AccountInfo,
    CollateralComponent,
    LeaderboardPage,
    OrderFillsPage,
    OrderInfo,
    PnlSnapshot,
    PricesResult,
    SmartScore,
    TournamentInfo,
    parse_collateral,
    parse_exchange_book,
    parse_fill,
    parse_market,
    parse_market_books,
    parse_order_info,
    parse_position,
    parse_quote,
    parse_trade,
)
from sigcup.core.config import Settings
from sigcup.core.logging import REDACTED, redact_value
from sigcup.core.models import Fill, KeyName, Market, OrderBook, Position, Trade
from sigcup.core.ratelimit import (
    AccountBudget,
    KeyRateLimiter,
    Kind,
    Priority,
    current_priority,
)

log = structlog.get_logger(__name__)

ApiCallHook = Callable[[dict[str, Any]], Awaitable[None]]
SleepFn = Callable[[float], Awaitable[None]]

# Reads (and cancels): 15 s read timeout, 5 s to connect.
DEFAULT_TIMEOUT = httpx.Timeout(15.0, connect=5.0)
# Order placements (POST /orders, /orders/batch, /orders/multi-leg). SIG writes are slow
# (p50 2-6 s live; a batch places its orders one at a time under a server-side budget and
# answers 503 when it runs out). A read timeout shorter than the server's own budget
# turns a slow-but-fine write into NETWORK_ERROR + "outcome unknown", and the same-key
# retry then collides with the still-running original (409 REQUEST_IN_FLIGHT). So wait
# long enough to hear SIG's real answer. Connect/pool stay short: a failure there means
# the request never left this process (safe to retry, not an unknown outcome).
DEFAULT_PLACE_TIMEOUT = httpx.Timeout(connect=5.0, read=45.0, write=10.0, pool=5.0)
# Keep connections warm between sporadic writes (httpx's default expiry is 5 s, so most
# writes paid a fresh TCP+TLS handshake). Per key: plenty for 24 writes/min + reads.
DEFAULT_LIMITS = httpx.Limits(max_connections=20, max_keepalive_connections=10,
                              keepalive_expiry=20.0)
# Transport failures that provably happen before any request byte is sent.
_NOT_SENT_ERRORS: tuple[type[Exception], ...] = (
    httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout,
)
PRICES_CHUNK = 100
RATE_LIMIT_PENALTY_S = 60.0


async def _noop_hook(_row: dict[str, Any]) -> None:
    return None


# --------------------------------------------------------------------------------------
# Retry policy helpers (shared with _sig_write)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RetryPolicy:
    backoff_base_s: float = 0.1
    backoff_cap_s: float = 5.0
    max_attempts: int = 6  # total attempts for 503 / network / transient 5xx
    max_429_attempts: int = 3  # reads only: total attempts when 429s keep coming
    # Writes, 409 REQUEST_IN_FLIGHT (our own earlier attempt with this key is still
    # running on SIG). Same key + identical body after each wait; once the original
    # finishes, SIG replays its stored response (a pure status lookup). SIG's lease is
    # 90 s, but it ends as soon as the original completes (seconds, typically), so we
    # poll briefly inline and then hand off as UNKNOWN (the executor triggers an early
    # reconciliation) instead of blocking the bot for 90-180 s. Each retry costs a write.
    in_flight_waits_s: tuple[float, ...] = (1.5, 3.0, 6.0)
    max_unknown_attempts: int = 4  # writes: 502 ORDER_STATUS_UNKNOWN / network
    max_not_sent_attempts: int = 3  # writes: connect/pool failures (provably not sent)
    # Writes: stop retrying an uncertain placement after this long (from the first send)
    # and report UNKNOWN; reconciliation resolves it. Bounds how long a bot waits.
    write_budget_s: float = 60.0


def backoff_delay(attempt: int, policy: RetryPolicy, rng: random.Random) -> float:
    """Exponential backoff with equal jitter. ``attempt`` is 0-based:
    ~100ms, 200ms, 400ms, ... capped at ``backoff_cap_s``."""
    d: float = min(policy.backoff_cap_s, policy.backoff_base_s * 2.0**attempt)
    return d / 2 + rng.uniform(0, d / 2)


_RECON_READ = re.compile(
    r"^/orders(/[^/]+(/fills)?)?$|/portfolio/(positions|fills)$")
_ACCOUNT_READ = re.compile(
    r"^/account$|/portfolio/(pnl|collateral)$|^/tournaments(/[^/]+)?$")
_BOOK_READ = re.compile(r"^/markets(/|$)|^/exchanges(/prices$|/[^/]+/(orderbook|price)$|$)")
_PLACE_WRITE = re.compile(r"^/orders(/batch|/multi-leg)?$")


def default_priority(method: str, path: str) -> Priority:
    """Account-budget priority of a request, from its method and path (so callers need
    no plumbing; override with ``sig_priority(...)`` or ``send(priority=...)``).

    Writes: cancels (``DELETE /orders/{id}``, ``POST /orders/cancel-all``) URGENT, order
    placement HIGH (the executor raises risk-reducing placements to URGENT with
    ``placement_priority``), anything else NORMAL. Reads: reconciliation (positions, orders,
    fills) URGENT, account balance / P&L HIGH, books and market data NORMAL, the rest
    (leaderboard, trades, history, relationships) LOW."""
    m = method.upper()
    if m in ("GET", "HEAD"):
        if _RECON_READ.search(path):
            return Priority.URGENT
        if _ACCOUNT_READ.search(path):
            return Priority.HIGH
        if _BOOK_READ.search(path):
            return Priority.NORMAL
        return Priority.LOW
    if m == "POST" and _PLACE_WRITE.search(path):
        return Priority.HIGH
    if path.startswith("/orders/"):  # cancel one order (DELETE) or cancel-all (POST)
        return Priority.URGENT
    return Priority.NORMAL


def placement_priority(risk_reducing: bool) -> Priority:
    """Account-budget priority of an order placement (single, batch or multi-leg).

    Risk-reducing placements (the recycler's sell-backs of caught positions; the risk
    manager has verified the claim before the executor sees it) are URGENT, the same
    tier as cancels: turning a catch back into cash must not queue behind new opening
    orders or re-price cancels (2026-10-03). Opening orders stay HIGH."""
    return Priority.URGENT if risk_reducing else Priority.HIGH


def penalty_seconds(retry_after: float | None) -> float:
    """429 penalty: 60 s, or Retry-After if the server asks for longer."""
    return float(max(RATE_LIMIT_PENALTY_S, retry_after or 0.0))


# --------------------------------------------------------------------------------------
# Transport
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RawResponse:
    status: int
    body: Any
    retry_after: float | None
    latency_ms: float

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def error(self) -> SigApiError:
        return error_from_response(self.status, self.body, self.retry_after)


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            from email.utils import parsedate_to_datetime

            when = parsedate_to_datetime(value)
            return max(0.0, (when - datetime.now(UTC)).total_seconds())
        except (TypeError, ValueError):
            return None


def _scrub(value: Any, secret: str) -> Any:
    """Redact sensitive keys/bearer tokens, then remove any literal occurrence of our key."""
    value = redact_value(value)
    if not secret:
        return value
    if isinstance(value, str):
        return value.replace(secret, REDACTED)
    if isinstance(value, dict):
        return {k: _scrub(v, secret) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v, secret) for v in value]
    return value


class SigHttp:
    """One instance per SIG API key. Rate-limits, sends, measures and logs every call.

    ``send`` performs exactly ONE HTTP attempt and never raises for HTTP error statuses
    (it returns a ``RawResponse``); it raises ``SigNetworkError`` on transport failure
    and ``LocalRateLimited`` if no token arrives within ``acquire_timeout_s``. Retry
    logic lives in ``SigClient`` (reads) and ``_sig_write`` (writes).

    ``account``: the process-wide :class:`AccountBudget` shared by every key (SIG's
    limits are per ACCOUNT since 2026-10-01). Each request takes this key's token, then
    an account token at its priority (``default_priority`` unless overridden). With an
    account budget attached a 429 pauses the ACCOUNT (Retry-After, else a short adaptive
    pause) instead of boxing this key for 60 s. ``account_bypass=True`` is for the
    kill switch's dedicated cancel clients only: they never wait for the soft target.
    """

    def __init__(
        self,
        *,
        key_name: KeyName,
        api_key: SecretStr,
        base_url: str,
        limiter: KeyRateLimiter | None = None,
        on_api_call: ApiCallHook | None = None,
        sleep: SleepFn = asyncio.sleep,
        transport: httpx.AsyncBaseTransport | None = None,
        account: AccountBudget | None = None,
        account_bypass: bool = False,
        timeout: httpx.Timeout = DEFAULT_TIMEOUT,
        rng: random.Random | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        policy: RetryPolicy | None = None,
        limits: httpx.Limits = DEFAULT_LIMITS,
        http2: bool = False,
    ) -> None:
        self.key_name = key_name
        self.base_url = base_url.rstrip("/")
        self.limiter = limiter or KeyRateLimiter(key_name.value)
        self.account = account
        self.account_bypass = account_bypass
        self.on_api_call: ApiCallHook = on_api_call or _noop_hook
        self.sleep = sleep
        self.rng = rng or random.Random()
        self.monotonic = monotonic
        self.policy = policy or RetryPolicy()
        self._secret = api_key.get_secret_value()
        if http2 and importlib.util.find_spec("h2") is None:
            # SIG (Vercel) negotiates h2, but httpx needs the optional ``h2`` package.
            log.warning("sig_http2_unavailable", key=key_name.value,
                        hint="install h2; falling back to HTTP/1.1")
            http2 = False
        # Off by default: on one multiplexed h2 connection a single GOAWAY/reset fails
        # every in-flight write at once (each an unknown outcome); a keep-alive HTTP/1.1
        # pool already avoids per-request handshakes.
        self.http2 = http2
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self._secret}",
                "Accept": "application/json",
                "User-Agent": "sigcup/0.1",
            },
            timeout=timeout,
            transport=transport,
            limits=limits,
            http2=http2,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> SigHttp:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    def penalize(self, retry_after: float | None = None) -> float:
        """After a 429. Without an account budget: 60 s penalty box on this key. With
        one, ``send`` has already paused the ACCOUNT (the budget is shared, so boxing one
        key for 60 s would only stall its bot); returns the pause still in force."""
        if self.account is not None:
            return max(self.account.pause_remaining(k) for k in Kind)
        seconds = penalty_seconds(retry_after)
        self.limiter.penalize(seconds)
        log.warning("sig_rate_limited", key=self.key_name.value, penalty_s=seconds)
        return seconds

    def note_429(self, kind: Kind, retry_after: float | None = None) -> float:
        """Report a 429 seen OUTSIDE ``send`` (the realtime token mint). Returns the
        pause in seconds."""
        if self.account is None:
            return self.penalize(retry_after)
        pause = self.account.on_429(kind, retry_after, bypass=self.account_bypass)
        log.warning("sig_rate_limited", key=self.key_name.value, kind=kind.value,
                    retry_after=retry_after, account_pause_s=round(pause, 1))
        return pause

    async def acquire(self, kind: Kind, timeout_s: float | None = None, *,
                      priority: Priority | None = None) -> None:
        """Wait for this key's token, then the account's, sleeping via the injected
        ``sleep``. ``timeout_s`` bounds the two waits together."""
        bucket = self.limiter.buckets[kind]
        start = self.monotonic()
        while not bucket.try_acquire():
            wait = max(bucket.wait_time(), 0.01)
            if timeout_s is not None:
                remaining = timeout_s - (self.monotonic() - start)
                if remaining <= 0 or wait > remaining:
                    raise LocalRateLimited(
                        429, "LOCAL_RATE_LIMIT", f"no {kind.value} token within {timeout_s}s"
                    )
            await self.sleep(wait)
        if self.account is None:
            return
        left = None if timeout_s is None else max(0.0, timeout_s - (self.monotonic() - start))
        pri = priority if priority is not None else (current_priority() or Priority.NORMAL)
        if not await self.account.acquire(
            kind, pri, key=self.key_name.value, timeout_s=left,
            bypass=self.account_bypass, sleep=self.sleep,
        ):
            raise LocalRateLimited(
                429, "LOCAL_RATE_LIMIT",
                f"no account {kind.value} token within {timeout_s}s (priority {pri.name})"
            )

    async def send(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        acquire_timeout_s: float | None = None,
        attempt: int = 1,
        http_timeout: httpx.Timeout | None = None,
        priority: Priority | None = None,
    ) -> RawResponse:
        """``http_timeout`` overrides the client default for this one request (placements
        pass ``DEFAULT_PLACE_TIMEOUT``). ``priority``: account-budget priority; default
        the enclosing ``sig_priority`` block, else ``default_priority(method, path)``."""
        method = method.upper()
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        kind = KeyRateLimiter.kind_for_method(method)
        if priority is None:
            priority = current_priority() or default_priority(method, path)
        await self.acquire(kind, acquire_timeout_s, priority=priority)
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()
        extra: dict[str, Any] = {} if http_timeout is None else {"timeout": http_timeout}
        try:
            resp = await self._client.request(
                method, path, params=clean_params or None, json=json_body, **extra
            )
        except httpx.TransportError as exc:
            latency_ms = (time.perf_counter() - t0) * 1000
            maybe_sent = not isinstance(exc, _NOT_SENT_ERRORS)
            name = type(exc).__name__
            await self._record(
                method, path, clean_params, json_body, None, None, latency_ms, started_at,
                attempt, error_code="NETWORK_ERROR",
                error_message=name if maybe_sent else f"{name} (not sent)",
            )
            raise SigNetworkError(f"{method} {path}: {name}: {exc}", maybe_sent=maybe_sent,
                                  exc_type=name) from exc
        latency_ms = (time.perf_counter() - t0) * 1000
        body: Any
        try:
            body = resp.json() if resp.content else None
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = {"_non_json": resp.text[:2000]}
        raw = RawResponse(
            status=resp.status_code,
            body=body,
            retry_after=_parse_retry_after(resp.headers.get("Retry-After")),
            latency_ms=latency_ms,
        )
        if self.account is not None:
            if raw.status == 429:
                self.note_429(kind, raw.retry_after)
            elif self.account_bypass:
                self.account.on_bypass_ok(kind)
        error_code = None if raw.ok else raw.error().code
        await self._record(
            method, path, clean_params, json_body, raw.status, body, latency_ms, started_at,
            attempt, error_code=error_code,
        )
        return raw

    async def _record(
        self,
        method: str,
        path: str,
        params: dict[str, Any],
        req_body: Any,
        status: int | None,
        resp_body: Any,
        latency_ms: float,
        started_at: datetime,
        attempt: int,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> None:
        row = {
            "ts": started_at,
            "key_name": self.key_name.value,
            "base_url": self.base_url,
            "method": method,
            "path": path,
            "query": _scrub(params, self._secret),
            "status": status,
            "latency_ms": round(latency_ms, 2),
            "error_code": error_code,
            "error_message": _scrub(error_message, self._secret),
            "attempt": attempt,
            "request_body": _scrub(req_body, self._secret),
            "response_body": _scrub(resp_body, self._secret),
        }
        try:
            await self.on_api_call(row)
        except Exception:  # storage must never break trading
            log.exception("sig_on_api_call_failed", path=path)

    # ----------------------------------------------------------------------------------
    # Read with retries
    # ----------------------------------------------------------------------------------

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """GET with the read retry policy. Returns the parsed JSON body.

        - 429: pause (the account budget when attached, else this key for 60 s or
          Retry-After), wait, retry (bounded).
        - 503 / 500 / 502 / 504 and network errors: exponential backoff with jitter.
        - Any other 4xx: raise immediately.
        """
        p = self.policy
        transient_attempts = 0
        rl_attempts = 0
        attempt = 0
        while True:
            attempt += 1
            try:
                raw = await self.send("GET", path, params=params, attempt=attempt)
            except SigNetworkError:
                transient_attempts += 1
                if transient_attempts >= p.max_attempts:
                    raise
                await self.sleep(backoff_delay(transient_attempts - 1, p, self.rng))
                continue
            if raw.ok:
                return raw.body
            err = raw.error()
            if raw.status == 429:
                self.penalize(raw.retry_after)
                rl_attempts += 1
                if rl_attempts >= p.max_429_attempts:
                    raise err
                continue  # acquire() waits out the penalty
            if raw.status in (500, 502, 503, 504):
                transient_attempts += 1
                if transient_attempts >= p.max_attempts:
                    raise err
                delay = backoff_delay(transient_attempts - 1, p, self.rng)
                if raw.retry_after:
                    delay = max(delay, min(raw.retry_after, RATE_LIMIT_PENALTY_S))
                await self.sleep(delay)
                continue
            raise err


# --------------------------------------------------------------------------------------
# Read client
# --------------------------------------------------------------------------------------


class SigClient:
    """Typed read-only SIG client bound to one key and one tournament."""

    def __init__(self, http: SigHttp, *, tournament_id: str, tournament_slug: str) -> None:
        self.http = http
        self.tournament_id = tournament_id
        self.tournament_slug = tournament_slug

    @classmethod
    def from_context(
        cls,
        settings: Settings,
        key_name: KeyName,
        ctx: SigContext,
        *,
        on_api_call: ApiCallHook | None = None,
        limiter: KeyRateLimiter | None = None,
        account: AccountBudget | None = None,
    ) -> SigClient:
        http = SigHttp(
            key_name=key_name,
            api_key=settings.sig_key(key_name),
            base_url=ctx.base_url,
            limiter=limiter,
            on_api_call=on_api_call,
            account=account,
        )
        return cls(http, tournament_id=ctx.tournament_id, tournament_slug=ctx.tournament_slug)

    async def aclose(self) -> None:
        await self.http.aclose()

    def _tid(self, tournament_id: str | None) -> str:
        return tournament_id or self.tournament_id

    def _slug(self, slug: str | None) -> str:
        return slug or self.tournament_slug

    async def _paginate(
        self, path: str, params: dict[str, Any], *, items_key: str = "data",
        max_pages: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Follow ``pagination.nextCursor`` while ``hasMore`` (at most ``max_pages``
        pages when set). Stops on a repeated or missing cursor so a server bug cannot
        loop us forever."""
        cursor: str | None = None
        seen: set[str] = set()
        pages = 0
        while True:
            body = await self.http.get(path, {**params, "cursor": cursor})
            pages += 1
            for item in body.get(items_key) or []:
                yield item
            if max_pages is not None and pages >= max_pages:
                return
            pag = body.get("pagination") or {}
            nxt = pag.get("nextCursor")
            if not pag.get("hasMore") or not nxt or nxt in seen:
                if pag.get("hasMore") and (not nxt or nxt in seen):
                    log.warning("sig_pagination_stopped", path=path, cursor=nxt)
                return
            seen.add(nxt)
            cursor = nxt

    # --- account / tournaments --------------------------------------------------------

    async def get_account(self) -> AccountInfo:
        return AccountInfo.model_validate(await self.http.get("/account"))

    async def list_tournaments(
        self, status: Literal["draft", "active", "ended", "any"] = "any"
    ) -> list[TournamentInfo]:
        out: list[TournamentInfo] = []
        offset = 0
        while True:
            body = await self.http.get(
                "/tournaments", {"status": status, "limit": 100, "offset": offset}
            )
            rows = body.get("data") or []
            out.extend(TournamentInfo.model_validate(r) for r in rows)
            if not (body.get("pagination") or {}).get("hasMore") or not rows:
                return out
            offset += len(rows)

    async def get_tournament(self, slug: str | None = None) -> TournamentInfo:
        return TournamentInfo.model_validate(
            await self.http.get(f"/tournaments/{self._slug(slug)}")
        )

    # --- markets ----------------------------------------------------------------------

    async def iter_markets(
        self,
        tournament_id: str | None = None,
        *,
        status: Literal["open", "closed", "settled", "any"] = "any",
    ) -> AsyncIterator[Market]:
        tid = self._tid(tournament_id)
        params = {"tournamentId": tid, "limit": 100, "status": status}
        async for raw in self._paginate("/markets", params):
            yield parse_market(raw, tid)

    async def list_markets(self, tournament_id: str | None = None) -> list[Market]:
        return [m async for m in self.iter_markets(tournament_id)]

    async def get_market(self, market_id: str) -> Market:
        raw = await self.http.get(f"/markets/{market_id}", {"tournamentId": self.tournament_id})
        return parse_market(raw, self.tournament_id)

    async def get_market_nodes(self, market_id: str) -> dict[str, Any]:
        body: dict[str, Any] = await self.http.get(
            f"/markets/{market_id}/nodes", {"tournamentId": self.tournament_id}
        )
        return body

    # --- books / prices / tape ---------------------------------------------------------

    async def get_market_orderbook(self, market_id: str, depth: int = 200) -> list[OrderBook]:
        raw = await self.http.get(
            f"/markets/{market_id}/orderbook",
            {"tournamentId": self.tournament_id, "depth": depth},
        )
        return parse_market_books(raw, market_id, self.tournament_id)

    async def get_exchange_orderbook(self, exchange_id: str, depth: int = 200) -> OrderBook:
        raw = await self.http.get(
            f"/exchanges/{exchange_id}/orderbook",
            {"tournamentId": self.tournament_id, "depth": depth},
        )
        return parse_exchange_book(raw)

    async def get_prices(self, exchange_ids: Sequence[str]) -> PricesResult:
        """Bulk top-of-book. Auto-chunks into <=100 ids per call, fetched concurrently."""
        ids = list(dict.fromkeys(str(i) for i in exchange_ids))  # dedupe, keep order
        if not ids:
            return PricesResult(quotes=[], missing_ids=[])
        chunks = [ids[i : i + PRICES_CHUNK] for i in range(0, len(ids), PRICES_CHUNK)]
        bodies = await asyncio.gather(
            *(
                self.http.get(
                    "/exchanges/prices",
                    {"ids": ",".join(c), "tournamentId": self.tournament_id},
                )
                for c in chunks
            )
        )
        quotes = [parse_quote(r) for b in bodies for r in b.get("data") or []]
        missing = [str(m) for b in bodies for m in b.get("missingIds") or []]
        return PricesResult(quotes=quotes, missing_ids=missing)

    async def get_trades(
        self,
        exchange_id: str,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        max_items: int | None = None,
    ) -> list[Trade]:
        params: dict[str, Any] = {
            "tournamentId": self.tournament_id,
            "limit": 200,
            "from": since.isoformat() if since else None,
            "to": until.isoformat() if until else None,
        }
        out: list[Trade] = []
        path = f"/exchanges/{exchange_id}/trades"
        cursor: str | None = None
        while True:
            body = await self.http.get(path, {**params, "cursor": cursor})
            market_id = str(body.get("marketId", ""))
            for r in body.get("data") or []:
                t = parse_trade(r, exchange_id, market_id)
                if t is not None:
                    out.append(t)
                if max_items is not None and len(out) >= max_items:
                    return out
            pag = body.get("pagination") or {}
            nxt = pag.get("nextCursor")
            if not pag.get("hasMore") or not nxt or nxt == cursor:
                return out
            cursor = nxt

    async def get_price_history(
        self,
        exchange_id: str,
        *,
        resolution: Literal["1m", "5m", "1h", "1d", "1w"] = "1h",
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        body: dict[str, Any] = await self.http.get(
            f"/exchanges/{exchange_id}/price-history",
            {
                "tournamentId": self.tournament_id,
                "resolution": resolution,
                "from": since.isoformat() if since else None,
                "to": until.isoformat() if until else None,
                "limit": limit,
            },
        )
        return body

    # --- orders -----------------------------------------------------------------------

    async def list_orders(
        self,
        status: Literal["open", "closed", "expired", "all"] = "open",
        *,
        exchange_id: str | None = None,
        market_id: str | None = None,
    ) -> list[OrderInfo]:
        params = {
            "status": status,
            "exchangeId": exchange_id,
            "marketId": market_id,
            "limit": 200,
            "tournamentId": self.tournament_id,
        }
        return [parse_order_info(r) async for r in self._paginate("/orders", params)]

    async def get_order(self, order_id: str) -> OrderInfo:
        return parse_order_info(await self.http.get(f"/orders/{order_id}"))

    async def get_order_fills(self, order_id: str, *, market_id: str) -> OrderFillsPage:
        """All fills of one order. The endpoint omits marketId, so the caller supplies it."""
        path = f"/orders/{order_id}/fills"
        fills: list[Fill] = []
        first: dict[str, Any] | None = None
        cursor: str | None = None
        while True:
            body = await self.http.get(path, {"limit": 200, "cursor": cursor})
            first = first or body
            eid = str(body["exchangeId"])
            for r in body.get("data") or []:
                f = parse_fill({**r, "orderId": body.get("orderId")},
                               market_id=market_id, exchange_id=eid)
                if f is not None:
                    fills.append(f)
            pag = body.get("pagination") or {}
            nxt = pag.get("nextCursor")
            if not pag.get("hasMore") or not nxt or nxt == cursor:
                break
            cursor = nxt
        return OrderFillsPage(
            order_id=str(first["orderId"]),
            exchange_id=str(first["exchangeId"]),
            tournament_id=first.get("tournamentId"),
            fills=fills,
            total_quantity_filled=float(first.get("totalQuantityFilled") or 0.0),
            avg_fill_price=first.get("avgFillPrice"),
        )

    # --- tournament portfolio (always slug-scoped, never /portfolio/* defaults) ---------

    async def get_positions(self, slug: str | None = None) -> list[Position]:
        """Raises ``MissingTournamentValuation`` (409) if holdings lack valuation prices."""
        body = await self.http.get(f"/tournaments/{self._slug(slug)}/portfolio/positions")
        return [parse_position(r) for r in body.get("positions") or []]

    async def get_fills(
        self,
        *,
        exchange_id: str | None = None,
        market_id: str | None = None,
        slug: str | None = None,
        max_pages: int | None = None,
        limit: int = 200,
    ) -> list[Fill]:
        """Newest first. ``max_pages``: stop after that many pages (None = all; the
        silent-feed fallback reads one page per poll)."""
        params = {"exchangeId": exchange_id, "marketId": market_id,
                  "limit": max(1, min(200, limit))}
        path = f"/tournaments/{self._slug(slug)}/portfolio/fills"
        out: list[Fill] = []
        if max_pages is not None and max_pages < 1:
            return out
        async for r in self._paginate(path, params, max_pages=max_pages):
            f = parse_fill(r)
            if f is not None:
                out.append(f)
        return out

    async def get_pnl(
        self,
        period: Literal["day", "week", "month", "quarter", "year", "all"] = "all",
        slug: str | None = None,
    ) -> PnlSnapshot:
        body = await self.http.get(
            f"/tournaments/{self._slug(slug)}/portfolio/pnl", {"period": period}
        )
        return PnlSnapshot.model_validate(body)

    async def get_history(
        self,
        interval: Literal["1h", "6h", "1d", "1w", "all"] = "1h",
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        slug: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = await self.http.get(
            f"/tournaments/{self._slug(slug)}/portfolio/history",
            {
                "interval": interval,
                "from": since.isoformat() if since else None,
                "to": until.isoformat() if until else None,
            },
        )
        return body

    async def get_transactions(
        self, *, types: str | None = None, slug: str | None = None
    ) -> list[dict[str, Any]]:
        path = f"/tournaments/{self._slug(slug)}/portfolio/transactions"
        return [r async for r in self._paginate(path, {"type": types, "limit": 200})]

    async def get_settlements(
        self, *, types: str | None = None, market_id: str | None = None,
        slug: str | None = None,
    ) -> list[dict[str, Any]]:
        path = f"/tournaments/{self._slug(slug)}/portfolio/settlements"
        params = {"type": types, "marketId": market_id, "limit": 200}
        return [r async for r in self._paginate(path, params)]

    async def get_collateral(self, tournament_id: str | None = None) -> list[CollateralComponent]:
        body = await self.http.get(
            "/portfolio/collateral", {"tournamentId": self._tid(tournament_id)}
        )
        return [parse_collateral(r) for r in body.get("data") or []]

    async def get_smart_score(self, slug: str | None = None) -> list[SmartScore]:
        body = await self.http.get(f"/tournaments/{self._slug(slug)}/me/smart-score")
        return [SmartScore.model_validate(r) for r in body or []]

    # --- leaderboards -----------------------------------------------------------------

    async def get_tournament_leaderboard(
        self,
        slug: str | None = None,
        period: Literal["1d", "7d", "30d", "all"] = "all",
        limit: int = 100,
        offset: int = 0,
    ) -> LeaderboardPage:
        body = await self.http.get(
            f"/tournaments/{self._slug(slug)}/leaderboard",
            {"period": period, "limit": limit, "offset": offset},
        )
        return LeaderboardPage.model_validate(body)

    async def get_leaderboards(
        self,
        *,
        sort: Literal["pnl", "roi", "winRate", "volume", "trades"] = "pnl",
        period: Literal["1d", "7d", "30d", "quarter", "all"] = "all",
        limit: int = 100,
        offset: int = 0,
        slug: str | None = None,
    ) -> LeaderboardPage:
        body = await self.http.get(
            "/leaderboards",
            {
                "tournamentSlug": self._slug(slug),
                "sort": sort,
                "period": period,
                "limit": limit,
                "offset": offset,
            },
        )
        return LeaderboardPage.model_validate(body)

    # --- relationships (ALL) ------------------------------------------------------------

    async def list_relationships(
        self,
        *,
        market_id: str | None = None,
        exchange_id: str | None = None,
        type: str | None = None,
        depth: int | None = None,
    ) -> list[dict[str, Any]]:
        params = {
            "marketId": market_id,
            "exchangeId": exchange_id,
            "type": type,
            "depth": depth,
            "limit": 200,
            "tournamentId": self.tournament_id,
        }
        return [r async for r in self._paginate("/relationships", params)]

    async def get_relationship_graph(self, market_id: str, depth: int = 2) -> dict[str, Any]:
        body: dict[str, Any] = await self.http.get(
            "/relationships/graph",
            {"marketId": market_id, "depth": depth, "tournamentId": self.tournament_id},
        )
        return body

    async def get_constraints(
        self,
        *,
        violations_only: bool = False,
        tournament_id: str | None = None,
        market_id: str | None = None,
        min_violation: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = await self.http.get(
            "/relationships/constraints",
            {
                "violationsOnly": "true" if violations_only else "false",
                "tournamentId": self._tid(tournament_id),
                "marketId": market_id,
                "minViolation": min_violation,
            },
        )
        return body


# --------------------------------------------------------------------------------------
# Startup verification
# --------------------------------------------------------------------------------------


class SigContext(BaseModel):
    """What bootstrap resolved; shared by every client of every key."""

    model_config = ConfigDict(frozen=True)

    base_url: str
    tournament_id: str
    tournament_slug: str
    tournament_name: str
    tournament_status: str
    start_date: datetime | None
    end_date: datetime | None
    profile_id: str  # account id == realtime user channel id
    username: str | None
    my_balance: float | None
    initial_balance: float | None
    verified_with_key: KeyName


# Waits between bootstrap passes while SIG is unreachable (``wait_for_sig``): 5, 10, 20,
# 40, then 60 s for as long as it takes.
BOOTSTRAP_BACKOFF_BASE_S = 5.0
BOOTSTRAP_BACKOFF_CAP_S = 60.0


def is_transient(exc: BaseException) -> bool:
    """True for failures that say "SIG is slow / down right now" (worth waiting out):
    transport errors and timeouts, 429 and any 5xx. Auth (401/403), validation and other
    4xx say "this will not fix itself" and are not transient."""
    if isinstance(exc, SigNetworkError):
        return True
    if isinstance(exc, SigApiError):
        return exc.status == 429 or exc.status >= 500
    return False


def bootstrap_backoff_s(attempt: int) -> float:
    """Wait after the ``attempt``-th failed bootstrap pass (1-based): 5, 10, 20, 40, 60..."""
    return float(min(BOOTSTRAP_BACKOFF_CAP_S,
                     BOOTSTRAP_BACKOFF_BASE_S * 2.0 ** min(attempt - 1, 10)))


async def bootstrap(
    settings: Settings,
    key_name: KeyName = KeyName.OPS,
    *,
    on_api_call: ApiCallHook | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: SleepFn = asyncio.sleep,
    limiter: KeyRateLimiter | None = None,
    wait_for_sig: bool = False,
    account_budget: AccountBudget | None = None,
) -> SigContext:
    """Find a working base URL via ``GET /account`` (primary, then fallback), then
    resolve the tournament by slug. Raises if neither URL works, the tournament is not
    found, or it disagrees with a configured ``SIG_TOURNAMENT_ID``.

    ``wait_for_sig=True`` (long-running processes: the app, the account snapshotter):
    while every failure is TRANSIENT (timeout / network / 429 / 5xx, see
    ``is_transient``) keep cycling through both URLs with backoff (5, 10, 20, 40, 60 s
    cap) instead of raising, so a SIG outage at startup means "wait", not a crash loop.
    A 401/403 raises at once (the key is bad on every URL), and so does a pass with no
    transient failure at all. Default False: one pass, then raise (kill-switch CLI and
    go-live checks must answer quickly)."""
    api_key = settings.sig_key(key_name)
    limiter = limiter or KeyRateLimiter(key_name.value)
    urls = list(dict.fromkeys([settings.sig_base_url, settings.sig_fallback_base_url]))
    attempt = 0
    while True:
        attempt += 1
        last_exc: Exception | None = None
        transient = False
        for base_url in urls:
            http = SigHttp(
                key_name=key_name, api_key=api_key, base_url=base_url, limiter=limiter,
                on_api_call=on_api_call, transport=transport, sleep=sleep,
                account=account_budget,
                policy=RetryPolicy(max_attempts=2, max_429_attempts=1),
            )
            try:
                try:
                    account = AccountInfo.model_validate(await http.get("/account"))
                except (SigError, ValueError) as exc:
                    log.warning("sig_base_url_failed", base_url=base_url, error=repr(exc))
                    last_exc = exc
                    if wait_for_sig and isinstance(exc, Unauthorized | Forbidden):
                        break  # the key itself is refused: waiting cannot help
                    transient = transient or is_transient(exc)
                    continue
                try:
                    client = SigClient(http, tournament_id="",
                                       tournament_slug=settings.sig_tournament_slug)
                    t = await client.get_tournament()
                except SigError as exc:
                    if not (wait_for_sig and is_transient(exc)):
                        raise
                    log.warning("sig_bootstrap_tournament_failed", base_url=base_url,
                                error=repr(exc))
                    last_exc = exc
                    transient = True
                    continue
            finally:
                await http.aclose()
            if settings.sig_tournament_id and settings.sig_tournament_id != t.id:
                raise RuntimeError(
                    f"tournament id mismatch: .env has {settings.sig_tournament_id}, "
                    f"SIG slug '{t.slug}' resolves to {t.id}"
                )
            ctx = SigContext(
                base_url=base_url,
                tournament_id=t.id,
                tournament_slug=t.slug,
                tournament_name=t.name,
                tournament_status=t.status,
                start_date=t.start_date,
                end_date=t.end_date,
                profile_id=account.id,
                username=account.username,
                my_balance=t.my_balance,
                initial_balance=t.initial_balance,
                verified_with_key=key_name,
            )
            log.info("sig_bootstrap_ok", base_url=base_url, tournament_id=t.id,
                     status=t.status, key=key_name.value, attempt=attempt)
            return ctx
        if not (wait_for_sig and transient) or isinstance(last_exc, Unauthorized | Forbidden):
            raise RuntimeError(f"no working SIG base URL among {urls}") from last_exc
        delay = bootstrap_backoff_s(attempt)
        log.warning("sig_bootstrap_retry", attempt=attempt, retry_in_s=delay,
                    key=key_name.value, error=repr(last_exc))
        await sleep(delay)


__all__ = [
    "DEFAULT_LIMITS",
    "DEFAULT_PLACE_TIMEOUT",
    "DEFAULT_TIMEOUT",
    "ApiCallHook",
    "RawResponse",
    "RetryPolicy",
    "SigClient",
    "SigContext",
    "SigHttp",
    "backoff_delay",
    "bootstrap",
    "bootstrap_backoff_s",
    "default_priority",
    "is_transient",
    "penalty_seconds",
    "placement_priority",
]
