"""Mock SIG participant API (FastAPI), close enough to docs/api-1.json for end-to-end runs.

Run:  .venv/bin/python -m sigcup.mock.server --port 8099
Base URL for clients: ``http://127.0.0.1:8099/api/v1`` (routes are also served at the root).
Default accepted keys: ``mock-sniper``, ``mock-probes``, ``mock-logger``, ``mock-ops`` and
``mock-extra1``..``mock-extra8`` (all the same account, like our real keys). Admin/test
controls live under ``/_admin/*`` (no auth, never rate limited).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from sigcup.mock.engine import (
    MM_PROFILE,
    Engine,
    EngineError,
    MarketMakerConfig,
    ReserveMode,
    iso,
    parse_iso,
)
from sigcup.mock.faults import PRE_HANDLER, FaultInjector, FaultKind
from sigcup.mock.fixtures import MarketFixture, Universe, generate_universe, load_snapshot
from sigcup.mock.gateway import OrderDesk

API_PREFIX = "/api/v1"
ME = "me-profile-0001"
DEFAULT_KEYS = {k: ME for k in ("mock-sniper", "mock-probes", "mock-logger", "mock-ops",
                                 *(f"mock-extra{i}" for i in range(1, 9)))}


@dataclass
class MockConfig:
    api_keys: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_KEYS))
    accept_any_key: bool = False  # any non-empty key -> ME
    reserve_mode: ReserveMode = "full"
    open_at: datetime | None = None  # None = trading open
    not_open_status: int = 403
    not_open_code: str = "FORBIDDEN"  # real code unknown (VERIFY at the open)
    not_open_message: str = "Tournament trading has not started"
    read_limit: int = 100
    write_limit: int = 30
    rate_window_s: float = 60.0
    seed: int = 7
    snapshot_path: str | None = None
    seed_market_maker: bool = True
    mm: MarketMakerConfig = field(default_factory=MarketMakerConfig)
    max_quantity: int = 1_000_000


class RateLimiter:
    """Sliding-window per-key limiter: ``limit`` requests per ``window_s``."""

    def __init__(self, clock: Callable[[], datetime], window_s: float) -> None:
        self.clock = clock
        self.window_s = window_s
        self._hits: dict[tuple[str, str], deque[float]] = {}

    def allow(self, key: str, kind: str, limit: int) -> bool:
        now = self.clock().timestamp()
        q = self._hits.setdefault((key, kind), deque())
        while q and q[0] <= now - self.window_s:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True

    def reset(self) -> None:
        self._hits.clear()


def _race_suffix(title: str) -> str | None:
    for party in ("Democratic", "Republican"):
        prefix = f"Will the {party} Party win the "
        if title.startswith(prefix):
            return title[len(prefix) :].rstrip("?")
    return None


class MockState:
    """Everything the app serves. Tests construct it directly and poke at it."""

    def __init__(
        self,
        config: MockConfig | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
        universe: Universe | None = None,
    ) -> None:
        self.config = config or MockConfig()
        self.clock = clock or (lambda: datetime.now(UTC))
        self._universe_override = universe
        self.faults = FaultInjector()
        self.limiter = RateLimiter(self.clock, self.config.rate_window_s)
        self.reset()

    def reset(self) -> None:
        cfg = self.config
        if self._universe_override is not None:
            universe = self._universe_override
        elif cfg.snapshot_path:
            universe = load_snapshot(cfg.snapshot_path)
        else:
            universe = generate_universe(cfg.seed)
        self.universe = universe
        self.engine = Engine(
            universe,
            clock=self.clock,
            reserve_mode=cfg.reserve_mode,
            open_at=cfg.open_at,
            max_quantity=cfg.max_quantity,
            not_open_status=cfg.not_open_status,
            not_open_code=cfg.not_open_code,
            not_open_message=cfg.not_open_message,
        )
        self.engine.mm = cfg.mm
        for profile in set(cfg.api_keys.values()) | {ME}:
            self.engine.ensure_account(profile, username=f"user-{profile[-4:]}")
        if cfg.seed_market_maker:
            self.engine.seed_market_maker()
        self.desk = OrderDesk(self.engine, self.faults, universe.tournament.id)
        self.relationships = self._build_relationships()
        self.desk.relationships = {
            r["id"]: {n["exchangeId"] for n in r["nodes"]} for r in self.relationships
        }
        self.limiter.reset()
        self.faults.clear()

    @property
    def tournament_id(self) -> str:
        return self.universe.tournament.id

    def profile_for_key(self, key: str) -> str | None:
        if key in self.config.api_keys:
            return self.config.api_keys[key]
        return ME if self.config.accept_any_key and key else None

    # ---- relationships (D/R pairs -> non-exhaustive mutually exclusive) -------------------

    def _build_relationships(self) -> list[dict[str, Any]]:
        by_race: dict[str, list[MarketFixture]] = {}
        for m in self.universe.markets:
            suffix = _race_suffix(m.title)
            if suffix is not None and len(m.exchanges) == 1:
                by_race.setdefault(suffix, []).append(m)
        rels = []
        for suffix, markets in by_race.items():
            if len(markets) != 2:
                continue
            ex_ids = [m.exchanges[0].exchange_id for m in markets]
            rel_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"sigmock:{self.tournament_id}:{suffix}"))
            rels.append(
                {
                    "id": rel_id,
                    "type": "mutually_exclusive",
                    "source": "auto_derived",
                    "status": "active",
                    "label": f"{suffix}: D/R",
                    "reason": "At most one party wins the race",
                    "isExhaustive": False,
                    "expression": {
                        "kind": "or",
                        "children": [{"kind": "leaf", "exchangeId": int(e)} for e in ex_ids],
                    },
                    "nodes": [
                        {
                            "exchangeId": m.exchanges[0].exchange_id,
                            "marketId": m.market_id,
                            "marketTitle": m.title,
                            "outcome": "YES",
                            "currentPrice": None,
                            "role": "member",
                            "contractId": None,
                        }
                        for m in markets
                    ],
                    "direction": {
                        "kind": "symmetric",
                        "fromExchangeIds": ex_ids,
                        "toExchangeIds": ex_ids,
                        "description": "Members are mutually exclusive",
                    },
                    "constraint": {
                        "description": "Sum of member YES prices must not exceed 1",
                        "priceRule": "sum(P) <= 1",
                        "boundSemantics": "upper",
                        "evaluationEndpoint": "/api/v1/relationships/constraints",
                    },
                    "createdAt": "2026-09-15T00:00:00.000Z",
                    "updatedAt": "2026-09-15T00:00:00.000Z",
                    "version": 1,
                }
            )
        return rels


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _state(request: Request) -> MockState:
    st: MockState = request.app.state.mock
    return st


def _profile(request: Request) -> str:
    profile: str = request.state.profile
    return profile


def _json(status: int, body: Any, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(body, status_code=status, headers=headers)


def _q_int(request: Request, name: str, default: int, lo: int, hi: int) -> int:
    raw = request.query_params.get(name)
    if raw is None:
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise EngineError(400, "VALIDATION_ERROR", f"{name} must be an integer") from exc
    if not lo <= val <= hi:
        raise EngineError(400, "VALIDATION_ERROR", f"{name} must be between {lo} and {hi}")
    return val


def _cursor_offset(request: Request) -> int:
    raw = request.query_params.get("cursor")
    if not raw:
        return 0
    try:
        return int(base64.urlsafe_b64decode(raw.encode()).decode())
    except Exception as exc:
        raise EngineError(400, "INVALID_CURSOR", "Pagination cursor could not be decoded") from exc


def _cursor(offset: int) -> str:
    return base64.urlsafe_b64encode(str(offset).encode()).decode()


def _page(items: list[Any], offset: int, limit: int) -> tuple[list[Any], bool, str | None]:
    chunk = items[offset : offset + limit]
    more = offset + limit < len(items)
    return chunk, more, _cursor(offset + limit) if more else None


def _check_tid(st: MockState, request: Request) -> None:
    tid = request.query_params.get("tournamentId")
    if tid is None:
        return
    try:
        uuid.UUID(tid)
    except ValueError as exc:
        raise EngineError(400, "VALIDATION_ERROR", "tournamentId must be a UUID") from exc
    if tid != st.tournament_id:
        raise EngineError(403, "FORBIDDEN", "Not a member of the requested tournament")


def _check_slug(st: MockState, slug: str) -> None:
    if slug != st.universe.tournament.slug:
        raise EngineError(404, "NOT_FOUND", f"Tournament {slug} not found")


def _digits(value: str, what: str) -> str:
    if not value.isdigit():
        raise EngineError(400, "INVALID_ID", f"{what} must be a numeric id")
    return value


async def _body(request: Request) -> Any:
    raw = await request.body()
    if not raw.strip():
        return None
    try:
        return await request.json()
    except ValueError as exc:
        raise EngineError(400, "INVALID_JSON", "Request body is not valid JSON") from exc


def _tournament_ctx(st: MockState) -> dict[str, Any]:
    t = st.universe.tournament
    return {
        "id": t.id,
        "slug": t.slug,
        "name": t.name,
        "currencyName": t.currency_name,
        "isOngoingPlay": False,
    }


def _market(st: MockState, m: MarketFixture) -> dict[str, Any]:
    latest = st.engine.state.latest_price
    return {
        "id": m.market_id,
        "title": m.title,
        "thumbnailUrl": None,
        "status": m.status,
        "createdAt": m.created_at,
        "settlementDate": m.settlement_date,
        "settledWith": None,
        "settledOn": None,
        "categories": m.categories,
        "isComposite": m.is_composite,
        "isMultiOutcome": m.is_multi_outcome,
        "exchanges": [
            {
                "id": e.exchange_id,
                "option": e.option,
                "latestPrice": latest.get(e.exchange_id),
                "initialPrice": e.initial_price,
            }
            for e in m.exchanges
        ],
        "contexts": [
            {
                "type": "tournament",
                "tournament": _tournament_ctx(st),
                "exchanges": [
                    {"id": e.exchange_id, "latestPrice": latest.get(e.exchange_id)}
                    for e in m.exchanges
                ],
            }
        ],
        "creator": {"id": "sig-admin", "username": "SIG"},
    }


def _get_market(st: MockState, market_id: str) -> MarketFixture:
    m = st.engine.markets.get(_digits(market_id, "Market id"))
    if m is None:
        raise EngineError(404, "NOT_FOUND", f"Market {market_id} not found")
    return m


def _get_exchange_market(st: MockState, exchange_id: str) -> str:
    mid = st.engine.exchange_market.get(_digits(exchange_id, "Exchange id"))
    if mid is None:
        raise EngineError(404, "NOT_FOUND", f"Exchange {exchange_id} not found")
    return mid


def _account_value(st: MockState, profile: str) -> tuple[float, float, float]:
    """(cash, holdings market value, cost basis)."""
    cash = st.engine.ensure_account(profile).balance
    mv, cb = st.engine.holdings_value(profile)
    return cash, mv, cb


# --------------------------------------------------------------------------------------
# Participant API routes
# --------------------------------------------------------------------------------------


def build_router() -> APIRouter:
    r = APIRouter()

    @r.get("/account")
    async def account(request: Request) -> JSONResponse:
        st, me = _state(request), _profile(request)
        acct = st.engine.ensure_account(me)
        return _json(
            200,
            {
                "id": me,
                "username": acct.username,
                "email": None,
                "createdAt": iso(acct.created_at),
                "avatarUrl": None,
                "bio": None,
                "balance": acct.balance,
            },
        )

    def _tsummary(st: MockState, me: str) -> dict[str, Any]:
        t = st.universe.tournament
        return {
            "id": t.id,
            "slug": t.slug,
            "name": t.name,
            "description": t.description,
            "status": t.status,
            "startDate": t.start_date,
            "endDate": t.end_date,
            "initialBalance": t.initial_balance,
            "currencyName": t.currency_name,
            "myBalance": st.engine.ensure_account(me).balance,
            "isPendingEnrolment": False,
        }

    @r.get("/tournaments")
    async def tournaments(request: Request) -> JSONResponse:
        st, me = _state(request), _profile(request)
        status = request.query_params.get("status", "any")
        limit = _q_int(request, "limit", 50, 1, 100)
        offset = _q_int(request, "offset", 0, 0, 10**9)
        rows = [{**_tsummary(st, me), "joinedAt": "2026-09-20T00:00:00.000Z"}]
        if status not in ("any", st.universe.tournament.status):
            rows = []
        page = rows[offset : offset + limit]
        return _json(
            200,
            {
                "data": page,
                "pagination": {
                    "limit": limit,
                    "offset": offset,
                    "hasMore": False,
                    "total": len(rows),
                },
            },
        )

    @r.get("/tournaments/{slug}")
    async def tournament(request: Request, slug: str) -> JSONResponse:
        st, me = _state(request), _profile(request)
        _check_slug(st, slug)
        body = _tsummary(st, me)
        body["memberCount"] = len(
            [a for a in st.engine.state.accounts.values() if not a.is_market_maker]
        )
        body["marketCount"] = len(st.universe.markets)
        return _json(200, body)

    @r.get("/markets")
    async def markets(request: Request) -> JSONResponse:
        st = _state(request)
        _check_tid(st, request)
        q = request.query_params
        limit = _q_int(request, "limit", 20, 1, 100)
        offset = _cursor_offset(request)
        rows = list(st.universe.markets)
        if (ids := q.get("ids")) is not None:
            wanted = {i.strip() for i in ids.split(",") if i.strip()}
            rows = [m for m in rows if m.market_id in wanted]
        if (status := q.get("status")) and status != "any":
            want = "settled" if status == "resolved" else status
            rows = [m for m in rows if m.status == want]
        if search := q.get("search"):
            rows = [m for m in rows if search.lower() in m.title.lower()]
        if category := q.get("category"):
            rows = [
                m for m in rows if category in {c.lower().replace(" ", "-") for c in m.categories}
            ]
        if (comp := q.get("is_composite")) is not None:
            rows = [m for m in rows if m.is_composite == (comp == "true")]
        if (multi := q.get("is_multi_outcome")) is not None:
            rows = [m for m in rows if m.is_multi_outcome == (multi == "true")]
        page, more, nxt = _page(rows, offset, limit)
        return _json(
            200,
            {
                "data": [_market(st, m) for m in page],
                "pagination": {
                    "total": len(rows),
                    "limit": limit,
                    "hasMore": more,
                    "nextCursor": nxt,
                },
            },
        )

    @r.get("/markets/{market_id}")
    async def market(request: Request, market_id: str) -> JSONResponse:
        st = _state(request)
        _check_tid(st, request)
        return _json(200, _market(st, _get_market(st, market_id)))

    @r.get("/markets/{market_id}/orderbook")
    async def market_orderbook(request: Request, market_id: str) -> JSONResponse:
        st = _state(request)
        _check_tid(st, request)
        m = _get_market(st, market_id)
        depth = _q_int(request, "depth", 20, 1, 200)
        exchanges = []
        for e in m.exchanges:
            bids, asks = st.engine.book_levels(e.exchange_id, depth)
            implied = (
                (bids[0]["price"] + asks[0]["price"]) / 2
                if bids and asks
                else st.engine.state.latest_price.get(e.exchange_id)
            )
            exchanges.append(
                {
                    "exchangeId": e.exchange_id,
                    "option": e.option,
                    "asOf": st.engine.book_version(e.exchange_id),
                    "impliedProbability": implied,
                    "bids": bids,
                    "asks": asks,
                }
            )
        combined = {"exchanges": exchanges, "overround": None, "hasArbitrageOpportunity": False}
        return _json(
            200,
            {
                **combined,
                "contexts": [
                    {"type": "tournament", "tournament": _tournament_ctx(st), "orderbook": combined}
                ],
            },
        )

    @r.get("/exchanges/prices")
    async def exchange_prices(request: Request) -> JSONResponse:
        st = _state(request)
        _check_tid(st, request)
        raw = request.query_params.get("ids")
        if not raw:
            raise EngineError(400, "VALIDATION_ERROR", "ids is required")
        ids = [i.strip() for i in raw.split(",") if i.strip()]
        if len(ids) > 100:
            raise EngineError(400, "VALIDATION_ERROR", "ids accepts at most 100 exchange ids")
        data, missing = [], []
        for ex in ids:
            mid = st.engine.exchange_market.get(ex)
            if mid is None:
                missing.append(ex)
                continue
            bid, ask = st.engine.top(ex)
            opt = next(e.option for e in st.engine.markets[mid].exchanges if e.exchange_id == ex)
            data.append(
                {
                    "exchangeId": ex,
                    "marketId": mid,
                    "option": opt,
                    "latestPrice": st.engine.state.latest_price.get(ex),
                    "bestBid": bid,
                    "bestAsk": ask,
                    "spread": round(ask - bid, 3) if bid is not None and ask is not None else None,
                }
            )
        return _json(200, {"data": data, "missingIds": missing})

    @r.get("/exchanges/{exchange_id}/orderbook")
    async def exchange_orderbook(request: Request, exchange_id: str) -> JSONResponse:
        st = _state(request)
        _check_tid(st, request)
        mid = _get_exchange_market(st, exchange_id)
        depth = _q_int(request, "depth", 20, 1, 200)
        bids, asks = st.engine.book_levels(exchange_id, depth)
        bb = bids[0]["price"] if bids else None
        ba = asks[0]["price"] if asks else None
        return _json(
            200,
            {
                "exchangeId": exchange_id,
                "marketId": mid,
                "asOf": st.engine.book_version(exchange_id),
                "depth": depth,
                "bids": bids,
                "asks": asks,
                "bestBid": bb,
                "bestAsk": ba,
                "spread": round(ba - bb, 3) if bb is not None and ba is not None else None,
            },
        )

    @r.get("/exchanges/{exchange_id}/trades")
    async def exchange_trades(request: Request, exchange_id: str) -> JSONResponse:
        st = _state(request)
        _check_tid(st, request)
        mid = _get_exchange_market(st, exchange_id)
        limit = _q_int(request, "limit", 50, 1, 200)
        offset = _cursor_offset(request)
        q = request.query_params
        start = parse_iso(q["from"]) if "from" in q else datetime(2026, 1, 1, tzinfo=UTC)
        end = parse_iso(q["to"]) if "to" in q else st.clock()
        trades = [
            t
            for t in st.engine.exchange_trades(exchange_id)
            if start <= t.created_at and ("to" not in q or t.created_at < end)
        ]
        trades.sort(key=lambda t: t.sequence, reverse=True)
        page, more, nxt = _page(trades, offset, limit)
        data = [
            {
                "id": str(t.trade_id),
                "createdAt": iso(t.created_at),
                "price": t.price,
                "size": int(t.size),
                "side": t.side,
                "volume": t.volume,
            }
            for t in page
        ]
        return _json(
            200,
            {
                "exchangeId": exchange_id,
                "marketId": mid,
                "from": iso(start),
                "to": iso(end),
                "data": data,
                "pagination": {"limit": limit, "hasMore": more, "nextCursor": nxt},
                "coverage": {
                    "complete": True,
                    "projectedThroughSequence": st.engine.state.next_trade_id - 1,
                },
            },
        )

    @r.get("/orders")
    async def list_orders(request: Request) -> JSONResponse:
        st, me = _state(request), _profile(request)
        _check_tid(st, request)
        st.engine.sweep_expired()
        q = request.query_params
        status = q.get("status", "open")
        if status not in ("open", "closed", "expired", "all"):
            raise EngineError(400, "VALIDATION_ERROR", "status must be open|closed|expired|all")
        limit = _q_int(request, "limit", 50, 1, 200)
        offset = _cursor_offset(request)
        rows = [o for o in st.engine.state.orders.values() if o.profile_id == me]
        if ex := q.get("exchangeId"):
            rows = [o for o in rows if o.exchange_id == ex]
        if mk := q.get("marketId"):
            rows = [o for o in rows if o.market_id == mk]
        if status == "open":
            rows = [o for o in rows if o.is_open]
        elif status == "expired":
            rows = [o for o in rows if o.status == "expired"]
        elif status == "closed":  # filled, cancelled, or expired (api-1.json)
            rows = [o for o in rows if not o.is_open]
        rows.sort(key=lambda o: o.order_id, reverse=True)
        page, more, nxt = _page(rows, offset, limit)
        return _json(
            200,
            {
                "data": [st.engine.order_resource(o) for o in page],
                "pagination": {"limit": limit, "hasMore": more, "nextCursor": nxt},
                "coverage": {"complete": True, "projectedThroughSequence": None},
            },
        )

    def _own_order(st: MockState, me: str, order_id: str) -> Any:
        st.engine.sweep_expired()
        o = st.engine.state.orders.get(int(_digits(order_id, "Order id")))
        if o is None:
            raise EngineError(404, "NOT_FOUND", f"Order {order_id} not found")
        if o.profile_id != me:
            raise EngineError(403, "FORBIDDEN", "Cannot access another user's order")
        return o

    @r.get("/orders/{order_id}")
    async def get_order(request: Request, order_id: str) -> JSONResponse:
        st, me = _state(request), _profile(request)
        return _json(200, st.engine.order_resource(_own_order(st, me, order_id)))

    @r.get("/orders/{order_id}/fills")
    async def order_fills(request: Request, order_id: str) -> JSONResponse:
        st, me = _state(request), _profile(request)
        o = _own_order(st, me, order_id)
        limit = _q_int(request, "limit", 50, 1, 200)
        offset = _cursor_offset(request)
        fills = st.engine.order_fills(o.order_id)
        page, more, nxt = _page(fills, offset, limit)
        # REST fill quantities are OUTCOME-SIGNED: negative = NO side (api-1.json).
        def signed(f: Any) -> float:
            return float(f.quantity if f.side == "yes" else -f.quantity)

        total = sum(signed(f) for f in fills)
        return _json(
            200,
            {
                "orderId": o.order_id,
                "exchangeId": o.exchange_id,
                "tournamentId": st.tournament_id,
                "data": [
                    {
                        "id": f.fill_id,
                        "price": f.price,
                        "quantity": signed(f),
                        "side": f.side,
                        "filledAt": iso(f.filled_at),
                    }
                    for f in page
                ],
                "pagination": {"limit": limit, "hasMore": more, "nextCursor": nxt},
                "coverage": {"complete": True, "projectedThroughSequence": None},
                "totalQuantityFilled": total,
                "avgFillPrice": o.fill_price,
            },
        )

    @r.post("/orders")
    async def place_order(request: Request) -> JSONResponse:
        st = _state(request)
        status, body, headers = st.desk.place_single(_profile(request), await _body(request))
        return _json(status, body, headers)

    @r.post("/orders/batch")
    async def place_batch(request: Request) -> JSONResponse:
        st = _state(request)
        status, body, headers = st.desk.place_batch(_profile(request), await _body(request))
        return _json(status, body, headers)

    @r.post("/orders/multi-leg")
    async def place_multi_leg(request: Request) -> JSONResponse:
        st = _state(request)
        status, body, headers = st.desk.place_multi_leg(_profile(request), await _body(request))
        return _json(status, body, headers)

    @r.post("/orders/cancel-all")
    async def cancel_all(request: Request) -> JSONResponse:
        st = _state(request)
        status, body, headers = st.desk.cancel_all(_profile(request), await _body(request))
        return _json(status, body, headers)

    @r.delete("/orders/{order_id}")
    async def cancel_order(request: Request, order_id: str) -> JSONResponse:
        st, me = _state(request), _profile(request)
        o = st.engine.cancel(me, int(_digits(order_id, "Order id")))
        return _json(
            200,
            {"orderId": o.order_id, "tournamentId": st.tournament_id, "message": "Order cancelled"},
        )

    @r.get("/tournaments/{slug}/portfolio/positions")
    async def positions(request: Request, slug: str) -> JSONResponse:
        st, me = _state(request), _profile(request)
        _check_slug(st, slug)
        rows = []
        tot_mv = tot_cb = 0.0
        for ex, lots in st.engine.positions(me):
            mid = st.engine.exchange_market[ex]
            m = st.engine.markets[mid]
            side = lots[0].side
            qty = sum(lot.quantity for lot in lots)
            cb = sum(lot.quantity * lot.entry_price for lot in lots)
            val = st.engine.valuation_price(ex)
            mv = qty * (val if side == "yes" else 1 - val)
            tot_mv, tot_cb = tot_mv + mv, tot_cb + cb
            rows.append(
                {
                    "exchangeId": ex,
                    "marketId": mid,
                    "marketTitle": m.title,
                    "option": m.exchanges[0].option,
                    "settled": False,
                    "quantity": qty if side == "yes" else -qty,
                    "avgCost": round(cb / qty, 6),
                    "currentPrice": val,
                    "marketValue": round(mv, 6),
                    "costBasis": round(cb, 6),
                    "unrealizedPnl": round(mv - cb, 6),
                    "unrealizedPnlPct": round((mv - cb) / cb * 100, 4) if cb else 0.0,
                    "moneyEarned": 0.0,
                    "lots": [
                        {
                            "lotId": lot.lot_id,
                            "side": lot.side,
                            "quantity": lot.quantity,
                            "entryPrice": lot.entry_price,
                            "openedAt": iso(lot.opened_at),
                        }
                        for lot in lots
                    ],
                }
            )
        return _json(
            200,
            {
                "positions": rows,
                "summary": {
                    "totalMarketValue": round(tot_mv, 6),
                    "totalCostBasis": round(tot_cb, 6),
                    "totalUnrealizedPnl": round(tot_mv - tot_cb, 6),
                },
            },
        )

    @r.get("/tournaments/{slug}/portfolio/fills")
    async def portfolio_fills(request: Request, slug: str) -> JSONResponse:
        st, me = _state(request), _profile(request)
        _check_slug(st, slug)
        q = request.query_params
        limit = _q_int(request, "limit", 50, 1, 200)
        offset = _cursor_offset(request)
        fills = st.engine.profile_fills(me)
        if ex := q.get("exchangeId"):
            fills = [f for f in fills if f.exchange_id == ex]
        if mk := q.get("marketId"):
            fills = [f for f in fills if f.market_id == mk]
        fills = sorted(fills, key=lambda f: f.fill_id, reverse=True)
        page, more, nxt = _page(fills, offset, limit)
        return _json(
            200,
            {
                "data": [st.engine.fill_resource(f) for f in page],
                "pagination": {"limit": limit, "hasMore": more, "nextCursor": nxt},
                "coverage": {"complete": True, "projectedThroughSequence": None},
            },
        )

    @r.get("/tournaments/{slug}/portfolio/pnl")
    async def pnl(request: Request, slug: str) -> JSONResponse:
        st, me = _state(request), _profile(request)
        _check_slug(st, slug)
        period = request.query_params.get("period", "quarter")
        cash, mv, cb = _account_value(st, me)
        total = cash + mv
        initial = st.engine.initial_balance
        return _json(
            200,
            {
                "period": period,
                "periodStart": None,
                "periodEnd": iso(st.clock()),
                "periodPnl": round(total - initial, 6),
                "unrealizedPnl": round(mv - cb, 6),
                "totalAccountValue": round(total, 6),
                "totalHoldingsValue": mv,
                "totalCostBasis": cb,
                "roi": round((total - initial) / initial * 100, 4),
                "sharpe": None,
            },
        )

    @r.get("/tournaments/{slug}/leaderboard")
    async def leaderboard(request: Request, slug: str) -> JSONResponse:
        st, me = _state(request), _profile(request)
        _check_slug(st, slug)
        period = request.query_params.get("period", "all")
        limit = _q_int(request, "limit", 50, 1, 100)
        offset = _q_int(request, "offset", 0, 0, 10**9)
        entries: list[dict[str, Any]] = []
        for acct in st.engine.state.accounts.values():
            if acct.is_market_maker or not st.engine.has_traded(acct.profile_id):
                continue
            cash, mv, _ = _account_value(st, acct.profile_id)
            fills = st.engine.profile_fills(acct.profile_id)
            volume = sum(f.quantity * (f.price if f.side == "yes" else 1 - f.price) for f in fills)
            p = cash + mv - st.engine.initial_balance
            roi = max(-500.0, min(500.0, round(p / volume * 100, 2))) if volume else 0.0
            entries.append(
                {
                    "profileId": acct.profile_id,
                    "username": acct.username,
                    "pnl": round(p, 6),
                    "tradesCount": len(fills),
                    "volume": round(volume, 6),
                    "winRate": None,
                    "roi": roi,
                }
            )
        entries.sort(key=lambda e: -e["pnl"])
        rank = 0
        for i, e in enumerate(entries):
            if i == 0 or e["pnl"] != entries[i - 1]["pnl"]:
                rank = i + 1
            e["rank"] = rank
        my_rank = next((e["rank"] for e in entries if e["profileId"] == me), None)
        return _json(
            200,
            {
                "leaderboard": entries[offset : offset + limit],
                "total": len(entries),
                "period": period,
                "limit": limit,
                "offset": offset,
                "myRank": my_rank,
                "season": {"season_key": "current", "archived": False},
                "boundGroups": [],
                "activeGroupId": None,
            },
        )

    @r.get("/relationships")
    async def relationships(request: Request) -> JSONResponse:
        st = _state(request)
        _check_tid(st, request)
        q = request.query_params
        rels = st.relationships
        if mk := q.get("marketId"):
            rels = [x for x in rels if any(n["marketId"] == mk for n in x["nodes"])]
        if ex := q.get("exchangeId"):
            rels = [x for x in rels if any(n["exchangeId"] == ex for n in x["nodes"])]
        if t := q.get("type"):
            rels = [x for x in rels if x["type"] == t]
        limit = _q_int(request, "limit", 100, 1, 200)
        page, more, nxt = _page(rels, _cursor_offset(request), limit)
        out = []
        for rel in page:
            nodes = [
                {**n, "currentPrice": st.engine.state.latest_price.get(n["exchangeId"])}
                for n in rel["nodes"]
            ]
            out.append({**rel, "nodes": nodes})
        return _json(
            200, {"data": out, "pagination": {"limit": limit, "hasMore": more, "nextCursor": nxt}}
        )

    @r.get("/relationships/constraints")
    async def constraints(request: Request) -> JSONResponse:
        st = _state(request)
        _check_tid(st, request)
        q = request.query_params
        violations_only = q.get("violationsOnly", "false") == "true"
        min_violation = float(q.get("minViolation", "0.01"))
        data = []
        for rel in st.relationships:
            if (mk := q.get("marketId")) and not any(n["marketId"] == mk for n in rel["nodes"]):
                continue
            if (rid := q.get("relationshipId")) and rel["id"] != rid:
                continue
            prices = [
                {"exchangeId": n["exchangeId"], "price": st.engine.valuation_price(n["exchangeId"])}
                for n in rel["nodes"]
            ]
            total = sum(p["price"] for p in prices)
            violation = max(0.0, round(total - 1, 6))
            violated = violation >= min_violation
            if violations_only and not violated:
                continue
            data.append(
                {
                    "relationshipId": rel["id"],
                    "type": rel["type"],
                    "violationAmount": violation,
                    "reason": "sum of member prices exceeds 1" if violated else "satisfied",
                    "suggestedCorrectiveTrades": [],
                    "observedPrices": prices,
                    "bound": 1.0,
                    "lowerBound": None,
                    "upperBound": 1.0,
                    "currentValue": round(total, 6),
                    "evaluationStatus": "violated" if violated else "satisfied",
                    "diagnostic": None,
                    "tournamentId": st.tournament_id,
                    "direction": rel["direction"],
                    "constraint": rel["constraint"],
                }
            )
        return _json(
            200,
            {
                "data": data,
                "violationsCount": sum(1 for d in data if d["evaluationStatus"] == "violated"),
                "computedAt": iso(st.clock()),
            },
        )

    @r.get("/portfolio/collateral")
    async def collateral(request: Request) -> JSONResponse:
        st = _state(request)
        _check_tid(st, request)
        return _json(200, {"data": []})  # ALL collateral is not emulated

    @r.post("/realtime/token")
    async def realtime_token(request: Request) -> JSONResponse:
        st, me = _state(request), _profile(request)
        return _json(
            200,
            {
                "token": f"mock-realtime-{uuid.uuid4().hex}",
                "expiresAt": iso(st.clock() + timedelta(hours=3)),
                "supabaseUrl": "http://127.0.0.1:0/mock-realtime",
                "anonKey": "mock-anon-key",
                "channels": {"user": f"user:{me}"},
            },
        )

    return r


# --------------------------------------------------------------------------------------
# Admin routes (no auth, no rate limit)
# --------------------------------------------------------------------------------------


def build_admin_router() -> APIRouter:
    r = APIRouter(prefix="/_admin")

    async def body(request: Request) -> dict[str, Any]:
        raw = await _body(request)
        return raw if isinstance(raw, dict) else {}

    @r.post("/reset")
    async def reset(request: Request) -> JSONResponse:
        st, b = _state(request), await body(request)
        if "reserveMode" in b:
            st.config.reserve_mode = b["reserveMode"]
        if "openAt" in b:
            st.config.open_at = parse_iso(b["openAt"]) if b["openAt"] else None
        st.reset()
        return _json(200, {"ok": True})

    @r.post("/open-time")
    async def open_time(request: Request) -> JSONResponse:
        st, b = _state(request), await body(request)
        value = b.get("openAt")
        st.config.open_at = st.engine.open_at = parse_iso(value) if value else None
        return _json(200, {"openAt": iso(st.engine.open_at)})

    @r.post("/reserve-mode")
    async def reserve_mode(request: Request) -> JSONResponse:
        st, b = _state(request), await body(request)
        mode = b.get("mode")
        if mode not in ("full", "none"):
            raise EngineError(400, "VALIDATION_ERROR", "mode must be full|none")
        st.config.reserve_mode = st.engine.reserve_mode = mode
        return _json(200, {"mode": mode})

    @r.get("/faults")
    async def get_faults(request: Request) -> JSONResponse:
        return _json(200, {"faults": _state(request).faults.active()})

    @r.post("/faults")
    async def post_faults(request: Request) -> JSONResponse:
        st, b = _state(request), await body(request)
        if b.get("clear"):
            st.faults.clear()
        elif "kind" in b:
            try:
                kind = FaultKind(b["kind"])
            except ValueError as exc:
                raise EngineError(400, "VALIDATION_ERROR", f"unknown fault {b['kind']}") from exc
            st.faults.inject(
                kind,
                b.get("count", 1),
                path=b.get("path"),
                method=b.get("method"),
                **(b.get("params") or {}),
            )
        return _json(200, {"faults": st.faults.active()})

    @r.post("/mm/quotes")
    async def mm_quotes(request: Request) -> JSONResponse:
        st, b = _state(request), await body(request)
        ex = str(b.get("exchangeId", ""))
        if b.get("clear"):
            n = st.engine.cancel_all(MM_PROFILE, exchange_id=ex)
            return _json(200, {"cancelled": n})
        st.engine.requote(
            ex,
            float(b["fairValue"]),
            spread=b.get("spread"),
            levels=b.get("levels"),
            depth=b.get("depth"),
            level_step=b.get("levelStep"),
        )
        bids, asks = st.engine.book_levels(ex, 20)
        return _json(200, {"exchangeId": ex, "bids": bids, "asks": asks})

    @r.post("/counterparty/order")
    async def counterparty(request: Request) -> JSONResponse:
        st, b = _state(request), await body(request)
        profile = str(b.pop("profileId", "counterparty-0001"))
        st.engine.ensure_account(profile, username=profile)
        o = st.engine.place(profile, st.engine.parse_order(b), enforce_open=False)
        return _json(200, st.engine.order_response(o))

    @r.post("/balance")
    async def balance(request: Request) -> JSONResponse:
        st, b = _state(request), await body(request)
        acct = st.engine.ensure_account(str(b.get("profileId", ME)))
        acct.balance = float(b["balance"])
        return _json(200, {"profileId": acct.profile_id, "balance": acct.balance})

    @r.get("/snapshot")
    async def snapshot(request: Request) -> JSONResponse:
        st = _state(request)
        e = st.engine
        return _json(
            200,
            {
                "now": iso(st.clock()),
                "openAt": iso(e.open_at),
                "reserveMode": e.reserve_mode,
                "tournamentId": st.tournament_id,
                "markets": len(st.universe.markets),
                "accounts": {
                    a.profile_id: {
                        "balance": a.balance,
                        "reserved": e.reserved(a.profile_id),
                        "marketMaker": a.is_market_maker,
                    }
                    for a in e.state.accounts.values()
                },
                "positions": {
                    pid: {ex: e.net_quantity(pid, ex) for ex, _ in e.positions(pid)}
                    for pid in e.state.accounts
                },
                "openOrders": len(e.open_orders()),
                "myOpenOrders": [e.order_resource(o) for o in e.open_orders(ME)],
                "fills": len(e.state.fills),
                "trades": len(e.state.trades),
                "faults": st.faults.active(),
            },
        )

    return r


# --------------------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------------------

_UNAUTHED_PREFIXES = ("/_admin", "/docs", "/openapi.json", "/healthz", "/redoc")


def _api_path(path: str) -> str:
    return path[len(API_PREFIX) :] or "/" if path.startswith(API_PREFIX) else path


def _fault_response(kind: FaultKind) -> JSONResponse:
    table: dict[FaultKind, tuple[int, str, str]] = {
        FaultKind.RATE_LIMIT: (429, "RATE_LIMITED", "Per-key rate limit exceeded"),
        FaultKind.TX_CONFLICT: (503, "TX_CONFLICT", "Serializable transaction conflict"),
        FaultKind.SERVICE_UNAVAILABLE: (503, "SERVICE_UNAVAILABLE", "Service unavailable"),
        FaultKind.REQUEST_IN_FLIGHT: (
            409,
            "REQUEST_IN_FLIGHT",
            "The same idempotency key is still executing",
        ),
    }
    status, code, msg = table[kind]
    headers = {"Retry-After": "60"} if kind is FaultKind.RATE_LIMIT else None
    return _json(status, EngineError(status, code, msg).body(), headers)


def create_app(state: MockState | None = None) -> FastAPI:
    app = FastAPI(title="sigcup mock SIG API", version="0.1.0")
    app.state.mock = state or MockState()

    @app.middleware("http")
    async def gate(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        path = request.url.path
        if path.startswith(_UNAUTHED_PREFIXES):
            return await call_next(request)
        st: MockState = app.state.mock
        api_path, method = _api_path(path), request.method
        auth = request.headers.get("authorization", "")
        key = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        key = key or request.headers.get("x-api-key", "").strip()
        if not key:
            return _json(401, EngineError(401, "MISSING_API_KEY", "No API key provided").body())
        profile = st.profile_for_key(key)
        if profile is None:
            return _json(401, EngineError(401, "INVALID_API_KEY", "Key not recognised").body())
        request.state.profile = profile
        request.state.api_key = key
        latency = st.faults.take(FaultKind.LATENCY, api_path, method)
        if latency is not None:
            await asyncio.sleep(float(latency.params.get("ms", 500)) / 1000)
        for kind in PRE_HANDLER:
            if st.faults.take(kind, api_path, method):
                return _fault_response(kind)
        is_read = method in ("GET", "HEAD")
        limit = st.config.read_limit if is_read else st.config.write_limit
        if not st.limiter.allow(key, "read" if is_read else "write", limit):
            return _fault_response(FaultKind.RATE_LIMIT)
        return await call_next(request)

    @app.exception_handler(EngineError)
    async def engine_error(_: Request, exc: EngineError) -> JSONResponse:
        return _json(exc.status, exc.body())

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "NOT_FOUND", 405: "VALIDATION_ERROR"}.get(exc.status_code, "INTERNAL_ERROR")
        return _json(exc.status_code, EngineError(exc.status_code, code, str(exc.detail)).body())

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _json(
            400,
            EngineError(
                400, "VALIDATION_ERROR", "Invalid request", {"errors": str(exc.errors())}
            ).body(),
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    router = build_router()
    app.include_router(router, prefix=API_PREFIX)
    app.include_router(router)
    app.include_router(build_admin_router())
    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    p = argparse.ArgumentParser(description="Mock SIG participant API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--keys", help="comma-separated accepted API keys (default: mock-*)")
    p.add_argument("--accept-any-key", action="store_true")
    p.add_argument("--reserve-mode", choices=["full", "none"], default="full")
    p.add_argument("--open-at", help="ISO-8601 trading open time (orders 403 before it)")
    p.add_argument("--snapshot", help="serve markets from a captured JSON snapshot")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--no-mm", action="store_true", help="do not seed market-maker liquidity")
    p.add_argument("--mm-spread", type=float, default=0.04)
    p.add_argument("--mm-depth", type=int, default=500)
    p.add_argument("--mm-levels", type=int, default=5)
    a = p.parse_args(argv)
    cfg = MockConfig(
        accept_any_key=a.accept_any_key,
        reserve_mode=a.reserve_mode,
        open_at=parse_iso(a.open_at) if a.open_at else None,
        snapshot_path=a.snapshot,
        seed=a.seed,
        seed_market_maker=not a.no_mm,
        mm=MarketMakerConfig(spread=a.mm_spread, depth=a.mm_depth, levels=a.mm_levels),
    )
    if a.keys:
        cfg.api_keys = {k.strip(): ME for k in a.keys.split(",") if k.strip()}
    uvicorn.run(create_app(MockState(cfg)), host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
