"""Pure parsers: SIG JSON (camelCase, per docs/api-1.json) -> ``core.models`` types and a
few SIG-specific response models. No I/O here, so everything is trivially unit-testable.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

import structlog
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from sigcup.core.models import (
    Action,
    AllEconomics,
    BookLevel,
    BookVersion,
    Exchange,
    Fill,
    Market,
    OrderBook,
    Position,
    Quote,
    Side,
    Trade,
)

log = structlog.get_logger(__name__)


class _SigModel(BaseModel):
    """SIG response model: camelCase aliases, tolerant of new fields, immutable."""

    model_config = ConfigDict(
        frozen=True, extra="ignore", alias_generator=to_camel, populate_by_name=True
    )


# --------------------------------------------------------------------------------------
# SIG-specific response models (no core equivalent)
# --------------------------------------------------------------------------------------


class AccountInfo(_SigModel):
    id: str
    username: str | None = None
    created_at: datetime | None = None
    balance: float | None = None


class TournamentInfo(_SigModel):
    id: str
    slug: str
    name: str
    status: str
    start_date: datetime | None = None
    end_date: datetime | None = None
    initial_balance: float | None = None
    currency_name: str | None = None
    member_count: int | None = None
    market_count: int | None = None
    my_balance: float | None = None
    is_pending_enrolment: bool | None = None
    joined_at: datetime | None = None


class OrderInfo(_SigModel):
    """GET /orders item and GET /orders/{id}. ``price_limit`` is side-relative."""

    order_id: str = Field(alias="id")
    exchange_id: str
    side: Side
    action: Action
    quantity: float
    price_limit: float | None = None
    open: bool
    created_at: datetime
    expiration_date: datetime | None = None


class OrderAck(_SigModel):
    """Response of POST /orders (and each successful batch/multi-leg item).

    ``action``/``side``/``price``/``quantity`` are the CANONICAL fields as placed (a flat
    ``sell yes q@p`` comes back as ``buy no q@(1-p)``). They may be absent on replays
    of responses stored before SIG added them.
    """

    order_id: str | None = None
    exchange_id: str
    open: bool
    remaining_quantity: float | None = None
    action: Action | None = None
    side: Side | None = None
    price: float | None = None
    quantity: int | None = None
    terminal_reason_code: str | None = None
    quantity_traded: float = 0.0
    total_cost: float = 0.0
    fill_price: float | None = None
    all: AllEconomics | None = None


class PricesResult(_SigModel):
    quotes: list[Quote]
    missing_ids: list[str]


class CollateralComponent(_SigModel):
    profile_id: str | None = None
    tournament_id: str | None = None
    outstanding_advance: float
    component_id: str
    covered_exchange_ids: list[str] = Field(default_factory=list)
    relationship_ids: list[str] = Field(default_factory=list)
    guaranteed_payout_floor: float | None = None
    diagnostic: str | None = None


class LeaderboardEntry(_SigModel):
    rank: int
    profile_id: str
    username: str | None = None
    pnl: float | None = None
    trades_count: int | None = None
    volume: float | None = None
    win_rate: float | None = None
    roi: float | None = None
    final_total_value: float | None = None  # archived-season entries
    final_balance: float | None = None


class LeaderboardPage(_SigModel):
    entries: list[LeaderboardEntry] = Field(alias="leaderboard")
    total: int
    period: str
    limit: int
    offset: int
    my_rank: int | None = None


class PnlSnapshot(_SigModel):
    period: str
    period_start: datetime | None = None
    period_end: datetime | None = None
    period_pnl: float | None = None
    unrealized_pnl: float
    total_account_value: float
    total_holdings_value: float
    total_cost_basis: float
    roi: float | None = None
    sharpe: float | None = None


class SmartScore(_SigModel):
    market_type: str
    smart_score: float
    smart_score_decayed: float | None = None
    is_elite: bool
    rank: int | None = None
    total_traders: int | None = None
    minimum_elite_score: float | None = None
    calculation_as_of: datetime | None = None


class OrderFillsPage(_SigModel):
    order_id: str
    exchange_id: str
    tournament_id: str | None = None
    fills: list[Fill]
    total_quantity_filled: float
    avg_fill_price: float | None = None


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _str_or_none(v: Any) -> str | None:
    return None if v is None else str(v)


def _f(v: Any) -> float | None:
    return None if v is None else float(v)


def _dt(v: Any) -> datetime | None:
    if v is None or v == "":
        return None
    if isinstance(v, datetime):
        dt = v
    else:
        s = str(v)
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
    # Contract: every timestamp is tz-aware UTC. A naive server timestamp would make
    # every later comparison with an aware datetime raise TypeError; SIG serves UTC.
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


def _side(v: Any) -> Side:
    return Side(str(v).lower())


# --------------------------------------------------------------------------------------
# Markets
# --------------------------------------------------------------------------------------


def _context_prices(raw: dict[str, Any], tournament_id: str | None) -> dict[str, float | None]:
    """latestPrice per exchange from the tournament context matching ``tournament_id``."""
    if tournament_id is None:
        return {}
    for ctx in raw.get("contexts") or []:
        t = ctx.get("tournament") or {}
        if ctx.get("type") == "tournament" and str(t.get("id")) == tournament_id:
            return {str(e["id"]): _f(e.get("latestPrice")) for e in ctx.get("exchanges") or []}
    return {}


def parse_market(raw: dict[str, Any], tournament_id: str | None = None) -> Market:
    """Market + exchanges. ``latest_price`` is the tournament-context price when the
    response carries a matching context (SIG returns null until the first trade)."""
    market_id = str(raw["id"])
    ctx_prices = _context_prices(raw, tournament_id)
    exchanges = []
    for e in raw.get("exchanges") or []:
        eid = str(e["id"])
        latest = ctx_prices[eid] if eid in ctx_prices else _f(e.get("latestPrice"))
        exchanges.append(
            Exchange(
                exchange_id=eid,
                market_id=market_id,
                option=e.get("option"),
                initial_price=_f(e.get("initialPrice")),
                latest_price=latest,
            )
        )
    return Market(
        market_id=market_id,
        title=str(raw["title"]),
        status=raw["status"],
        is_composite=bool(raw.get("isComposite", False)),
        is_multi_outcome=bool(raw.get("isMultiOutcome", False)),
        settlement_date=_dt(raw.get("settlementDate")),
        settled_with=raw.get("settledWith"),
        categories=[str(c) for c in raw.get("categories") or []],
        exchanges=exchanges,
    )


# --------------------------------------------------------------------------------------
# Books and quotes
# --------------------------------------------------------------------------------------


def _levels(rows: Any) -> list[BookLevel]:
    return [BookLevel(price=float(r["price"]), quantity=float(r["quantity"])) for r in rows or []]


def _version(raw: Any) -> BookVersion | None:
    if not isinstance(raw, dict):
        return None
    at = _dt(raw.get("at"))
    if raw.get("sequence") is None or at is None:
        return None
    return BookVersion(sequence=int(raw["sequence"]), at=at)


def _sorted_book(bids: list[BookLevel], asks: list[BookLevel]) -> tuple[list[BookLevel], ...]:
    """Enforce the OrderBook contract (bids desc, asks asc) regardless of server order."""
    return (
        sorted(bids, key=lambda lv: lv.price, reverse=True),
        sorted(asks, key=lambda lv: lv.price),
    )


def parse_exchange_book(
    raw: dict[str, Any], origin: Literal["rest", "realtime", "mock"] = "rest"
) -> OrderBook:
    """GET /exchanges/{id}/orderbook."""
    bids, asks = _sorted_book(_levels(raw.get("bids")), _levels(raw.get("asks")))
    return OrderBook(
        exchange_id=str(raw["exchangeId"]),
        market_id=str(raw["marketId"]),
        bids=bids,
        asks=asks,
        as_of=_version(raw.get("asOf")),
        next_expiry_at=_dt(raw.get("nextExpiryAt")),
        origin=origin,
    )


def parse_market_books(
    raw: dict[str, Any], market_id: str, tournament_id: str | None
) -> list[OrderBook]:
    """GET /markets/{id}/orderbook. Prefer the context matching ``tournament_id``; fall
    back to the legacy top-level ``exchanges`` (which mirror the requested/default
    context)."""
    book: dict[str, Any] | None = None
    if tournament_id is not None:
        for ctx in raw.get("contexts") or []:
            t = ctx.get("tournament") or {}
            if ctx.get("type") == "tournament" and str(t.get("id")) == tournament_id:
                book = ctx.get("orderbook")
                break
    exchanges = (book or raw).get("exchanges") or []
    out = []
    for e in exchanges:
        bids, asks = _sorted_book(_levels(e.get("bids")), _levels(e.get("asks")))
        out.append(
            OrderBook(
                exchange_id=str(e["exchangeId"]),
                market_id=market_id,
                bids=bids,
                asks=asks,
                as_of=_version(e.get("asOf")),
                next_expiry_at=_dt(e.get("nextExpiryAt")),
            )
        )
    return out


def parse_quote(raw: dict[str, Any]) -> Quote:
    """GET /exchanges/prices item (BulkExchangePrice)."""
    return Quote(
        exchange_id=str(raw["exchangeId"]),
        market_id=str(raw["marketId"]),
        latest_price=_f(raw.get("latestPrice")),
        best_bid=_f(raw.get("bestBid")),
        best_ask=_f(raw.get("bestAsk")),
        spread=_f(raw.get("spread")),
    )


def parse_trade(raw: dict[str, Any], exchange_id: str, market_id: str) -> Trade | None:
    """GET /exchanges/{id}/trades item. Returns None for rows without a price."""
    price = _f(raw.get("price"))
    if price is None:
        return None
    executed_at = _dt(raw.get("createdAt"))
    if executed_at is None:
        return None
    return Trade(
        trade_id=_str_or_none(raw.get("id")),
        sequence=None,
        exchange_id=exchange_id,
        market_id=market_id,
        price=price,
        quantity=float(raw.get("size") or 0),
        executed_at=executed_at,
    )


# --------------------------------------------------------------------------------------
# Fills, positions, orders
# --------------------------------------------------------------------------------------


def parse_fill(raw: dict[str, Any], *, market_id: str | None = None,
               exchange_id: str | None = None) -> Fill | None:
    """Portfolio fill or order-fill row. Returned ``price`` is YES-normalized (REST gives a
    side-relative price; converted below).
    Returns None (and warns) for a row with no price; positions reconcile from REST.

    REST ``quantity`` is OUTCOME-SIGNED (negative = NO side, per docs/api-1.json) while
    ``core.models.Fill.quantity`` is always positive with direction in ``side``. We take
    the absolute value; ``side`` stays authoritative (a sign/side mismatch is logged)."""
    price = _f(raw.get("price"))
    mid = raw.get("marketId", market_id)
    eid = raw.get("exchangeId", exchange_id)
    executed_at = _dt(raw.get("filledAt"))
    if price is None or mid is None or eid is None or executed_at is None:
        log.warning("sig_fill_unparseable", fill_id=raw.get("id"))
        return None
    side = _side(raw["side"])
    signed_qty = float(raw["quantity"])
    if (signed_qty < 0) != (side is Side.NO) and signed_qty != 0:
        log.warning("sig_fill_sign_side_mismatch", fill_id=raw.get("id"),
                    side=side.value, quantity=signed_qty)
    # LIVE-VERIFIED 2026-10-01: REST portfolio/order fills report the SIDE-RELATIVE price
    # (a NO fill at 2.5c shows price 0.025), unlike realtime fills (YES-normalized).
    # core.models.Fill.price is YES-normalized, so convert NO fills here.
    yes_price = price if side is Side.YES else round(1.0 - price, 6)
    return Fill(
        fill_id=_str_or_none(raw.get("id")),
        order_id=_str_or_none(raw.get("orderId")),
        exchange_id=str(eid),
        market_id=str(mid),
        side=side,
        price=yes_price,
        quantity=abs(signed_qty),
        executed_at=executed_at,
    )


def parse_position(raw: dict[str, Any]) -> Position:
    """TournamentPortfolioPosition. ``quantity`` > 0 = YES, < 0 = NO (per spec)."""
    return Position(
        exchange_id=str(raw["exchangeId"]),
        market_id=str(raw["marketId"]),
        quantity=float(raw["quantity"]),
        avg_cost=float(raw.get("avgCost") or 0.0),
        cost_basis=float(raw.get("costBasis") or 0.0),
        current_price=_f(raw.get("currentPrice")),
        unrealized_pnl=_f(raw.get("unrealizedPnl")),
    )


def parse_all_economics(raw: Any) -> AllEconomics | None:
    if not isinstance(raw, dict):
        return None
    return AllEconomics(
        full_notional_cost=float(raw["fullNotionalCost"]),
        effective_entry_cost=float(raw["effectiveEntryCost"]),
        collateral_savings=float(raw["collateralSavings"]),
        relationship_ids=[str(x) for x in raw.get("relationshipIds") or []],
        component_id=_str_or_none(raw.get("componentId")),
        guaranteed_payout_floor_after=float(raw["guaranteedPayoutFloorAfter"]),
        outstanding_advance_after=float(raw["outstandingAdvanceAfter"]),
        collateral_repayment=float(raw["collateralRepayment"]),
        net_buying_power_impact=float(raw["netBuyingPowerImpact"]),
    )


def _abs_or_none(v: float | None) -> float | None:
    return None if v is None else abs(v)


def parse_order_ack(raw: dict[str, Any]) -> OrderAck:
    """POST /orders 200 body (also batch item ``data`` and multi-leg ``results[].data``)."""
    return OrderAck(
        order_id=_str_or_none(raw.get("orderId")),
        exchange_id=str(raw["exchangeId"]),
        open=bool(raw["open"]),
        # LIVE 2026-10-02: SIG signs ``remainingQuantity`` by side (a resting NO order
        # of 877 reports -877). Everything downstream needs the size: the exposure book
        # treated a negative remaining as "nothing resting", so resting NO orders used
        # no per-race room until the next reconciliation (buckets were placed twice).
        remaining_quantity=_abs_or_none(_f(raw.get("remainingQuantity"))),
        action=Action(raw["action"]) if raw.get("action") else None,
        side=_side(raw["side"]) if raw.get("side") else None,
        price=_f(raw.get("price")),
        quantity=int(raw["quantity"]) if raw.get("quantity") is not None else None,
        terminal_reason_code=raw.get("terminalReasonCode"),
        quantity_traded=float(raw.get("quantityTraded") or 0.0),
        total_cost=float(raw.get("totalCost") or 0.0),
        fill_price=_f(raw.get("fillPrice")),
        all=parse_all_economics(raw.get("all")),
    )


def parse_order_info(raw: dict[str, Any]) -> OrderInfo:
    return OrderInfo.model_validate({**raw, "id": str(raw["id"])})


def parse_collateral(raw: dict[str, Any]) -> CollateralComponent:
    return CollateralComponent.model_validate(
        {**raw, "coveredExchangeIds": [str(x) for x in raw.get("coveredExchangeIds") or []]}
    )
