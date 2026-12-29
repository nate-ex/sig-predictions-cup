"""Tiny matching engine emulating SIG's tournament trading semantics.

Model
-----
- One price-time-priority CLOB per exchange, in YES terms.
- Every order is canonicalized to a BUY: ``buy yes @p`` rests as a YES bid at ``p``;
  ``buy no @p`` rests as a YES ask at ``1-p``. A SELL becomes ``buy <other side> @(1-p)``.
  If the seller fully holds the shares, the response still reports ``action: sell``
  (closes conventionally); otherwise it reports the canonical complement BUY.
- Netting: a fill on the side opposite a held position cancels pairs FIFO and pays
  1 per cancelled pair to cash immediately (economically identical to a backed sell).
- Self-trade prevention: own resting orders are skipped; if any were crossed, the incoming
  remainder is cancelled with ``terminalReasonCode: "SelfTradePrevented"``.
- Expired orders are swept lazily at the start of every operation (reads included).
- Balance reservation (``reserve_mode``): ``full`` = resting buys reserve price x remaining;
  ``none`` = nothing reserved, makers are shrunk to fit their balance at fill time.

All monetary values are SUSQies; fill/trade prices are YES-normalized.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from sigcup.core.models import is_on_tick
from sigcup.mock.fixtures import MarketFixture, Universe

ReserveMode = Literal["full", "none"]
EPS = 1e-9
MM_PROFILE = "sig-market-maker"


def _r(x: float, nd: int = 6) -> float:
    return round(x + 0.0, nd)


def iso(ts: datetime | None) -> str | None:
    if ts is None:
        return None
    return ts.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_iso(value: str) -> datetime:
    ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return ts


class EngineError(Exception):
    """An API-level error: rendered as ``{error: {code, message, details}}``."""

    def __init__(
        self, status: int, code: str, message: str, details: dict[str, Any] | None = None
    ) -> None:
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.details = details or {}

    def body(self) -> dict[str, Any]:
        err: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            err["details"] = self.details
        return {"error": err}


# --------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------


@dataclass
class Account:
    profile_id: str
    username: str
    balance: float
    created_at: datetime
    is_market_maker: bool = False


@dataclass
class Lot:
    lot_id: str
    side: str  # "yes" | "no"
    quantity: float
    entry_price: float  # side-relative
    opened_at: datetime


@dataclass
class OrderState:
    order_id: int
    profile_id: str
    exchange_id: str
    market_id: str
    side: str  # canonical BUY side
    price: float | None  # canonical side-relative limit; None = market order
    quantity: int  # canonical quantity as admitted
    remaining: float
    created_at: datetime
    seq: int
    expiration: datetime | None
    reported_action: str
    reported_side: str
    reported_price: float | None
    status: str = "open"  # open | filled | cancelled | expired | closed
    traded: float = 0.0
    total_cost: float = 0.0
    yes_notional: float = 0.0  # sum(qty * yes_price) for fillPrice
    terminal_reason: str | None = None
    reserved: float = 0.0
    netting_payout: float = 0.0

    @property
    def is_open(self) -> bool:
        return self.status == "open"

    @property
    def yes_limit(self) -> float | None:
        if self.price is None:
            return None
        return self.price if self.side == "yes" else _r(1 - self.price, 3)

    @property
    def fill_price(self) -> float | None:
        return _r(self.yes_notional / self.traded, 6) if self.traded > EPS else None


@dataclass
class FillRec:
    fill_id: int
    order_id: int
    profile_id: str
    exchange_id: str
    market_id: str
    side: str
    price: float  # YES-normalized
    quantity: float  # positive; API signs it (negative = NO)
    filled_at: datetime


@dataclass
class TradeRec:
    trade_id: int
    sequence: int
    exchange_id: str
    market_id: str
    price: float  # YES-normalized
    size: float
    side: str  # taker's side, "YES" | "NO"
    volume: float
    created_at: datetime


@dataclass
class EngineState:
    accounts: dict[str, Account] = field(default_factory=dict)
    orders: dict[int, OrderState] = field(default_factory=dict)
    resting: dict[str, list[int]] = field(default_factory=dict)  # exchange -> order ids
    lots: dict[tuple[str, str], list[Lot]] = field(default_factory=dict)
    fills: list[FillRec] = field(default_factory=list)
    trades: list[TradeRec] = field(default_factory=list)
    book_seq: dict[str, int] = field(default_factory=dict)
    book_at: dict[str, datetime] = field(default_factory=dict)
    latest_price: dict[str, float] = field(default_factory=dict)
    next_order_id: int = 1001
    next_fill_id: int = 1
    next_trade_id: int = 1
    next_lot_id: int = 1
    next_seq: int = 1
    next_expiry: datetime | None = None  # soonest resting expiry (sweep fast path)


@dataclass(frozen=True)
class ParsedOrder:
    exchange_id: str
    side: str
    action: str
    quantity: int
    price: float | None  # None = market
    expiration: datetime | None


@dataclass
class MarketMakerConfig:
    spread: float = 0.04  # full width around fair value, YES terms
    levels: int = 5
    depth: int = 500  # shares per level
    level_step: float = 0.01
    balance: float = 1e12


# --------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------


class Engine:
    def __init__(
        self,
        universe: Universe,
        *,
        clock: Callable[[], datetime] | None = None,
        reserve_mode: ReserveMode = "full",
        open_at: datetime | None = None,
        initial_balance: float | None = None,
        max_quantity: int = 1_000_000,
        not_open_status: int = 403,
        not_open_code: str = "FORBIDDEN",
        not_open_message: str = "Tournament trading has not started",
    ) -> None:
        self.universe = universe
        self.clock = clock or (lambda: datetime.now(UTC))
        self.reserve_mode: ReserveMode = reserve_mode
        self.open_at = open_at
        self.initial_balance = (
            initial_balance if initial_balance is not None else universe.tournament.initial_balance
        )
        self.max_quantity = max_quantity
        self.not_open = (not_open_status, not_open_code, not_open_message)
        self.markets: dict[str, MarketFixture] = {m.market_id: m for m in universe.markets}
        self.exchange_market: dict[str, str] = {
            e.exchange_id: m.market_id for m in universe.markets for e in m.exchanges
        }
        self.state = EngineState()
        self.mm = MarketMakerConfig()

    # ---- accounts -------------------------------------------------------------------

    def ensure_account(
        self, profile_id: str, *, username: str | None = None, mm: bool = False
    ) -> Account:
        acct = self.state.accounts.get(profile_id)
        if acct is None:
            acct = Account(
                profile_id=profile_id,
                username=username or profile_id,
                balance=self.mm.balance if mm else self.initial_balance,
                created_at=self.clock(),
                is_market_maker=mm,
            )
            self.state.accounts[profile_id] = acct
        return acct

    def reserved(self, profile_id: str) -> float:
        return sum(
            o.reserved
            for o in self.state.orders.values()
            if o.profile_id == profile_id and o.is_open
        )

    def available(self, profile_id: str) -> float:
        return self.ensure_account(profile_id).balance - self.reserved(profile_id)

    # ---- snapshot / rollback (multi-leg atomicity) ------------------------------------

    def snapshot_state(self) -> EngineState:
        return copy.deepcopy(self.state)

    def restore_state(self, saved: EngineState) -> None:
        self.state = saved

    # ---- positions --------------------------------------------------------------------

    def lots(self, profile_id: str, exchange_id: str) -> list[Lot]:
        return self.state.lots.setdefault((profile_id, exchange_id), [])

    def holding(self, profile_id: str, exchange_id: str) -> tuple[str | None, float]:
        lots = self.state.lots.get((profile_id, exchange_id)) or []
        qty = sum(lot.quantity for lot in lots)
        return (lots[0].side if lots and qty > EPS else None), qty

    def net_quantity(self, profile_id: str, exchange_id: str) -> float:
        side, qty = self.holding(profile_id, exchange_id)
        return qty if side == "yes" else -qty if side == "no" else 0.0

    # ---- validation -------------------------------------------------------------------

    def parse_order(self, raw: Any, *, where: str = "body") -> ParsedOrder:
        def bad(msg: str, fld: str) -> EngineError:
            return EngineError(400, "VALIDATION_ERROR", msg, {"field": fld, "where": where})

        if not isinstance(raw, dict):
            raise bad("order must be an object", "order")
        ex = raw.get("exchangeId")
        if not isinstance(ex, str | int) or not str(ex).isdigit():
            raise bad("exchangeId is required", "exchangeId")
        side, action = raw.get("side"), raw.get("action")
        if side not in ("yes", "no"):
            raise bad("side must be 'yes' or 'no'", "side")
        if action not in ("buy", "sell"):
            raise bad("action must be 'buy' or 'sell'", "action")
        qty = raw.get("quantity")
        if isinstance(qty, bool) or not isinstance(qty, int | float) or qty != int(qty) or qty <= 0:
            raise bad("quantity must be a positive integer", "quantity")
        if qty > self.max_quantity:
            raise bad(f"quantity must be <= {self.max_quantity}", "quantity")
        price_raw = raw.get("price")
        price: float | None
        if price_raw is None:
            price = None
        elif isinstance(price_raw, bool) or not isinstance(price_raw, int | float):
            raise bad("price must be a number", "price")
        elif (action == "buy" and price_raw == 1) or (action == "sell" and price_raw == 0):
            price = None
        elif not is_on_tick(float(price_raw)):
            raise bad("price must be on the 0.005 tick between 0.005 and 0.995", "price")
        else:
            price = round(float(price_raw), 3)
        exp_raw = raw.get("expirationDate")
        expiration: datetime | None = None
        if exp_raw is not None:
            if not isinstance(exp_raw, str):
                raise bad("expirationDate must be an ISO-8601 string", "expirationDate")
            try:
                expiration = parse_iso(exp_raw)
            except ValueError as exc:
                raise bad("expirationDate must be an ISO-8601 string", "expirationDate") from exc
            if price is None:
                raise bad("expirationDate is only valid on limit orders", "expirationDate")
            if expiration <= self.clock():
                raise bad("expirationDate must be in the future", "expirationDate")
        return ParsedOrder(str(ex), str(side), str(action), int(qty), price, expiration)

    def check_open(self) -> None:
        if self.open_at is not None and self.clock() < self.open_at:
            status, code, message = self.not_open
            raise EngineError(status, code, message, {"opensAt": iso(self.open_at)})

    # ---- expiry -----------------------------------------------------------------------

    def sweep_expired(self) -> None:
        now = self.clock()
        nxt = self.state.next_expiry
        if nxt is None or now < nxt:
            return
        self.state.next_expiry = None
        for ex_id, ids in self.state.resting.items():
            keep = []
            for oid in ids:
                o = self.state.orders[oid]
                if o.is_open and o.expiration is not None and o.expiration <= now:
                    o.status = "expired"
                    o.reserved = 0.0
                    o.terminal_reason = "Expired"
                    self._touch(ex_id)
                elif o.is_open:
                    keep.append(oid)
                    self._note_expiry(o)
            ids[:] = keep

    def _note_expiry(self, o: OrderState) -> None:
        if o.expiration is not None:
            nxt = self.state.next_expiry
            self.state.next_expiry = o.expiration if nxt is None else min(nxt, o.expiration)

    def next_expiry_at(self, exchange_id: str) -> datetime | None:
        """Soonest expiry among the book's resting orders (realtime ``nextExpiryAt``)."""
        exps = [
            o.expiration
            for oid in self.state.resting.get(exchange_id, [])
            if (o := self.state.orders[oid]).is_open and o.expiration is not None
        ]
        return min(exps) if exps else None

    # ---- order placement ---------------------------------------------------------------

    def place(
        self, profile_id: str, order: ParsedOrder, *, enforce_open: bool = True
    ) -> OrderState:
        """Place (and match) one order. Raises EngineError on rejection."""
        self.sweep_expired()
        if enforce_open:
            self.check_open()
        market_id = self.exchange_market.get(order.exchange_id)
        if market_id is None:
            raise EngineError(404, "NOT_FOUND", f"Exchange {order.exchange_id} not found")
        market = self.markets[market_id]
        if market.status != "open":
            raise EngineError(409, "CONFLICT", f"Market {market_id} is {market.status}")
        acct = self.ensure_account(profile_id)

        # Canonicalize to a BUY.
        if order.action == "buy":
            side, price = order.side, order.price
            rep = ("buy", order.side, order.price)
        else:
            side = "no" if order.side == "yes" else "yes"
            price = None if order.price is None else _r(1 - order.price, 3)
            held_side, held_qty = self.holding(profile_id, order.exchange_id)
            backed = held_side == order.side and held_qty + EPS >= order.quantity
            rep = ("sell", order.side, order.price) if backed else ("buy", side, price)

        # Balance check (limit orders): cost net of netting credit against held lots.
        held_side, held_qty = self.holding(profile_id, order.exchange_id)
        netable = held_qty if held_side is not None and held_side != side else 0.0
        if price is not None:
            required = price * max(0.0, order.quantity - netable)
            cash = acct.balance if self.reserve_mode == "none" else self.available(profile_id)
            if required > cash + EPS:
                raise EngineError(
                    400,
                    "INSUFFICIENT_BALANCE",
                    "Insufficient balance for this order",
                    {"required": _r(required), "available": _r(cash)},
                )
        elif self.available(profile_id) <= EPS and netable <= EPS:
            raise EngineError(400, "INSUFFICIENT_BALANCE", "Insufficient balance for this order")

        st = self.state
        o = OrderState(
            order_id=st.next_order_id,
            profile_id=profile_id,
            exchange_id=order.exchange_id,
            market_id=market_id,
            side=side,
            price=price,
            quantity=order.quantity,
            remaining=float(order.quantity),
            created_at=self.clock(),
            seq=st.next_seq,
            expiration=order.expiration,
            reported_action=rep[0],
            reported_side=rep[1],
            reported_price=rep[2],
        )
        st.next_order_id += 1
        st.next_seq += 1
        st.orders[o.order_id] = o
        self._match(o)
        return o

    def _affordable(self, o: OrderState, side_price: float, *, use_available: bool) -> float:
        """Max shares ``o``'s owner can buy at ``side_price`` right now."""
        held_side, held_qty = self.holding(o.profile_id, o.exchange_id)
        netable = held_qty if held_side is not None and held_side != o.side else 0.0
        acct = self.state.accounts[o.profile_id]
        cash = (
            (acct.balance - self.reserved(o.profile_id) + o.reserved)
            if use_available
            else (acct.balance)
        )
        if side_price <= EPS:
            return math.inf
        return netable + max(0.0, math.floor((cash + EPS) / side_price))

    def _opposite(self, o: OrderState) -> list[OrderState]:
        ids = self.state.resting.get(o.exchange_id, [])
        makers = [self.state.orders[i] for i in ids]
        want = "no" if o.side == "yes" else "yes"
        makers = [m for m in makers if m.is_open and m.side == want]
        if o.side == "yes":  # we lift asks: lowest YES price first
            makers.sort(key=lambda m: (m.yes_limit or 0.0, m.seq))
        else:  # we hit bids: highest YES price first
            makers.sort(key=lambda m: (-(m.yes_limit or 0.0), m.seq))
        return makers

    def _crosses(self, taker: OrderState, maker: OrderState) -> bool:
        if taker.price is None:
            return True
        my, ty = maker.yes_limit, taker.yes_limit
        assert my is not None and ty is not None
        return my <= ty + EPS if taker.side == "yes" else my + EPS >= ty

    def _match(self, o: OrderState) -> None:
        self_crossed = False
        starved = False
        for maker in self._opposite(o):
            if o.remaining <= EPS:
                break
            if not self._crosses(o, maker):
                break
            if maker.profile_id == o.profile_id:
                self_crossed = True
                continue
            yes_px = maker.yes_limit
            assert yes_px is not None and maker.price is not None
            taker_px = yes_px if o.side == "yes" else _r(1 - yes_px, 3)
            qty = min(o.remaining, maker.remaining)
            # Taker affordability (market orders / none-mode)
            t_aff = self._affordable(o, taker_px, use_available=self.reserve_mode == "full")
            if t_aff < qty:
                qty = t_aff
                starved = True
            # Maker affordability: full mode is covered by its reservation.
            if self.reserve_mode == "none":
                m_aff = self._affordable(maker, maker.price, use_available=False)
                if m_aff < qty:
                    if m_aff < maker.remaining:  # shrink to fit the decreased balance
                        maker.quantity = int(maker.traded + m_aff)
                        maker.remaining = float(m_aff)
                    qty = min(qty, m_aff)
            if qty <= EPS:
                if maker.remaining <= EPS:
                    self._close(maker, "filled" if maker.traded > EPS else "cancelled")
                if starved:
                    break
                continue
            self._execute(o, maker, qty, yes_px)
            if starved:
                break
        if o.remaining <= EPS:
            o.remaining = 0.0
            o.status = "filled"
        elif self_crossed:
            o.status = "closed"
            o.terminal_reason = "SelfTradePrevented"
        elif o.price is None or starved:
            o.status = "closed"
            if o.price is None:
                o.quantity = round(o.traded)
            o.remaining = 0.0 if o.price is None else o.remaining
            if starved and o.price is not None:
                o.terminal_reason = "InsufficientBalance"
        else:
            self._rest(o)

    def _rest(self, o: OrderState) -> None:
        assert o.price is not None
        if self.reserve_mode == "full":
            held_side, held_qty = self.holding(o.profile_id, o.exchange_id)
            netable = held_qty if held_side is not None and held_side != o.side else 0.0
            o.reserved = _r(o.price * max(0.0, o.remaining - netable))
        self.state.resting.setdefault(o.exchange_id, []).append(o.order_id)
        self._note_expiry(o)
        self._touch(o.exchange_id)

    def _close(self, o: OrderState, status: str, reason: str | None = None) -> None:
        o.status = status
        o.reserved = 0.0
        if reason:
            o.terminal_reason = reason
        ids = self.state.resting.get(o.exchange_id, [])
        if o.order_id in ids:
            ids.remove(o.order_id)
            self._touch(o.exchange_id)

    def _execute(self, taker: OrderState, maker: OrderState, qty: float, yes_px: float) -> None:
        now = self.clock()
        st = self.state
        for o in (maker, taker):
            px = yes_px if o.side == "yes" else _r(1 - yes_px, 3)
            self._apply_fill(o, qty, px, yes_px, now)
        if maker.remaining <= EPS:
            maker.remaining = 0.0
            self._close(maker, "filled")
        else:
            self._touch(maker.exchange_id)
        taker_px = yes_px if taker.side == "yes" else 1 - yes_px
        st.trades.append(
            TradeRec(
                trade_id=st.next_trade_id,
                sequence=st.next_trade_id,
                exchange_id=taker.exchange_id,
                market_id=taker.market_id,
                price=yes_px,
                size=qty,
                side=taker.side.upper(),
                volume=_r(qty * taker_px),
                created_at=now,
            )
        )
        st.next_trade_id += 1
        st.latest_price[taker.exchange_id] = yes_px

    def _apply_fill(
        self, o: OrderState, qty: float, side_px: float, yes_px: float, now: datetime
    ) -> None:
        st = self.state
        acct = st.accounts[o.profile_id]
        cost = _r(qty * side_px)
        acct.balance = _r(acct.balance - cost)
        if o.reserved > 0:
            assert o.price is not None
            o.reserved = _r(max(0.0, o.reserved - qty * o.price))
        # Netting: cancel opposite lots FIFO, pay 1 per pair.
        lots = self.lots(o.profile_id, o.exchange_id)
        left = qty
        if lots and lots[0].side != o.side:
            while lots and left > EPS:
                lot = lots[0]
                n = min(lot.quantity, left)
                lot.quantity = _r(lot.quantity - n)
                left = _r(left - n)
                acct.balance = _r(acct.balance + n)
                o.netting_payout = _r(o.netting_payout + n)
                if lot.quantity <= EPS:
                    lots.pop(0)
        if left > EPS:
            lots.append(Lot(f"lot-{st.next_lot_id}", o.side, left, side_px, now))
            st.next_lot_id += 1
        o.remaining = _r(o.remaining - qty)
        o.traded = _r(o.traded + qty)
        o.total_cost = _r(o.total_cost + cost)
        o.yes_notional = _r(o.yes_notional + qty * yes_px, 9)
        st.fills.append(
            FillRec(
                st.next_fill_id,
                o.order_id,
                o.profile_id,
                o.exchange_id,
                o.market_id,
                o.side,
                yes_px,
                qty,
                now,
            )
        )
        st.next_fill_id += 1

    # ---- cancellation ------------------------------------------------------------------

    def cancel(self, profile_id: str, order_id: int) -> OrderState:
        self.sweep_expired()
        o = self.state.orders.get(order_id)
        if o is None:
            raise EngineError(404, "NOT_FOUND", f"Order {order_id} not found")
        if o.profile_id != profile_id:
            raise EngineError(403, "FORBIDDEN", "Cannot cancel another user's order")
        if not o.is_open:
            raise EngineError(409, "CONFLICT", f"Order {order_id} is not open ({o.status})")
        self._close(o, "cancelled")
        return o

    def open_orders(
        self,
        profile_id: str | None = None,
        *,
        exchange_id: str | None = None,
        market_id: str | None = None,
    ) -> list[OrderState]:
        self.sweep_expired()
        return [
            o
            for o in self.state.orders.values()
            if o.is_open
            and (profile_id is None or o.profile_id == profile_id)
            and (exchange_id is None or o.exchange_id == exchange_id)
            and (market_id is None or o.market_id == market_id)
        ]

    def cancel_all(
        self,
        profile_id: str,
        *,
        exchange_id: str | None = None,
        market_id: str | None = None,
        limit: int | None = None,
    ) -> int:
        targets = self.open_orders(profile_id, exchange_id=exchange_id, market_id=market_id)
        if limit is not None:
            targets = targets[:limit]
        for o in targets:
            self._close(o, "cancelled")
        return len(targets)

    # ---- books ------------------------------------------------------------------------

    def _touch(self, exchange_id: str) -> None:
        st = self.state
        st.book_seq[exchange_id] = st.book_seq.get(exchange_id, 0) + 1
        st.book_at[exchange_id] = self.clock()

    def book_version(self, exchange_id: str) -> dict[str, Any]:
        at = self.state.book_at.get(exchange_id) or datetime(2026, 9, 30, tzinfo=UTC)
        return {"sequence": self.state.book_seq.get(exchange_id, 0), "at": iso(at)}

    def book_levels(
        self, exchange_id: str, depth: int = 20
    ) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
        self.sweep_expired()
        bids: dict[float, float] = {}
        asks: dict[float, float] = {}
        for oid in self.state.resting.get(exchange_id, []):
            o = self.state.orders[oid]
            y = o.yes_limit
            if not o.is_open or y is None:
                continue
            book = bids if o.side == "yes" else asks
            book[y] = book.get(y, 0.0) + o.remaining

        def levels(d: dict[float, float], reverse: bool) -> list[dict[str, float]]:
            return [
                {"price": p, "quantity": _r(q)}
                for p, q in sorted(d.items(), reverse=reverse)[:depth]
                if q > EPS
            ]

        return levels(bids, True), levels(asks, False)

    def top(self, exchange_id: str) -> tuple[float | None, float | None]:
        bids, asks = self.book_levels(exchange_id, 1)
        return (bids[0]["price"] if bids else None, asks[0]["price"] if asks else None)

    def valuation_price(self, exchange_id: str) -> float:
        bid, ask = self.top(exchange_id)
        if bid is not None and ask is not None:
            return _r((bid + ask) / 2, 4)
        last = self.state.latest_price.get(exchange_id)
        if last is not None:
            return last
        ex = next(
            e
            for e in self.markets[self.exchange_market[exchange_id]].exchanges
            if e.exchange_id == exchange_id
        )
        return ex.initial_price if ex.initial_price is not None else 0.5

    # ---- market maker -----------------------------------------------------------------

    def seed_market_maker(self, exchange_ids: Iterable[str] | None = None) -> None:
        self.ensure_account(MM_PROFILE, username="SIG Market Maker", mm=True)
        fv = {e.exchange_id: e.fair_value for m in self.universe.markets for e in m.exchanges}
        for ex_id in exchange_ids if exchange_ids is not None else list(fv):
            market = self.markets[self.exchange_market[ex_id]]
            if market.status == "open":
                self.requote(ex_id, fv[ex_id])

    def requote(
        self,
        exchange_id: str,
        fair_value: float,
        *,
        spread: float | None = None,
        levels: int | None = None,
        depth: int | None = None,
        level_step: float | None = None,
    ) -> None:
        """Replace the SIG market maker's ladder on one exchange around ``fair_value``."""
        if exchange_id not in self.exchange_market:
            raise EngineError(404, "NOT_FOUND", f"Exchange {exchange_id} not found")
        mm = self.mm
        spread = mm.spread if spread is None else spread
        levels = mm.levels if levels is None else levels
        depth = mm.depth if depth is None else depth
        step = mm.level_step if level_step is None else level_step
        self.ensure_account(MM_PROFILE, username="SIG Market Maker", mm=True)
        self.cancel_all(MM_PROFILE, exchange_id=exchange_id)
        half = spread / 2
        for i in range(levels):
            bid = math.floor((fair_value - half - i * step) / 0.005 + EPS) * 0.005
            ask = math.ceil((fair_value + half + i * step) / 0.005 - EPS) * 0.005
            for side, px in (("yes", bid), ("no", 1 - ask)):
                px = round(px, 3)
                if 0.005 - EPS <= px <= 0.995 + EPS:
                    self.place(
                        MM_PROFILE,
                        ParsedOrder(exchange_id, side, "buy", depth, round(px, 3), None),
                        enforce_open=False,
                    )

    # ---- reads --------------------------------------------------------------------------

    def order_fills(self, order_id: int) -> list[FillRec]:
        return [f for f in self.state.fills if f.order_id == order_id]

    def profile_fills(self, profile_id: str) -> list[FillRec]:
        return [f for f in self.state.fills if f.profile_id == profile_id]

    def exchange_trades(self, exchange_id: str) -> list[TradeRec]:
        return [t for t in self.state.trades if t.exchange_id == exchange_id]

    def positions(self, profile_id: str) -> list[tuple[str, list[Lot]]]:
        return [
            (ex, lots)
            for (pid, ex), lots in self.state.lots.items()
            if pid == profile_id and sum(lot.quantity for lot in lots) > EPS
        ]

    def holdings_value(self, profile_id: str) -> tuple[float, float]:
        """(market value, cost basis) of all positions at valuation price."""
        mv = cb = 0.0
        for ex, lots in self.positions(profile_id):
            val = self.valuation_price(ex)
            for lot in lots:
                mv += lot.quantity * (val if lot.side == "yes" else 1 - val)
                cb += lot.quantity * lot.entry_price
        return _r(mv), _r(cb)

    def has_traded(self, profile_id: str) -> bool:
        return any(f.profile_id == profile_id for f in self.state.fills)

    # ---- serialization -------------------------------------------------------------------

    def order_response(self, o: OrderState) -> dict[str, Any]:
        """Body of a successful POST /orders (also batch item ``data`` / multi-leg leg)."""
        return {
            "orderId": o.order_id,
            "exchangeId": o.exchange_id,
            "open": o.is_open,
            "remainingQuantity": _r(o.remaining),
            "action": o.reported_action,
            "side": o.reported_side,
            "price": o.reported_price
            if o.reported_price is not None
            else (1 if o.reported_action == "buy" else 0),
            "quantity": o.quantity,
            "terminalReasonCode": o.terminal_reason,
            "quantityTraded": _r(o.traded),
            "totalCost": _r(o.total_cost),
            "fillPrice": o.fill_price,
            "all": {
                "fullNotionalCost": _r(o.total_cost),
                "effectiveEntryCost": _r(o.total_cost),
                "collateralSavings": 0.0,
                "relationshipIds": [],
                "componentId": None,
                "guaranteedPayoutFloorAfter": 0.0,
                "outstandingAdvanceAfter": 0.0,
                "collateralRepayment": 0.0,
                # Positive consumes buying power, negative releases it (api-1.json).
                "netBuyingPowerImpact": _r(o.total_cost + o.reserved - o.netting_payout),
            },
        }

    def order_resource(self, o: OrderState) -> dict[str, Any]:
        """``Order`` schema (GET /orders, GET /orders/{id})."""
        qty = o.remaining if o.is_open else o.remaining + o.traded
        return {
            "id": o.order_id,
            "exchangeId": o.exchange_id,
            "side": o.reported_side,
            "action": o.reported_action,
            "quantity": _r(qty),
            "priceLimit": o.reported_price,
            "open": o.is_open,
            "createdAt": iso(o.created_at),
            "expirationDate": iso(o.expiration),
        }

    @staticmethod
    def fill_resource(f: FillRec) -> dict[str, Any]:
        return {
            "id": f.fill_id,
            "orderId": f.order_id,
            "exchangeId": f.exchange_id,
            "marketId": f.market_id,
            "price": f.price,
            "quantity": f.quantity if f.side == "yes" else -f.quantity,
            "side": f.side,
            "filledAt": iso(f.filled_at),
        }
