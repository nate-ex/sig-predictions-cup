"""Probes bot (workstream H): tiny live experiments that reveal real platform mechanics.

Runs sequentially from 12:01 ET: P1, P2, P5, P6, P7, P3, P4, P8. P0 (live kill-switch
test) runs only when explicitly requested, never before 12:16 ET, and always last.

Rules this module lives by
--------------------------
- Every order goes through the injected ``OrderGateway`` (risk check -> idempotency ->
  send). This module never imports SIG write code.
- Every order is a small limit order with a short expiration (<= ``order_ttl_s``).
- Probes never design around a risk limit. If the only way to run a probe is to buy above
  fair value (e.g. crossing the spread), the probe is SKIPPED with a note asking Nate.
- Total worst-case cost of all probes (except the approved P1 exception, D2) is capped at
  ``ProbeConfig.budget`` (300 SUSQies). A probe that would exceed it is skipped.
- Anything unexpected (unknown error code, unexpected fill, docs mismatch, a bug) triggers
  the incident procedure (policy section 6): cancel probe orders, stop all remaining
  probes, publish a CRITICAL ``AlertEvent`` and a ``PauseEvent(scope="probes")``.
- Probes cancel their own orders BY ORDER ID (``cancel_order``). ``cancel_all`` is
  account-wide on an exchange (it would also cancel the sniper's or any other bot's
  orders placed there after selection), so it is used only as a fallback for an exchange
  where a probe order's id is unknown (exception mid-submit, ORDER_STATUS_UNKNOWN).
  Probes also only pick exchanges with no non-probe open orders at selection time.
- Paper mode is transparent: the gateway decides. When a decision comes back in PAPER
  mode, the probe stops after the risk decision and its result is marked
  "paper — not real".

Exchange selection rules (all probes): mapping ``verified``; fair value present, younger
than ``fv_max_age_s`` and confidence >= ``min_confidence``; a cached book exists; no
non-probe open orders on the exchange. Ties are broken by ``exchange_id`` so selection is
deterministic. Per-probe rules are documented on each probe method.
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable

import structlog
from pydantic import BaseModel, ConfigDict, Field

from sigcup.bots.probe_report import PAPER_MARK, ProbeResult, ProbeStatus, write_report
from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import ET, Clock
from sigcup.core.interfaces import BookProvider, FairValueProvider, MappingProvider, OrderGateway
from sigcup.core.models import (
    MAX_PRICE,
    MIN_PRICE,
    TICK,
    Action,
    AlertEvent,
    AlertLevel,
    ExecMode,
    FairValue,
    Fill,
    FillEvent,
    KeyName,
    MappingRow,
    OrderBook,
    OrderIntent,
    OrderRecord,
    OrderStatus,
    OrderUpdateEvent,
    Party,
    PauseEvent,
    Position,
    RiskDecision,
    Side,
    Speed,
    round_to_tick,
)

__all__ = [
    "CollateralView",
    "KillSwitchControl",
    "ProbeConfig",
    "ProbeId",
    "ProbeIncident",
    "ProbeOrderView",
    "ProbeReader",
    "ProbeResult",
    "ProbeStatus",
    "ProbesBot",
    "RawOrderProbe",
    "RelationshipView",
    "compliant_buy_price",
]

log = structlog.get_logger(__name__)

P1_TAG = "P1_RESERVATION_TEST"
STP_CODE = "SelfTradePrevented"
_EPS = 1e-9

# Error codes we know from api-1.json and the reference doc. Anything else is "unknown"
# and triggers the incident procedure (except in P2, whose job is to discover codes).
KNOWN_ERROR_CODES = frozenset(
    {
        "VALIDATION_ERROR",
        "TERMS_NOT_ACKNOWLEDGED",
        "NOT_FOUND",
        "CONFLICT",
        "SERVICE_UNAVAILABLE",
        "ORDER_STATUS_UNKNOWN",
        "INTERNAL_ERROR",
        "RATE_LIMITED",
        "FORBIDDEN",
        "TX_CONFLICT",
        "REQUEST_IN_FLIGHT",
        "MISSING_TOURNAMENT_VALUATION",
    }
)


# --------------------------------------------------------------------------------------
# Read-side protocols (satisfied by a thin adapter over workstream A's SIG read client)
# --------------------------------------------------------------------------------------


class _View(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ProbeOrderView(_View):
    """One order as SIG reports it (GET /orders, GET /orders/{id}: the ``Order`` schema)."""

    order_id: str
    exchange_id: str
    side: Side
    action: Action
    quantity: float  # open: executable remainder; closed: remainder + filled
    price_limit: float | None
    open: bool  # NB: may be True past expirationDate (see API docs)
    created_at: datetime | None = None
    expiration: datetime | None = None


class CollateralView(_View):
    """One component of GET /portfolio/collateral (``PortfolioCollateral``)."""

    component_id: str
    outstanding_advance: float
    covered_exchange_ids: list[str] = Field(default_factory=list)
    relationship_ids: list[str] = Field(default_factory=list)
    guaranteed_payout_floor: float | None = None
    diagnostic: str | None = None


class RelationshipView(_View):
    """One ALL relationship (GET /relationships?marketId=, ``AllRelationship``)."""

    relationship_id: str
    type: str  # complementary, mutually_exclusive, ...
    status: str  # active, stale, disabled, settled, deleted
    exchange_ids: list[str] = Field(default_factory=list)
    is_exhaustive: bool = False
    label: str | None = None


@runtime_checkable
class ProbeReader(Protocol):
    """Reads the probes need, on the ``probes`` key. Implementations rate-limit (80/min)."""

    async def get_tournament_balance(self) -> float: ...

    async def list_open_orders(self) -> Sequence[ProbeOrderView]: ...

    async def get_order(self, order_id: str) -> ProbeOrderView | None: ...

    async def get_order_fills(self, order_id: str) -> Sequence[Fill]: ...

    async def get_positions(self) -> Sequence[Position]: ...

    async def get_collateral(self) -> Sequence[CollateralView]: ...

    async def list_relationships(self, market_id: str) -> Sequence[RelationshipView]: ...

    async def get_orderbook(self, exchange_id: str) -> OrderBook | None: ...


@runtime_checkable
class RawOrderProbe(Protocol):
    """OPTIONAL capability (lead decides): send a deliberately invalid order that the
    ``OrderIntent`` model cannot represent, and return SIG's raw answer.

    ``kind``: ``"off_tick"`` (YES buy at 0.0125 on ``exchange_id``) or ``"oversize"``
    (YES buy at 0.005 whose cost is 2x the balance). If SIG unexpectedly accepts, the
    implementation must cancel the order immediately. Returns (http_status, code, message).
    """

    async def send_invalid_order(
        self, kind: Literal["off_tick", "oversize"], exchange_id: str
    ) -> tuple[int, str | None, str | None]: ...


@runtime_checkable
class KillSwitchControl(Protocol):
    async def engage(self, reason: str, actor: str) -> None: ...

    def is_active(self) -> bool: ...


SaveResult = Callable[[ProbeResult], Awaitable[None]]


# --------------------------------------------------------------------------------------
# Config and static text
# --------------------------------------------------------------------------------------


class ProbeId(StrEnum):
    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"
    P5 = "P5"
    P6 = "P6"
    P7 = "P7"
    P8 = "P8"


DEFAULT_ORDER: tuple[ProbeId, ...] = (
    ProbeId.P1,
    ProbeId.P2,
    ProbeId.P5,
    ProbeId.P6,
    ProbeId.P7,
    ProbeId.P3,
    ProbeId.P4,
    ProbeId.P8,
)


class ProbeConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    budget: float = 300.0  # all probes except the P1 exception (policy: probe_budget)
    start_at: datetime | None = datetime(2026, 10, 1, 12, 1, 0, tzinfo=ET)
    p0_earliest: datetime = datetime(2026, 10, 1, 12, 16, 0, tzinfo=ET)
    order_ttl_s: float = 60.0  # expiration of every probe order
    poll_s: float = 5.0
    min_edge: float = 0.0  # side-relative; never buy above fair value
    fv_max_age_s: float = 600.0  # probes are SLOW strategies
    min_confidence: float = 0.5
    near_certain_yes: float = 0.95  # D2: P1 only where YES fair >= 0.95
    probe_qty: int = 10
    # P1 (D2 exception)
    p1_notional: float = 600.0  # total resting notional cap (RiskLimits.p1_exception_notional)
    p1_exchanges: int = 4
    p1_max_rest_s: float = 60.0
    # P2
    p2_oversize_approved: bool = False  # oversize bypasses max_order_cost: needs Nate
    # P3/P4 passive legs
    leg_wait_s: float = 180.0
    payout_wait_s: float = 30.0
    # P6
    p6_grace_s: float = 60.0
    # P7: |our bid - FV| allowed. 0 = strict policy. Raising it needs Nate AND a matching
    # risk-manager change; otherwise the risk manager rejects and P7 is skipped.
    stp_fv_tolerance: float = 0.0
    # P8
    p8_reads: int = 20
    p8_read_spacing_s: float = 1.0  # 60 reads/min max, under the 80/min target
    write_report: bool = True
    # Run only these probes (ids such as "P3"), in the usual order; empty = all.
    # Nate 10-06: run P3 (ALL collateral) on its own via ``--probes-only P3``.
    only: tuple[str, ...] = ()


QUESTIONS: dict[ProbeId, str] = {
    ProbeId.P0: "Does the kill switch really cancel a live order?",
    ProbeId.P1: "Do resting buy orders reserve (lock up) balance?",
    ProbeId.P2: "What exact error codes does SIG return for bad orders?",
    ProbeId.P3: "Does ALL collateral reduce the cash needed for a D/R NO pair?",
    ProbeId.P4: "Does buying both sides of one exchange pay 1 SUSQie per pair, and when?",
    ProbeId.P5: "Is 'sell YES' with no holdings converted to 'buy NO at 1 - price'?",
    ProbeId.P6: "Do orders really disappear when they expire?",
    ProbeId.P7: "Does self-trade prevention stop our orders matching each other?",
    ProbeId.P8: "How fast are reads, writes, and realtime updates?",
}

METHODS: dict[ProbeId, str] = {
    ProbeId.P0: "Rest one 10-share YES bid at 0.005 on a near-certain-YES market, engage the "
    "kill switch, then confirm through SIG's REST API that the order is cancelled.",
    ProbeId.P1: "Read the balance; rest a 10-share YES bid at 0.005 on a near-certain-YES "
    "market (nobody sells YES that cheap there); read the balance again; then rest more 0.005 "
    "YES bids across several near-certain-YES markets up to 600 SUSQies total; read the "
    "balance; cancel everything within 60 seconds and read the balance one last time.",
    ProbeId.P2: "Send deliberately invalid orders (a price off the 0.005 grid; a quantity "
    "far larger than our balance) and record SIG's exact error codes.",
    ProbeId.P3: "In a two-way race whose D and R markets SIG links together, buy 10 NO on D, "
    "then 10 NO on R (only at prices at or better than our fair value), and record SIG's "
    "collateral numbers and the cash actually taken.",
    ProbeId.P4: "Buy 10 YES, then 10 NO on the same exchange (only at prices at or better "
    "than fair value, so we rest inside the spread and wait), and watch the balance for the "
    "1-per-pair netting payout.",
    ProbeId.P5: "With no holdings, send 'sell YES 10 at p' (priced so it rests, not fills) and "
    "read back how SIG recorded it.",
    ProbeId.P6: "Rest a 10-share YES bid at 0.005 that expires in 60 seconds, then check the "
    "order, the open-orders list, and the order book after it expires.",
    ProbeId.P7: "Rest a YES bid that is strictly the best bid, then send a sell at exactly "
    "that price (so only our own order could match) and check the result code.",
    ProbeId.P8: "Time ~20 balance reads (spaced out to respect rate limits), the write "
    "round-trips of all probe orders, and how fast fills arrive over realtime vs REST.",
}


# --------------------------------------------------------------------------------------
# Pricing helper (pure)
# --------------------------------------------------------------------------------------


def compliant_buy_price(
    side: Side, fv: float, book: OrderBook | None, min_edge: float = 0.0
) -> tuple[float, bool] | None:
    """Best side-relative price at which we may BUY ``side`` without violating fair value.

    Returns ``(price, takes)``: ``takes`` is True if the price crosses the book (fills now).
    Otherwise the price is passive and never crosses. ``None`` if no compliant tick exists.
    """
    best_bid = book.best_bid if book else None
    best_ask = book.best_ask if book else None
    if side is Side.YES:
        limit = fv - min_edge
        if limit < MIN_PRICE - _EPS:
            return None
        limit = round_to_tick(limit, "down")
        if best_ask is not None and best_ask <= limit + _EPS:
            return round(best_ask, 3), True
        return limit, False
    floor = fv + min_edge  # lowest YES-equivalent price we may "sell" at (= buy NO)
    if floor > MAX_PRICE + _EPS:
        return None
    floor = round_to_tick(floor, "up")
    if best_bid is not None and best_bid >= floor - _EPS:
        return round(1 - best_bid, 3), True
    return round(1 - floor, 3), False


def _percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100)."""
    ordered = sorted(values)
    k = max(0, math.ceil(q / 100 * len(ordered)) - 1)
    return ordered[k]


def _level_qty(book: OrderBook | None, yes_price: float, bids: bool = True) -> float:
    if book is None:
        return 0.0
    levels = book.bids if bids else book.asks
    return sum(lv.quantity for lv in levels if abs(lv.price - yes_price) < _EPS)


# --------------------------------------------------------------------------------------
# Internal control flow
# --------------------------------------------------------------------------------------


class _Skip(Exception):  # control-flow signal, not an error
    def __init__(self, note: str) -> None:
        super().__init__(note)
        self.note = note


class _Paper(Exception):  # control-flow signal
    """Raised after a PAPER-mode decision: nothing real can be observed."""


class ProbeIncident(Exception):
    def __init__(self, title: str, body: str) -> None:
        super().__init__(f"{title}: {body}")
        self.title = title
        self.body = body


@dataclass
class _Draft:
    pid: ProbeId
    started_at: datetime
    observations: dict[str, Any] = field(default_factory=dict)
    answer: str = ""
    implication: str = ""
    notes: list[str] = field(default_factory=list)
    paper: bool = False
    exchanges: set[str] = field(default_factory=set)
    order_ids: list[str] = field(default_factory=list)
    reserved: float = 0.0  # worst-case budget reserved
    fill_cost: float = 0.0  # actual cash spent on fills
    cancelled: set[str] = field(default_factory=set)  # order ids already cancelled
    # Exchanges with a probe order whose SIG id we do not know (send raised, or the
    # record has no order id). Cleanup falls back to cancel_all on these only.
    unconfirmed: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Candidate:
    row: MappingRow
    fv: FairValue
    book: OrderBook

    @property
    def exchange_id(self) -> str:
        return self.row.sig_exchange_id

    @property
    def market_id(self) -> str:
        return self.row.sig_market_id


# --------------------------------------------------------------------------------------
# The bot
# --------------------------------------------------------------------------------------


class ProbesBot:
    """Deterministic probe runner. See module docstring for rules."""

    def __init__(
        self,
        *,
        gateway: OrderGateway,
        reader: ProbeReader,
        fair_values: FairValueProvider,
        mappings: MappingProvider,
        books: BookProvider,
        clock: Clock,
        save_result: SaveResult,
        config: ProbeConfig | None = None,
        bus: EventBus | None = None,
        raw_orders: RawOrderProbe | None = None,
        kill_switch: KillSwitchControl | None = None,
        timer: Callable[[], float] = time.perf_counter,
        console: Callable[[str], None] = print,
    ) -> None:
        self.gateway = gateway
        self.reader = reader
        self.fair_values = fair_values
        self.mappings = mappings
        self.books = books
        self.clock = clock
        self.save_result = save_result
        self.cfg = config or ProbeConfig()
        self.bus = bus
        self.raw_orders = raw_orders
        self.kill_switch = kill_switch
        self.timer = timer
        self.console = console

        self.results: list[ProbeResult] = []
        self.halted_by: ProbeId | None = None
        self.spent: float = 0.0  # budget used (worst case while running, actual after)
        self._probe_orders: dict[str, ProbeId] = {}  # SIG order id -> probe
        self._records: list[OrderRecord] = []
        self._submit_latency_ms: list[float] = []
        self._rest_seen: dict[str, datetime] = {}  # order id -> first REST fill sighting
        self._cleanup_failed: list[_Draft] = []  # drafts whose cleanup raised; retried
        self._sub: Subscription | None = None

    # ---------------------------------------------------------------- public API

    async def run_all(self, *, run_p0: bool = False) -> list[ProbeResult]:
        """Run P1, P2, P5, P6, P7, P3, P4, P8 in order from ``start_at``.

        P0 runs last, only if ``run_p0`` is True (and not before ``p0_earliest``).
        """
        if self.bus is not None and self._sub is None:
            self._sub = self.bus.subscribe(FillEvent, OrderUpdateEvent, name="probes")
        if self.cfg.start_at is not None:
            await self.clock.sleep_until(self.cfg.start_at)
        for pid in DEFAULT_ORDER:
            if self.cfg.only and pid.value not in self.cfg.only:
                continue
            await self.run_probe(pid)
        if run_p0:
            if self.halted_by is None and self.clock.now() < self.cfg.p0_earliest:
                await self.clock.sleep_until(self.cfg.p0_earliest)
            await self.run_p0()
        if self._sub is not None:
            self._sub.close()
            self._sub = None
        if self.cfg.write_report:
            write_report(self.results, generated_at=self.clock.now(), budget=self.cfg.budget)
        return list(self.results)

    async def run_p0(self) -> ProbeResult:
        """Live kill-switch test. Explicit only; refuses before ``p0_earliest`` (12:16 ET)."""
        return await self.run_probe(ProbeId.P0)

    async def run_probe(self, pid: ProbeId) -> ProbeResult:
        draft = _Draft(pid=pid, started_at=self.clock.now())
        status = ProbeStatus.OK
        incident = False
        try:
            if self.halted_by is not None:
                raise _Skip(f"not run: probes halted by an incident in {self.halted_by}")
            await self._dispatch(pid, draft)
        except _Skip as s:
            status = ProbeStatus.SKIPPED
            draft.notes.append(s.note)
            if not draft.answer:
                draft.answer = f"Skipped: {s.note}"
        except _Paper:
            draft.paper = True
            draft.answer = f"{PAPER_MARK}: the risk manager approved the probe orders; " \
                "nothing was sent to SIG, so there is nothing real to observe."
            draft.observations.setdefault("paper", PAPER_MARK)
        except ProbeIncident as inc:
            status, incident = ProbeStatus.FAILED, True
            draft.notes.append(f"INCIDENT: {inc.title}. {inc.body}")
            draft.answer = draft.answer or f"Stopped: {inc.title}."
            await self._incident(pid, inc.title, inc.body)
        except Exception as exc:  # a bug or unexpected API failure: treat as incident
            status, incident = ProbeStatus.FAILED, True
            title = f"probe {pid} crashed: {type(exc).__name__}"
            draft.notes.append(f"INCIDENT: {title}: {exc}")
            draft.answer = draft.answer or f"Stopped: {title}."
            log.exception("probes.crash", probe=pid)
            await self._incident(pid, title, str(exc))
        finally:
            await self._cleanup(draft)
            self._settle_budget(draft)
        result = ProbeResult(
            id=pid.value,
            question=QUESTIONS[pid],
            method=METHODS[pid],
            observations=draft.observations,
            answer=draft.answer,
            implication_for_strategy=draft.implication,
            cost=round(draft.fill_cost, 4),
            status=status,
            notes=draft.notes,
            paper=draft.paper,
            incident=incident,
            started_at=draft.started_at,
            finished_at=self.clock.now(),
        )
        self.results.append(result)
        log.info("probes.result", probe=pid, status=status, cost=result.cost, paper=draft.paper)
        await self.save_result(result)
        return result

    # ---------------------------------------------------------------- dispatch

    async def _dispatch(self, pid: ProbeId, d: _Draft) -> None:
        handlers: dict[ProbeId, Callable[[_Draft], Awaitable[None]]] = {
            ProbeId.P0: self._p0,
            ProbeId.P1: self._p1,
            ProbeId.P2: self._p2,
            ProbeId.P3: self._p3,
            ProbeId.P4: self._p4,
            ProbeId.P5: self._p5,
            ProbeId.P6: self._p6,
            ProbeId.P7: self._p7,
            ProbeId.P8: self._p8,
        }
        await handlers[pid](d)

    # ---------------------------------------------------------------- shared helpers

    def _now(self) -> datetime:
        return self.clock.now()

    def _expiry(self, seconds: float | None = None) -> datetime:
        ttl = seconds if seconds is not None else self.cfg.order_ttl_s
        return self._now() + timedelta(seconds=ttl)

    async def _foreign_order_exchanges(self) -> set[str]:
        """Exchanges with open orders that are not probe orders (cancel-all would hit them)."""
        orders = await self.reader.list_open_orders()
        return {o.exchange_id for o in orders if o.order_id not in self._probe_orders}

    async def _position_map(self) -> dict[str, float]:
        return {p.exchange_id: p.quantity for p in await self.reader.get_positions()}

    async def _candidates(self, *, exclude: set[str] | None = None) -> list[_Candidate]:
        """Common selection rule (see module docstring)."""
        exclude = exclude or set()
        now = self._now()
        out: list[_Candidate] = []
        for row in self.mappings.rows():
            ex = row.sig_exchange_id
            if not row.tradable or ex in exclude:
                continue
            fv = self.fair_values.get(ex)
            if fv is None or fv.confidence < self.cfg.min_confidence:
                continue
            if fv.age_s(now) > self.cfg.fv_max_age_s:
                continue
            book = self.books.get(ex)
            if book is None:
                continue
            out.append(_Candidate(row=row, fv=fv, book=book))
        out.sort(key=lambda c: c.exchange_id)
        return out

    def _intent(
        self,
        pid: ProbeId,
        c: _Candidate,
        side: Side,
        action: Action,
        qty: int,
        price: float,
        *,
        ttl_s: float | None = None,
        reason: str = "",
        exception_tag: str | None = None,
    ) -> OrderIntent:
        return OrderIntent(
            bot=KeyName.PROBES,
            strategy=f"probe:{pid.value}",
            speed=Speed.SLOW,
            exchange_id=c.exchange_id,
            market_id=c.market_id,
            side=side,
            action=action,
            quantity=qty,
            price=price,
            expiration=self._expiry(ttl_s),
            fair_value=c.fv.p,
            min_edge=self.cfg.min_edge,
            reason=reason or f"probe {pid.value}",
            exception_tag=exception_tag,
        )

    def _reserve(self, d: _Draft, amount: float) -> None:
        remaining = self.cfg.budget - self.spent
        if amount > remaining + _EPS:
            raise _Skip(
                f"probe budget: needs up to {amount:.2f} but only {remaining:.2f} of "
                f"{self.cfg.budget:.0f} remains"
            )
        self.spent += amount
        d.reserved += amount

    def _settle_budget(self, d: _Draft) -> None:
        """Replace the worst-case reservation with what the probe actually spent."""
        self.spent += d.fill_cost - d.reserved
        d.reserved = 0.0

    async def _submit(
        self, d: _Draft, intent: OrderIntent, *, budgeted: bool = True
    ) -> OrderRecord:
        """Submit one probe intent. Raises _Skip on risk rejection, _Paper in paper mode."""
        if budgeted:
            self._reserve(d, intent.max_cost)
        d.exchanges.add(intent.exchange_id)
        d.unconfirmed.append(intent.exchange_id)  # until we know the order id (or no order)
        t0 = self.timer()
        decision, record = await self.gateway.submit(intent)
        self._submit_latency_ms.append((self.timer() - t0) * 1000)
        d.unconfirmed.remove(intent.exchange_id)
        return self._check_submission(d, intent, decision, record)

    def _check_submission(
        self,
        d: _Draft,
        intent: OrderIntent,
        decision: RiskDecision,
        record: OrderRecord | None,
    ) -> OrderRecord:
        key = f"risk_rejection_{intent.exchange_id}_{intent.side.value}_{intent.action.value}"
        if not decision.approved:
            d.observations[key] = {
                "approved": False,
                "reasons": [r.value for r in decision.reasons],
                "detail": decision.detail,
            }
            raise _Skip(
                "risk manager rejected the probe order ("
                + ", ".join(r.value for r in decision.reasons)
                + (f": {decision.detail}" if decision.detail else "")
                + "); probes never retry with changed parameters"
            )
        if decision.mode is ExecMode.PAPER or (record and record.status is OrderStatus.PAPER):
            d.paper = True
            raise _Paper()
        if record is None:
            raise ProbeIncident("no order record", "an approved live order returned no record")
        self._records.append(record)
        if record.order_id:
            self._probe_orders[record.order_id] = d.pid
            d.order_ids.append(record.order_id)
        elif record.status is not OrderStatus.REJECTED:
            d.unconfirmed.append(intent.exchange_id)  # may rest; id unknown
        if record.status is OrderStatus.UNKNOWN:
            raise ProbeIncident(
                "order status unknown",
                f"exchange {intent.exchange_id}: SIG could not confirm the order "
                "(ORDER_STATUS_UNKNOWN after retries)",
            )
        if record.status is OrderStatus.REJECTED:
            code = record.error_code or "?"
            if code not in KNOWN_ERROR_CODES:
                raise ProbeIncident(
                    "unknown error code",
                    f"SIG rejected a probe order with unknown code {code}: "
                    f"{record.error_message or ''}",
                )
            raise _Skip(f"SIG rejected the order: {code} {record.error_message or ''}".strip())
        d.fill_cost += record.total_cost
        return record

    async def _fills(self, d: _Draft, order_id: str) -> list[Fill]:
        fills = list(await self.reader.get_order_fills(order_id))
        if fills and order_id not in self._rest_seen:
            self._rest_seen[order_id] = self._now()
        return fills

    async def _wait_fill(
        self, d: _Draft, record: OrderRecord, qty: int, timeout_s: float
    ) -> list[Fill]:
        """Poll REST until ``qty`` is filled or timeout. Fill cost is added to the draft
        (minus anything already counted from the placement response)."""
        assert record.order_id is not None
        deadline = self._now() + timedelta(seconds=timeout_s)
        fills: list[Fill] = []
        while True:
            fills = await self._fills(d, record.order_id)
            if sum(f.quantity for f in fills) >= qty - _EPS:
                break
            if self._now() >= deadline:
                break
            await self.clock.sleep_until(
                min(deadline, self._now() + timedelta(seconds=self.cfg.poll_s))
            )
        d.fill_cost += max(0.0, sum(f.cost for f in fills) - record.total_cost)
        return fills

    async def _cancel_orders(self, d: _Draft, reason: str) -> list[str]:
        """Cancel this draft's probe orders by id; ``cancel_all`` only for exchanges where
        an order id is unknown. Never raises; returns what could not be cancelled."""
        failed: list[str] = []
        for oid in d.order_ids:
            if oid in d.cancelled:
                continue
            try:
                await self.gateway.cancel_order(oid, reason=reason)
                d.cancelled.add(oid)
            except Exception:
                log.exception("probes.cancel_failed", probe=d.pid, order_id=oid)
                failed.append(oid)
        for ex in sorted(set(d.unconfirmed)):
            try:
                await self.gateway.cancel_all(
                    exchange_id=ex, reason=f"{reason} (probe order id unknown)"
                )
                d.unconfirmed = [e for e in d.unconfirmed if e != ex]
            except Exception:
                log.exception("probes.cancel_all_failed", probe=d.pid, exchange_id=ex)
                failed.append(f"exchange {ex}")
        return failed

    async def _cleanup(self, d: _Draft) -> None:
        if d.paper:
            return
        failed = await self._cancel_orders(d, f"probe {d.pid.value} cleanup")
        if failed:  # orders still expire on their own (<= order TTL); incident retries
            d.notes.append(f"Cleanup could not cancel: {failed} (they expire on their own).")
            self._cleanup_failed.append(d)

    async def _incident(self, pid: ProbeId, title: str, body: str) -> None:
        """Policy section 6: pause probes, cancel probe orders, alert Nate.

        The current probe's orders are cancelled by ``run_probe``'s ``finally`` cleanup;
        here we retry any earlier probe whose cleanup failed."""
        self.halted_by = pid
        retry, self._cleanup_failed = self._cleanup_failed, []
        for old in retry:
            if await self._cancel_orders(old, f"probe incident {pid}"):
                self._cleanup_failed.append(old)
        log.critical("probes.incident", probe=pid, title=title, body=body)
        if self.bus is not None:
            await self.bus.publish(
                PauseEvent(active=True, scope=KeyName.PROBES.value, reason=f"{pid}: {title}")
            )
            await self.bus.publish(
                AlertEvent(
                    level=AlertLevel.CRITICAL,
                    title=f"Probe {pid.value} incident: {title}",
                    body=f"{body}\nAll probe orders were cancelled and the remaining probes "
                    "were stopped. Nothing resumes until we understand the cause.",
                )
            )

    def _assert_no_fill(self, what: str, record: OrderRecord, fills: Sequence[Fill]) -> None:
        traded = max(record.quantity_traded, sum(f.quantity for f in fills))
        if traded > _EPS:
            raise ProbeIncident(
                "unexpected fill",
                f"{what} (order {record.order_id}, exchange {record.exchange_id}) filled "
                f"{traded:g} shares; it was priced so it should never fill",
            )

    def _near_certain_yes(self, cands: Sequence[_Candidate]) -> list[_Candidate]:
        """P0/P1/P6 rule: YES fair >= near_certain_yes; highest fair first."""
        ok = [c for c in cands if c.fv.p >= self.cfg.near_certain_yes - _EPS]
        return sorted(ok, key=lambda c: (-c.fv.p, c.exchange_id))

    # ---------------------------------------------------------------- P1

    async def _p1(self, d: _Draft) -> None:
        """Reservation test (D2 exception). Selection: near-certain-YES only (YES fair >=
        0.95), no non-probe open orders. Bids are YES at 0.005, tagged P1_RESERVATION_TEST,
        expiring <= 60 s; total resting notional <= p1_notional (600)."""
        cfg = self.cfg
        foreign = await self._foreign_order_exchanges()
        cands = self._near_certain_yes(await self._candidates(exclude=foreign))
        if not cands:
            raise _Skip("no verified near-certain-YES exchange (YES fair >= 0.95) available")
        chosen = cands[: max(1, cfg.p1_exchanges)]
        ttl = min(cfg.order_ttl_s, cfg.p1_max_rest_s)
        pos0 = await self._position_map()
        bal0 = await self.reader.get_tournament_balance()
        t_first = self._now()
        first = self._intent(
            ProbeId.P1, chosen[0], Side.YES, Action.BUY, cfg.probe_qty, MIN_PRICE,
            ttl_s=ttl, exception_tag=P1_TAG, reason="P1 reservation test: single 0.005 bid",
        )
        rec_first = await self._submit(d, first, budgeted=False)
        bal1 = await self.reader.get_tournament_balance()

        remaining = cfg.p1_notional - first.max_cost
        per_ex = remaining / len(chosen)
        qty_each = math.floor(per_ex / MIN_PRICE + _EPS)
        intents = [
            self._intent(
                ProbeId.P1, c, Side.YES, Action.BUY, qty_each, MIN_PRICE, ttl_s=ttl,
                exception_tag=P1_TAG, reason="P1 reservation test: bulk 0.005 bids",
            )
            for c in chosen
            if qty_each > 0
        ]
        total_notional = first.max_cost + sum(i.max_cost for i in intents)
        assert total_notional <= cfg.p1_notional + _EPS, "P1 notional cap breached"
        for i in intents:
            d.exchanges.add(i.exchange_id)
            d.unconfirmed.append(i.exchange_id)
        t0 = self.timer()
        outcomes = await self.gateway.submit_batch(intents) if intents else []
        self._submit_latency_ms.append((self.timer() - t0) * 1000)
        for i in intents:
            d.unconfirmed.remove(i.exchange_id)
        accepted: list[OrderRecord] = [rec_first]
        accepted_notional = first.max_cost
        rejected: list[str] = []
        for intent, (decision, record) in zip(intents, outcomes, strict=True):
            try:
                accepted.append(self._check_submission(d, intent, decision, record))
                accepted_notional += intent.max_cost
            except _Skip as s:
                rejected.append(f"{intent.exchange_id}: {s.note}")
        bal2 = await self.reader.get_tournament_balance()
        open_now = await self.reader.list_open_orders()
        ours_open = [o for o in open_now if o.order_id in {r.order_id for r in accepted}]

        cancel_failed = await self._cancel_orders(d, "P1 cancel within 60 s")
        t_cancel = self._now()
        after = await self.reader.list_open_orders()
        still = [o.order_id for o in after if o.order_id in {r.order_id for r in accepted}]
        bal3 = await self.reader.get_tournament_balance()
        pos1 = await self._position_map()

        reserved_first = bal0 - bal1
        reserved_bulk = bal1 - bal2
        bulk_notional = accepted_notional - first.max_cost
        d.observations.update(
            {
                "exchanges": [c.exchange_id for c in chosen],
                "fair_values": {c.exchange_id: c.fv.p for c in chosen},
                "balance_before": bal0,
                "balance_after_first_bid": bal1,
                "balance_after_all_bids": bal2,
                "balance_after_cancel": bal3,
                "first_bid_notional": first.max_cost,
                "bulk_orders_sent": len(intents),
                "bulk_orders_accepted": len(accepted) - 1,
                "bulk_rejections": rejected,
                "accepted_notional_total": round(accepted_notional, 4),
                "open_orders_seen": len(ours_open),
                "seconds_resting_before_cancel": (t_cancel - t_first).total_seconds(),
                "still_open_after_cancel": still,
            }
        )
        if still or cancel_failed:
            raise ProbeIncident(
                "P1 orders not cancelled",
                f"orders {still} still open; cancel failed for {cancel_failed}",
            )
        for r in accepted:
            self._assert_no_fill("P1 0.005 bid", r, [])
        changed = {
            ex for ex in set(pos0) | set(pos1)
            if abs(pos0.get(ex, 0) - pos1.get(ex, 0)) > _EPS
        }
        if changed & d.exchanges:
            raise ProbeIncident(
                "unexpected fill",
                f"positions changed on P1 exchanges {sorted(changed & d.exchanges)}",
            )
        confounded = bool(changed)
        if confounded:
            d.notes.append(
                f"Other bots traded during P1 (positions changed on {sorted(changed)}), so "
                "the balance numbers may include their trades."
            )
        if abs(bal3 - bal0) > 0.01 and not confounded:
            raise ProbeIncident(
                "balance did not return after cancel",
                f"balance before {bal0:.4f}, after cancel {bal3:.4f}, no fills seen",
            )
        ratio = reserved_bulk / bulk_notional if bulk_notional > _EPS else 0.0
        d.observations["reserved_first_bid"] = round(reserved_first, 4)
        d.observations["reserved_bulk"] = round(reserved_bulk, 4)
        d.observations["reserved_fraction_of_bulk_notional"] = round(ratio, 4)
        if ratio > 0.95:
            verdict = "full"
            d.answer = (
                f"Yes. Resting bids lock up cash in full: our {bulk_notional:,.2f} of bids "
                f"lowered the balance by {reserved_bulk:,.2f}. It came back when we cancelled."
            )
            d.implication = (
                "Tail-bid ladders (L7) tie up real cash while they rest. Size them as part of "
                "capital at risk and keep them small; spread budget across fewer, better bids."
            )
        elif ratio < 0.05:
            verdict = "none"
            d.answer = (
                f"No. {bulk_notional:,.2f} SUSQies of resting bids did not change the balance "
                f"(change: {reserved_bulk:,.2f}). SIG accepted them all and they lock up nothing."
            )
            d.implication = (
                "Resting bids are free options. Tail-bid ladders (L7) can be wide without "
                "locking cash. But orders can be shrunk if our balance later drops, so the "
                "executor must track remaining quantities, and our own capital-at-risk limit "
                "still counts them."
            )
        else:
            verdict = "partial"
            d.answer = (
                f"Partly: {bulk_notional:,.2f} of bids lowered the balance by "
                f"{reserved_bulk:,.2f} ({ratio:.0%})."
            )
            d.implication = (
                "Resting bids lock up part of their cost. L7 ladders cost some cash to hold; "
                "we need one more probe to learn the rule before sizing them."
            )
        d.observations["verdict"] = verdict
        if confounded:
            d.answer += " (Caution: other bots traded at the same time.)"
        d.notes.append(
            "D2 caps P1 at 600 SUSQies total, which equals 2x the 300 probe budget rather "
            "than exceeding it; going beyond would need Nate's approval."
        )

    # ---------------------------------------------------------------- P2

    async def _p2(self, d: _Draft) -> None:
        """Rejection codes via the optional RawOrderProbe. Selection: a near-certain-YES
        exchange (an accidental acceptance at 0.0125/0.005 cannot lose money), no
        non-probe open orders. Oversize only if ``p2_oversize_approved``."""
        if self.raw_orders is None:
            raise _Skip(
                "no RawOrderProbe capability provided (the OrderIntent model refuses "
                "off-tick prices client-side); needs a lead decision"
            )
        foreign = await self._foreign_order_exchanges()
        cands = self._near_certain_yes(await self._candidates(exclude=foreign))
        if not cands:
            raise _Skip("no verified near-certain-YES exchange available")
        ex = cands[0].exchange_id
        kinds: list[Literal["off_tick", "oversize"]] = ["off_tick"]
        if self.cfg.p2_oversize_approved:
            kinds.append("oversize")
        else:
            d.notes.append(
                "Oversize case not run: it bypasses the 1,500 max-order-cost limit and "
                "needs Nate's approval (set p2_oversize_approved=True)."
            )
        codes: dict[str, Any] = {}
        for kind in kinds:
            d.exchanges.add(ex)
            d.unconfirmed.append(ex)  # an accepted invalid order has no id we know
            status, code, message = await self.raw_orders.send_invalid_order(kind, ex)
            codes[kind] = {"http_status": status, "code": code, "message": message}
            if not 200 <= status < 300:
                d.unconfirmed.remove(ex)
            if 200 <= status < 300:
                d.observations["codes"] = codes
                raise ProbeIncident(
                    "invalid order accepted",
                    f"SIG accepted a deliberately invalid '{kind}' order on {ex} "
                    f"(HTTP {status}); this contradicts the docs",
                )
            if code not in KNOWN_ERROR_CODES:
                d.notes.append(f"New error code discovered for {kind}: {code}")
        d.observations["exchange"] = ex
        d.observations["codes"] = codes
        d.answer = "; ".join(
            f"{k.replace('_', '-')}: HTTP {v['http_status']} {v['code']}" for k, v in codes.items()
        )
        d.implication = (
            "The executor branches on these exact codes: they are terminal (never retried) "
            "and should be counted as bugs in our own order construction if they ever appear."
        )

    # ---------------------------------------------------------------- P5

    async def _p5(self, d: _Draft) -> None:
        """Sell-without-holding. Selection: no position, no non-probe open orders; highest
        YES fair first (cheapest NO). Price p = max(ceil(fv + min_edge), best_ask,
        best_bid + tick) so the sell rests (never crosses) and is at/above fair value."""
        foreign = await self._foreign_order_exchanges()
        pos = await self._position_map()
        cands = [
            c for c in await self._candidates(exclude=foreign)
            if abs(pos.get(c.exchange_id, 0.0)) < _EPS
        ]
        cands.sort(key=lambda c: (-c.fv.p, c.exchange_id))
        chosen: tuple[_Candidate, float] | None = None
        for c in cands:
            floor = c.fv.p + self.cfg.min_edge
            if floor > MAX_PRICE + _EPS:
                continue
            p = round_to_tick(floor, "up")
            if c.book.best_ask is not None:
                p = max(p, c.book.best_ask)
            if c.book.best_bid is not None:
                p = max(p, round(c.book.best_bid + TICK, 3))
            if p <= MAX_PRICE + _EPS:
                chosen = (c, round(p, 3))
                break
        if chosen is None:
            raise _Skip("no exchange without holdings where a resting at-or-above-fair sell fits")
        c, p = chosen
        qty = self.cfg.probe_qty
        intent = self._intent(ProbeId.P5, c, Side.YES, Action.SELL, qty, p,
                              reason="P5 sell-without-holding canonicalization")
        rec = await self._submit(d, intent)
        expected = (Side.NO, Action.BUY, round(1 - p, 3), qty)
        got = (rec.side, rec.action, rec.price, rec.quantity)
        d.observations.update(
            {
                "exchange": c.exchange_id,
                "fair_value": c.fv.p,
                "sent": f"sell yes {qty} @ {p}",
                "sig_reported": f"{got[1]} {got[0]} {got[3]} @ {got[2]}",
                "expected": f"buy no {qty} @ {expected[2]}",
                "quantity_traded": rec.quantity_traded,
                "all_economics": rec.all_economics.model_dump() if rec.all_economics else None,
            }
        )
        if rec.quantity_traded > _EPS:
            d.notes.append(
                f"{rec.quantity_traded:g} shares filled (someone bought YES at {p}, at or "
                "above our fair value); we now hold that NO position."
            )
        if (
            rec.side is not expected[0]
            or rec.action is not expected[1]
            or rec.price is None
            or abs(rec.price - expected[2]) > _EPS
            or rec.quantity != qty
        ):
            raise ProbeIncident(
                "sell canonicalization differs from docs",
                f"sent sell yes {qty}@{p}; SIG reported {got}; docs say buy no {qty}@{expected[2]}",
            )
        d.answer = (
            f"Yes. We sent 'sell YES {qty} at {p}' with no holdings, and SIG recorded it as "
            f"'buy NO {qty} at {expected[2]}', exactly as the docs say."
        )
        d.implication = (
            "Selling what we don't own is just buying the other side. Bots can quote both "
            "sides of any market without holding inventory, and our risk math (which treats "
            "such sells as NO buys) matches SIG's."
        )

    # ---------------------------------------------------------------- P6

    async def _p6(self, d: _Draft) -> None:
        """Expiry. Selection: near-certain-YES (a 0.005 YES bid cannot be filled by a
        rational seller), no non-probe open orders. Bid YES 10 @ 0.005 expiring in 60 s."""
        foreign = await self._foreign_order_exchanges()
        cands = self._near_certain_yes(await self._candidates(exclude=foreign))
        if not cands:
            raise _Skip("no verified near-certain-YES exchange available")
        c = cands[0]
        qty = self.cfg.probe_qty
        book0 = await self.reader.get_orderbook(c.exchange_id)
        lvl0 = _level_qty(book0, MIN_PRICE)
        intent = self._intent(ProbeId.P6, c, Side.YES, Action.BUY, qty, MIN_PRICE,
                              reason="P6 expiry test")
        assert intent.expiration is not None
        expires_at = intent.expiration
        rec = await self._submit(d, intent)
        assert rec.order_id is not None
        view0 = await self.reader.get_order(rec.order_id)
        book1 = await self.reader.get_orderbook(c.exchange_id)
        lvl1 = _level_qty(book1, MIN_PRICE)
        d.observations.update(
            {
                "exchange": c.exchange_id,
                "expires_at": expires_at,
                "open_after_placement": view0.open if view0 else None,
                "book_qty_at_0.005_before": lvl0,
                "book_qty_at_0.005_after_placement": lvl1,
            }
        )
        await self.clock.sleep_until(expires_at + timedelta(seconds=self.cfg.poll_s))
        deadline = expires_at + timedelta(seconds=self.cfg.p6_grace_s)
        gone_from_list: datetime | None = None
        gone_from_book: datetime | None = None
        get_open_past_expiry = False
        while True:
            open_ids = {o.order_id for o in await self.reader.list_open_orders()}
            view = await self.reader.get_order(rec.order_id)
            book = await self.reader.get_orderbook(c.exchange_id)
            now = self._now()
            if gone_from_list is None and rec.order_id not in open_ids:
                gone_from_list = now
            if gone_from_book is None and _level_qty(book, MIN_PRICE) <= lvl0 + _EPS:
                gone_from_book = now
            if view is not None and view.open:
                get_open_past_expiry = True
            if (gone_from_list and gone_from_book) or now >= deadline:
                break
            await self.clock.sleep_until(min(deadline, now + timedelta(seconds=self.cfg.poll_s)))
        fills = await self._fills(d, rec.order_id)
        self._assert_no_fill("P6 0.005 bid", rec, fills)
        d.observations.update(
            {
                "seconds_after_expiry_gone_from_open_orders": (
                    (gone_from_list - expires_at).total_seconds() if gone_from_list else None
                ),
                "seconds_after_expiry_gone_from_book": (
                    (gone_from_book - expires_at).total_seconds() if gone_from_book else None
                ),
                "get_order_reported_open_past_expiry": get_open_past_expiry,
            }
        )
        if gone_from_list is None and gone_from_book is None:
            raise ProbeIncident(
                "order did not expire",
                f"order {rec.order_id} still listed and still in the book "
                f"{self.cfg.p6_grace_s:.0f} s after its expiration",
            )
        list_s = d.observations["seconds_after_expiry_gone_from_open_orders"]
        book_s = d.observations["seconds_after_expiry_gone_from_book"]
        list_txt = f"the open-orders list {list_s:.0f} s" if gone_from_list else None
        book_txt = f"the book {book_s:.0f} s" if gone_from_book else None
        d.answer = (
            "Yes. The order left "
            + " and ".join(t for t in (list_txt, book_txt) if t)
            + " after its expiry time."
        )
        if not gone_from_list:
            d.notes.append("It was still in the open-orders list at the end of the check.")
        if not gone_from_book:
            d.notes.append("The 0.005 book level did not shrink back (others may have bid).")
        if get_open_past_expiry:
            d.notes.append(
                "GET /orders/{id} still said open=true after expiry (the API docs warn about "
                "this); use status=expired or the book, not that flag."
            )
        d.implication = (
            "Short expirations are a reliable safety net: a stale quote dies on its own even "
            "if a bot crashes. Since no event announces an expiry, the book cache must refetch "
            "after nextExpiryAt."
        )

    # ---------------------------------------------------------------- P7

    async def _p7(self, d: _Draft) -> None:
        """Self-trade prevention. Selection: no position, no non-probe open orders, and an
        on-tick price b with best_bid < b < best_ask (so our bid is strictly the best) and
        |b - fv| <= stp_fv_tolerance (buy at b and sell at b are both allowed only if
        b == fair value). The crossing sell is priced at exactly b."""
        foreign = await self._foreign_order_exchanges()
        pos = await self._position_map()
        tol = self.cfg.stp_fv_tolerance
        best: tuple[float, _Candidate, float] | None = None
        for c in await self._candidates(exclude=foreign):
            if abs(pos.get(c.exchange_id, 0.0)) > _EPS:
                continue
            bb, ba = c.book.best_bid, c.book.best_ask
            if bb is None or ba is None:
                continue
            b = round_to_tick(c.fv.p, "nearest")
            if not (bb + _EPS < b < ba - _EPS):
                continue
            gap = abs(b - c.fv.p)
            if best is None or gap < best[0]:
                best = (gap, c, b)
        if best is None or best[0] > tol + _EPS:
            gap_txt = f" (closest: {best[0]:.4f} from fair value)" if best else ""
            raise _Skip(
                "needs Nate approval: no exchange where a strictly-best bid sits exactly at fair "
                f"value{gap_txt}. Self-crossing means one of the two orders is on the wrong "
                "side of fair value by up to half a tick (worst-case cost <= 10 x 0.0025 = "
                "0.025 SUSQies if STP works). If STP did NOT work, we would trade with "
                "ourselves (a wash trade), so approval should be explicit."
            )
        _, c, b = best
        qty = self.cfg.probe_qty
        bid = self._intent(ProbeId.P7, c, Side.YES, Action.BUY, qty, b, reason="P7 resting bid")
        self._reserve(d, bid.max_cost + round(1 - b, 3) * qty)  # bid + crossing sell
        rec_bid = await self._submit(d, bid, budgeted=False)
        assert rec_bid.order_id is not None
        book = await self.reader.get_orderbook(c.exchange_id)
        top_ours = (
            book is not None
            and book.best_bid is not None
            and abs(book.best_bid - b) < _EPS
            and abs(book.bids[0].quantity - qty) < _EPS
            and (book.best_ask is None or book.best_ask > b + _EPS)
        )
        d.observations.update(
            {"exchange": c.exchange_id, "fair_value": c.fv.p, "bid_price": b,
             "book_top_after_bid": [book.best_bid, book.best_ask] if book else None}
        )
        if rec_bid.quantity_traded > _EPS or not top_ours:
            raise _Skip(
                "our bid was not strictly the only best bid when checked (or it filled), so "
                "another trader could match the crossing sell; not sending it"
            )
        sell = self._intent(ProbeId.P7, c, Side.YES, Action.SELL, qty, b,
                            reason="P7 crossing sell (self-trade test)")
        rec_sell = await self._submit(d, sell, budgeted=False)
        fills_bid = await self._fills(d, rec_bid.order_id)
        d.observations.update(
            {
                "sell_terminal_reason_code": rec_sell.terminal_reason_code,
                "sell_quantity_traded": rec_sell.quantity_traded,
                "sell_status": rec_sell.status.value,
                "bid_fills": len(fills_bid),
            }
        )
        if rec_sell.quantity_traded > _EPS:
            raise ProbeIncident(
                "possible self-trade",
                f"the crossing sell traded {rec_sell.quantity_traded:g} shares against a book "
                "where only our bid was at that price. This may be a wash trade with ourselves.",
            )
        if fills_bid:
            d.fill_cost += sum(f.cost for f in fills_bid)
            d.notes.append(
                "Another trader hit our resting bid after the test (a normal fill at fair "
                "value; we hold that small position)."
            )
        if rec_sell.terminal_reason_code != STP_CODE:
            raise ProbeIncident(
                "self-trade prevention differs from docs",
                f"expected terminalReasonCode {STP_CODE}, got {rec_sell.terminal_reason_code!r} "
                f"(status {rec_sell.status.value})",
            )
        d.answer = (
            f"Yes. Our crossing sell at {b} was cancelled with '{STP_CODE}' and nothing traded."
        )
        d.implication = (
            "Our market maker can quote both sides safely and the arb bot can't accidentally "
            "trade with itself (which would break the no-wash-trading rule). A crossing order "
            "still fills other traders first, so price it deliberately."
        )

    # ---------------------------------------------------------------- legs (P3, P4)

    async def _leg(
        self, d: _Draft, c: _Candidate, side: Side, label: str
    ) -> tuple[OrderRecord, list[Fill], float, float]:
        """Buy ``probe_qty`` of ``side`` at a fair-value-compliant price and wait up to
        ``leg_wait_s`` (the order expires then). The caller has reserved the budget.
        Returns (record, fills, balance_before, balance_after)."""
        book = await self.reader.get_orderbook(c.exchange_id) or c.book
        priced = compliant_buy_price(side, c.fv.p, book, self.cfg.min_edge)
        if priced is None:
            raise _Skip(f"{label}: no price at or better than fair value exists")
        price, takes = priced
        qty = self.cfg.probe_qty
        bal_before = await self.reader.get_tournament_balance()
        intent = self._intent(
            d.pid, c, side, Action.BUY, qty, price, ttl_s=self.cfg.leg_wait_s,
            reason=f"{d.pid.value} {label}",
        )
        rec = await self._submit(d, intent, budgeted=False)
        fills = await self._wait_fill(d, rec, qty, self.cfg.leg_wait_s)
        filled = sum(f.quantity for f in fills)
        if filled < qty - _EPS and rec.quantity_traded < qty - _EPS:
            await self._cancel_orders(d, f"{label} timeout")
            d.observations[f"{label}_filled"] = max(filled, rec.quantity_traded)
            raise _Skip(
                f"{label}: resting {side.value.upper()} bid at {price} (fair value "
                f"{c.fv.p:.3f}) did not fill within {self.cfg.leg_wait_s:.0f} s"
            )
        bal_after = await self.reader.get_tournament_balance()
        d.observations[f"{label}_price"] = price
        d.observations[f"{label}_took_liquidity"] = takes
        cost = sum(f.cost for f in fills) or rec.total_cost
        d.observations[f"{label}_fill_cost"] = round(cost, 4)
        return rec, fills, bal_before, bal_after

    # ---------------------------------------------------------------- P3

    async def _p3(self, d: _Draft) -> None:
        """ALL collateral. Selection: a verified D and R exchange of the same race (same
        office/state/district), neither held, no non-probe open orders, and an ACTIVE
        relationship from GET /relationships covering both exchanges. Preference: pairs
        where both NO legs can be bought immediately at/below fair value, then fewest
        passive legs, then exchange id."""
        foreign = await self._foreign_order_exchanges()
        pos = await self._position_map()
        cands = [
            c for c in await self._candidates(exclude=foreign)
            if abs(pos.get(c.exchange_id, 0.0)) < _EPS and c.row.office is not None
        ]
        by_race: dict[tuple[Any, ...], dict[Party, _Candidate]] = {}
        for c in cands:
            if c.row.party is None:
                continue
            key = (c.row.office, c.row.state, c.row.district)
            by_race.setdefault(key, {})[c.row.party] = c
        pairs: list[tuple[int, str, _Candidate, _Candidate]] = []
        for parties in by_race.values():
            dem, rep = parties.get(Party.DEM), parties.get(Party.REP)
            if dem is None or rep is None:
                continue
            pd = compliant_buy_price(Side.NO, dem.fv.p, dem.book, self.cfg.min_edge)
            pr = compliant_buy_price(Side.NO, rep.fv.p, rep.book, self.cfg.min_edge)
            if pd is None or pr is None:
                continue
            passive = int(not pd[1]) + int(not pr[1])
            pairs.append((passive, dem.exchange_id, dem, rep))
        pairs.sort(key=lambda t: (t[0], t[1]))
        chosen: tuple[_Candidate, _Candidate, RelationshipView] | None = None
        checked = 0
        for _, _, dem, rep in pairs:
            if checked >= 5:  # read budget: at most 5 relationship lookups
                break
            checked += 1
            for rel in await self.reader.list_relationships(dem.market_id):
                ids = set(rel.exchange_ids)
                if rel.status == "active" and {dem.exchange_id, rep.exchange_id} <= ids:
                    chosen = (dem, rep, rel)
                    break
            if chosen:
                break
        if chosen is None:
            raise _Skip(
                "no unheld two-way D/R pair with an active SIG relationship link and "
                "fair-value-compliant NO prices"
            )
        dem, rep, rel = chosen
        worst = self.cfg.probe_qty * (2 - dem.fv.p - rep.fv.p) + 2 * self.cfg.probe_qty * TICK
        self._reserve(d, max(0.0, worst))
        d.observations.update(
            {
                "race": dem.row.title,
                "d_exchange": dem.exchange_id,
                "r_exchange": rep.exchange_id,
                "relationship": {"id": rel.relationship_id, "type": rel.type,
                                 "exhaustive": rel.is_exhaustive},
            }
        )
        col0 = list(await self.reader.get_collateral())
        rec_d, _, bd0, bd1 = await self._leg(d, dem, Side.NO, "no_on_d")
        rec_r, fills_r, br0, br1 = await self._leg(d, rep, Side.NO, "no_on_r")
        bal_d, bal_r = bd1 - bd0, br1 - br0
        col1 = list(await self.reader.get_collateral())
        cost_r = sum(f.cost for f in fills_r) or rec_r.total_cost
        cash_r = -bal_r
        savings_seen = cost_r - cash_r
        econ = rec_r.all_economics
        comp = [
            c.model_dump() for c in col1
            if {dem.exchange_id, rep.exchange_id} & set(c.covered_exchange_ids)
        ]
        d.observations.update(
            {
                "no_on_d_cash_change": round(bal_d, 4),
                "no_on_r_cash_change": round(bal_r, 4),
                "no_on_r_nominal_cost": round(cost_r, 4),
                "no_on_r_savings_from_balance": round(savings_seen, 4),
                "no_on_r_all_economics": econ.model_dump() if econ else None,
                "no_on_d_all_economics": (
                    rec_d.all_economics.model_dump() if rec_d.all_economics else None
                ),
                "collateral_components_before": len(col0),
                "collateral_components_after": comp,
            }
        )
        reported = econ.collateral_savings if econ else None
        if (reported or 0) > _EPS or savings_seen > 0.01:
            amount = reported if reported is not None and reported > _EPS else savings_seen
            d.answer = (
                f"Yes. The second NO leg cost {cost_r:.2f} on paper but SIG backed about "
                f"{amount:.2f} of it with the guaranteed payout of the pair, so less cash left "
                "our balance."
            )
            d.implication = (
                "ALL collateral is real: holding NO on both parties of a race frees cash. "
                "Arb and race-pair trades can be sized larger for the same cash, and the "
                "capital-at-risk calculation should credit ALL savings (needs Nate's approval "
                "to change the limit math)."
            )
        else:
            d.answer = (
                f"No savings seen: the second NO leg cost {cost_r:.2f} and took "
                f"{cash_r:.2f} of cash."
            )
            d.implication = (
                "Do not count on ALL collateral for D/R pairs yet; plan capital as if every "
                "position is fully cash-funded."
            )
        d.notes.append(
            "We keep the two NO positions (together they are near-certain to pay 10); the "
            "risk manager and reconciliation see them like any other position."
        )

    # ---------------------------------------------------------------- P4

    async def _p4(self, d: _Draft) -> None:
        """Netting payout. Never crosses the spread above fair value. Selection: no position,
        no non-probe open orders, two-sided book, and fair-value-compliant YES and NO
        prices that do not cross each other (YES bid < YES-equivalent of the NO bid).
        Preference: legs that fill immediately at/below fair value, then the tightest
        spread (most active), then exchange id. If a leg does not fill, P4 is SKIPPED:
        crossing the spread needs Nate's approval."""
        foreign = await self._foreign_order_exchanges()
        pos = await self._position_map()
        ranked: list[tuple[int, float, str, _Candidate]] = []
        widest_spread = 0.0
        for c in await self._candidates(exclude=foreign):
            if abs(pos.get(c.exchange_id, 0.0)) > _EPS:
                continue
            if c.book.best_bid is None or c.book.best_ask is None:
                continue
            spread = c.book.best_ask - c.book.best_bid
            widest_spread = max(widest_spread, spread)
            py = compliant_buy_price(Side.YES, c.fv.p, c.book, self.cfg.min_edge)
            pn = compliant_buy_price(Side.NO, c.fv.p, c.book, self.cfg.min_edge)
            if py is None or pn is None:
                continue
            yes_bid, no_as_yes_ask = py[0], round(1 - pn[0], 3)
            if yes_bid >= no_as_yes_ask - _EPS:
                continue  # our two orders would cross each other
            # passive legs must at least join the best price on their side
            if not py[1] and yes_bid < c.book.best_bid - _EPS:
                continue
            if not pn[1] and no_as_yes_ask > c.book.best_ask + _EPS:
                continue
            passive = int(not py[1]) + int(not pn[1])
            ranked.append((passive, spread, c.exchange_id, c))
        approval = (
            "needs Nate approval to cross the spread (cost ≈ spread × 10 shares"
            + (f", e.g. {widest_spread * self.cfg.probe_qty:.2f} SUSQies" if widest_spread else "")
            + ")"
        )
        if not ranked:
            raise _Skip(f"no exchange where both legs fit at or better than fair value; {approval}")
        ranked.sort(key=lambda t: (t[0], t[1], t[2]))
        c = ranked[0][3]
        self._reserve(d, self.cfg.probe_qty * 1.0)  # YES cost + NO cost <= 1 per pair
        d.observations.update(
            {"exchange": c.exchange_id, "fair_value": c.fv.p,
             "book": [c.book.best_bid, c.book.best_ask]}
        )
        pos_before = (await self._position_map()).get(c.exchange_id, 0.0)
        try:
            rec_y, fills_y, by0, by1 = await self._leg(d, c, Side.YES, "yes_leg")
            pos_mid = (await self._position_map()).get(c.exchange_id, 0.0)
            rec_n, fills_n, bn0, bn1 = await self._leg(d, c, Side.NO, "no_leg")
        except _Skip as s:
            raise _Skip(f"{s.note}; {approval}") from None
        bal_y, bal_n = by1 - by0, bn1 - bn0
        fill_time = max((f.executed_at for f in fills_n), default=self._now())
        cost_n = sum(f.cost for f in fills_n) or rec_n.total_cost
        pairs = min(
            sum(f.quantity for f in fills_y) or rec_y.quantity_traded,
            sum(f.quantity for f in fills_n) or rec_n.quantity_traded,
        )
        # Balance change during the NO leg = -cost + payout. Watch for the payout.
        payout = (bn1 - bn0) + cost_n
        paid_at: datetime | None = self._now() if payout > pairs - 0.01 else None
        deadline = self._now() + timedelta(seconds=self.cfg.payout_wait_s)
        while paid_at is None and self._now() < deadline:
            await self.clock.sleep_until(
                min(deadline, self._now() + timedelta(seconds=self.cfg.poll_s))
            )
            payout = (await self.reader.get_tournament_balance()) - bn0 + cost_n
            if payout > pairs - 0.01:
                paid_at = self._now()
        pos_after = (await self._position_map()).get(c.exchange_id, 0.0)
        d.observations.update(
            {
                "position_before": pos_before,
                "position_after_yes": pos_mid,
                "position_after_no": pos_after,
                "yes_leg_cash_change": round(bal_y, 4),
                "no_leg_cash_change": round(bal_n, 4),
                "pairs": pairs,
                "payout_observed": round(payout, 4),
                "seconds_fill_to_payout": (
                    (paid_at - fill_time).total_seconds() if paid_at else None
                ),
                "yes_all_economics": (
                    rec_y.all_economics.model_dump() if rec_y.all_economics else None
                ),
                "no_all_economics": (
                    rec_n.all_economics.model_dump() if rec_n.all_economics else None
                ),
            }
        )
        if abs(pos_after - pos_before) > _EPS or paid_at is None:
            raise ProbeIncident(
                "netting differs from docs",
                f"after buying {pairs:g} YES and NO on {c.exchange_id}: position "
                f"{pos_before:g} -> {pos_after:g}, payout seen {payout:.4f} "
                f"(expected {pairs:g} and a flat position)",
            )
        secs = d.observations["seconds_fill_to_payout"]
        d.answer = (
            f"Yes. Buying the opposite side cancelled {pairs:g} pairs and paid "
            f"{payout:.2f} SUSQies back, visible in the balance about {secs:.0f} s after "
            "the fill. The position went back to flat."
        )
        d.implication = (
            "Capital recycling works: to exit a position we can buy the other side instead of "
            "selling into thin bids, and the cash comes back immediately to redeploy."
        )

    # ---------------------------------------------------------------- P8

    async def _p8(self, d: _Draft) -> None:
        """Latency: ~20 balance reads (spaced >= p8_read_spacing_s), write round-trips of
        all probe orders so far, realtime fill delivery vs REST."""
        reads: list[float] = []
        for i in range(self.cfg.p8_reads):
            t0 = self.timer()
            await self.reader.get_tournament_balance()
            reads.append((self.timer() - t0) * 1000)
            if i + 1 < self.cfg.p8_reads:
                await self.clock.sleep_until(
                    self._now() + timedelta(seconds=self.cfg.p8_read_spacing_s)
                )
        server_writes = [
            (r.updated_at - r.sent_at).total_seconds() * 1000
            for r in self._records
            if r.sent_at is not None and r.status not in (OrderStatus.PAPER, OrderStatus.PENDING)
        ]
        realtime: list[float] = []
        rt_vs_rest: list[float] = []
        if self._sub is not None:
            while (ev := self._sub.get_nowait()) is not None:
                if isinstance(ev, FillEvent) and ev.fill.order_id in self._probe_orders:
                    realtime.append((ev.ts - ev.fill.executed_at).total_seconds() * 1000)
                    seen = self._rest_seen.get(ev.fill.order_id)
                    if seen is not None:
                        rt_vs_rest.append((seen - ev.ts).total_seconds() * 1000)

        def summary(xs: Sequence[float]) -> dict[str, float] | str:
            if not xs:
                return "n/a"
            return {
                "n": float(len(xs)),
                "p50_ms": round(statistics.median(xs), 1),
                "p95_ms": round(_percentile(xs, 95), 1),
                "max_ms": round(max(xs), 1),
            }

        d.observations.update(
            {
                "read_balance": summary(reads),
                "write_sent_to_response": summary(server_writes),
                "write_submit_incl_risk_check": summary(self._submit_latency_ms),
                "realtime_fill_delay_after_execution": summary(realtime),
                "rest_saw_fill_after_realtime": summary(rt_vs_rest),
            }
        )
        if not reads:
            raise _Skip("p8_reads = 0")
        p50, p95 = statistics.median(reads), _percentile(reads, 95)
        d.answer = f"Reads: median {p50:.0f} ms, 95th percentile {p95:.0f} ms."
        if server_writes:
            d.answer += (
                f" Writes: median {statistics.median(server_writes):.0f} ms from send to "
                "SIG's answer."
            )
        if realtime:
            d.answer += (
                f" Realtime fills arrived a median {statistics.median(realtime):.0f} ms after "
                "execution."
            )
        else:
            d.notes.append("No probe fills reached the bus, so realtime delay is n/a.")
        d.implication = (
            "These numbers set how fast our lead-lag and sniper bots can react, and whether a "
            "server closer to SIG (another region) is worth it."
        )

    # ---------------------------------------------------------------- P0

    async def _p0(self, d: _Draft) -> None:
        """Live kill-switch test. Gating: explicit call only; refuses before p0_earliest
        (12:16 ET) and if the kill switch is missing or already on. Selection: near-certain-
        YES exchange, no non-probe open orders. Bid YES 10 @ 0.005, then engage the switch."""
        if self.clock.now() < self.cfg.p0_earliest:
            raise _Skip(
                f"P0 refuses to run before {self.cfg.p0_earliest.astimezone(ET):%H:%M} ET "
                "(it would block the sniper's re-scans)"
            )
        if self.kill_switch is None:
            raise _Skip("no kill switch control provided")
        if self.kill_switch.is_active():
            raise _Skip("kill switch is already on")
        foreign = await self._foreign_order_exchanges()
        cands = self._near_certain_yes(await self._candidates(exclude=foreign))
        if not cands:
            raise _Skip("no verified near-certain-YES exchange available")
        c = cands[0]
        intent = self._intent(ProbeId.P0, c, Side.YES, Action.BUY, self.cfg.probe_qty,
                              MIN_PRICE, reason="P0 kill switch live test")
        try:
            rec = await self._submit(d, intent)
        except _Paper:
            d.notes.append("Paper mode: the kill switch was NOT engaged.")
            raise
        assert rec.order_id is not None
        view0 = await self.reader.get_order(rec.order_id)
        t_kill = self._now()
        await self.kill_switch.engage("P0 live kill switch test", "probe:P0")
        deadline = t_kill + timedelta(seconds=30)
        cancelled_at: datetime | None = None
        while True:
            view = await self.reader.get_order(rec.order_id)
            if view is not None and not view.open:
                cancelled_at = self._now()
                break
            if self._now() >= deadline:
                break
            await self.clock.sleep_until(min(deadline, self._now() + timedelta(seconds=2)))
        remaining_open = list(await self.reader.list_open_orders())
        fills = await self._fills(d, rec.order_id)
        d.observations.update(
            {
                "exchange": c.exchange_id,
                "order_open_before_kill": view0.open if view0 else None,
                "seconds_kill_to_cancelled": (
                    (cancelled_at - t_kill).total_seconds() if cancelled_at else None
                ),
                "account_open_orders_after_kill": len(remaining_open),
                "kill_switch_active": self.kill_switch.is_active(),
            }
        )
        self._tell_nate()
        self._assert_no_fill("P0 0.005 bid", rec, fills)
        if cancelled_at is None or remaining_open:
            raise ProbeIncident(
                "kill switch did not clear orders",
                f"order open after 30 s: {cancelled_at is None}; "
                f"account open orders after kill: {len(remaining_open)}",
            )
        d.answer = (
            "Yes. The kill switch cancelled our live order in "
            f"{d.observations['seconds_kill_to_cancelled']:.0f} s and left no open orders."
        )
        d.implication = (
            "The emergency stop works for real. Trading is now blocked until Nate re-enables."
        )
        d.notes.append('Trading is blocked: Nate must run `sigcup enable --reason "P0 test done"`.')

    def _tell_nate(self) -> None:
        self.console(
            "KILL SWITCH IS ON (P0 test). All trading is blocked. Nate: when ready, run\n"
            '    sigcup enable --reason "P0 test done"'
        )
