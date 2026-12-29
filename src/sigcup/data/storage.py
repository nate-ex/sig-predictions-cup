"""Persistence: Postgres/TimescaleDB writer (``Storage``) and an in-memory twin
(``MemoryStorage``) with the same API. Schema: ``infra/sql/001_schema.sql``.

Two write paths
---------------
- **Durable, awaited** (the order path): ``persist_intent_now``, ``persist_decision_now``,
  ``persist_order_now`` (== ``upsert_order``). The executor must ``await`` these BEFORE it
  sends an order; they raise ``StorageUnavailable`` if the row could not be written, so the
  executor can refuse to send (policy: idempotency key persisted before sending).
  ``record_intent`` / ``record_decision`` are aliases of the ``*_now`` methods.
- **Buffered, non-blocking** (everything else): rows are queued in memory and flushed by a
  background task every ``flush_interval`` seconds or when ``batch_size`` rows are waiting.
  If the database is down, rows stay buffered (and the writer reconnects with backoff).
  Bulk market-data tables are capped at ``max_buffer_rows``; beyond that new rows are
  DROPPED and logged loudly (``stats()["dropped"]``). Critical tables (fills, kill switch,
  reconciliation, probes, positions, sniper candidates) use a much larger cap.

``record_event(event)`` routes bus events: books/trades/external quotes/fair values go to
their hypertables only; fills and kills go to their tables AND the ``events`` log;
everything else goes to ``events``.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections import OrderedDict, deque
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import asyncpg
import structlog

from sigcup.core.config import PROJECT_ROOT
from sigcup.core.logging import redact_value
from sigcup.core.models import (
    BookUpdate,
    DecisionEvent,
    Event,
    ExecMode,
    ExternalQuote,
    ExternalQuoteEvent,
    FairValue,
    FairValueEvent,
    Fill,
    FillEvent,
    IntentEvent,
    KillEvent,
    OrderBook,
    OrderIntent,
    OrderRecord,
    OrderStatus,
    Position,
    RiskDecision,
    Trade,
    TradeEvent,
    utcnow,
)

log = structlog.get_logger(__name__)

SCHEMA_PATH = PROJECT_ROOT / "infra" / "sql" / "001_schema.sql"
BOOK_DEPTH = 5


class StorageUnavailable(RuntimeError):
    """A durable (awaited) write failed. The caller must not proceed as if persisted."""


# --------------------------------------------------------------------------------------
# Table specs (column order = INSERT order)
# --------------------------------------------------------------------------------------

TABLES: dict[str, tuple[str, ...]] = {
    "api_calls": (
        "ts",
        "key_name",
        "service",
        "method",
        "path",
        "params",
        "request",
        "response",
        "status",
        "error_code",
        "latency_ms",
        "idempotency_key",
        "attempt",
    ),
    "events": ("ts", "kind", "payload"),
    "order_intents": (
        "intent_id",
        "created_at",
        "bot",
        "strategy",
        "speed",
        "exchange_id",
        "market_id",
        "side",
        "action",
        "quantity",
        "price",
        "expiration",
        "fair_value",
        "min_edge",
        "reason",
        "risk_reducing",
        "exception_tag",
        "payload",
    ),
    "risk_decisions": (
        "intent_id",
        "decided_at",
        "approved",
        "reasons",
        "detail",
        "idempotency_key",
        "exposure",
        "mode",
    ),
    "orders": (
        "idempotency_key",
        "intent_id",
        "key_name",
        "exchange_id",
        "status",
        "order_id",
        "side",
        "action",
        "price",
        "quantity",
        "remaining_quantity",
        "quantity_traded",
        "total_cost",
        "fill_price",
        "terminal_reason_code",
        "all_economics",
        "http_status",
        "error_code",
        "error_message",
        "attempts",
        "sent_at",
        "updated_at",
    ),
    "fills": (
        "dedupe_key",
        "fill_id",
        "order_id",
        "exchange_id",
        "market_id",
        "side",
        "price",
        "quantity",
        "executed_at",
        "origin",
    ),
    "positions_snapshots": (
        "ts",
        "source",
        "exchange_id",
        "market_id",
        "quantity",
        "avg_cost",
        "cost_basis",
        "current_price",
        "unrealized_pnl",
    ),
    "book_snapshots": (
        "ts",
        "exchange_id",
        "market_id",
        "as_of_sequence",
        "as_of_at",
        "bids",
        "asks",
        "best_bid",
        "best_ask",
        "mid",
        "spread",
        "bid_depth5",
        "ask_depth5",
        "next_expiry_at",
        "origin",
    ),
    "trades": ("ts", "trade_id", "sequence", "exchange_id", "market_id", "price", "quantity"),
    "external_quotes": (
        "ts",
        "source",
        "external_id",
        "bid",
        "ask",
        "last",
        "volume_24h",
        "last_trade_ts",
    ),
    "fair_values": (
        "ts",
        "exchange_id",
        "p",
        "confidence",
        "input_ts",
        "source_disagreement",
        "sources",
    ),
    "leaderboard_snapshots": (
        "ts",
        "period",
        "rank",
        "profile_id",
        "username",
        "pnl",
        "trades_count",
        "volume",
        "win_rate",
        "roi",
    ),
    "kill_switch_log": ("ts", "active", "reason", "actor", "detail"),
    "reconciliation_runs": (
        "ts",
        "trigger",
        "ok",
        "positions_checked",
        "orders_checked",
        "max_drift_frac",
        "drift",
        "detail",
    ),
    "probe_results": ("ts", "probe_id", "ok", "summary", "detail"),
    "sniper_candidates": (
        "ts",
        "run_id",
        "exchange_id",
        "market_id",
        "side",
        "action",
        "price",
        "fair_value",
        "edge",
        "size",
        "confidence",
        "selected",
        "reason",
        "detail",
    ),
}

_ORDER_UPDATE = ", ".join(f"{c} = EXCLUDED.{c}" for c in TABLES["orders"][1:])
# A terminal order row is never regressed to a non-terminal status by a late/out-of-order
# write (e.g. a delayed RESTING response landing after a FILLED/CANCELLED update).
# Terminal -> terminal corrections (e.g. CANCELLED -> PARTIAL) are still applied.
TERMINAL_ORDER_STATUSES = frozenset(
    {
        OrderStatus.FILLED,
        OrderStatus.PARTIAL,
        OrderStatus.CANCELLED,
        OrderStatus.EXPIRED,
        OrderStatus.REJECTED,
    }
)
_TERMINAL_SQL = ", ".join(f"'{s.value}'" for s in sorted(TERMINAL_ORDER_STATUSES))
# Statuses that mean "this order may still be on SIG's book" (``paper`` never was).
LIVE_ORDER_STATUSES = (
    OrderStatus.PENDING,
    OrderStatus.SENT,
    OrderStatus.RESTING,
    OrderStatus.UNKNOWN,
)
# Closing stale rows: anything that traded becomes PARTIAL, the rest CANCELLED.
CLOSE_STALE_ORDERS_SQL = (
    "UPDATE orders SET "
    "status = CASE WHEN quantity_traded > 0 THEN 'partial' ELSE 'cancelled' END, "
    "remaining_quantity = 0, "
    "terminal_reason_code = coalesce(terminal_reason_code, $3), "
    "updated_at = $4 "
    "WHERE status = ANY($1::text[]) AND created_at < $2 "
    "AND NOT (idempotency_key = ANY($5::uuid[]))"
)
# Startup inheritance (ops/reconcile.py): the previous process's in-flight LIVE orders.
# A row is PAPER if its risk decision says so (paper rows can sit PENDING if a paper
# process died between persisting and marking them PAPER).
INFLIGHT_ORDERS_SQL = (
    "SELECT o.idempotency_key, o.key_name, o.exchange_id, o.status, o.order_id, o.side, "
    "o.action, o.price, o.quantity, o.created_at, i.strategy, i.expiration "
    "FROM orders o LEFT JOIN order_intents i ON i.intent_id = o.intent_id "
    "WHERE o.status = ANY($1::text[]) AND o.created_at >= $2 AND o.created_at < $3 "
    "AND NOT EXISTS (SELECT 1 FROM risk_decisions d "
    "WHERE d.idempotency_key = o.idempotency_key AND d.mode = 'paper') "
    "ORDER BY o.created_at"
)
INFLIGHT_ORDER_STATUSES = (OrderStatus.PENDING, OrderStatus.SENT, OrderStatus.UNKNOWN)
CONFLICT: dict[str, str] = {
    "orders": (
        f"ON CONFLICT (idempotency_key) DO UPDATE SET {_ORDER_UPDATE} "
        f"WHERE orders.status NOT IN ({_TERMINAL_SQL}) OR EXCLUDED.status IN ({_TERMINAL_SQL})"
    ),
    "order_intents": "ON CONFLICT (intent_id) DO NOTHING",
    "fills": "ON CONFLICT (dedupe_key) DO NOTHING",
    "trades": "ON CONFLICT DO NOTHING",
}
CRITICAL_TABLES = frozenset(
    {
        "fills",
        "kill_switch_log",
        "reconciliation_runs",
        "probe_results",
        "positions_snapshots",
        "sniper_candidates",
        "orders",
        "order_intents",
        "risk_decisions",
    }
)


def insert_sql(table: str) -> str:
    cols = TABLES[table]
    ph = ", ".join(f"${i}" for i in range(1, len(cols) + 1))
    return f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({ph}) {CONFLICT.get(table, '')}"


# --------------------------------------------------------------------------------------
# Row builders (pure; shared by both implementations)
# --------------------------------------------------------------------------------------

Row = dict[str, Any]


def book_row(book: OrderBook, depth: int = BOOK_DEPTH) -> Row:
    bids = [[lv.price, lv.quantity] for lv in book.bids[:depth]]
    asks = [[lv.price, lv.quantity] for lv in book.asks[:depth]]
    return {
        "ts": book.received_at,
        "exchange_id": book.exchange_id,
        "market_id": book.market_id,
        "as_of_sequence": book.as_of.sequence if book.as_of else None,
        "as_of_at": book.as_of.at if book.as_of else None,
        "bids": bids,
        "asks": asks,
        "best_bid": book.best_bid,
        "best_ask": book.best_ask,
        "mid": book.mid,
        "spread": book.spread,
        "bid_depth5": sum(q for _, q in bids),
        "ask_depth5": sum(q for _, q in asks),
        "next_expiry_at": book.next_expiry_at,
        "origin": book.origin,
    }


def trade_row(t: Trade) -> Row:
    return {
        "ts": t.executed_at,
        "trade_id": t.trade_id,
        "sequence": t.sequence,
        "exchange_id": t.exchange_id,
        "market_id": t.market_id,
        "price": t.price,
        "quantity": t.quantity,
    }


def external_quote_row(q: ExternalQuote) -> Row:
    return {
        "ts": q.ts,
        "source": q.source.value,
        "external_id": q.external_id,
        "bid": q.bid,
        "ask": q.ask,
        "last": q.last,
        "volume_24h": q.volume_24h,
        "last_trade_ts": q.last_trade_ts,
    }


def fair_value_row(fv: FairValue) -> Row:
    return {
        "ts": fv.ts,
        "exchange_id": fv.exchange_id,
        "p": fv.p,
        "confidence": fv.confidence,
        "input_ts": fv.input_ts,
        "source_disagreement": fv.source_disagreement,
        "sources": [s.model_dump(mode="json") for s in fv.sources],
    }


def intent_row(i: OrderIntent) -> Row:
    return {
        "intent_id": i.intent_id,
        "created_at": i.created_at,
        "bot": i.bot.value,
        "strategy": i.strategy,
        "speed": i.speed.value,
        "exchange_id": i.exchange_id,
        "market_id": i.market_id,
        "side": i.side.value,
        "action": i.action.value,
        "quantity": i.quantity,
        "price": i.price,
        "expiration": i.expiration,
        "fair_value": i.fair_value,
        "min_edge": i.min_edge,
        "reason": i.reason,
        "risk_reducing": i.risk_reducing,
        "exception_tag": i.exception_tag,
        "payload": i.model_dump(mode="json"),
    }


def decision_row(d: RiskDecision) -> Row:
    return {
        "intent_id": d.intent_id,
        "decided_at": d.decided_at,
        "approved": d.approved,
        "reasons": [r.value for r in d.reasons],
        "detail": d.detail,
        "idempotency_key": d.idempotency_key,
        "exposure": d.exposure_after.model_dump(mode="json") if d.exposure_after else None,
        "mode": d.mode.value,
    }


def order_row(r: OrderRecord) -> Row:
    row = r.model_dump()
    row["key_name"] = r.key_name.value
    row["status"] = r.status.value
    row["side"] = r.side.value if r.side else None
    row["action"] = r.action.value if r.action else None
    row["all_economics"] = r.all_economics.model_dump(mode="json") if r.all_economics else None
    return {c: row[c] for c in TABLES["orders"]}


def fill_row(f: Fill) -> Row:
    return {
        "dedupe_key": f.dedupe_key,
        "fill_id": f.fill_id,
        "order_id": f.order_id,
        "exchange_id": f.exchange_id,
        "market_id": f.market_id,
        "side": f.side.value,
        "price": f.price,
        "quantity": f.quantity,
        "executed_at": f.executed_at,
        "origin": f.origin,
    }


def position_row(p: Position, source: str) -> Row:
    return {
        "ts": p.ts,
        "source": source,
        "exchange_id": p.exchange_id,
        "market_id": p.market_id,
        "quantity": p.quantity,
        "avg_cost": p.avg_cost,
        "cost_basis": p.cost_basis,
        "current_price": p.current_price,
        "unrealized_pnl": p.unrealized_pnl,
    }


def leaderboard_row(entry: Mapping[str, Any], ts: datetime, period: str) -> Row:
    def g(camel: str, snake: str) -> Any:
        return entry.get(camel, entry.get(snake))

    return {
        "ts": ts,
        "period": period,
        "rank": int(entry["rank"]),
        "profile_id": str(g("profileId", "profile_id")),
        "username": entry.get("username"),
        "pnl": entry.get("pnl"),
        "trades_count": g("tradesCount", "trades_count"),
        "volume": entry.get("volume"),
        "win_rate": g("winRate", "win_rate"),
        "roi": entry.get("roi"),
    }


def api_call_row(row: Mapping[str, Any]) -> Row:
    """Normalize + redact an API call log row. Unknown keys are ignored."""
    clean = redact_value(dict(row))
    out = {c: clean.get(c) for c in TABLES["api_calls"]}
    out["ts"] = out["ts"] or utcnow()
    out["service"] = out["service"] or "sig"
    out["method"] = out["method"] or "GET"
    out["path"] = out["path"] or ""
    key = out["idempotency_key"]
    if isinstance(key, str):
        try:
            out["idempotency_key"] = uuid.UUID(key)
        except ValueError:
            out["idempotency_key"] = None
    return out


def event_row(e: Event) -> Row:
    return {"ts": e.ts, "kind": e.kind, "payload": e.model_dump(mode="json")}


def kill_row(e: KillEvent, detail: Mapping[str, Any] | None = None) -> Row:
    return {
        "ts": e.ts,
        "active": e.active,
        "reason": e.reason,
        "actor": e.actor,
        "detail": dict(detail) if detail else None,
    }


def _order_from_row(row: Mapping[str, Any]) -> OrderRecord:
    data = {k: row[k] for k in TABLES["orders"] if k in row}
    for k in ("idempotency_key", "intent_id"):
        if isinstance(data.get(k), str):
            data[k] = uuid.UUID(data[k])
    data = {k: v for k, v in data.items() if v is not None or k in ("order_id",)}
    return OrderRecord.model_validate(data)


# --------------------------------------------------------------------------------------
# Shared API
# --------------------------------------------------------------------------------------


class _StorageBase:
    """Typed API in terms of three primitives implemented by subclasses."""

    def _buffer(self, table: str, row: Row) -> None:
        raise NotImplementedError

    async def _write_now(self, table: str, row: Row) -> None:
        raise NotImplementedError

    async def get_order(self, idempotency_key: str) -> OrderRecord | None:
        raise NotImplementedError

    async def list_orders(self, statuses: Sequence[OrderStatus] | None = None) -> list[OrderRecord]:
        raise NotImplementedError

    async def close_stale_orders(
        self,
        *,
        keep: Iterable[uuid.UUID | str],
        created_before: datetime,
        reason: str,
        now: datetime | None = None,
    ) -> int:
        """Mark every non-terminal order row (pending/sent/resting/unknown) created before
        ``created_before`` whose idempotency key is NOT in ``keep`` as closed: CANCELLED,
        or PARTIAL if it traded. ``terminal_reason_code`` = ``reason`` (unless SIG already
        gave one). Returns the number of rows closed.

        Used by reconciliation (``keep`` = the orders the live process still tracks) and
        at startup (after the startup cancel-all every older row is dead). Rows closed this
        way are never re-opened by a late non-terminal write (terminal guard)."""
        raise NotImplementedError

    async def load_inflight_orders(
        self, *, created_after: datetime, created_before: datetime,
    ) -> list[dict[str, Any]]:
        """Non-paper order rows still pending/sent/unknown, created in
        [``created_after``, ``created_before``): the previous process's in-flight orders
        (startup inheritance). Each dict: idempotency_key, key_name, exchange_id, status,
        order_id, side, action, price, quantity, created_at, strategy and expiration (the
        intent's; None if unknown)."""
        raise NotImplementedError

    # ---- durable (awaited) -----------------------------------------------------------

    async def persist_intent_now(self, intent: OrderIntent) -> None:
        await self._write_now("order_intents", intent_row(intent))

    async def persist_decision_now(self, decision: RiskDecision) -> None:
        await self._write_now("risk_decisions", decision_row(decision))

    async def persist_order_now(self, record: OrderRecord) -> None:
        await self._write_now("orders", order_row(record))

    async def record_intent(self, intent: OrderIntent) -> None:
        await self.persist_intent_now(intent)

    async def record_decision(self, decision: RiskDecision) -> None:
        await self.persist_decision_now(decision)

    async def upsert_order(self, record: OrderRecord) -> None:
        await self.persist_order_now(record)

    # ---- buffered ---------------------------------------------------------------------

    async def record_event(self, event: Event) -> None:
        if isinstance(event, BookUpdate):
            await self.record_book(event.book)
        elif isinstance(event, TradeEvent):
            await self.record_trade(event.trade)
        elif isinstance(event, ExternalQuoteEvent):
            await self.record_external_quote(event.quote)
        elif isinstance(event, FairValueEvent):
            await self.record_fair_value(event.fair_value)
        else:
            if isinstance(event, FillEvent):
                await self.record_fill(event.fill)
            elif isinstance(event, KillEvent):
                await self.record_kill(event)
            elif isinstance(event, DecisionEvent):
                self._buffer("risk_decisions", decision_row(event.decision))
            elif isinstance(event, IntentEvent):
                self._buffer("order_intents", intent_row(event.intent))
            self._buffer("events", event_row(event))

    async def record_api_call(self, row: dict[str, Any]) -> None:
        self._buffer("api_calls", api_call_row(row))

    async def record_book(self, book: OrderBook) -> None:
        self._buffer("book_snapshots", book_row(book))

    async def record_trade(self, trade: Trade) -> None:
        self.record_trade_if_new(trade)

    # One trade can reach us twice: over Realtime (``executedAt`` in microseconds) and
    # from ``GET /exchanges/{id}/trades`` (``createdAt`` in milliseconds), with the SAME
    # id. The table's unique index includes ``ts``, so it does not catch that pair;
    # this bounded memory of ``exchange:trade_id`` does (verified live 2026-10-02: trade
    # 5574081 on exchange 1043 is 07:35:36.376903 on the feed and 07:35:36.376 on REST).
    TRADE_DEDUPE_MAX = 150_000

    def _trade_ids(self) -> OrderedDict[str, None]:
        ids: OrderedDict[str, None] | None = getattr(self, "_seen_trade_ids", None)
        if ids is None:
            ids = OrderedDict()
            self._seen_trade_ids = ids
        return ids

    def note_trade_ids(self, pairs: Iterable[tuple[str, str]]) -> int:
        """Remember ``(exchange_id, trade_id)`` pairs already stored (primed from the
        table before REST trade polling starts). Returns how many were new."""
        ids = self._trade_ids()
        n = 0
        for ex, tid in pairs:
            key = f"{ex}:{tid}"
            if key not in ids:
                ids[key] = None
                n += 1
        while len(ids) > self.TRADE_DEDUPE_MAX:
            ids.popitem(last=False)
        return n

    def record_trade_if_new(self, trade: Trade) -> bool:
        """Buffer a trade unless its ``(exchange_id, trade_id)`` was already recorded by
        this process (or primed). Trades without an id are always written."""
        if trade.trade_id is not None and not self.note_trade_ids(
                [(trade.exchange_id, trade.trade_id)]):
            return False
        self._buffer("trades", trade_row(trade))
        return True

    async def record_external_quote(self, quote: ExternalQuote) -> None:
        self._buffer("external_quotes", external_quote_row(quote))

    async def record_fair_value(self, fv: FairValue) -> None:
        self._buffer("fair_values", fair_value_row(fv))

    async def record_fill(self, fill: Fill) -> None:
        self._buffer("fills", fill_row(fill))

    async def record_positions(self, positions: Sequence[Position], source: str = "rest") -> None:
        for p in positions:
            self._buffer("positions_snapshots", position_row(p, source))

    async def record_leaderboard(
        self,
        entries: Sequence[Mapping[str, Any]],
        *,
        ts: datetime | None = None,
        period: str = "all",
    ) -> None:
        ts = ts or utcnow()
        for e in entries:
            self._buffer("leaderboard_snapshots", leaderboard_row(e, ts, period))

    async def record_kill(self, event: KillEvent, detail: Mapping[str, Any] | None = None) -> None:
        self._buffer("kill_switch_log", kill_row(event, detail))

    async def record_reconciliation(
        self,
        *,
        trigger: str,
        ok: bool,
        positions_checked: int | None = None,
        orders_checked: int | None = None,
        max_drift_frac: float | None = None,
        drift: Mapping[str, Any] | Sequence[Any] | None = None,
        detail: str = "",
        ts: datetime | None = None,
    ) -> None:
        self._buffer(
            "reconciliation_runs",
            {
                "ts": ts or utcnow(),
                "trigger": trigger,
                "ok": ok,
                "positions_checked": positions_checked,
                "orders_checked": orders_checked,
                "max_drift_frac": max_drift_frac,
                "drift": None
                if drift is None
                else redact_value(json.loads(json.dumps(drift, default=str))),
                "detail": detail,
            },
        )

    async def record_probe_result(
        self,
        probe_id: str,
        *,
        ok: bool,
        summary: str,
        detail: Mapping[str, Any] | None = None,
        ts: datetime | None = None,
    ) -> None:
        self._buffer(
            "probe_results",
            {
                "ts": ts or utcnow(),
                "probe_id": probe_id,
                "ok": ok,
                "summary": summary,
                "detail": None if detail is None else json.loads(json.dumps(detail, default=str)),
            },
        )

    async def record_sniper_candidate(
        self,
        *,
        run_id: str,
        exchange_id: str,
        side: str,
        market_id: str | None = None,
        action: str = "buy",
        price: float | None = None,
        fair_value: float | None = None,
        edge: float | None = None,
        size: int | None = None,
        confidence: float | None = None,
        selected: bool = False,
        reason: str = "",
        detail: Mapping[str, Any] | None = None,
        ts: datetime | None = None,
    ) -> None:
        self._buffer(
            "sniper_candidates",
            {
                "ts": ts or utcnow(),
                "run_id": run_id,
                "exchange_id": exchange_id,
                "market_id": market_id,
                "side": side,
                "action": action,
                "price": price,
                "fair_value": fair_value,
                "edge": edge,
                "size": size,
                "confidence": confidence,
                "selected": selected,
                "reason": reason,
                "detail": None if detail is None else json.loads(json.dumps(detail, default=str)),
            },
        )

    # ---- lifecycle (no-ops by default) -------------------------------------------------

    async def start(self) -> None:
        return None

    async def flush(self) -> None:
        return None

    async def close(self) -> None:
        return None


# --------------------------------------------------------------------------------------
# In-memory implementation
# --------------------------------------------------------------------------------------


class MemoryStorage(_StorageBase):
    """Same API, kept in lists. For unit tests and paper runs without Docker.

    ``fail_durable = True`` makes awaited writes raise ``StorageUnavailable`` (to test the
    executor's refuse-to-send path)."""

    def __init__(self) -> None:
        self.tables: dict[str, list[Row]] = {t: [] for t in TABLES}
        self.orders: dict[str, OrderRecord] = {}
        self._fill_keys: set[str] = set()
        self._trade_keys: set[tuple[Any, ...]] = set()
        self._intent_ids: set[uuid.UUID] = set()
        self._order_created: dict[str, datetime] = {}  # first write (== DB created_at)
        self.fail_durable = False

    def _buffer(self, table: str, row: Row) -> None:
        if table == "fills":
            if row["dedupe_key"] in self._fill_keys:
                return
            self._fill_keys.add(row["dedupe_key"])
        if table == "trades" and row["trade_id"] is not None:
            key = (row["exchange_id"], row["trade_id"], row["ts"])
            if key in self._trade_keys:
                return
            self._trade_keys.add(key)
        self.tables[table].append(row)

    async def _write_now(self, table: str, row: Row) -> None:
        if self.fail_durable:
            raise StorageUnavailable(f"memory storage set to fail ({table})")
        if table == "orders":
            rec = _order_from_row(row)
            prev = self.orders.get(str(rec.idempotency_key))
            if (
                prev is not None
                and prev.status in TERMINAL_ORDER_STATUSES
                and rec.status not in TERMINAL_ORDER_STATUSES
            ):
                log.warning(
                    "storage.order_regression_ignored",
                    idempotency_key=str(rec.idempotency_key),
                    held=prev.status.value,
                    incoming=rec.status.value,
                )
                return
            self.orders[str(rec.idempotency_key)] = rec
            self._order_created.setdefault(str(rec.idempotency_key), rec.updated_at)
            self.tables["orders"] = [
                r for r in self.tables["orders"] if r["idempotency_key"] != row["idempotency_key"]
            ] + [row]
            return
        if table == "order_intents":
            if row["intent_id"] in self._intent_ids:
                return
            self._intent_ids.add(row["intent_id"])
        self.tables[table].append(row)

    async def get_order(self, idempotency_key: str) -> OrderRecord | None:
        return self.orders.get(str(idempotency_key))

    async def list_orders(self, statuses: Sequence[OrderStatus] | None = None) -> list[OrderRecord]:
        recs = list(self.orders.values())
        return [r for r in recs if statuses is None or r.status in statuses]

    async def close_stale_orders(
        self,
        *,
        keep: Iterable[uuid.UUID | str],
        created_before: datetime,
        reason: str,
        now: datetime | None = None,
    ) -> int:
        if self.fail_durable:
            raise StorageUnavailable("memory storage set to fail (orders)")
        keep_s = {str(k) for k in keep}
        ts = now or utcnow()
        n = 0
        for key, rec in list(self.orders.items()):
            if rec.status not in LIVE_ORDER_STATUSES or key in keep_s:
                continue
            created = self._order_created.get(key, rec.updated_at)
            if created >= created_before:
                continue
            status = OrderStatus.PARTIAL if rec.quantity_traded > 0 else OrderStatus.CANCELLED
            new = rec.model_copy(update={
                "status": status, "remaining_quantity": 0.0, "updated_at": ts,
                "terminal_reason_code": rec.terminal_reason_code or reason})
            self.orders[key] = new
            self.tables["orders"] = [
                r for r in self.tables["orders"] if str(r["idempotency_key"]) != key
            ] + [order_row(new)]
            n += 1
        return n

    async def load_inflight_orders(
        self, *, created_after: datetime, created_before: datetime,
    ) -> list[dict[str, Any]]:
        if self.fail_durable:
            raise StorageUnavailable("memory storage set to fail (orders)")
        paper = {str(r["idempotency_key"]) for r in self.tables["risk_decisions"]
                 if r.get("mode") == ExecMode.PAPER.value and r.get("idempotency_key")}
        strategy = {r["intent_id"]: r.get("strategy") for r in self.tables["order_intents"]}
        expiration = {r["intent_id"]: r.get("expiration")
                      for r in self.tables["order_intents"]}
        out: list[dict[str, Any]] = []
        for key, rec in self.orders.items():
            created = self._order_created.get(key, rec.updated_at)
            if rec.status not in INFLIGHT_ORDER_STATUSES or key in paper \
                    or not created_after <= created < created_before:
                continue
            out.append({
                "idempotency_key": rec.idempotency_key, "key_name": rec.key_name.value,
                "exchange_id": rec.exchange_id, "status": rec.status.value,
                "order_id": rec.order_id,
                "side": rec.side.value if rec.side else None,
                "action": rec.action.value if rec.action else None,
                "price": rec.price, "quantity": rec.quantity, "created_at": created,
                "strategy": strategy.get(rec.intent_id),
                "expiration": expiration.get(rec.intent_id),
            })
        return sorted(out, key=lambda r: r["created_at"])

    def stats(self) -> dict[str, Any]:
        return {"rows": {t: len(rows) for t, rows in self.tables.items() if rows}}


# --------------------------------------------------------------------------------------
# Postgres implementation
# --------------------------------------------------------------------------------------


def _json_dumps(v: Any) -> str:
    return json.dumps(v, default=str)


async def _init_conn(conn: Any) -> None:
    for typ in ("jsonb", "json"):
        await conn.set_type_codec(typ, encoder=_json_dumps, decoder=json.loads, schema="pg_catalog")


def _is_connection_error(exc: BaseException) -> bool:
    ex = asyncpg.exceptions
    conn_types: tuple[type[BaseException], ...] = (
        OSError,
        TimeoutError,
        ex.ConnectionDoesNotExistError,
        ex.InterfaceError,
        ex.PostgresConnectionError,
        ex.CannotConnectNowError,
        ex.TooManyConnectionsError,
        ex.AdminShutdownError,
    )
    return isinstance(exc, conn_types)


class Storage(_StorageBase):
    """asyncpg-backed storage with a buffered background writer. See module docstring.

    Usage::

        storage = Storage(settings.database_url)
        await storage.start()          # never raises if the DB is down; keeps retrying
        ...
        await storage.close()          # final flush (bounded by ``close_timeout``)
    """

    def __init__(
        self,
        dsn: str,
        *,
        flush_interval: float = 0.25,
        batch_size: int = 500,
        max_buffer_rows: int = 200_000,
        critical_buffer_rows: int = 2_000_000,
        durable_timeout: float = 3.0,
        close_timeout: float = 5.0,
        apply_schema_on_start: bool = True,
        schema_path: Path = SCHEMA_PATH,
        server_settings: Mapping[str, str] | None = None,
    ) -> None:
        self.dsn = dsn
        self.server_settings = dict(server_settings or {})
        self.flush_interval = flush_interval
        self.batch_size = batch_size
        self.max_buffer_rows = max_buffer_rows
        self.critical_buffer_rows = critical_buffer_rows
        self.durable_timeout = durable_timeout
        self.close_timeout = close_timeout
        self.apply_schema_on_start = apply_schema_on_start
        self.schema_path = schema_path
        self._pool: Any = None
        self._buf: dict[str, deque[Row]] = {t: deque() for t in TABLES}
        self._bulk_rows = 0
        self._critical_rows = 0
        self.dropped: dict[str, int] = {}
        self.written: dict[str, int] = {}
        self.last_error: str | None = None
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._closing = False
        self._backoff = 0.0
        self._connect_lock = asyncio.Lock()
        self._schema_applied = False

    # ---- lifecycle --------------------------------------------------------------------

    async def start(self) -> None:
        await self._ensure_pool()
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="storage-writer")

    async def close(self) -> None:
        self._closing = True
        self._wake.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, self.close_timeout)
            except TimeoutError:
                self._task.cancel()
            self._task = None
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
        pending = self.pending()
        if pending:
            log.error("storage.close_with_unflushed_rows", pending=pending)

    async def apply_schema(self) -> None:
        sql = self.schema_path.read_text()
        async with self._pool.acquire() as conn:
            await conn.execute(sql)
        self._schema_applied = True

    async def _ensure_pool(self) -> bool:
        if self._pool is not None:
            return True
        async with self._connect_lock:
            if self._pool is not None:
                return True
            try:
                self._pool = await asyncpg.create_pool(
                    self.dsn,
                    min_size=1,
                    max_size=16,  # concurrent pre-send persists (reviewer 10-01; was 4)
                    init=_init_conn,
                    timeout=2.0,
                    command_timeout=10.0,
                    server_settings=self.server_settings or None,
                )
            except Exception as exc:
                self._note_error("connect", exc)
                return False
            try:
                if self.apply_schema_on_start and not self._schema_applied:
                    await self.apply_schema()
            except Exception as exc:
                self._note_error("apply_schema", exc)
            log.info("storage.connected")
            return True

    def _note_error(self, where: str, exc: BaseException) -> None:
        msg = f"{where}: {type(exc).__name__}: {exc}"
        if msg != self.last_error:
            log.warning("storage.error", where=where, error=str(redact_value(msg)))
        self.last_error = msg

    # ---- buffering --------------------------------------------------------------------

    def _buffer(self, table: str, row: Row) -> None:
        critical = table in CRITICAL_TABLES
        if critical:
            if self._critical_rows >= self.critical_buffer_rows:
                self._drop(table)
                return
            self._critical_rows += 1
        else:
            if self._bulk_rows >= self.max_buffer_rows:
                self._drop(table)
                return
            self._bulk_rows += 1
        self._buf[table].append(row)
        if len(self._buf[table]) >= self.batch_size:
            self._wake.set()

    def _drop(self, table: str) -> None:
        n = self.dropped.get(table, 0) + 1
        self.dropped[table] = n
        if n == 1 or n % 1000 == 0:
            log.error(
                "storage.buffer_full_dropping", table=table, dropped=n, last_error=self.last_error
            )

    def pending(self) -> dict[str, int]:
        return {t: len(q) for t, q in self._buf.items() if q}

    def stats(self) -> dict[str, Any]:
        return {
            "connected": self._pool is not None,
            "pending": self.pending(),
            "dropped": dict(self.dropped),
            "written": dict(self.written),
            "last_error": self.last_error,
        }

    # ---- writer loop ------------------------------------------------------------------

    async def _run(self) -> None:
        while True:
            try:
                await asyncio.wait_for(self._wake.wait(), self.flush_interval)
            except TimeoutError:
                pass
            self._wake.clear()
            if self._backoff:
                await asyncio.sleep(self._backoff)
            try:
                await self._flush_all()
            except Exception as exc:  # never let the writer task die silently
                self._note_error("flush:unexpected", exc)
                log.exception("storage.writer_error")
                self._backoff = min(5.0, max(0.5, self._backoff * 2))
            if self._closing:
                return

    async def flush(self) -> None:
        """Flush everything now (best effort; leaves rows buffered if the DB is down)."""
        await self._flush_all()

    async def _flush_all(self) -> None:
        if not any(self._buf.values()):
            return
        if not await self._ensure_pool():
            self._backoff = min(5.0, max(0.5, self._backoff * 2))
            return
        for table, q in self._buf.items():
            while q:
                n = min(len(q), self.batch_size)
                rows = [q.popleft() for _ in range(n)]
                ok = await self._write_batch(table, rows)
                if not ok:
                    q.extendleft(reversed(rows))  # keep order; retry next tick
                    return
                self._account(table, n)
        self._backoff = 0.0

    def _account(self, table: str, n: int) -> None:
        if table in CRITICAL_TABLES:
            self._critical_rows -= n
        else:
            self._bulk_rows -= n
        self.written[table] = self.written.get(table, 0) + n

    async def _write_batch(self, table: str, rows: list[Row]) -> bool:
        cols = TABLES[table]
        args = [tuple(r.get(c) for c in cols) for r in rows]
        sql = insert_sql(table)
        pool = self._pool
        if pool is None:  # reset concurrently (e.g. by a failed durable write): retry later
            return False
        try:
            async with pool.acquire() as conn, conn.transaction():
                await conn.executemany(sql, args)
            return True
        except Exception as exc:
            if _is_connection_error(exc):
                self._note_error(f"flush:{table}", exc)
                self._backoff = min(5.0, max(0.5, self._backoff * 2))
                await self._reset_pool()
                return False
            # Data problem: write row-by-row, dropping only the bad rows.
            self._note_error(f"flush:{table}:data", exc)
        good = 0
        for row_args in args:
            if self._pool is None:
                return False  # connection lost mid-way: keep the rows buffered
            try:
                async with self._pool.acquire() as conn:
                    await conn.execute(sql, *row_args)
                good += 1
            except Exception as exc:
                if _is_connection_error(exc):
                    self._note_error(f"flush:{table}", exc)
                    await self._reset_pool()
                    return False
                self._drop(table)
                log.error("storage.bad_row_dropped", table=table, error=str(exc)[:300])
        return True

    async def _reset_pool(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            try:
                pool.terminate()
            except Exception:
                pass

    # ---- durable writes ----------------------------------------------------------------

    async def _write_now(self, table: str, row: Row) -> None:
        if not await self._ensure_pool():
            raise StorageUnavailable(f"database unavailable: {self.last_error}")
        cols = TABLES[table]
        pool = self._pool
        if pool is None:
            raise StorageUnavailable(f"database unavailable: {self.last_error}")
        try:
            async with pool.acquire(timeout=self.durable_timeout) as conn:
                status = await conn.execute(
                    insert_sql(table), *(row.get(c) for c in cols), timeout=self.durable_timeout
                )
        except Exception as exc:
            self._note_error(f"durable:{table}", exc)
            if _is_connection_error(exc):
                await self._reset_pool()
            raise StorageUnavailable(f"durable write to {table} failed: {exc}") from exc
        if table == "orders" and isinstance(status, str) and status.endswith(" 0"):
            log.warning(
                "storage.order_regression_ignored",
                idempotency_key=str(row.get("idempotency_key")),
                incoming=row.get("status"),
            )
        self.written[table] = self.written.get(table, 0) + 1

    # ---- reads ------------------------------------------------------------------------

    async def get_order(self, idempotency_key: str) -> OrderRecord | None:
        if not await self._ensure_pool():
            raise StorageUnavailable(f"database unavailable: {self.last_error}")
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM orders WHERE idempotency_key = $1", uuid.UUID(str(idempotency_key))
            )
        return None if row is None else _order_from_row(dict(row))

    async def list_orders(self, statuses: Sequence[OrderStatus] | None = None) -> list[OrderRecord]:
        if not await self._ensure_pool():
            raise StorageUnavailable(f"database unavailable: {self.last_error}")
        async with self._pool.acquire() as conn:
            if statuses is None:
                rows = await conn.fetch("SELECT * FROM orders ORDER BY updated_at")
            else:
                rows = await conn.fetch(
                    "SELECT * FROM orders WHERE status = ANY($1::text[]) ORDER BY updated_at",
                    [s.value for s in statuses],
                )
        return [_order_from_row(dict(r)) for r in rows]

    async def close_stale_orders(
        self,
        *,
        keep: Iterable[uuid.UUID | str],
        created_before: datetime,
        reason: str,
        now: datetime | None = None,
    ) -> int:
        if not await self._ensure_pool():
            raise StorageUnavailable(f"database unavailable: {self.last_error}")
        pool = self._pool
        if pool is None:
            raise StorageUnavailable(f"database unavailable: {self.last_error}")
        keep_ids = [uuid.UUID(str(k)) for k in keep]
        try:
            async with pool.acquire(timeout=self.durable_timeout) as conn:
                status = await conn.execute(
                    CLOSE_STALE_ORDERS_SQL,
                    [s.value for s in LIVE_ORDER_STATUSES],
                    created_before,
                    reason,
                    now or utcnow(),
                    keep_ids,
                    timeout=max(self.durable_timeout, 10.0),
                )
        except Exception as exc:
            self._note_error("close_stale_orders", exc)
            if _is_connection_error(exc):
                await self._reset_pool()
            raise StorageUnavailable(f"closing stale orders failed: {exc}") from exc
        try:
            return int(str(status).rsplit(" ", 1)[-1])
        except ValueError:
            return 0

    async def load_inflight_orders(
        self, *, created_after: datetime, created_before: datetime,
    ) -> list[dict[str, Any]]:
        if not await self._ensure_pool():
            raise StorageUnavailable(f"database unavailable: {self.last_error}")
        pool = self._pool
        if pool is None:
            raise StorageUnavailable(f"database unavailable: {self.last_error}")
        try:
            async with pool.acquire(timeout=self.durable_timeout) as conn:
                rows = await conn.fetch(
                    INFLIGHT_ORDERS_SQL, [st.value for st in INFLIGHT_ORDER_STATUSES],
                    created_after, created_before, timeout=max(self.durable_timeout, 10.0))
        except Exception as exc:
            self._note_error("load_inflight_orders", exc)
            if _is_connection_error(exc):
                await self._reset_pool()
            raise StorageUnavailable(f"loading in-flight orders failed: {exc}") from exc
        return [dict(r) for r in rows]

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        """Ad-hoc read helper (dashboards, tests, attribution)."""
        if not await self._ensure_pool():
            raise StorageUnavailable(f"database unavailable: {self.last_error}")
        async with self._pool.acquire() as conn:
            return [dict(r) for r in await conn.fetch(sql, *args)]
