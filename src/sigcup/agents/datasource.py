"""Read-only access to the live app's Postgres for the agents.

Safety:
- Every session is opened with ``default_transaction_read_only = on`` and a statement
  timeout, so a bug here can never write to (or stall) the trading app's database.
- Only SELECTs, all bounded by a time window and a LIMIT.
- No SIG API calls anywhere in the agents package: SIG-derived data comes from the tables
  the trading app already records.

``AgentDataSource`` is the seam tests replace with an in-memory fake.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Protocol

Row = dict[str, Any]

_JSON_COLS = {"bids", "asks", "sources", "payload", "detail"}


class AgentDataSource(Protocol):
    async def latest_books(self, since: datetime) -> list[Row]: ...
    async def latest_fair_values(self, since: datetime) -> list[Row]: ...
    async def latest_positions(self, since: datetime) -> list[Row]: ...
    async def fills(self, since: datetime) -> list[Row]: ...
    async def orders(self, since: datetime) -> list[Row]: ...
    async def risk_decisions(self, since: datetime) -> list[Row]: ...
    async def book_series(self, since: datetime, until: datetime,
                          exchange_ids: Sequence[str] | None = None) -> list[Row]: ...
    async def external_series(self, since: datetime, until: datetime) -> list[Row]: ...
    async def external_at(self, at: datetime) -> list[Row]: ...
    async def fair_values_at(self, at: datetime) -> list[Row]: ...
    async def leaderboard(self, since: datetime) -> list[Row]: ...
    async def events(self, since: datetime, kinds: Sequence[str] | None = None) -> list[Row]: ...
    async def table_counts(self, since: datetime) -> dict[str, int]: ...


def _norm(rec: Any) -> Row:
    out: Row = dict(rec)
    for k in _JSON_COLS & out.keys():
        v = out[k]
        if isinstance(v, str):
            try:
                out[k] = json.loads(v)
            except ValueError:
                pass
    return out


class PgDataSource:
    """asyncpg pool, read-only sessions."""

    def __init__(self, dsn: str, statement_timeout_ms: int = 15_000) -> None:
        self._dsn = dsn
        self._timeout_ms = statement_timeout_ms
        self._pool: Any = None

    def __repr__(self) -> str:
        return "PgDataSource(read_only=True)"

    async def connect(self) -> None:
        import asyncpg

        if self._pool is None:
            self._pool = await asyncpg.create_pool(
                self._dsn, min_size=1, max_size=2, command_timeout=self._timeout_ms / 1000 + 5,
                server_settings={
                    "default_transaction_read_only": "on",
                    "statement_timeout": str(self._timeout_ms),
                    "application_name": "sigcup-agents",
                },
            )

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def _fetch(self, sql: str, *args: Any) -> list[Row]:
        await self.connect()
        async with self._pool.acquire() as conn:
            recs = await conn.fetch(sql, *args)
        return [_norm(r) for r in recs]

    async def latest_books(self, since: datetime) -> list[Row]:
        return await self._fetch(
            """SELECT DISTINCT ON (exchange_id) ts, exchange_id, market_id, bids, asks,
                      best_bid, best_ask, mid, spread, bid_depth5, ask_depth5, origin
               FROM book_snapshots WHERE ts >= $1
               ORDER BY exchange_id, ts DESC""", since)

    async def latest_fair_values(self, since: datetime) -> list[Row]:
        return await self._fetch(
            """SELECT DISTINCT ON (exchange_id) ts, exchange_id, p, confidence, input_ts,
                      source_disagreement, sources
               FROM fair_values WHERE ts >= $1
               ORDER BY exchange_id, ts DESC""", since)

    async def fair_values_at(self, at: datetime) -> list[Row]:
        return await self._fetch(
            """SELECT DISTINCT ON (exchange_id) ts, exchange_id, p, confidence
               FROM fair_values WHERE ts <= $1 AND ts >= $1 - interval '30 minutes'
               ORDER BY exchange_id, ts DESC""", at)

    async def latest_positions(self, since: datetime) -> list[Row]:
        # Prefer SIG's own view (rest/reconcile) over the local book when both exist.
        return await self._fetch(
            """SELECT DISTINCT ON (exchange_id) ts, source, exchange_id, market_id, quantity,
                      avg_cost, cost_basis, current_price, unrealized_pnl
               FROM positions_snapshots WHERE ts >= $1
               ORDER BY exchange_id, (source = 'local'), ts DESC""", since)

    async def fills(self, since: datetime) -> list[Row]:
        return await self._fetch(
            """SELECT f.executed_at, f.order_id, f.exchange_id, f.market_id, f.side, f.price,
                      f.quantity, f.origin, o.action, o.key_name, oi.strategy, oi.bot,
                      oi.fair_value AS intent_fair_value, oi.min_edge, oi.price AS intent_price
               FROM fills f
               LEFT JOIN orders o ON o.order_id = f.order_id
               LEFT JOIN order_intents oi ON oi.intent_id = o.intent_id
               WHERE f.executed_at >= $1
               ORDER BY f.executed_at LIMIT 5000""", since)

    async def orders(self, since: datetime) -> list[Row]:
        return await self._fetch(
            """SELECT o.updated_at, o.sent_at, o.status, o.exchange_id, o.side, o.action,
                      o.price, o.quantity, o.quantity_traded, o.total_cost,
                      o.terminal_reason_code, o.error_code, o.key_name, oi.strategy, oi.bot,
                      oi.fair_value, oi.min_edge
               FROM orders o LEFT JOIN order_intents oi ON oi.intent_id = o.intent_id
               WHERE o.updated_at >= $1 ORDER BY o.updated_at LIMIT 5000""", since)

    async def risk_decisions(self, since: datetime) -> list[Row]:
        return await self._fetch(
            """SELECT d.decided_at, d.approved, d.reasons, d.detail, d.mode, oi.strategy,
                      oi.bot, oi.exchange_id
               FROM risk_decisions d LEFT JOIN order_intents oi ON oi.intent_id = d.intent_id
               WHERE d.decided_at >= $1 ORDER BY d.decided_at LIMIT 10000""", since)

    async def book_series(self, since: datetime, until: datetime,
                          exchange_ids: Sequence[str] | None = None) -> list[Row]:
        if exchange_ids is not None:
            return await self._fetch(
                """SELECT ts, exchange_id, best_bid, best_ask, mid, bid_depth5, ask_depth5,
                          origin
                   FROM book_snapshots WHERE ts >= $1 AND ts <= $2 AND exchange_id = ANY($3)
                   ORDER BY ts LIMIT 100000""", since, until, list(exchange_ids))
        return await self._fetch(
            """SELECT ts, exchange_id, best_bid, best_ask, mid, bid_depth5, ask_depth5, origin
               FROM book_snapshots WHERE ts >= $1 AND ts <= $2
               ORDER BY ts LIMIT 100000""", since, until)

    async def external_series(self, since: datetime, until: datetime) -> list[Row]:
        return await self._fetch(
            """SELECT ts, source, external_id, bid, ask, last
               FROM external_quotes WHERE ts >= $1 AND ts <= $2
               ORDER BY ts LIMIT 200000""", since, until)

    async def external_at(self, at: datetime) -> list[Row]:
        return await self._fetch(
            """SELECT DISTINCT ON (source, external_id) ts, source, external_id, bid, ask, last
               FROM external_quotes WHERE ts <= $1 AND ts >= $1 - interval '2 hours'
               ORDER BY source, external_id, ts DESC""", at)

    async def leaderboard(self, since: datetime) -> list[Row]:
        return await self._fetch(
            """SELECT ts, period, rank, profile_id, username, pnl, trades_count, volume,
                      win_rate, roi
               FROM leaderboard_snapshots WHERE ts >= $1 AND rank <= 200
               ORDER BY ts, rank LIMIT 100000""", since)

    async def events(self, since: datetime, kinds: Sequence[str] | None = None) -> list[Row]:
        if kinds:
            return await self._fetch(
                """SELECT ts, kind, payload FROM events WHERE ts >= $1 AND kind = ANY($2)
                   ORDER BY ts DESC LIMIT 500""", since, list(kinds))
        return await self._fetch(
            "SELECT ts, kind, payload FROM events WHERE ts >= $1 ORDER BY ts DESC LIMIT 500",
            since)

    async def table_counts(self, since: datetime) -> dict[str, int]:
        cols = {"book_snapshots": "ts", "fair_values": "ts", "external_quotes": "ts",
                "fills": "executed_at", "orders": "updated_at", "risk_decisions": "decided_at",
                "positions_snapshots": "ts", "leaderboard_snapshots": "ts", "trades": "ts"}
        out: dict[str, int] = {}
        for t, c in cols.items():
            rows = await self._fetch(f"SELECT count(*) AS n FROM {t} WHERE {c} >= $1", since)
            out[t] = int(rows[0]["n"]) if rows else 0
        return out
