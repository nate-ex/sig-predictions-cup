"""Protocols that let workstreams depend on each other without importing each other.

Implementations:
- FairValueProvider   -> sigcup.fairvalue.engine.FairValueEngine
- MappingProvider     -> sigcup.data.mapping.MappingTable
- BookProvider        -> sigcup.clients.sig_realtime.BookCache
- OrderGateway        -> sigcup.risk.gateway.RiskGatedExecutor  (the ONLY way bots trade)
- Storage             -> sigcup.data.storage.Storage (Postgres) / MemoryStorage (tests)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from sigcup.core.models import (
    Event,
    FairValue,
    MappingRow,
    MultiLegIntent,
    OrderBook,
    OrderIntent,
    OrderRecord,
    Party,
    RiskDecision,
)


@runtime_checkable
class FairValueProvider(Protocol):
    def get(self, exchange_id: str) -> FairValue | None: ...


@runtime_checkable
class MappingProvider(Protocol):
    def get(self, exchange_id: str) -> MappingRow | None: ...

    def is_verified(self, exchange_id: str) -> bool: ...

    def party(self, exchange_id: str) -> Party | None: ...

    def rows(self) -> Sequence[MappingRow]: ...


@runtime_checkable
class BookProvider(Protocol):
    def get(self, exchange_id: str) -> OrderBook | None: ...


@runtime_checkable
class OrderGateway(Protocol):
    """Risk check -> persist idempotency key -> send (or paper-log). Bots get only this."""

    async def submit(self, intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]: ...

    async def submit_batch(
        self, intents: Sequence[OrderIntent]
    ) -> list[tuple[RiskDecision, OrderRecord | None]]: ...

    async def submit_multi_leg(
        self, group: MultiLegIntent
    ) -> tuple[list[RiskDecision], list[OrderRecord]]: ...

    async def cancel_all(self, *, exchange_id: str | None = None,
                         market_id: str | None = None, reason: str) -> int: ...

    async def cancel_order(self, order_id: str, *, reason: str) -> bool:
        """Cancel one order. Risk-reducing: allowed even while killed/paused.
        Returns True if cancelled, False if it was already closed."""
        ...


@runtime_checkable
class Storage(Protocol):
    """Append-only event log + typed tables. Writers must never block trading:
    implementations buffer and flush in the background."""

    async def record_event(self, event: Event) -> None: ...

    async def record_api_call(self, row: dict[str, Any]) -> None: ...

    async def upsert_order(self, record: OrderRecord) -> None:
        """DURABLE: awaited until committed (alias of persist_order_now)."""
        ...

    async def persist_order_now(self, record: OrderRecord) -> None:
        """DURABLE write the executor awaits BEFORE sending an order. Raises if the
        database is unavailable; the executor must then refuse to send."""
        ...

    async def get_order(self, idempotency_key: str) -> OrderRecord | None: ...
