"""Quote logger: persists every SIG book update, public trade and our fills.

This is the raw dataset for reverse-engineering SIG's market maker and for competitor
intelligence. It subscribes to the bus and hands each event to storage, which buffers
and flushes in the background, so this never blocks trading.

Storage writes (``sigcup.data.storage``):
- ``BookUpdate``  -> ``record_book(book)``   -> ``book_snapshots`` (top 5 levels per side,
  best bid/ask, mid, spread, asOf sequence/at, origin)
- ``TradeEvent``  -> ``record_trade(trade)`` -> ``trades``
- ``FillEvent``   -> ``record_fill(fill)``   -> ``fills`` (deduped by fill key)

The logger is the ONLY component that should write book/trade rows; other components
must not also pass BookUpdate/TradeEvent to ``Storage.record_event`` (double rows).

A counter line (events/sec by kind, errors, bus backlog) is logged every
``stats_interval_s``.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import Counter
from collections.abc import Callable
from typing import Any, Protocol

import structlog

from sigcup.core.bus import EventBus, Subscription
from sigcup.core.models import BookUpdate, Event, Fill, FillEvent, OrderBook, Trade, TradeEvent

log = structlog.get_logger(__name__)

BOOK_DEPTH = 5


class MarketDataSink(Protocol):
    """Implemented by ``sigcup.data.storage.Storage`` / ``MemoryStorage``."""

    async def record_book(self, book: OrderBook) -> None: ...

    async def record_trade(self, trade: Trade) -> None: ...

    async def record_fill(self, fill: Fill) -> None: ...


def truncate_book(book: OrderBook, depth: int = BOOK_DEPTH) -> OrderBook:
    """Keep only the top ``depth`` levels per side (storage also truncates; doing it here
    keeps the buffered rows small)."""
    if len(book.bids) <= depth and len(book.asks) <= depth:
        return book
    return book.model_copy(update={"bids": book.bids[:depth], "asks": book.asks[:depth]})


class QuoteLogger:
    def __init__(
        self,
        bus: EventBus,
        sink: MarketDataSink,
        *,
        depth: int = BOOK_DEPTH,
        stats_interval_s: float = 60.0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sink = sink
        self._depth = depth
        self._stats_interval = stats_interval_s
        self._mono = monotonic
        self._sub: Subscription = bus.subscribe(
            BookUpdate, TradeEvent, FillEvent, name="quote_logger"
        )
        self.counts: Counter[str] = Counter()
        self.errors: Counter[str] = Counter()
        self._window_counts: Counter[str] = Counter()
        self._window_start = monotonic()

    async def handle(self, event: Event) -> None:
        try:
            if isinstance(event, BookUpdate):
                await self._sink.record_book(truncate_book(event.book, self._depth))
            elif isinstance(event, TradeEvent):
                await self._sink.record_trade(event.trade)
            elif isinstance(event, FillEvent):
                await self._sink.record_fill(event.fill)
            else:
                return
        except Exception as exc:
            self.errors[event.kind] += 1
            # Log the first error and then every 100th, so a storage outage cannot
            # flood the console.
            if self.errors[event.kind] == 1 or self.errors[event.kind] % 100 == 0:
                log.exception("quote_logger.store_failed", kind=event.kind,
                              errors=self.errors[event.kind], error=type(exc).__name__)
            return
        self.counts[event.kind] += 1
        self._window_counts[event.kind] += 1

    def rates(self) -> dict[str, Any]:
        """Events/sec by kind since the last call; resets the window."""
        now = self._mono()
        elapsed = max(now - self._window_start, 1e-9)
        out: dict[str, Any] = {
            f"{k}_per_s": round(v / elapsed, 3) for k, v in sorted(self._window_counts.items())
        }
        out["window_s"] = round(elapsed, 1)
        out["totals"] = dict(self.counts)
        out["errors"] = dict(self.errors)
        out["backlog"] = self._sub.queue.qsize()
        self._window_counts.clear()
        self._window_start = now
        return out

    def stats(self) -> dict[str, Any]:
        """Non-resetting view for health/heartbeat."""
        return {"totals": dict(self.counts), "errors": dict(self.errors),
                "backlog": self._sub.queue.qsize()}

    async def _stats_loop(self) -> None:
        while True:
            await asyncio.sleep(self._stats_interval)
            log.info("quote_logger.rates", **self.rates())

    async def run(self) -> None:
        stats_task = asyncio.create_task(self._stats_loop())
        try:
            async for event in self._sub:
                await self.handle(event)
        finally:
            stats_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stats_task
            self._sub.close()
