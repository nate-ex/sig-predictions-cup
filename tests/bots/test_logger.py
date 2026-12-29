from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from structlog.testing import capture_logs

from sigcup.bots.logger import QuoteLogger, truncate_book
from sigcup.core.bus import EventBus
from sigcup.core.models import (
    AlertEvent,
    AlertLevel,
    BookLevel,
    BookUpdate,
    BookVersion,
    Fill,
    FillEvent,
    OrderBook,
    Side,
    Trade,
    TradeEvent,
)
from sigcup.data.storage import MemoryStorage

T = datetime(2026, 10, 1, 16, 0, tzinfo=UTC)


def book(n: int = 8) -> OrderBook:
    return OrderBook(
        exchange_id="11", market_id="1",
        bids=[BookLevel(price=round(0.50 - i * 0.005, 3), quantity=10 + i) for i in range(n)],
        asks=[BookLevel(price=round(0.52 + i * 0.005, 3), quantity=20 + i) for i in range(n)],
        as_of=BookVersion(sequence=42, at=T), origin="realtime", received_at=T,
    )


def test_truncate_book() -> None:
    b = truncate_book(book(8))
    assert len(b.bids) == 5 and len(b.asks) == 5 and b.best_bid == 0.5
    small = book(3)
    assert truncate_book(small) is small


class Mono:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


async def test_fan_out_to_storage_and_rates() -> None:
    bus = EventBus()
    store = MemoryStorage()
    mono = Mono()
    ql = QuoteLogger(bus, store, monotonic=mono, stats_interval_s=3600)
    task = asyncio.create_task(ql.run())
    await bus.publish(BookUpdate(book=book()))
    await bus.publish(BookUpdate(book=book()))
    await bus.publish(TradeEvent(trade=Trade(trade_id="t1", sequence=1, exchange_id="11",
                                             market_id="1", price=0.51, quantity=5,
                                             executed_at=T)))
    await bus.publish(FillEvent(fill=Fill(fill_id="f1", order_id="o1", exchange_id="11",
                                          market_id="1", side=Side.YES, price=0.51,
                                          quantity=5, executed_at=T)))
    await bus.publish(AlertEvent(level=AlertLevel.INFO, title="ignored"))
    await asyncio.sleep(0.01)
    task.cancel()
    rows = store.tables["book_snapshots"]
    assert len(rows) == 2
    r = rows[0]
    assert len(r["bids"]) == 5 and len(r["asks"]) == 5
    assert r["best_bid"] == 0.5 and r["best_ask"] == 0.52
    assert r["as_of_sequence"] == 42 and r["origin"] == "realtime"
    assert len(store.tables["trades"]) == 1 and len(store.tables["fills"]) == 1
    mono.t = 2.0
    rates = ql.rates()
    assert rates["book_per_s"] == 1.0 and rates["trade_per_s"] == 0.5
    assert rates["totals"] == {"book": 2, "trade": 1, "fill": 1}
    assert ql.rates()["totals"]["book"] == 2  # totals persist, window resets


class BrokenSink:
    async def record_book(self, book: OrderBook) -> None:
        raise RuntimeError("db down")

    async def record_trade(self, trade: Trade) -> None:
        raise RuntimeError("db down")

    async def record_fill(self, fill: Fill) -> None:
        raise RuntimeError("db down")


async def test_storage_errors_do_not_kill_logger() -> None:
    bus = EventBus()
    ql = QuoteLogger(bus, BrokenSink())
    with capture_logs() as logs:
        for _ in range(3):
            await ql.handle(BookUpdate(book=book()))
    assert ql.errors["book"] == 3 and ql.counts["book"] == 0
    assert sum(1 for e in logs if e["event"] == "quote_logger.store_failed") == 1
