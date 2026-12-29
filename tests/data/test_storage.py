"""Storage: MemoryStorage fully; Postgres tests run in an isolated schema and skip if the DB
is unreachable. Point them at a DB with SIGCUP_TEST_DATABASE_URL (default: the compose DB)."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import asyncpg
import pytest

from sigcup.core.models import (
    Action,
    AlertEvent,
    AlertLevel,
    BookLevel,
    BookUpdate,
    BookVersion,
    ExecMode,
    ExternalQuote,
    ExternalQuoteEvent,
    FairValue,
    FairValueEvent,
    Fill,
    FillEvent,
    KeyName,
    KillEvent,
    OrderBook,
    OrderIntent,
    OrderRecord,
    OrderStatus,
    Position,
    RejectReason,
    RiskDecision,
    Side,
    Source,
    Trade,
    TradeEvent,
)
from sigcup.data.storage import MemoryStorage, Storage, StorageUnavailable, api_call_row

NOW = datetime(2026, 10, 1, 16, 0, tzinfo=UTC)
# Default = the docker-compose DB (host port 5433, see infra/docker-compose.yml).
DSN = os.environ.get(
    "SIGCUP_TEST_DATABASE_URL", "postgresql://sigcup:sigcup@127.0.0.1:5433/sigcup"
)


def book() -> OrderBook:
    return OrderBook(
        exchange_id="1010",
        market_id="110",
        bids=[BookLevel(price=0.5 - i * 0.01, quantity=100) for i in range(7)],
        asks=[BookLevel(price=0.55 + i * 0.01, quantity=50) for i in range(7)],
        as_of=BookVersion(sequence=42, at=NOW),
        received_at=NOW,
    )


def intent() -> OrderIntent:
    return OrderIntent(
        bot=KeyName.SNIPER,
        strategy="sniper",
        exchange_id="1010",
        market_id="110",
        side=Side.YES,
        action=Action.BUY,
        quantity=10,
        price=0.55,
        fair_value=0.62,
    )


def record(it: OrderIntent, key: uuid.UUID, status: OrderStatus) -> OrderRecord:
    return OrderRecord(
        idempotency_key=key,
        intent_id=it.intent_id,
        key_name=KeyName.SNIPER,
        exchange_id="1010",
        status=status,
        attempts=1,
    )


def fill(fill_id: str | None = "77") -> Fill:
    return Fill(
        fill_id=fill_id,
        order_id="1001",
        exchange_id="1010",
        market_id="110",
        side=Side.YES,
        price=0.55,
        quantity=10,
        executed_at=NOW,
    )


def fair_value() -> FairValue:
    return FairValue(exchange_id="1010", p=0.62, confidence=0.8, input_ts=NOW, ts=NOW)


def ext_quote() -> ExternalQuote:
    return ExternalQuote(
        source=Source.KALSHI, external_id="SENATECO-26-D", bid=0.6, ask=0.63, last=0.61, ts=NOW
    )


def trade() -> Trade:
    return Trade(
        trade_id="5",
        sequence=5,
        exchange_id="1010",
        market_id="110",
        price=0.55,
        quantity=10,
        executed_at=NOW,
    )


# ---- MemoryStorage -------------------------------------------------------------------


async def test_memory_order_path_round_trip() -> None:
    s = MemoryStorage()
    it = intent()
    key = uuid.uuid4()
    await s.persist_intent_now(it)
    await s.persist_intent_now(it)  # idempotent
    await s.persist_decision_now(
        RiskDecision(intent_id=it.intent_id, approved=True, idempotency_key=key)
    )
    await s.persist_order_now(record(it, key, OrderStatus.PENDING))
    await s.upsert_order(record(it, key, OrderStatus.RESTING).model_copy(update={"order_id": "9"}))
    got = await s.get_order(str(key))
    assert got is not None and got.status is OrderStatus.RESTING and got.order_id == "9"
    assert len(s.tables["order_intents"]) == 1 and len(s.tables["orders"]) == 1
    assert [r.idempotency_key for r in await s.list_orders([OrderStatus.RESTING])] == [key]
    assert await s.list_orders([OrderStatus.UNKNOWN]) == []


async def test_memory_fail_durable() -> None:
    s = MemoryStorage()
    s.fail_durable = True
    it = intent()
    with pytest.raises(StorageUnavailable):
        await s.persist_order_now(record(it, uuid.uuid4(), OrderStatus.PENDING))


async def test_memory_event_routing_and_dedupe() -> None:
    s = MemoryStorage()
    await s.record_event(BookUpdate(book=book()))
    await s.record_event(TradeEvent(trade=trade()))
    await s.record_event(TradeEvent(trade=trade()))  # duplicate
    await s.record_event(ExternalQuoteEvent(quote=ext_quote()))
    await s.record_event(FairValueEvent(fair_value=fair_value()))
    await s.record_event(FillEvent(fill=fill()))
    await s.record_event(FillEvent(fill=fill()))  # duplicate
    await s.record_event(KillEvent(active=True, reason="test", actor="manual:cli"))
    await s.record_event(AlertEvent(level=AlertLevel.INFO, title="hi"))
    t = s.tables
    assert len(t["book_snapshots"]) == 1 and len(t["trades"]) == 1
    assert len(t["external_quotes"]) == 1 and len(t["fair_values"]) == 1
    assert len(t["fills"]) == 1 and len(t["kill_switch_log"]) == 1
    assert sorted(r["kind"] for r in t["events"]) == ["alert", "fill", "fill", "kill"]
    b = t["book_snapshots"][0]
    assert len(b["bids"]) == 5 and b["best_bid"] == 0.5 and b["as_of_sequence"] == 42
    assert b["bid_depth5"] == 500


async def test_memory_typed_helpers() -> None:
    s = MemoryStorage()
    await s.record_leaderboard(
        [
            {
                "rank": 1,
                "profileId": "p1",
                "username": "a",
                "pnl": 5.0,
                "tradesCount": 3,
                "volume": 10.0,
                "winRate": None,
                "roi": 50.0,
            }
        ],
        ts=NOW,
    )
    await s.record_positions(
        [Position(exchange_id="1010", market_id="110", quantity=-10, avg_cost=0.4, cost_basis=4.0)]
    )
    await s.record_reconciliation(
        trigger="scheduled", ok=True, positions_checked=1, drift={"1010": 0.0}
    )
    await s.record_probe_result("P1", ok=True, summary="reserves in full", detail={"x": NOW})
    await s.record_sniper_candidate(
        run_id="scan-1155",
        exchange_id="1010",
        side="yes",
        price=0.55,
        fair_value=0.62,
        edge=0.07,
        size=100,
    )
    rej = RiskDecision(
        intent_id=uuid.uuid4(), approved=False, reasons=[RejectReason.FV_STALE], detail="old"
    )
    await s.record_decision(rej)
    assert s.tables["leaderboard_snapshots"][0]["trades_count"] == 3
    assert s.tables["positions_snapshots"][0]["quantity"] == -10
    assert s.tables["probe_results"][0]["detail"] == {"x": str(NOW)}
    assert s.tables["risk_decisions"][0]["reasons"] == ["fv_stale"]
    assert s.stats()["rows"]["sniper_candidates"] == 1


def test_api_call_row_redacts_secrets() -> None:
    row = api_call_row(
        {
            "key_name": "sniper",
            "method": "POST",
            "path": "/orders",
            "status": 200,
            "request": {
                "headers": {"Authorization": "Bearer sk-live-SECRET"},
                "body": {"idempotencyKey": "x"},
            },
            "response": {"note": "Bearer abc.def"},
            "idempotency_key": str(uuid.uuid4()),
            "unexpected": 1,
        }
    )
    assert "SECRET" not in str(row) and "abc.def" not in str(row)
    assert isinstance(row["idempotency_key"], uuid.UUID) and "unexpected" not in row
    assert row["ts"] is not None and row["service"] == "sig"


# ---- Storage without a database --------------------------------------------------------


async def test_storage_db_down_buffers_drops_and_refuses_durable() -> None:
    s = Storage("postgresql://nobody:bad@127.0.0.1:1/none", max_buffer_rows=3, flush_interval=0.01)
    await s.start()  # must not raise
    t0 = time.perf_counter()
    for _ in range(5):
        await s.record_book(book())
    await s.record_fill(fill())  # critical: separate cap, never dropped here
    assert time.perf_counter() - t0 < 0.05  # never blocks callers
    assert s.dropped == {"book_snapshots": 2}
    assert s.pending() == {"book_snapshots": 3, "fills": 1}
    with pytest.raises(StorageUnavailable):
        await s.persist_order_now(record(intent(), uuid.uuid4(), OrderStatus.PENDING))
    assert s.stats()["connected"] is False and s.last_error
    s.close_timeout = 0.2
    await s.close()


# ---- Postgres --------------------------------------------------------------------------


async def _db_reachable() -> bool:
    try:
        conn = await asyncpg.connect(DSN, timeout=2)
    except Exception:
        return False
    await conn.close()
    return True


@pytest.fixture
async def pg() -> AsyncIterator[Storage]:
    if not await _db_reachable():
        pytest.skip(f"Postgres not reachable at SIGCUP_TEST_DATABASE_URL ({DSN.split('@')[-1]})")
    schema = f"test_{uuid.uuid4().hex[:10]}"
    conn = await asyncpg.connect(DSN)
    await conn.execute(f"CREATE SCHEMA {schema}")
    s = Storage(DSN, server_settings={"search_path": f"{schema},public"}, flush_interval=0.02)
    await s.start()
    try:
        yield s
    finally:
        await s.close()
        await conn.execute(f"DROP SCHEMA {schema} CASCADE")
        await conn.close()


async def test_pg_order_path(pg: Storage) -> None:
    it = intent()
    key = uuid.uuid4()
    await pg.persist_intent_now(it)
    await pg.persist_intent_now(it)
    await pg.persist_decision_now(
        RiskDecision(intent_id=it.intent_id, approved=True, idempotency_key=key)
    )
    await pg.persist_order_now(record(it, key, OrderStatus.PENDING))
    rec = record(it, key, OrderStatus.FILLED).model_copy(
        update={
            "order_id": "1001",
            "quantity_traded": 10.0,
            "total_cost": 5.5,
            "sent_at": NOW,
            "side": Side.YES,
            "action": Action.BUY,
        }
    )
    await pg.upsert_order(rec)
    got = await pg.get_order(str(key))
    assert got is not None and got.status is OrderStatus.FILLED and got.order_id == "1001"
    assert got.total_cost == 5.5 and got.side is Side.YES and got.sent_at == NOW
    assert await pg.get_order(str(uuid.uuid4())) is None
    assert [r.idempotency_key for r in await pg.list_orders([OrderStatus.FILLED])] == [key]
    n = await pg.fetch("SELECT count(*) AS n FROM orders")
    assert n[0]["n"] == 1
    n = await pg.fetch("SELECT count(*) AS n FROM order_intents")
    assert n[0]["n"] == 1


async def test_pg_buffered_tables(pg: Storage) -> None:
    await pg.record_event(BookUpdate(book=book()))
    await pg.record_event(TradeEvent(trade=trade()))
    await pg.record_event(TradeEvent(trade=trade()))
    await pg.record_event(ExternalQuoteEvent(quote=ext_quote()))
    await pg.record_event(FairValueEvent(fair_value=fair_value()))
    await pg.record_event(FillEvent(fill=fill()))
    await pg.record_fill(fill())
    await pg.record_event(KillEvent(active=True, reason="t", actor="manual:cli"))
    await pg.record_api_call(
        {
            "key_name": "logger",
            "method": "GET",
            "path": "/markets",
            "status": 200,
            "latency_ms": 12.5,
            "request": {"headers": {"X-API-Key": "zzz"}},
        }
    )
    await pg.record_leaderboard([{"rank": 1, "profileId": "p", "pnl": 1.0}], ts=NOW)
    await pg.record_positions(
        [Position(exchange_id="1010", market_id="110", quantity=5, avg_cost=0.5, cost_basis=2.5)]
    )
    await pg.record_reconciliation(trigger="startup", ok=True, drift=[])
    await pg.record_probe_result("P2", ok=True, summary="codes", detail={"a": 1})
    await pg.record_sniper_candidate(run_id="r", exchange_id="1010", side="no", edge=0.05)
    await pg.flush()
    expect = {
        "book_snapshots": 1,
        "trades": 1,
        "external_quotes": 1,
        "fair_values": 1,
        "fills": 1,
        "kill_switch_log": 1,
        "events": 2,
        "api_calls": 1,
        "leaderboard_snapshots": 1,
        "positions_snapshots": 1,
        "reconciliation_runs": 1,
        "probe_results": 1,
        "sniper_candidates": 1,
    }
    for table, n in expect.items():
        rows = await pg.fetch(f"SELECT count(*) AS n FROM {table}")
        assert rows[0]["n"] == n, table
    b = (await pg.fetch("SELECT bids, best_bid, as_of_sequence FROM book_snapshots"))[0]
    assert len(b["bids"]) == 5 and b["best_bid"] == 0.5 and b["as_of_sequence"] == 42
    req = (await pg.fetch("SELECT request FROM api_calls"))[0]["request"]
    assert "zzz" not in str(req)
    assert pg.pending() == {} and not pg.dropped


async def test_pg_background_flush(pg: Storage) -> None:
    await pg.record_fair_value(fair_value())  # no explicit flush: the writer task does it
    n = 0
    for _ in range(150):
        n = (await pg.fetch("SELECT count(*) AS n FROM fair_values"))[0]["n"]
        if n == 1:
            break
        await asyncio.sleep(0.02)
    assert n == 1


async def test_pg_bad_row_is_dropped_not_wedged(pg: Storage) -> None:
    good = fair_value()
    pg._buffer(
        "fair_values",
        {
            "ts": NOW,
            "exchange_id": "1",
            "p": None,
            "confidence": 0.5,
            "input_ts": NOW,
            "sources": [],
        },
    )  # p NOT NULL
    await pg.record_fair_value(good.model_copy(update={"ts": NOW + timedelta(seconds=1)}))
    await pg.flush()
    rows = await pg.fetch("SELECT count(*) AS n FROM fair_values")
    assert rows[0]["n"] == 1 and pg.dropped.get("fair_values") == 1


# ---- review regressions -----------------------------------------------------------------


async def test_memory_terminal_order_status_never_regresses() -> None:
    s = MemoryStorage()
    it, key = intent(), uuid.uuid4()
    await s.persist_order_now(record(it, key, OrderStatus.PENDING))
    await s.persist_order_now(record(it, key, OrderStatus.FILLED))
    await s.persist_order_now(record(it, key, OrderStatus.RESTING))  # late, out of order
    got = await s.get_order(str(key))
    assert got is not None and got.status is OrderStatus.FILLED
    # terminal -> terminal corrections still apply
    await s.persist_order_now(record(it, key, OrderStatus.PARTIAL))
    got = await s.get_order(str(key))
    assert got is not None and got.status is OrderStatus.PARTIAL


async def test_pg_terminal_order_status_never_regresses(pg: Storage) -> None:
    it, key = intent(), uuid.uuid4()
    await pg.persist_order_now(record(it, key, OrderStatus.SENT))
    await pg.persist_order_now(record(it, key, OrderStatus.CANCELLED))
    await pg.persist_order_now(record(it, key, OrderStatus.RESTING))
    got = await pg.get_order(str(key))
    assert got is not None and got.status is OrderStatus.CANCELLED
    await pg.persist_order_now(record(it, key, OrderStatus.PARTIAL))
    got = await pg.get_order(str(key))
    assert got is not None and got.status is OrderStatus.PARTIAL


async def test_flush_with_pool_reset_keeps_rows_buffered() -> None:
    """A pool reset by a concurrent failed durable write must not turn buffered rows into
    'bad rows' that get dropped (was: AttributeError on None pool -> row-by-row drop)."""
    s = Storage("postgresql://nobody:bad@127.0.0.1:1/none")
    await s.record_fill(fill())
    rows = list(s._buf["fills"])
    assert await s._write_batch("fills", rows) is False  # pool is None
    assert s.dropped == {}


async def test_writer_task_survives_unexpected_error() -> None:
    s = Storage("postgresql://nobody:bad@127.0.0.1:1/none", flush_interval=0.01)
    calls = 0

    async def boom() -> None:
        nonlocal calls
        calls += 1
        raise RuntimeError("unexpected")

    s._flush_all = boom  # type: ignore[method-assign]
    s._backoff = 0.0
    task = asyncio.create_task(s._run())
    await asyncio.sleep(0.05)
    assert not task.done() and calls >= 1
    s._backoff = 0.0
    s._closing = True
    s._wake.set()
    await asyncio.wait_for(task, 7)


# ---- closing stale order rows (dashboard showed 2,871 "open" rows; ~27 were live) -------


async def _stale_fixture(s: MemoryStorage | Storage) -> dict[str, uuid.UUID]:
    it = intent()
    await s.persist_intent_now(it)
    statuses = {"resting": OrderStatus.RESTING, "pending": OrderStatus.PENDING,
                "unknown": OrderStatus.UNKNOWN, "sent": OrderStatus.SENT,
                "traded": OrderStatus.RESTING, "kept": OrderStatus.RESTING,
                "filled": OrderStatus.FILLED, "paper": OrderStatus.PAPER}
    keys = {n: uuid.uuid4() for n in statuses}
    for n, k in keys.items():
        rec = record(it, k, statuses[n]).model_copy(update={"updated_at": NOW})
        if n == "traded":
            rec = rec.model_copy(update={"quantity_traded": 4.0, "remaining_quantity": 6.0})
        await s.persist_order_now(rec)
    return keys


async def test_memory_close_stale_orders() -> None:
    s = MemoryStorage()
    keys = await _stale_fixture(s)
    later = NOW + timedelta(minutes=5)
    n = await s.close_stale_orders(keep=[keys["kept"]], created_before=later,
                                   reason="stale_startup", now=later)
    assert n == 5
    got = {name: await s.get_order(str(k)) for name, k in keys.items()}
    for name in ("resting", "pending", "unknown", "sent"):
        r = got[name]
        assert r is not None and r.status is OrderStatus.CANCELLED, name
        assert r.terminal_reason_code == "stale_startup" and r.remaining_quantity == 0
        assert r.updated_at == later
    traded = got["traded"]
    assert traded is not None and traded.status is OrderStatus.PARTIAL
    assert traded.quantity_traded == 4.0
    for name, st in (("kept", OrderStatus.RESTING), ("filled", OrderStatus.FILLED),
                     ("paper", OrderStatus.PAPER)):
        r = got[name]
        assert r is not None and r.status is st, name
    assert len(s.tables["orders"]) == len(keys)  # one row per key
    # a late non-terminal write cannot re-open a closed row (terminal guard)
    closed = got["resting"]
    assert closed is not None
    await s.upsert_order(closed.model_copy(update={"status": OrderStatus.RESTING}))
    again = await s.get_order(str(keys["resting"]))
    assert again is not None and again.status is OrderStatus.CANCELLED
    assert await s.close_stale_orders(keep=[keys["kept"]], created_before=later,
                                      reason="x") == 0  # idempotent


async def test_memory_close_stale_orders_respects_cutoff_and_keep() -> None:
    s = MemoryStorage()
    keys = await _stale_fixture(s)
    assert await s.close_stale_orders(keep=[], created_before=NOW, reason="x") == 0
    assert await s.close_stale_orders(keep=[str(k) for k in keys.values()],
                                      created_before=NOW + timedelta(hours=1),
                                      reason="x") == 0
    s.fail_durable = True
    with pytest.raises(StorageUnavailable):
        await s.close_stale_orders(keep=[], created_before=NOW, reason="x")


async def test_pg_close_stale_orders(pg: Storage) -> None:
    keys = await _stale_fixture(pg)
    later = datetime.now(UTC) + timedelta(seconds=5)  # created_at = DB now()
    n = await pg.close_stale_orders(keep=[keys["kept"]], created_before=later,
                                    reason="recon_not_live", now=later)
    assert n == 5
    rows = {str(r["idempotency_key"]): r for r in await pg.fetch(
        "SELECT idempotency_key, status, terminal_reason_code FROM orders")}
    assert rows[str(keys["resting"])]["status"] == "cancelled"
    assert rows[str(keys["resting"])]["terminal_reason_code"] == "recon_not_live"
    assert rows[str(keys["traded"])]["status"] == "partial"
    assert rows[str(keys["kept"])]["status"] == "resting"
    assert rows[str(keys["filled"])]["status"] == "filled"
    assert rows[str(keys["paper"])]["status"] == "paper"
    assert await pg.close_stale_orders(
        keep=[], created_before=datetime.now(UTC) - timedelta(hours=1), reason="x") == 0


# ---- startup inheritance of the previous process's in-flight orders (18:56 10-01) -------


async def _inflight_fixture(s: MemoryStorage | Storage) -> dict[str, uuid.UUID]:
    it = intent()
    await s.persist_intent_now(it)
    statuses = {"pending": OrderStatus.PENDING, "sent": OrderStatus.SENT,
                "unknown": OrderStatus.UNKNOWN, "resting": OrderStatus.RESTING,
                "filled": OrderStatus.FILLED, "paper_pending": OrderStatus.PENDING}
    keys = {n: uuid.uuid4() for n in statuses}
    for n, k in keys.items():
        await s.persist_decision_now(RiskDecision(
            intent_id=it.intent_id, approved=True, idempotency_key=k,
            mode=ExecMode.PAPER if n.startswith("paper") else ExecMode.LIVE))
        await s.persist_order_now(record(it, k, statuses[n]).model_copy(update={
            "updated_at": NOW, "side": Side.NO, "action": Action.BUY, "price": 0.905,
            "quantity": 552}))
    return keys


def _check_inflight(rows: list[dict[str, object]], keys: dict[str, uuid.UUID]) -> None:
    got = {str(r["idempotency_key"]): r for r in rows}
    assert set(got) == {str(keys[n]) for n in ("pending", "sent", "unknown")}
    r = got[str(keys["pending"])]
    assert r["side"] == "no" and r["action"] == "buy" and r["price"] == 0.905
    assert r["quantity"] == 552 and r["strategy"] == "sniper" and r["exchange_id"] == "1010"
    assert r["key_name"] == "sniper" and r["created_at"] is not None


async def test_memory_load_inflight_orders() -> None:
    s = MemoryStorage()
    keys = await _inflight_fixture(s)
    rows = await s.load_inflight_orders(created_after=NOW - timedelta(minutes=5),
                                        created_before=NOW + timedelta(seconds=1))
    _check_inflight(rows, keys)
    assert await s.load_inflight_orders(created_after=NOW + timedelta(seconds=1),
                                        created_before=NOW + timedelta(minutes=5)) == []


async def test_pg_load_inflight_orders(pg: Storage) -> None:
    keys = await _inflight_fixture(pg)
    now = datetime.now(UTC)
    rows = await pg.load_inflight_orders(created_after=now - timedelta(minutes=5),
                                         created_before=now + timedelta(seconds=5))
    _check_inflight(rows, keys)
    assert await pg.load_inflight_orders(created_after=now + timedelta(seconds=5),
                                         created_before=now + timedelta(minutes=5)) == []


async def test_trade_dedupe_ignores_timestamp_precision() -> None:
    """Realtime gives microseconds, REST milliseconds, for the SAME trade id (live
    2026-10-02): one row, whichever arrives first. Id-less trades are always kept."""
    s = MemoryStorage()
    feed = trade().model_copy(update={"executed_at": NOW + timedelta(microseconds=376903)})
    rest = trade().model_copy(update={"executed_at": NOW + timedelta(milliseconds=376)})
    assert s.record_trade_if_new(feed) is True
    assert s.record_trade_if_new(rest) is False
    await s.record_trade(rest)
    assert len(s.tables["trades"]) == 1
    other = trade().model_copy(update={"exchange_id": "99"})  # same id, other exchange
    assert s.record_trade_if_new(other) is True
    anon = trade().model_copy(update={"trade_id": None})
    assert s.record_trade_if_new(anon) and s.record_trade_if_new(
        anon.model_copy(update={"price": 0.5}))
    assert s.note_trade_ids([("7", "1"), ("7", "1"), ("7", "2")]) == 2
    assert s.record_trade_if_new(trade().model_copy(update={"exchange_id": "7",
                                                            "trade_id": "2"})) is False
