"""Reconciliation: drift rule, unknown orders, UNKNOWN resolution, adoption, records."""

from __future__ import annotations

import asyncio
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.clients.sig_parse import OrderInfo
from sigcup.core.models import (
    Action,
    AlertEvent,
    AlertLevel,
    Fill,
    KeyName,
    OrderRecord,
    OrderStatus,
    Position,
    ResyncRequired,
    Side,
)
from sigcup.ops.reconcile import Drift, Reconciler, canonical_rest_order
from tests.risk.fakes import T0, Env, intent, make_env, order_info, position


class FakeReader:
    def __init__(self) -> None:
        self.positions: list[list[Position]] = []
        self.orders: list[list[OrderInfo]] = []
        self.fail: BaseException | None = None
        self.calls = 0
        self.fills: dict[str, list[Fill]] = {}
        self.fill_calls: list[str | None] = []

    def push(self, positions: list[Position], orders: list[OrderInfo] | None = None) -> None:
        self.positions.append(positions)
        self.orders.append(orders or [])

    async def get_positions(self, slug: str | None = None) -> list[Position]:
        self.calls += 1
        if self.fail is not None:
            raise self.fail
        return self.positions.pop(0) if len(self.positions) > 1 else self.positions[0]

    async def list_orders(self, status: Any = "open", **kw: Any) -> list[OrderInfo]:
        return self.orders.pop(0) if len(self.orders) > 1 else self.orders[0]

    async def get_fills(self, *, exchange_id: str | None = None, market_id: str | None = None,
                        slug: str | None = None) -> list[Fill]:
        self.fill_calls.append(exchange_id)
        return list(self.fills.get(exchange_id or "", []))


class FakeKill:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def trigger(self, reason: str, actor: str) -> None:
        self.calls.append((reason, actor))


@pytest.fixture
def env(tmp_path: Path) -> Env:
    e = make_env(tmp_path)
    e.fv.set("100", 0.5)
    return e


def recon(env: Env, reader: FakeReader, kill: FakeKill) -> Reconciler:
    return Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock,
                      storage=env.storage, bus=env.bus, sleep=lambda s: asyncio.sleep(0))


async def test_clean_run_adopts_and_records(env: Env) -> None:
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 10, 4)])
    env.book.load_positions([position("100", 10, 4)], T0 - timedelta(hours=1))
    res = await recon(env, reader, kill).run()
    assert res.ok and not res.discrepancies and not kill.calls
    assert env.storage.tables["reconciliation_runs"][0]["ok"] is True
    assert env.book.positions_as_of == env.clock.now()


@pytest.mark.parametrize(("sig", "kills"), [(98.0, False), (97.9, True)])
async def test_drift_boundary(env: Env, sig: float, kills: bool) -> None:
    env.book.load_positions([position("100", 100, 40)], T0 - timedelta(hours=1))
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", sig, 40)])
    res = await recon(env, reader, kill).run()
    assert bool(kill.calls) is kills and res.killed is kills
    assert len(res.discrepancies) == 1
    assert env.book.position_qty("100") == sig  # REST adopted either way


async def test_unknown_exchange_position_kills(env: Env) -> None:
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("103", 5, 2)])
    res = await recon(env, reader, kill).run()
    assert kill.calls and kill.calls[0][1] == "auto:reconciliation"
    assert res.drift[0].exchange_id == "103"


async def test_transient_drift_cleared_on_confirm(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40)], T0 - timedelta(hours=1))
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 50, 20)])
    reader.push([position("100", 100, 40)])
    res = await recon(env, reader, kill).run()
    assert not kill.calls and res.ok


async def test_unknown_order_kills_but_bootstrap_adopts(env: Env) -> None:
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [order_info("o-x", "100")])
    res = await recon(env, reader, kill).run()
    assert res.unknown_orders == ["o-x"] and kill.calls
    env2 = make_env(env.state.path.parent / "b")
    kill2 = FakeKill()
    res2 = await recon(env2, reader, kill2).run("startup", bootstrap=True)
    assert not kill2.calls and res2.ok
    e = env2.book.entry_by_order_id("o-x")
    assert e is not None and e.external and e.market_id == "m100"


async def test_unknown_order_resolved_by_matching(env: Env) -> None:
    from sigcup.clients.sig_errors import OrderStatusUnknown

    env.client.script("place_order", OrderStatusUnknown(502, "ORDER_STATUS_UNKNOWN"))
    _, rec = await env.gateway.submit(intent(qty=10, price=0.40))
    assert rec is not None and rec.status is OrderStatus.UNKNOWN
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [order_info("o-1", "100", qty=10, price=0.40)])
    res = await recon(env, reader, kill).run()
    assert not kill.calls and res.resolved_unknown == [str(rec.idempotency_key)]
    e = env.book.entry_by_order_id("o-1")
    assert e is not None and e.status is OrderStatus.RESTING
    # next run: matched by order id and kept
    res = await recon(env, reader, kill).run()
    assert res.ok and env.book.entry_by_order_id("o-1") is not None


async def test_sell_rest_order_canonicalized_for_matching(env: Env) -> None:
    o = order_info("s", "100", side=Side.YES, action=Action.SELL, price=0.70)
    assert canonical_rest_order(o) == (Side.NO, 0.3)
    o2 = OrderInfo(id="n", exchange_id="1", side=Side.YES, action=Action.SELL, quantity=1,
                   price_limit=None, open=True, created_at=T0)
    assert canonical_rest_order(o2) == (Side.NO, None)


async def test_resting_order_missing_from_rest_is_closed(env: Env) -> None:
    await env.gateway.submit(intent(qty=10, expiration=T0 + timedelta(minutes=1)))
    await env.gateway.submit(intent(qty=10))
    env.clock.advance(120)
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    res = await recon(env, reader, kill).run()
    assert len(res.closed_orders) == 2 and not env.book.orders and not kill.calls


async def test_unknown_entry_closed_after_grace(env: Env) -> None:
    from sigcup.clients.sig_errors import OrderStatusUnknown

    env.client.script("place_order", OrderStatusUnknown(502, "ORDER_STATUS_UNKNOWN"))
    await env.gateway.submit(intent())
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    r = recon(env, reader, kill)
    await r.run()
    assert len(env.book.orders) == 1  # within grace
    env.clock.advance(121)
    await r.run()
    assert not env.book.orders


async def test_fetch_failure_alerts_without_kill(env: Env) -> None:
    reader, kill = FakeReader(), FakeKill()
    reader.fail = RuntimeError("409 missing valuation")
    sub = env.bus.subscribe(AlertEvent)
    res = await recon(env, reader, kill).run()
    assert not res.ok and res.error and not kill.calls
    assert isinstance(sub.get_nowait(), AlertEvent)
    assert env.storage.tables["reconciliation_runs"][0]["ok"] is False


async def test_confirm_fetch_failure_still_kills(env: Env) -> None:
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 5, 2)])
    r = recon(env, reader, kill)

    async def fail_then(_s: float) -> None:
        reader.fail = RuntimeError("down")

    r._sleep = fail_then
    res = await r.run()
    assert kill.calls and res.killed


async def test_small_discrepancy_alerts(env: Env) -> None:
    env.book.load_positions([position("100", 1000, 400)], T0 - timedelta(hours=1))
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 990, 396)])
    sub = env.bus.subscribe(AlertEvent)
    res = await recon(env, reader, kill).run()
    assert res.ok and not kill.calls
    ev = sub.get_nowait()
    assert isinstance(ev, AlertEvent) and "discrepancy" in ev.title


async def test_record_fallback_and_failure(env: Env) -> None:
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    rows: list[dict[str, Any]] = []

    class S:
        async def record_api_call(self, row: dict[str, Any]) -> None:
            rows.append(row)

    r = Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock, storage=S())  # type: ignore[arg-type]
    await r.run()
    assert rows[0]["path"] == "reconciliation_run" and rows[0]["request"]["ok"]

    class Bad:
        async def record_reconciliation(self, **kw: Any) -> None:
            raise RuntimeError("db")

    r2 = Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock, storage=Bad())  # type: ignore[arg-type]
    assert (await r2.run()).ok
    r3 = Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock)
    assert (await r3.run()).ok


def test_drift_frac() -> None:
    assert Drift("1", 0, 0).frac == 0
    assert Drift("1", 100, 98).frac == pytest.approx(0.02)


async def test_follow_resyncs_and_loop(env: Env) -> None:
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    r = recon(env, reader, kill)
    sub = env.bus.subscribe(ResyncRequired)
    await env.bus.publish(ResyncRequired(market_id="m1", reason="book_gap"))  # ignored
    await env.bus.publish(ResyncRequired(reason="gap"))
    await env.bus.publish(ResyncRequired(market_id="m1", reason="account_gap"))
    task = asyncio.create_task(r.follow_resyncs(sub))
    for _ in range(10):
        await asyncio.sleep(0)
    assert r.last_result is not None and r.last_result.trigger == "resync:gap"
    # within min interval: waits, then runs again
    await env.bus.publish(ResyncRequired(reason="again"))
    for _ in range(10):
        await asyncio.sleep(0)
    task.cancel()
    calls = {"n": 0}

    async def stop_after_two(_s: float) -> None:
        calls["n"] += 1
        if calls["n"] > 2:
            raise asyncio.CancelledError

    r._sleep = stop_after_two
    with pytest.raises(asyncio.CancelledError):
        await r.loop(1.0)
    assert reader.calls >= 3


async def test_loop_survives_errors(env: Env) -> None:
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    r = recon(env, reader, kill)
    n = {"i": 0}

    async def boom(*a: Any, **k: Any) -> None:
        raise RuntimeError("x")

    r.run = boom  # type: ignore[method-assign,assignment]

    async def stop(_s: float) -> None:
        n["i"] += 1
        if n["i"] > 1:
            raise asyncio.CancelledError

    r._sleep = stop
    with pytest.raises(asyncio.CancelledError):
        await r.loop(1.0)
    sub = env.bus.subscribe(ResyncRequired)
    await env.bus.publish(ResyncRequired(reason="x"))
    task = asyncio.create_task(r.follow_resyncs(sub))
    for _ in range(5):
        await asyncio.sleep(0)
    task.cancel()
    assert uuid.uuid4()


# ---------------------------------------------------------------- late fills (incident)
# 2026-10-01 12:30 ET: a fill of OUR order arrived over realtime before the slow ack
# recorded its order id; realtime dropped it, REST showed 2x our position -> false KILL.


def rest_fill(order_id: str | None, ex: str = "100", *, side: Side = Side.YES,
              qty: float = 10, price: float = 0.40, fid: str = "f1") -> Fill:
    return Fill(fill_id=fid, order_id=order_id, exchange_id=ex, market_id=f"m{ex}",
                side=side, price=price, quantity=qty, executed_at=T0 + timedelta(seconds=1))


async def test_drift_explained_by_our_acked_order_fill_adopts_without_kill(env: Env) -> None:
    sub = env.bus.subscribe(AlertEvent, name="t")
    _, rec = await env.gateway.submit(intent(qty=10, price=0.40))  # acked: order 9001
    assert rec is not None and rec.order_id == "9001"
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 10, 4)])  # realtime fill never applied: ours=0
    reader.fills["100"] = [rest_fill("9001")]
    res = await recon(env, reader, kill).run("resync:account_fill_side_unknown")
    assert not kill.calls and not res.killed and res.ok
    assert res.corrected == ["100"] and reader.fill_calls == ["100"]
    assert env.book.position_qty("100") == 10
    e = env.book.entry_by_order_id("9001")
    assert e is None or e.traded_applied == 10  # order accounting caught up
    row = env.storage.tables["reconciliation_runs"][-1]
    assert row["ok"] is True and "corrected_late_fill" in row["detail"]
    titles = []
    while (ev := sub.get_nowait()) is not None:
        assert isinstance(ev, AlertEvent)
        titles.append((ev.level, ev.title))
    assert (AlertLevel.WARN, "Position corrected from SIG (our own fill arrived late)") in titles


async def test_drift_explained_by_in_flight_order_ack_pending(env: Env) -> None:
    """The exact incident: the ack (and so the order id) had not arrived yet."""
    from sigcup.clients.sig_errors import OrderStatusUnknown

    env.client.script("place_order", OrderStatusUnknown(502, "ORDER_STATUS_UNKNOWN"))
    _, rec = await env.gateway.submit(intent(qty=10, price=0.40))
    assert rec is not None and rec.order_id is None
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 10, 4)])
    reader.fills["100"] = [rest_fill("766075", price=0.39)]
    res = await recon(env, reader, kill).run()
    assert not kill.calls and res.corrected == ["100"]
    e = env.book.entry_by_order_id("766075")  # bound to our in-flight entry
    assert e is not None and e.key == rec.idempotency_key and e.traded_applied == 10


async def test_drift_explained_no_side_in_flight(env: Env) -> None:
    """Second incident (16:37Z): NO-side buy of an ack-pending catcher order."""
    from sigcup.clients.sig_errors import OrderStatusUnknown

    env.client.script("place_order", OrderStatusUnknown(502, "ORDER_STATUS_UNKNOWN"))
    _, rec = await env.gateway.submit(intent(qty=10, side=Side.NO, price=0.45))
    assert rec is not None and rec.status is OrderStatus.UNKNOWN
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", -10, 4.5)])
    # YES-normalized 0.55 == NO at 0.45 (at the limit)
    reader.fills["100"] = [rest_fill("o-77", side=Side.NO, price=0.55)]
    res = await recon(env, reader, kill).run()
    assert not kill.calls and res.corrected == ["100"]


async def test_drift_from_unknown_order_fill_still_kills(env: Env) -> None:
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 10, 4)])
    reader.fills["100"] = [rest_fill("not-ours")]  # no in-flight order of ours either
    res = await recon(env, reader, kill).run()
    assert kill.calls and res.killed and res.corrected == []


async def test_drift_not_explained_by_fills_still_kills(env: Env) -> None:
    await env.gateway.submit(intent(qty=10, price=0.40))  # order 9001
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 30, 12)])
    reader.fills["100"] = [rest_fill("9001")]  # explains only 10 of 30
    res = await recon(env, reader, kill).run()
    assert kill.calls and res.killed


async def test_in_flight_match_requires_compatible_price_and_side(env: Env) -> None:
    from sigcup.clients.sig_errors import OrderStatusUnknown

    env.client.script("place_order", OrderStatusUnknown(502, "ORDER_STATUS_UNKNOWN"))
    await env.gateway.submit(intent(qty=10, price=0.40))
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 10, 4.5)])
    reader.fills["100"] = [rest_fill("x", price=0.45)]  # worse than our 0.40 limit
    res = await recon(env, reader, kill).run()
    assert kill.calls and res.killed


# ------------------------------------------------- our own SELL fills (979, 14:28 ET)


def _reserve_sell(env: Env, ex: str, side: Side, qty: int, price: float) -> uuid.UUID:
    key = uuid.uuid4()
    env.book.reserve(intent(ex, side=side, action=Action.SELL, qty=qty, price=price,
                            strategy="recycler", risk_reducing=True),
                     key, family="recycler", bucket="recycler", risk_reducing=True, paper=False)
    env.book.set_status(key, OrderStatus.SENT)
    return key


async def test_drift_explained_by_our_sell_fill_sig_below_ours(env: Env) -> None:
    """We hold 20,000 NO; our closing SELL of NO filled but the fill never reached the
    book: SIG shows FEWER NO than ours. The REST fill (side NO) must count as +qty."""
    env.mapping.add("979")
    env.book.load_positions([position("979", -20_000, 500.0)], T0 - timedelta(minutes=1))
    key = _reserve_sell(env, "979", Side.NO, 2_285, 0.13)
    env.book.update_from_response(key, order_id="s1", open_=True, traded=0, remaining=2_285,
                                  status=OrderStatus.RESTING)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("979", -17_715, 442.875)])  # filled: no longer open
    reader.fills["979"] = [rest_fill("s1", "979", side=Side.NO, qty=2_285, price=0.87)]
    res = await recon(env, reader, kill).run()
    assert not kill.calls and not res.killed and res.corrected == ["979"]
    assert env.book.position_qty("979") == pytest.approx(-17_715)


async def test_drift_explained_by_in_flight_sell_ack_pending(env: Env) -> None:
    env.mapping.add("979")
    env.book.load_positions([position("979", -20_000, 500.0)], T0 - timedelta(minutes=1))
    key = _reserve_sell(env, "979", Side.NO, 2_285, 0.13)
    env.book.set_status(key, OrderStatus.UNKNOWN)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("979", -17_715, 442.875)])
    # Sold NO at 0.135 >= our 0.13 limit (YES-normalized 0.865 <= canonical 0.87).
    reader.fills["979"] = [rest_fill("s7", "979", side=Side.NO, qty=2_285, price=0.865)]
    res = await recon(env, reader, kill).run()
    assert not kill.calls and res.corrected == ["979"]
    e = env.book.entry_by_order_id("s7")
    assert e is None or e.key == key
    assert env.book.order_buy_side("s7") is Side.YES


async def test_sell_fill_with_wrong_direction_still_kills(env: Env) -> None:
    """SIG shows MORE NO than ours: a fill of our NO sell cannot explain that."""
    env.mapping.add("979")
    env.book.load_positions([position("979", -20_000, 500.0)], T0 - timedelta(minutes=1))
    key = _reserve_sell(env, "979", Side.NO, 2_285, 0.13)
    env.book.update_from_response(key, order_id="s1", open_=True, traded=0, remaining=2_285,
                                  status=OrderStatus.RESTING)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("979", -22_285, 557.0)],
                [order_info("s1", "979", side=Side.NO, action=Action.SELL, qty=2_285,
                            price=0.13)])
    reader.fills["979"] = [rest_fill("s1", "979", side=Side.NO, qty=2_285, price=0.87)]
    res = await recon(env, reader, kill).run()
    assert kill.calls and res.killed


async def test_in_flight_order_without_rest_price_is_not_unknown(env: Env) -> None:
    """15:03 incident: our order was still awaiting SIG's ack (record PENDING/SENT) when
    REST listed it open with no limit price: it must be matched, not killed."""
    from sigcup.clients.sig_errors import OrderStatusUnknown

    env.client.script("place_order", OrderStatusUnknown(502, "ORDER_STATUS_UNKNOWN"))
    _, rec = await env.gateway.submit(intent(qty=10, price=0.40))
    assert rec is not None
    reader, kill = FakeReader(), FakeKill()
    o = order_info("o-np", "100", qty=10, price=0.40).model_copy(update={"price_limit": None})
    reader.push([], [o])
    res = await recon(env, reader, kill).run()
    assert not kill.calls and res.unknown_orders == []
    assert env.book.entry_by_order_id("o-np") is not None


async def test_in_flight_matching_is_best_fit_by_size(env: Env) -> None:
    """15:08 incident: two in-flight orders, same exchange/side/price, sizes 30 and 12;
    REST lists both. Each must bind to its own record (no false unknown)."""
    from sigcup.clients.sig_errors import OrderStatusUnknown

    env.client.script("place_order", OrderStatusUnknown(502, "ORDER_STATUS_UNKNOWN"),
                      OrderStatusUnknown(502, "ORDER_STATUS_UNKNOWN"))
    _, r30 = await env.gateway.submit(intent(qty=30, price=0.40))
    _, r12 = await env.gateway.submit(intent(qty=12, price=0.40))
    assert r30 is not None and r12 is not None
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [order_info("o-12", "100", qty=12, price=0.40),
                     order_info("o-30", "100", qty=30, price=0.40)])
    res = await recon(env, reader, kill).run()
    assert not kill.calls and res.unknown_orders == []
    e12, e30 = env.book.entry_by_order_id("o-12"), env.book.entry_by_order_id("o-30")
    assert e12 is not None and e30 is not None and e12.quantity == 12 and e30.quantity == 30


# ------------------------------------------- stale rows in the orders table (dashboard bug)


async def _row(env: Env, status: OrderStatus, age_s: float,
               key: uuid.UUID | None = None) -> uuid.UUID:
    key = key or uuid.uuid4()
    await env.storage.persist_order_now(OrderRecord(
        idempotency_key=key, intent_id=uuid.uuid4(), key_name=KeyName.SNIPER,
        exchange_id="100", status=status, updated_at=env.clock.now() - timedelta(seconds=age_s)))
    return key


def owning(env: Env, reader: FakeReader, kill: FakeKill, owns: bool = True) -> Reconciler:
    return Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock,
                      storage=env.storage, bus=env.bus, sleep=lambda s: asyncio.sleep(0),
                      owns_orders=owns)


async def test_startup_closes_every_old_open_row(env: Env) -> None:
    """After the startup cancel-all nothing from an earlier run is live: every old
    pending/sent/resting/unknown row is closed; terminal rows are untouched."""
    old = [await _row(env, st, 3600) for st in (OrderStatus.RESTING, OrderStatus.PENDING,
                                                 OrderStatus.UNKNOWN, OrderStatus.SENT)]
    done = await _row(env, OrderStatus.FILLED, 3600)
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [])
    res = await owning(env, reader, kill).run("startup", bootstrap=True)
    assert res.ok and res.stale_rows_closed == 4
    for k in old:
        r = await env.storage.get_order(str(k))
        assert r is not None and r.status is OrderStatus.CANCELLED
        assert r.terminal_reason_code == "stale_startup"
    f = await env.storage.get_order(str(done))
    assert f is not None and f.status is OrderStatus.FILLED
    assert "stale_rows_closed=4" in env.storage.tables["reconciliation_runs"][-1]["detail"]


async def test_timer_run_keeps_live_and_young_rows(env: Env) -> None:
    live_key = uuid.uuid4()
    env.book.reserve(intent(), live_key, family="sniper", bucket="sniper",
                     risk_reducing=False, paper=False)
    env.book.update_from_response(live_key, order_id="o-live", open_=True, traded=0,
                                  remaining=10, status=OrderStatus.RESTING)
    await _row(env, OrderStatus.RESTING, 3600, key=live_key)  # live: in the book
    dead = await _row(env, OrderStatus.RESTING, 3600)  # not tracked any more
    young = await _row(env, OrderStatus.PENDING, 5)  # just written, book may lag
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [order_info("o-live", "100", qty=10, price=0.40)])
    res = await owning(env, reader, kill).run()
    assert res.ok and not kill.calls and res.stale_rows_closed == 1
    statuses = {k: (await env.storage.get_order(str(k))).status  # type: ignore[union-attr]
                for k in (live_key, dead, young)}
    assert statuses == {live_key: OrderStatus.RESTING, dead: OrderStatus.CANCELLED,
                        young: OrderStatus.PENDING}
    r = await env.storage.get_order(str(dead))
    assert r is not None and r.terminal_reason_code == "recon_not_live"


async def test_paper_process_never_closes_rows(env: Env) -> None:
    k = await _row(env, OrderStatus.RESTING, 3600)
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [])
    res = await owning(env, reader, kill, owns=False).run("startup", bootstrap=True)
    assert res.stale_rows_closed == 0
    r = await env.storage.get_order(str(k))
    assert r is not None and r.status is OrderStatus.RESTING


async def test_close_rows_failure_does_not_fail_run(env: Env) -> None:
    await _row(env, OrderStatus.RESTING, 3600)

    async def boom(**kw: Any) -> int:
        raise RuntimeError("db gone")

    env.storage.close_stale_orders = boom  # type: ignore[method-assign]
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [])
    res = await owning(env, reader, kill).run()
    assert res.ok and res.stale_rows_closed == 0 and not kill.calls


# ------------------------------------- inherited in-flight orders (restart, 18:56 10-01)
# The market maker sent buy 552 NO @0.905; a redeploy killed the process before the ack;
# the order filled at SIG after the new process's startup reconcile -> false KILL.


async def _inflight_row(env: Env, *, ex: str = "100", side: Side = Side.NO,
                        action: Action = Action.BUY, price: float = 0.905, qty: int = 552,
                        age_s: float = 60.0, status: OrderStatus = OrderStatus.PENDING,
                        paper: bool = False) -> uuid.UUID:
    from sigcup.core.models import ExecMode, RiskDecision

    key, intent_id = uuid.uuid4(), uuid.uuid4()
    ts = env.clock.now() - timedelta(seconds=age_s)
    await env.storage.persist_order_now(OrderRecord(
        idempotency_key=key, intent_id=intent_id, key_name=KeyName.EXTRA8, exchange_id=ex,
        status=status, side=side, action=action, price=price, quantity=qty, updated_at=ts))
    await env.storage.persist_decision_now(RiskDecision(
        intent_id=intent_id, approved=True, idempotency_key=key, decided_at=ts,
        mode=ExecMode.PAPER if paper else ExecMode.LIVE))
    return key


async def _restart(env: Env, reader: FakeReader, kill: FakeKill) -> Reconciler:
    """What the app does at a LIVE start: inherit, then the bootstrap run."""
    r = owning(env, reader, kill)
    await r.load_inherited()
    await r.run("startup", bootstrap=True)
    return r


def _titles(sub: Any) -> list[tuple[AlertLevel, str]]:
    out = []
    while (ev := sub.get_nowait()) is not None:
        out.append((ev.level, ev.title))
    return out


LATE = "Position corrected from SIG (order from before the restart filled late)"


@pytest.mark.parametrize("sig", [-552.0, -300.0])
async def test_inherited_order_explains_drift_no_kill(env: Env, sig: float) -> None:
    key = await _inflight_row(env)
    sub = env.bus.subscribe(AlertEvent, name="t")
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [])  # startup: nothing yet
    reader.push([position("100", sig, abs(sig) * 0.905)])  # filled after bootstrap
    r = await _restart(env, reader, kill)
    assert [i.key for i in r.inherited()] == [key]
    row = await env.storage.get_order(str(key))
    assert row is not None and row.status is OrderStatus.PENDING  # evidence kept
    env.clock.advance(60)
    res = await r.run()
    assert not kill.calls and not res.killed and res.ok
    assert res.corrected == ["100"] and res.inherited_explained == ["100"]
    assert env.book.position_qty("100") == sig  # REST adopted
    assert (AlertLevel.WARN, LATE) in _titles(sub)
    assert "inherited_explained" in env.storage.tables["reconciliation_runs"][-1]["detail"]


async def test_inherited_order_explains_drift_with_rest_fill_evidence(env: Env) -> None:
    await _inflight_row(env)
    sub = env.bus.subscribe(AlertEvent, name="t")
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [])
    reader.push([position("100", -552, 499.56)])
    reader.fills["100"] = [Fill(fill_id="f9", order_id="770001", exchange_id="100",
                                market_id="m100", side=Side.NO, price=0.095, quantity=552,
                                executed_at=T0 + timedelta(seconds=30))]
    r = await _restart(env, reader, kill)
    env.clock.advance(60)
    res = await r.run()
    assert not kill.calls and res.inherited_explained == ["100"]
    assert r.inherited()[0].used == 552
    bodies = []
    while (ev := sub.get_nowait()) is not None:
        if isinstance(ev, AlertEvent) and ev.title == LATE:
            bodies.append(ev.body)
    assert len(bodies) == 1 and "order 770001" in bodies[0]  # the fill evidence path


@pytest.mark.parametrize(("case", "sig_ex", "sig_qty", "row_kw", "advance_s"), [
    ("wrong_side", "100", 552.0, {}, 60),
    ("bigger", "100", -1000.0, {}, 60),
    ("other_exchange", "101", -552.0, {}, 60),
    ("outside_window", "100", -552.0, {"age_s": 400.0}, 60),
    ("expired", "100", -552.0, {}, 601),
    ("paper_row", "100", -552.0, {"paper": True}, 60),
    ("sell_wrong_way", "100", -552.0, {"action": Action.SELL}, 60),  # SELL NO -> +YES
])
async def test_drift_not_matching_inherited_still_kills(
        env: Env, case: str, sig_ex: str, sig_qty: float, row_kw: dict[str, Any],
        advance_s: float) -> None:
    await _inflight_row(env, **row_kw)
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [])
    reader.push([position(sig_ex, sig_qty, abs(sig_qty) * 0.9)])
    r = await _restart(env, reader, kill)
    env.clock.advance(advance_s)
    res = await r.run()
    assert kill.calls and res.killed, case
    assert res.inherited_explained == []


async def test_inherited_sell_explains_drift_in_its_direction(env: Env) -> None:
    """Closing SELL of NO (from a held NO position) moves us toward YES."""
    env.book.load_positions([position("100", -552, 50)], T0 - timedelta(hours=1))
    await _inflight_row(env, action=Action.SELL, price=0.10)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", -552, 50)], [])
    reader.push([])  # the sell filled: flat
    r = await _restart(env, reader, kill)
    env.clock.advance(30)
    res = await r.run()
    assert not kill.calls and res.inherited_explained == ["100"]


async def test_inherited_quantity_explains_drift_only_once(env: Env) -> None:
    await _inflight_row(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [])
    reader.push([position("100", -552, 499.56)])
    reader.push([position("100", -1104, 999.12)])
    r = await _restart(env, reader, kill)
    env.clock.advance(30)
    assert not (await r.run()).killed
    env.clock.advance(30)
    res = await r.run()
    assert res.killed and kill.calls


async def test_open_order_matching_inherited_is_readopted(env: Env) -> None:
    await _inflight_row(env)
    sub = env.bus.subscribe(AlertEvent, name="t")
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [])
    # Rested at SIG after the startup cancel-all (SIG's 90 s execution lease).
    reader.push([], [order_info("o-77", "100", side=Side.NO, qty=552, price=0.905)])
    r = await _restart(env, reader, kill)
    env.clock.advance(20)
    res = await r.run()
    assert not kill.calls and res.unknown_orders == [] and res.inherited_adopted == ["o-77"]
    e = env.book.entry_by_order_id("o-77")
    assert e is not None and e.side is Side.NO and e.remaining == 552
    assert (AlertLevel.WARN, "Re-adopted an order from before the restart") in _titles(sub)
    # Its later fill is then ours by order id (no drift kill).
    assert r.inherited()[0].order_id == "o-77"


@pytest.mark.parametrize("info_kw", [
    {"side": Side.NO, "qty": 552, "price": 0.80},  # other price
    {"side": Side.YES, "qty": 552, "price": 0.905},  # other side
    {"side": Side.NO, "qty": 600, "price": 0.905},  # bigger
])
async def test_open_order_not_matching_inherited_still_kills(
        env: Env, info_kw: dict[str, Any]) -> None:
    await _inflight_row(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [])
    reader.push([], [order_info("o-x", "100", **info_kw)])
    r = await _restart(env, reader, kill)
    env.clock.advance(20)
    res = await r.run()
    assert res.unknown_orders == ["o-x"] and kill.calls


async def test_startup_close_stale_keeps_inherited_rows_until_expiry(env: Env) -> None:
    old = await _row(env, OrderStatus.PENDING, 3600)  # older than the window: dead
    inh = await _inflight_row(env, status=OrderStatus.SENT)
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [])
    r = owning(env, reader, kill)
    assert await r.load_inherited() == 1  # BEFORE the bootstrap run (as the app does)
    res = await r.run("startup", bootstrap=True)
    assert res.stale_rows_closed == 1
    o, i = await env.storage.get_order(str(old)), await env.storage.get_order(str(inh))
    assert o is not None and o.terminal_reason_code == "stale_startup"
    assert i is not None and i.status is OrderStatus.SENT
    env.clock.advance(120)
    await r.run()
    i = await env.storage.get_order(str(inh))
    assert i is not None and i.status is OrderStatus.SENT  # still active
    env.clock.advance(500)  # past the 10 min TTL
    res = await r.run()
    i = await env.storage.get_order(str(inh))
    assert i is not None and i.status is OrderStatus.CANCELLED
    assert i.terminal_reason_code == "inherited_inflight" and res.stale_rows_closed == 1
    assert r.inherited() == []


async def test_inherit_load_failure_inherits_nothing(env: Env) -> None:
    await _inflight_row(env)

    async def boom(**kw: Any) -> list[dict[str, Any]]:
        raise RuntimeError("db gone")

    env.storage.load_inflight_orders = boom  # type: ignore[method-assign]
    r = owning(env, FakeReader(), FakeKill())
    assert await r.load_inherited() == 0 and r.inherited() == []


async def test_in_flight_matching_prefers_the_order_alive_at_creation(env: Env) -> None:
    """06:59 10-02 incident: two identical in-flight orders 5 min apart (the first's ack
    never arrived and it expired); the REST order SIG created after that expiry belongs
    to the second. Same tie-break by expiration when both were alive."""
    exp_a = env.clock.now() + timedelta(seconds=300)
    da = env.manager.decide(intent(qty=10, price=0.40, expiration=exp_a))
    env.clock.advance(310)
    env.fv.set("100", 0.5)
    exp_b = env.clock.now() + timedelta(seconds=300)
    db = env.manager.decide(intent(qty=10, price=0.40, expiration=exp_b))
    assert da.idempotency_key is not None and db.idempotency_key is not None
    for d in (da, db):
        assert d.approved and d.idempotency_key is not None
        env.book.set_status(d.idempotency_key, OrderStatus.SENT)
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [order_info("o-b", "100", qty=10, price=0.40).model_copy(
        update={"created_at": env.clock.now(), "expiration_date": exp_b})])
    res = await recon(env, reader, kill).run()
    assert not kill.calls and res.unknown_orders == []
    e = env.book.entry_by_order_id("o-b")
    assert e is not None and e.key == db.idempotency_key
    assert res.resolved_unknown == [str(db.idempotency_key)]


async def test_inherited_matching_prefers_the_closest_expiration(env: Env) -> None:
    """Same tie-break on the inherited path: two identical rows of the previous process;
    the REST order carries the second one's expiration."""
    old = await _inflight_row(env, age_s=200.0)
    new = await _inflight_row(env, age_s=30.0)
    now = env.clock.now()
    exps = {old: now - timedelta(seconds=10), new: now + timedelta(seconds=270)}
    for key, exp in exps.items():
        await env.storage.persist_intent_now(
            intent("100", side=Side.NO, qty=552, price=0.905, expiration=exp).model_copy(
                update={"intent_id": env.storage.orders[str(key)].intent_id}))
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [])
    reader.push([], [order_info("o-77", "100", side=Side.NO, qty=552, price=0.905)
                     .model_copy(update={"created_at": now + timedelta(seconds=5),
                                         "expiration_date": exps[new]})])
    r = await _restart(env, reader, kill)
    assert {i.key: i.expiration for i in r.inherited()} == exps
    env.clock.advance(20)
    res = await r.run()
    assert not kill.calls and res.unknown_orders == [] and res.inherited_adopted == ["o-77"]
    assert {i.key: i.order_id for i in r.inherited()} == {old: None, new: "o-77"}


async def test_single_expired_inherited_row_is_still_readopted(env: Env) -> None:
    key = await _inflight_row(env)
    now = env.clock.now()
    await env.storage.persist_intent_now(
        intent("100", side=Side.NO, qty=552, price=0.905,
               expiration=now - timedelta(seconds=10)).model_copy(
            update={"intent_id": env.storage.orders[str(key)].intent_id}))
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [])
    reader.push([], [order_info("o-77", "100", side=Side.NO, qty=552, price=0.905)
                     .model_copy(update={"created_at": now + timedelta(seconds=5)})])
    r = await _restart(env, reader, kill)
    env.clock.advance(20)
    res = await r.run()
    assert not kill.calls and res.inherited_adopted == ["o-77"]
