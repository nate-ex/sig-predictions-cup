"""Bucket bot CPU (2026-10-02): finished orders leave the live-order index at once and
the order list after ``ORDER_RETAIN_S``, so per-tick work does not grow with history;
fills of finished / pruned orders are still counted."""

from __future__ import annotations

import dataclasses
import uuid
from datetime import timedelta
from typing import Any

import pytest

from sigcup.bots import sweep_buckets as sb
from sigcup.bots.sweep_buckets import FILL_EVENT_GRACE_S, ORDER_RETAIN_S, BucketOrder
from sigcup.core.models import Fill, FillEvent, OrderStatus, Side
from tests.bots.test_sweep_buckets import Env


async def _placed_env() -> Env:
    env = Env()
    env.add()
    env.seed()
    await env.run_for(2)
    assert env.bot.orders, env.bot.summary()
    return env


def _history(env: Env, n: int) -> None:
    """``n`` finished (closed) orders, as left behind by a long session."""
    tmpl = env.bot.orders[0]
    for _ in range(n):
        env.bot._track(dataclasses.replace(
            tmpl, record=None, closed=True,
            intent=tmpl.intent.model_copy(update={"intent_id": uuid.uuid4()})))


def _count_live_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls = [0]
    orig = BucketOrder.live

    def live(self: BucketOrder, *a: Any) -> bool:
        calls[0] += 1
        return orig(self, *a)

    monkeypatch.setattr(BucketOrder, "live", live)
    return calls


async def test_per_step_work_does_not_grow_with_history(
        monkeypatch: pytest.MonkeyPatch) -> None:
    small, big = await _placed_env(), await _placed_env()
    _history(big, 5_000)
    calls = _count_live_calls(monkeypatch)
    await small.run_for(3)
    n_small = calls[0]
    calls[0] = 0
    await big.run_for(3)
    assert n_small > 0
    assert calls[0] == n_small  # identical: the 5,000 finished orders are never rescanned
    assert len(big.bot._active) == len(small.bot._active)
    assert len(big.bot.live_orders()) == len(small.bot.live_orders())


async def test_finished_orders_pruned_after_retention_totals_kept() -> None:
    env = await _placed_env()
    _history(env, 300)
    placed = env.bot.summary()["orders_placed"]
    assert placed == len(env.bot.orders)
    await env.run_for(1)
    assert len(env.bot.orders) >= 300  # inside the retention window: kept
    env.clock.advance(ORDER_RETAIN_S + 60)
    await env.bot.step()
    s = env.bot.summary()
    assert env.bot.orders_pruned >= 300 and s["orders_pruned"] == env.bot.orders_pruned
    assert len(env.bot.orders) < 300
    assert s["orders_placed"] >= placed  # lifetime count, not the pruned list


async def test_live_orders_cache_matches_full_scan() -> None:
    env = await _placed_env()
    _history(env, 50)
    now = env.clock.now()
    full = [o for o in env.bot.orders if o.live(now, env.bot._grace)]
    assert env.bot.live_orders(now) == full
    # Inside a tick the list is cached, and every mutation site drops the cache.
    env.bot._in_step = True
    try:
        first = env.bot.live_orders(now)
        o = first[0]
        assert o.record is not None and o.record.order_id
        env.bot._set_record(o, o.record.model_copy(update={"status": OrderStatus.CANCELLED}))
        assert all(x is not o for x in env.bot.live_orders(now))
        assert len(env.bot.live_orders(now)) == len(first) - 1
    finally:
        env.bot._in_step = False


async def test_late_fill_event_for_pruned_order_still_counted() -> None:
    env = await _placed_env()
    o = env.bot.orders[0]
    assert o.record is not None and o.record.order_id
    oid = o.record.order_id
    env.bus.publish_nowait(FillEvent(fill=Fill(
        order_id=None, exchange_id="1077", market_id="m1077", side=Side.NO,
        price=0.5, quantity=1, executed_at=env.clock.now())))  # unrelated, no match
    o.closed = True  # cancelled before the fill was reported
    await env.bot.step()  # leaves the live index now; retention counts from here
    assert o.ended_at is not None
    env.clock.advance(ORDER_RETAIN_S + 60)
    await env.bot.step()
    assert all(x is not o for x in env.bot.orders)
    before = env.bot.summary()["filled_cost"]
    env.bus.publish_nowait(FillEvent(fill=Fill(
        order_id=oid, exchange_id="1077", market_id="m1077", side=Side.NO,
        price=round(1 - o.intent.price, 3), quantity=1000, executed_at=env.clock.now())))
    await env.bot.step()
    assert o.counted_qty == pytest.approx(1000)
    assert env.bot.summary()["filled_cost"] == pytest.approx(
        before + round(1000 * o.intent.price), abs=1)


async def test_book_fill_of_finished_order_synced_on_its_slower_cadence() -> None:
    env = await _placed_env()
    o = env.bot.orders[0]
    assert o.record is not None and o.record.order_id
    applied: dict[str, float] = {}
    env.bot._order_filled = lambda oid: applied.get(oid, 0.0)
    o.closed = True
    await env.run_for(1)  # leaves the live index
    assert o.ended_at is not None and o in env.bot.orders
    applied[o.record.order_id] = 400.0  # reconciliation applied a REST fill
    await env.run_for(sb.FINISHED_SYNC_S + 1)
    assert o.counted_qty == pytest.approx(400.0)
    assert env.bot.fills_from_book >= 1


async def test_reported_traded_on_finished_order_keeps_it_until_counted() -> None:
    env = await _placed_env()
    o = env.bot.orders[0]
    assert o.record is not None
    env.bot._set_record(o, o.record.model_copy(update={
        "status": OrderStatus.CANCELLED, "quantity_traded": 250.0}))
    await env.run_for(FILL_EVENT_GRACE_S + sb.FINISHED_SYNC_S + 2)
    assert o.counted_qty == pytest.approx(250.0)


async def test_parked_fill_replayed_when_its_order_binds() -> None:
    env = await _placed_env()
    o = env.bot.orders[0]
    assert o.record is not None
    late_oid = "o-late-bind"
    env.bus.publish_nowait(FillEvent(fill=Fill(
        order_id=late_oid, exchange_id="1077", market_id="m1077", side=Side.NO,
        price=round(1 - o.intent.price, 3), quantity=10, executed_at=env.clock.now())))
    env.bus.publish_nowait(FillEvent(fill=Fill(
        order_id="someone-else", exchange_id="1", market_id="m1", side=Side.YES,
        price=0.5, quantity=10, executed_at=env.clock.now())))
    env.bot._drain()
    assert env.bot._n_pending_fills == 2
    counted = o.counted_qty
    env.bot._set_record(o, o.record.model_copy(update={"order_id": late_oid}))
    assert o.counted_qty == pytest.approx(counted + 10)
    assert env.bot._n_pending_fills == 1 and "someone-else" in env.bot._pending_fills


def test_active_slack_covers_grace_tunes() -> None:
    assert sb.ACTIVE_SLACK_S >= 60.0
    assert timedelta(seconds=ORDER_RETAIN_S) >= timedelta(hours=1)


class _Rooms:
    def max_qty(self, exchange_id: str, side: Side, price: float) -> float:
        return float("inf")

    def take(self, exchange_id: str, side: Side, price: float, qty: float) -> bool:
        return True


async def test_race_rooms_built_only_when_something_is_placed() -> None:
    env = Env()
    built = [0]

    def factory() -> _Rooms:
        built[0] += 1
        return _Rooms()

    env.bot._race_rooms = factory
    env.add()
    env.seed()
    await env.run_for(2)
    assert env.gw.intents and built[0] >= 1
    n_built, n_batches = built[0], len(env.gw.batches)
    await env.run_for(3)  # fully resting: nothing missing -> no exposure view built
    assert len(env.gw.batches) == n_batches
    assert built[0] == n_built


async def test_race_rooms_build_failure_means_no_precheck() -> None:
    env = Env()

    def broken() -> _Rooms:
        raise RuntimeError("view failed")

    env.bot._race_rooms = broken
    env.add()
    env.seed()
    await env.run_for(1)
    assert env.gw.intents  # as before: no pre-check, the risk manager still enforces
