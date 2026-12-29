"""Executor (2026-10-03): a cancel that finds our "resting" order already closed asks
for an early, debounced reconciliation; risk-reducing placements (recycler sell-backs)
take URGENT account-budget priority, opening orders HIGH."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from sigcup.clients._sig_write import CancelResult
from sigcup.clients.sig_client import default_priority, placement_priority
from sigcup.clients.sig_errors import NotFound
from sigcup.core.models import ResyncRequired
from sigcup.core.ratelimit import Priority, current_priority
from sigcup.execution.executor import ExecutorPolicy
from tests.bots.test_recycler import make
from tests.risk.fakes import Env, ack, intent, make_env

REASON = "account_cancel_found_closed"


@pytest.fixture
def env(tmp_path: Path) -> Env:
    e = make_env(tmp_path)
    for ex in ("100", "101"):
        e.fv.set(ex, 0.5)
    return e


async def _drain() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


def reasons(sub: Any) -> list[str]:
    out = []
    while (e := sub.get_nowait()) is not None:
        assert isinstance(e, ResyncRequired) and e.market_id is None
        out.append(e.reason)
    return out


async def _resting(env: Env, order_id: str, ex: str = "100") -> None:
    env.client.script("place_order", ack(ex, order_id=order_id, open_=True))
    _, rec = await env.gateway.submit(intent(ex))
    assert rec is not None and rec.order_id == order_id


async def test_not_found_on_resting_order_requests_reconciliation(env: Env) -> None:
    sub = env.bus.subscribe(ResyncRequired)
    await _resting(env, "61")
    env.client.script("cancel_order", NotFound(404, "NOT_FOUND"))
    assert not await env.gateway.cancel_order("61", reason="t")
    await _drain()
    assert reasons(sub) == [REASON]  # at once, no delay
    assert env.executor.closed_resyncs == 1
    assert env.book.entry_by_order_id("61") is None  # stops counting as open


async def test_already_closed_409_on_resting_order_requests_reconciliation(env: Env) -> None:
    sub = env.bus.subscribe(ResyncRequired)
    await _resting(env, "62")
    env.client.script("cancel_order", CancelResult(order_id="62", cancelled=False,
                                                   already_closed=True))
    assert not await env.gateway.cancel_order("62", reason="t")
    await _drain()
    assert reasons(sub) == [REASON]


async def test_closed_resync_is_debounced(env: Env) -> None:
    sub = env.bus.subscribe(ResyncRequired)
    for oid, ex in (("71", "100"), ("72", "101"), ("73", "100")):
        await _resting(env, oid, ex)
    env.client.script("cancel_order", NotFound(404, "NOT_FOUND"), NotFound(404, "NOT_FOUND"),
                      NotFound(404, "NOT_FOUND"))
    await env.gateway.cancel_order("71", reason="t")
    await _drain()
    assert reasons(sub) == [REASON]
    env.sleeps.clear()
    env.clock.advance(3)
    await env.gateway.cancel_order("72", reason="t")  # inside the 10 s window
    await env.gateway.cancel_order("73", reason="t")  # joins the pending trailing run
    await _drain()
    assert reasons(sub) == [REASON]  # ONE trailing run for both
    assert env.sleeps and env.sleeps[0] == pytest.approx(7.0)  # at the window's end
    assert env.executor.closed_resyncs == 2


async def test_cancelled_or_unknown_order_requests_nothing(env: Env) -> None:
    sub = env.bus.subscribe(ResyncRequired)
    await _resting(env, "81")
    assert await env.gateway.cancel_order("81", reason="t")  # cancelled by us: clean
    env.client.script("cancel_order", NotFound(404, "NOT_FOUND"))
    assert not await env.gateway.cancel_order("not-ours", reason="t")
    await _drain()
    assert reasons(sub) == []


async def test_closed_resync_can_be_disabled(env: Env) -> None:
    env.executor.policy = ExecutorPolicy(closed_resync=False)
    sub = env.bus.subscribe(ResyncRequired)
    await _resting(env, "91")
    env.client.script("cancel_order", NotFound(404, "NOT_FOUND"))
    await env.gateway.cancel_order("91", reason="t")
    await _drain()
    assert reasons(sub) == []


# ------------------------------------------------------------------- write priority


def test_placement_priority_mapping() -> None:
    assert placement_priority(True) is Priority.URGENT
    assert placement_priority(False) is Priority.HIGH
    # Path defaults unchanged: placement HIGH, cancels URGENT.
    assert default_priority("POST", "/orders/batch") is Priority.HIGH
    assert default_priority("DELETE", "/orders/1") is Priority.URGENT


async def test_opening_order_goes_out_at_high_priority(env: Env) -> None:
    seen: list[Priority | None] = []
    inner = env.client.place_order

    async def spy(order: Any, key: Any) -> Any:
        seen.append(current_priority())
        return await inner(order, key)

    env.client.place_order = spy  # type: ignore[method-assign,assignment]
    await env.gateway.submit(intent())
    assert seen == [Priority.HIGH]
    assert current_priority() is None


async def test_recycler_sell_back_goes_out_at_urgent_priority(tmp_path: Path) -> None:
    h = make(tmp_path)
    seen: list[Priority | None] = []
    inner = h.env.client.place_batch

    async def spy(items: Any, key: Any) -> Any:
        seen.append(current_priority())
        return await inner(items, key)

    h.env.client.place_batch = spy  # type: ignore[method-assign,assignment]
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.rec.step()
    assert len(h.sent) == 1 and h.sent[0].action.value == "sell"
    assert seen == [Priority.URGENT]
    assert current_priority() is None
