"""Graceful drain on shutdown (incident 2026-10-01 18:56: a redeploy killed the process
while an order request was in flight; the order filled after the new process started)."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

import pytest

from sigcup.app import App, AppOptions, mock_settings, options_from_args, parse_args
from sigcup.clients._sig_write import OrderPayload
from sigcup.clients.sig_parse import OrderAck
from sigcup.core.models import OrderStatus, RejectReason
from sigcup.execution.executor import SHUTTING_DOWN
from tests.risk.fakes import Env, ack, intent, make_env


@pytest.fixture
def env(tmp_path: Path) -> Env:
    e = make_env(tmp_path)
    e.fv.set("100", 0.5)
    return e


def _block_sends(env: Env) -> asyncio.Event:
    """place_order waits until the returned event is set (a slow SIG write)."""
    release = asyncio.Event()

    async def slow(order: OrderPayload, idempotency_key: uuid.UUID) -> OrderAck:
        await release.wait()
        return ack(order.exchange_id, qty=order.quantity, side=order.side, price=order.price)

    env.client.place_order = slow  # type: ignore[method-assign]
    return release


async def _until(cond: Any) -> None:
    for _ in range(200):
        if cond():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition never became true")


async def test_drain_blocks_new_orders_and_waits_for_in_flight(env: Env) -> None:
    release = _block_sends(env)
    first = asyncio.create_task(env.gateway.submit(intent(qty=10, price=0.40)))
    await _until(lambda: env.executor.in_flight == 1)
    drain = asyncio.create_task(env.executor.drain(timeout_s=5.0, poll_s=0.005))
    await asyncio.sleep(0.02)
    assert not drain.done()  # still waiting for the in-flight order
    # A NEW order while draining: rejected before risk/executor, nothing sent.
    d, rec = await env.gateway.submit(intent(qty=5, price=0.40))
    assert not d.approved and rec is None
    assert d.reasons == [RejectReason.OTHER] and d.detail == "shutting_down"
    release.set()
    assert await drain is True
    d1, rec1 = await first
    assert d1.approved and rec1 is not None and rec1.status is OrderStatus.RESTING
    assert rec1.order_id == "9001"  # the ack was recorded before the drain returned
    assert env.executor.active == 0 and env.executor.in_flight == 0


async def test_executor_rejects_order_that_passed_risk_before_drain(env: Env) -> None:
    """Race: approved by risk, then the drain starts before the send -> SHUTTING_DOWN."""
    d = env.manager.decide(intent(qty=10, price=0.40))
    assert d.approved
    env.executor.start_drain()
    rec = await env.executor.execute(intent(qty=10, price=0.40), d)
    assert rec.status is OrderStatus.REJECTED and rec.error_code == SHUTTING_DOWN
    assert env.client.calls["place_order"] == []


async def test_batch_and_multi_leg_rejected_while_draining(env: Env) -> None:
    env.fv.set("101", 0.5)
    env.executor.start_drain()
    out = await env.gateway.submit_batch([intent(qty=10), intent("101", qty=10)])
    assert all(not d.approved and r is None for d, r in out)
    assert env.client.calls["place_batch"] == []


async def test_drain_deadline_is_respected(env: Env) -> None:
    release = _block_sends(env)
    task = asyncio.create_task(env.gateway.submit(intent(qty=10, price=0.40)))
    await _until(lambda: env.executor.in_flight == 1)
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    assert await env.executor.drain(timeout_s=0.1, poll_s=0.005) is False
    assert 0.09 <= loop.time() - t0 < 1.0
    release.set()
    await task


async def test_drain_returns_at_once_when_idle(env: Env) -> None:
    assert await env.executor.drain(timeout_s=5.0) is True
    assert env.executor.draining


async def test_cancels_still_allowed_while_draining(env: Env) -> None:
    env.executor.start_drain()
    assert await env.gateway.cancel_order("o-1", reason="test") is True


async def test_app_shutdown_drains_executor_first(env: Env, tmp_path: Path) -> None:
    release = _block_sends(env)
    app = App(settings=mock_settings("http://mock/api/v1",
                                     state_file=str(tmp_path / "ks.json")),
              options=AppOptions(target="mock", drain_timeout_s=5.0, telegram=False,
                                 install_signal_handlers=False))
    app.executor = env.executor
    task = asyncio.create_task(env.gateway.submit(intent(qty=10, price=0.40)))
    await _until(lambda: env.executor.in_flight == 1)
    stop = asyncio.create_task(app.shutdown())
    await asyncio.sleep(0.02)
    assert env.executor.draining and not stop.done()
    release.set()
    await stop
    _, rec = await task
    assert rec is not None and rec.status is OrderStatus.RESTING


def test_cli_drain_timeout_flag() -> None:
    _, opts = options_from_args(parse_args(["--mock"]))
    assert opts.drain_timeout_s == 60.0
    _, opts = options_from_args(parse_args(["--mock", "--drain-timeout-s", "20"]))
    assert opts.drain_timeout_s == 20.0
