"""Real SigWriteClient against the mock SIG server (ASGI, no network) with injected
faults: same-key polling on REQUEST_IN_FLIGHT, replay after 502, batch resume. Proves
the faster retry schedule never double-places."""

from __future__ import annotations

import random
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import httpx
import pytest
from pydantic import SecretStr

from sigcup.clients._sig_write import OrderPayload, SigWriteClient
from sigcup.clients.sig_client import SigHttp
from sigcup.core.clock import FakeClock
from sigcup.core.models import Action, KeyName, Side
from sigcup.mock import FaultKind, MockConfig, MockState, create_app

T0 = datetime(2026, 10, 1, 16, 0, tzinfo=UTC)
EX, EX2, EX3 = "1010", "1011", "1012"


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.now += s


@pytest.fixture
def state() -> MockState:
    return MockState(MockConfig(seed_market_maker=False), clock=FakeClock(T0).now)


@pytest.fixture
async def writer(state: MockState) -> AsyncIterator[tuple[SigWriteClient, FakeTime]]:
    ft = FakeTime()
    http = SigHttp(key_name=KeyName.SNIPER, api_key=SecretStr("mock-sniper"),
                   base_url="http://mock/api/v1",
                   transport=httpx.ASGITransport(app=create_app(state)),
                   sleep=ft.sleep, monotonic=ft.clock, rng=random.Random(3))
    yield SigWriteClient(http, state.tournament_id), ft
    await http.aclose()


def order(ex: str = EX, price: float = 0.10) -> OrderPayload:
    return OrderPayload(exchange_id=ex, side=Side.YES, action=Action.BUY, quantity=10,
                        price=price)


async def test_in_flight_polled_with_same_key_places_once(
    writer: tuple[SigWriteClient, FakeTime], state: MockState
) -> None:
    w, ft = writer
    state.faults.inject(FaultKind.REQUEST_IN_FLIGHT, 2, path="/orders")
    ack = await w.place_order(order(), uuid.uuid4())
    assert ack.order_id is not None
    assert ft.sleeps == [1.5, 3.0]  # seconds, not 2 x 90 s
    assert len(state.engine.open_orders()) == 1


async def test_502_placed_then_replay_places_once(
    writer: tuple[SigWriteClient, FakeTime], state: MockState
) -> None:
    w, _ = writer
    state.faults.inject(FaultKind.ORDER_STATUS_UNKNOWN, path="/orders")
    key = uuid.uuid4()
    ack = await w.place_order(order(), key)
    assert ack.order_id is not None
    assert len(state.engine.open_orders()) == 1  # same-key retry did not duplicate
    again = await w.place_order(order(), key)  # a later replay is a pure lookup
    assert again.order_id == ack.order_id and len(state.engine.open_orders()) == 1


async def test_batch_partial_resumes_same_key_without_duplicates(
    writer: tuple[SigWriteClient, FakeTime], state: MockState
) -> None:
    w, _ = writer
    state.faults.inject(FaultKind.BATCH_PARTIAL, path="/orders/batch", after_items=1)
    res = await w.place_batch([order(EX), order(EX2), order(EX3)], uuid.uuid4())
    assert res.complete and res.attempts == 2
    assert all(it.ok for it in res.items)
    assert len(state.engine.open_orders()) == 3


async def test_in_flight_on_batch_then_replay(
    writer: tuple[SigWriteClient, FakeTime], state: MockState
) -> None:
    w, ft = writer
    state.faults.inject(FaultKind.REQUEST_IN_FLIGHT, 1, path="/orders/batch")
    res = await w.place_batch([order(EX), order(EX2)], uuid.uuid4())
    assert res.complete and ft.sleeps == [1.5]
    assert len(state.engine.open_orders()) == 2
