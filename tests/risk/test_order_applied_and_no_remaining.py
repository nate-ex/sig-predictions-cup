"""2026-10-02 fixes around the bucket bot's first near-ladder fill:

- ``ExposureBook.order_applied_qty``: shares of an order the book applied, whatever the
  source (realtime, REST / reconciliation), each execution once, kept after the order
  closes. Bots check their own fill counters against it.
- SIG signs ``remainingQuantity`` by side (a resting NO order reports it negative): the
  ack parser and the book take the size, so resting NO orders count as exposure (they
  used no per-race room until the next reconciliation: deep buckets were placed twice).
"""

from __future__ import annotations

import uuid
from datetime import timedelta
from pathlib import Path

import pytest

from sigcup.clients.sig_parse import parse_order_ack
from sigcup.core.models import Fill, OrderStatus, Side
from tests.risk.fakes import T0, Env, intent, make_env


@pytest.fixture
def env(tmp_path: Path) -> Env:
    e = make_env(tmp_path)
    e.mapping.add("1072")
    return e


def buy_no(env: Env, order_id: str, qty: int, price: float, *,
           remaining: float | None = None) -> uuid.UUID:
    key = uuid.uuid4()
    env.book.reserve(intent("1072", side=Side.NO, qty=qty, price=price, strategy="bucket"),
                     key, family="bucket", bucket="bucket", risk_reducing=False, paper=False)
    env.book.set_status(key, OrderStatus.SENT)
    env.book.update_from_response(key, order_id=order_id, open_=True, traded=0.0,
                                  remaining=remaining, status=OrderStatus.RESTING)
    return key


def rest_fill(order_id: str, qty: float, yes_price: float, secs: float = 60) -> Fill:
    return Fill(fill_id="f1", order_id=order_id, exchange_id="1072", market_id="m1072",
                side=Side.NO, price=yes_price, quantity=qty,
                executed_at=T0 + timedelta(seconds=secs))


def test_order_applied_qty_counts_a_reconciliation_fill_on_a_closed_order(env: Env) -> None:
    key = buy_no(env, "1688653", 571, 0.875)
    assert env.book.order_applied_qty("1688653") == 0.0
    # Reconciliation: the order is no longer open at SIG (closed in the book), then its
    # REST fill explains the position drift and is force-applied.
    env.book.close_entry(key, OrderStatus.CANCELLED)
    f = rest_fill("1688653", 571, 0.125)
    assert env.book.apply_fill(f, force=True)
    assert env.book.order_applied_qty("1688653") == pytest.approx(571)
    assert env.book.position_qty("1072") == pytest.approx(-571)
    assert env.book.position_side_cost("1072", Side.NO) == pytest.approx(571 * 0.875)
    assert env.book.position_side_cost("1072", Side.YES) == 0.0
    # The realtime copy of the same execution arrives late: nothing is added.
    late = f.model_copy(update={"fill_id": None, "origin": "realtime",
                                "executed_at": f.executed_at - timedelta(milliseconds=4)})
    assert not env.book.apply_fill(late)
    assert not env.book.apply_fill(f, force=True)
    assert env.book.order_applied_qty("1688653") == pytest.approx(571)
    assert env.book.order_applied_qty("unknown") == 0.0


def test_order_applied_qty_adds_partial_pieces(env: Env) -> None:
    buy_no(env, "o1", 500, 0.80)
    assert env.book.apply_fill(rest_fill("o1", 200, 0.20, 60).model_copy(
        update={"fill_id": None, "origin": "realtime"}))
    assert env.book.apply_fill(rest_fill("o1", 300, 0.20, 61).model_copy(
        update={"fill_id": "f2"}))
    assert env.book.order_applied_qty("o1") == pytest.approx(500)


def test_ack_parser_takes_the_size_of_a_signed_remaining_quantity() -> None:
    raw = {"orderId": 1688662, "exchangeId": 1072, "open": True, "remainingQuantity": -877,
           "action": "buy", "side": "no", "price": 0.855, "quantity": 877,
           "quantityTraded": 0, "totalCost": 0}
    assert parse_order_ack(raw).remaining_quantity == pytest.approx(877)
    assert parse_order_ack({**raw, "remainingQuantity": 877}).remaining_quantity == 877
    del raw["remainingQuantity"]
    assert parse_order_ack(raw).remaining_quantity is None


def test_resting_no_order_with_negative_remaining_counts_as_exposure(env: Env) -> None:
    # Before the fix the entry kept remaining = -32854 -> live remaining 0 -> the order
    # used no capital-at-risk / per-race room.
    key = buy_no(env, "1688347", 32_854, 0.685, remaining=-32_854.0)
    e = env.book.orders[key]
    assert e.remaining == pytest.approx(32_854)
    assert e.live_remaining(env.clock.now()) == pytest.approx(32_854)
    assert env.book.snapshot().exchange_cost["1072"] == pytest.approx(32_854 * 0.685)
