from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from pydantic import ValidationError

from sigcup.core.models import (
    Action,
    BookLevel,
    BookVersion,
    FairValue,
    Fill,
    KeyName,
    OrderBook,
    OrderIntent,
    RejectReason,
    RiskDecision,
    Side,
    is_on_tick,
    round_to_tick,
)

T0 = datetime(2026, 10, 1, 16, 0, tzinfo=UTC)


def intent(**kw: object) -> OrderIntent:
    base: dict[str, object] = dict(
        bot=KeyName.SNIPER, strategy="sniper", exchange_id="1", market_id="1",
        side=Side.YES, action=Action.BUY, quantity=10, price=0.4,
    )
    base.update(kw)
    return OrderIntent(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("p", "ok"),
    [(0.005, True), (0.995, True), (0.5, True), (0.0, False), (1.0, False),
     (0.0051, False), (0.4325, False), (0.43, True)],
)
def test_tick(p: float, ok: bool) -> None:
    assert is_on_tick(p) is ok


def test_round_to_tick_directions() -> None:
    assert round_to_tick(0.4337, "down") == 0.43
    assert round_to_tick(0.4312, "up") == 0.435
    assert round_to_tick(0.0001, "down") == 0.005
    assert round_to_tick(0.9999, "up") == 0.995


def test_intent_rejects_off_tick_and_market_orders() -> None:
    with pytest.raises(ValidationError):
        intent(price=0.4321)
    with pytest.raises(ValidationError):
        intent(price=1.0)
    with pytest.raises(ValidationError):
        intent(quantity=0)


def test_canonical_sell_is_complement_buy() -> None:
    i = intent(side=Side.YES, action=Action.SELL, price=0.6)
    assert i.canonical() == (Side.NO, 0.4)
    assert i.max_cost == pytest.approx(4.0)


def test_edge_and_yes_price() -> None:
    buy_yes = intent(price=0.40, fair_value=0.50)
    assert buy_yes.edge() == pytest.approx(0.10)
    buy_no = intent(side=Side.NO, price=0.40, fair_value=0.50)  # NO fair = 0.50
    assert buy_no.edge() == pytest.approx(0.10)
    assert buy_no.yes_price == pytest.approx(0.60)
    overpay = intent(price=0.55, fair_value=0.50)
    assert overpay.edge() == pytest.approx(-0.05)


def test_risk_decision_invariants() -> None:
    with pytest.raises(ValidationError):
        RiskDecision(intent_id=uuid4(), approved=True)
    with pytest.raises(ValidationError):
        RiskDecision(intent_id=uuid4(), approved=False)
    ok = RiskDecision(intent_id=uuid4(), approved=True, idempotency_key=uuid4())
    assert ok.approved
    no = RiskDecision(intent_id=uuid4(), approved=False, reasons=[RejectReason.FV_STALE])
    assert no.reasons == [RejectReason.FV_STALE]


def test_book_supersedes() -> None:
    v1 = BookVersion(sequence=10, at=T0)
    v2 = BookVersion(sequence=11, at=T0)
    v1b = BookVersion(sequence=10, at=T0 + timedelta(seconds=1))
    b = lambda v: OrderBook(exchange_id="1", market_id="1", as_of=v)  # noqa: E731
    assert b(v2).supersedes(b(v1))
    assert not b(v1).supersedes(b(v2))
    assert b(v1b).supersedes(b(v1))
    assert not b(v1).supersedes(b(v1))
    assert b(v1).supersedes(b(None))  # unversioned held book always replaced
    assert not b(None).supersedes(b(v1))
    assert b(None).supersedes(None)


def test_book_derived_prices() -> None:
    book = OrderBook(
        exchange_id="1", market_id="1",
        bids=[BookLevel(price=0.575, quantity=100)], asks=[BookLevel(price=0.655, quantity=50)],
    )
    assert book.mid == pytest.approx(0.615)
    assert book.spread == pytest.approx(0.08)
    assert OrderBook(exchange_id="1", market_id="1").mid is None


def test_fill_cost_by_side() -> None:
    f = Fill(order_id="9", exchange_id="1", market_id="1", side=Side.NO, price=0.6,
             quantity=10, executed_at=T0)
    assert f.cost == pytest.approx(4.0)
    assert f.dedupe_key.startswith("9:1:")
    # REST copy (with id, 7-digit fractional time) dedupes with the realtime copy.
    rest = f.model_copy(update={"fill_id": "55", "executed_at": T0.replace(microsecond=123456)})
    rt = f.model_copy(update={"executed_at": T0.replace(microsecond=123000)})
    assert rest.dedupe_key == rt.dedupe_key


def test_fair_value_age_uses_input_ts() -> None:
    fv = FairValue(
        exchange_id="1", p=0.5, confidence=0.9, ts=T0, input_ts=T0 - timedelta(seconds=90)
    )
    assert fv.age_s(T0) == pytest.approx(90)
