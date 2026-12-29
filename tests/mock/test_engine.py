"""Matching-engine semantics: price-time priority, canonicalization, netting, STP, expiry,
balance reservation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from sigcup.core.clock import FakeClock
from sigcup.mock.engine import Engine, EngineError, ParsedOrder
from sigcup.mock.fixtures import generate_universe

EX = "1010"  # a race exchange (index 10 in the generated universe)
T0 = datetime(2026, 10, 1, 16, 0, tzinfo=UTC)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(T0)


@pytest.fixture
def eng(clock: FakeClock) -> Engine:
    e = Engine(generate_universe(), clock=clock.now)
    for p in ("me", "alice", "bob"):
        e.ensure_account(p)
    return e


def order(side: str, action: str, qty: int, price: float | None, **kw: object) -> ParsedOrder:
    exp = kw.get("expiration")
    assert exp is None or isinstance(exp, datetime)
    return ParsedOrder(str(kw.get("ex", EX)), side, action, qty, price, exp)


def test_price_time_priority_and_maker_price(eng: Engine) -> None:
    a1 = eng.place("alice", order("no", "buy", 10, 0.40))  # YES ask 0.60
    b1 = eng.place("bob", order("no", "buy", 10, 0.45))  # YES ask 0.55 (better)
    a2 = eng.place("alice", order("no", "buy", 10, 0.45))  # same price, later
    me = eng.place("me", order("yes", "buy", 15, 0.60))
    assert me.traded == 15 and me.status == "filled"
    assert b1.status == "filled" and a2.remaining == 5 and a1.remaining == 10
    assert me.total_cost == pytest.approx(15 * 0.55)  # executes at maker price
    assert eng.order_response(me)["fillPrice"] == pytest.approx(0.55)


def test_tick_validation(eng: Engine) -> None:
    with pytest.raises(EngineError) as ei:
        eng.parse_order(
            {"exchangeId": EX, "side": "yes", "action": "buy", "quantity": 1, "price": 0.503}
        )
    assert ei.value.status == 400 and ei.value.code == "VALIDATION_ERROR"
    for bad in ({"quantity": 0}, {"quantity": 1.5}, {"side": "maybe"}, {"price": 0.0}):
        raw = {"exchangeId": EX, "side": "yes", "action": "buy", "quantity": 1, "price": 0.5}
        with pytest.raises(EngineError):
            eng.parse_order({**raw, **bad})
    # market encodings
    assert (
        eng.parse_order(
            {"exchangeId": EX, "side": "yes", "action": "buy", "quantity": 1, "price": 1}
        ).price
        is None
    )
    assert (
        eng.parse_order(
            {"exchangeId": EX, "side": "yes", "action": "sell", "quantity": 1, "price": 0}
        ).price
        is None
    )


def test_sell_without_holding_is_canonicalized(eng: Engine) -> None:
    o = eng.place("me", order("yes", "sell", 10, 0.70))
    resp = eng.order_response(o)
    assert (resp["action"], resp["side"], resp["price"], resp["quantity"]) == ("buy", "no", 0.3, 10)
    bids, asks = eng.book_levels(EX)
    assert asks == [{"price": 0.7, "quantity": 10.0}] and not bids


def test_backed_sell_reports_sell_and_closes(eng: Engine) -> None:
    eng.place("alice", order("no", "buy", 10, 0.40))  # ask 0.60
    eng.place("me", order("yes", "buy", 10, 0.60))
    assert eng.net_quantity("me", EX) == 10
    eng.place("bob", order("yes", "buy", 10, 0.65))  # bid 0.65
    bal = eng.state.accounts["me"].balance
    o = eng.place("me", order("yes", "sell", 10, 0.65))
    resp = eng.order_response(o)
    assert (resp["action"], resp["side"]) == ("sell", "yes")
    assert eng.net_quantity("me", EX) == 0
    assert eng.state.accounts["me"].balance == pytest.approx(bal + 10 * 0.65)


def test_netting_pays_one_per_pair(eng: Engine) -> None:
    eng.place("alice", order("no", "buy", 10, 0.40))  # ask 0.60
    eng.place("me", order("yes", "buy", 10, 0.60))  # pay 6.0
    assert eng.state.accounts["me"].balance == pytest.approx(100_000 - 6.0)
    eng.place("bob", order("yes", "buy", 10, 0.62))  # bid 0.62 => NO at 0.38
    eng.place("me", order("no", "buy", 10, 0.38))  # pay 3.8, net 10 pairs -> +10
    assert eng.net_quantity("me", EX) == 0
    assert eng.state.accounts["me"].balance == pytest.approx(100_000 - 6.0 - 3.8 + 10)


def test_self_trade_prevention(eng: Engine) -> None:
    mine = eng.place("me", order("no", "buy", 10, 0.45))  # my ask 0.55
    eng.place("alice", order("no", "buy", 5, 0.44))  # alice ask 0.56
    o = eng.place("me", order("yes", "buy", 20, 0.60))
    assert o.traded == 5  # filled alice only
    assert o.terminal_reason == "SelfTradePrevented" and not o.is_open
    assert mine.is_open and mine.remaining == 10


def test_expiry_filtered_at_read_time(eng: Engine, clock: FakeClock) -> None:
    exp = clock.now() + timedelta(seconds=60)
    o = eng.place("me", order("yes", "buy", 10, 0.10, expiration=exp))
    assert eng.book_levels(EX)[0] == [{"price": 0.1, "quantity": 10.0}]
    assert eng.next_expiry_at(EX) == exp
    clock.advance(61)
    assert eng.book_levels(EX)[0] == []
    assert o.status == "expired" and eng.available("me") == pytest.approx(100_000)


def test_reserve_full_blocks_overcommit(eng: Engine) -> None:
    eng.ensure_account("me").balance = 100.0
    eng.place("me", order("yes", "buy", 100, 0.6))  # reserves 60
    assert eng.available("me") == pytest.approx(40)
    with pytest.raises(EngineError) as ei:
        eng.place("me", order("yes", "buy", 100, 0.5, ex="1011"))
    assert ei.value.code == "INSUFFICIENT_BALANCE"


def test_reserve_none_accepts_and_shrinks_maker(eng: Engine) -> None:
    eng.reserve_mode = "none"
    eng.ensure_account("me").balance = 100.0
    a = eng.place("me", order("yes", "buy", 100, 0.6))
    eng.place("me", order("yes", "buy", 100, 0.6, ex="1011"))  # accepted: nothing reserved
    assert eng.available("me") == pytest.approx(100)
    eng.place("alice", order("no", "buy", 100, 0.4, ex="1011"))  # fills my 1011 bid: -60
    t = eng.place("alice", order("no", "buy", 100, 0.4))  # my 1010 bid can afford only 66
    assert a.traded == 66 and a.quantity == 66 and not a.is_open
    assert t.traded == 66
    assert eng.state.accounts["me"].balance == pytest.approx(100 - 60 - 66 * 0.6)


def test_market_order_fills_and_never_rests(eng: Engine) -> None:
    eng.place("alice", order("no", "buy", 5, 0.40))
    o = eng.place("me", order("yes", "buy", 10, None))
    assert o.traded == 5 and not o.is_open and o.quantity == 5
    assert eng.book_levels(EX) == ([], [])


def test_market_maker_seed_and_requote(eng: Engine) -> None:
    eng.seed_market_maker([EX])
    bids, asks = eng.book_levels(EX)
    assert len(bids) == eng.mm.levels and len(asks) == eng.mm.levels
    assert asks[0]["price"] - bids[0]["price"] == pytest.approx(eng.mm.spread, abs=0.0051)
    eng.requote(EX, 0.30, spread=0.02, levels=1, depth=50)
    bids, asks = eng.book_levels(EX)
    assert bids == [{"price": 0.29, "quantity": 50.0}]
    assert asks == [{"price": 0.31, "quantity": 50.0}]


def test_not_open(eng: Engine, clock: FakeClock) -> None:
    eng.open_at = clock.now() + timedelta(minutes=5)
    with pytest.raises(EngineError) as ei:
        eng.place("me", order("yes", "buy", 1, 0.1))
    assert ei.value.status == 403 and ei.value.code == "FORBIDDEN"
    clock.advance(301)
    eng.place("me", order("yes", "buy", 1, 0.1))
