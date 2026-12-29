"""Fills of our SELL orders reduce the held side (2026-10-01 14:28 incident, exchange 979).

SIG fills carry ``side`` but no buy/sell action; the direction must come from our order
(canonical BUY side from the reservation / the ack). A backed ``sell no q@p`` is
``buy yes q@(1-p)`` and nets against the NO holding.
"""

from __future__ import annotations

import uuid
from datetime import timedelta
from pathlib import Path

import pytest

from sigcup.core.models import Action, Fill, OrderStatus, Side
from sigcup.risk.exposure import PARK_MAX_S
from tests.risk.fakes import T0, Env, intent, make_env, position


@pytest.fixture
def env(tmp_path: Path) -> Env:
    e = make_env(tmp_path)
    e.mapping.add("979")
    return e


def sell(env: Env, ex: str, side: Side, qty: int, price: float, *,
         rr: bool = True) -> uuid.UUID:
    key = uuid.uuid4()
    env.book.reserve(intent(ex, side=side, action=Action.SELL, qty=qty, price=price,
                            strategy="recycler", risk_reducing=rr),
                     key, family="recycler", bucket="recycler", risk_reducing=rr, paper=False)
    env.book.set_status(key, OrderStatus.SENT)
    return key


def ack_sell(env: Env, key: uuid.UUID, order_id: str, *, traded: float = 0.0,
             open_: bool = True, remaining: float | None = None) -> None:
    # A backed sell comes back as action=sell side=<held side>: no canonical BUY override.
    env.book.update_from_response(key, order_id=order_id, open_=open_, traded=traded,
                                  remaining=remaining, status=OrderStatus.RESTING if open_
                                  else OrderStatus.FILLED)


def rt(order_id: str | None, ex: str, side: Side, yes_price: float, qty: float,
       secs: float = 90) -> Fill:
    """Realtime copy: no fill id, YES-normalized price."""
    return Fill(order_id=order_id, exchange_id=ex, market_id=f"m{ex}", side=side,
                price=yes_price, quantity=qty, executed_at=T0 + timedelta(seconds=secs),
                origin="realtime")


def rest(f: Fill, fid: str = "f1") -> Fill:
    """REST copy of the same execution (fill id; parse_fill already YES-normalized it)."""
    return f.model_copy(update={"fill_id": fid, "origin": "rest",
                                "executed_at": f.executed_at + timedelta(milliseconds=3)})


def hold_979(env: Env) -> None:
    env.book.load_positions([position("979", -20_000, 500.0)], T0)  # 20,000 NO @ 0.025


# ------------------------------------------------------------------ direction


def test_sell_no_fill_reduces_no_and_realizes(env: Env) -> None:
    hold_979(env)
    key = sell(env, "979", Side.NO, 2_285, 0.13)
    ack_sell(env, key, "s1")
    assert env.book.apply_fill(rt("s1", "979", Side.NO, 0.87, 2_285))
    assert env.book.position_qty("979") == pytest.approx(-17_715)
    assert env.book.positions["979"].cost == pytest.approx(17_715 * 0.025)
    assert env.ledger.data.realized_pnl == pytest.approx(2_285 * (0.13 - 0.025))
    assert env.book.expected_positions()["979"] == pytest.approx(-17_715)


def test_sell_yes_fill_reduces_yes_and_realizes(env: Env) -> None:
    env.book.load_positions([position("100", 1_000, 400.0)], T0)
    key = sell(env, "100", Side.YES, 400, 0.55)
    ack_sell(env, key, "s1")
    # SIG may report the fill side as the held side or the canonical one: same result.
    assert env.book.apply_fill(rt("s1", "100", Side.YES, 0.55, 300))
    assert env.book.apply_fill(rt("s1", "100", Side.NO, 0.55, 100, secs=91))
    assert env.book.position_qty("100") == pytest.approx(600)
    assert env.ledger.data.realized_pnl == pytest.approx(400 * (0.55 - 0.40))


def test_rest_and_realtime_copies_of_a_sell_fill_count_once(env: Env) -> None:
    hold_979(env)
    key = sell(env, "979", Side.NO, 2_285, 0.13)
    ack_sell(env, key, "s1")
    f = rt("s1", "979", Side.NO, 0.87, 2_285)
    assert env.book.apply_fill(f)
    assert not env.book.apply_fill(rest(f))
    assert not env.book.apply_fill(rest(f), force=True)
    assert env.book.position_qty("979") == pytest.approx(-17_715)
    # ... in either order, and per partial piece.
    key2 = sell(env, "979", Side.NO, 2_000, 0.13)
    ack_sell(env, key2, "s2")
    p1, p2 = rt("s2", "979", Side.NO, 0.87, 1_200, 100), rt("s2", "979", Side.NO, 0.87, 800, 101)
    assert env.book.apply_fill(rest(p1, "a"))
    assert env.book.apply_fill(p2)
    assert not env.book.apply_fill(p1)
    assert not env.book.apply_fill(rest(p2, "b"), force=True)
    assert env.book.position_qty("979") == pytest.approx(-15_715)
    assert env.ledger.data.realized_pnl == pytest.approx(4_285 * 0.105)


def test_forced_reconciliation_sell_fill_reduces(env: Env) -> None:
    hold_979(env)
    key = sell(env, "979", Side.NO, 2_285, 0.13)
    ack_sell(env, key, "s1")
    f = rest(rt("s1", "979", Side.NO, 0.87, 2_285, secs=30))
    env.book.load_positions([position("979", -20_000, 500.0)], T0 + timedelta(seconds=60))
    assert not env.book.apply_fill(f)  # predates the snapshot: skipped
    assert env.book.apply_fill(f, force=True)
    assert env.book.position_qty("979") == pytest.approx(-17_715)
    assert not env.book.apply_fill(f, force=True)


# ------------------------------------------------------------------ fill before ack


def test_sell_fill_before_ack_is_parked_then_reduces(env: Env) -> None:
    """The 979 sequence: the taker lifted our offer before SIG's ack arrived."""
    hold_979(env)
    key = sell(env, "979", Side.NO, 2_285, 0.13)
    f = rt("s1", "979", Side.NO, 0.87, 2_285)
    assert not env.book.apply_fill(f)  # not guessed as a BUY of NO
    assert env.book.has_parked("979") and env.book.parked_fills("979") == [f]
    assert env.book.position_qty("979") == pytest.approx(-20_000)
    assert not env.book.fill_applied(f)
    # The ack reports it fully traded; the parked fill is applied with the order's side.
    ack_sell(env, key, "s1", traded=2_285, open_=False, remaining=0)
    assert not env.book.has_parked("979")
    assert env.book.position_qty("979") == pytest.approx(-17_715)
    assert env.book.expected_positions()["979"] == pytest.approx(-17_715)  # no double
    assert env.book.entry_by_order_id("s1") is None  # closed
    assert env.ledger.data.realized_pnl == pytest.approx(2_285 * 0.105)
    assert not env.book.apply_fill(f) and not env.book.apply_fill(rest(f), force=True)


def test_parked_fill_flushed_by_reconciliation_bind(env: Env) -> None:
    hold_979(env)
    key = sell(env, "979", Side.NO, 2_285, 0.13)
    env.book.set_status(key, OrderStatus.UNKNOWN)
    assert not env.book.apply_fill(rt("s1", "979", Side.NO, 0.87, 1_000))
    env.book.bind_order_id(key, "s1")
    assert env.book.position_qty("979") == pytest.approx(-19_000)


def test_parked_fill_expires_to_legacy_fallback(env: Env) -> None:
    hold_979(env)
    sell(env, "979", Side.NO, 2_285, 0.13)
    assert not env.book.apply_fill(rt("zz", "979", Side.NO, 0.87, 100))
    env.clock.advance(PARK_MAX_S + 1)
    env.book.sweep()
    assert not env.book.has_parked("979") and env.book.parked_expired == 1
    assert env.book.position_qty("979") == pytest.approx(-20_100)  # buy of fill.side


def test_unknown_order_without_inflight_applies_immediately(env: Env) -> None:
    hold_979(env)
    assert env.book.apply_fill(rt("zz", "979", Side.NO, 0.87, 100))
    assert env.book.position_qty("979") == pytest.approx(-20_100)


def test_oversized_sell_canonicalized_to_buy(env: Env) -> None:
    """SIG converts a sell larger than holdings into the complement BUY (ack: action=buy
    side=yes price=1-p): it nets the 100 NO held and opens 50 YES."""
    env.book.load_positions([position("979", -100, 2.5)], T0)
    key = sell(env, "979", Side.NO, 150, 0.13, rr=False)
    f = rt("s9", "979", Side.YES, 0.87, 150)
    assert not env.book.apply_fill(f)  # before the ack: parked
    env.book.update_from_response(key, order_id="s9", open_=False, traded=150, remaining=0,
                                  status=OrderStatus.FILLED,
                                  canonical_buy=(Side.YES, 0.87))
    assert env.book.position_qty("979") == pytest.approx(50)
    assert env.book.positions["979"].cost == pytest.approx(50 * 0.87)
    assert env.ledger.data.realized_pnl == pytest.approx(100 * (1 - 0.025 - 0.87))
    assert env.book.order_buy_side("s9") is Side.YES


def test_fill_signed_qty_uses_order_side(env: Env) -> None:
    hold_979(env)
    key = sell(env, "979", Side.NO, 100, 0.13)
    ack_sell(env, key, "s1")
    assert env.book.fill_signed_qty(rt("s1", "979", Side.NO, 0.87, 100)) == 100
    assert env.book.fill_signed_qty(rt("other", "979", Side.NO, 0.87, 100)) == -100
