"""ExposureBook: policy section 3 definitions, fills, netting, expiry, spend."""

from __future__ import annotations

import uuid
from datetime import timedelta
from pathlib import Path

import pytest

from sigcup.core.models import Action, Fill, KeyName, OrderStatus, Party, Side
from sigcup.risk.exposure import EXPIRY_GRACE_S, ExposureBook, apply_buy
from tests.risk.fakes import T0, Env, intent, make_env, position


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return make_env(tmp_path)


def reserve(env: Env, it: object, *, family: str = "sniper", rr: bool = False,
            paper: bool = False) -> uuid.UUID:
    key = uuid.uuid4()
    env.book.reserve(it, key, family=family, bucket=family, risk_reducing=rr,  # type: ignore[arg-type]
                     paper=paper)
    return key


def fill(ex: str, side: Side, price: float, qty: float, *, order_id: str | None = None,
         fill_id: str | None = None, minutes: float = 1) -> Fill:
    return Fill(fill_id=fill_id or str(uuid.uuid4()), order_id=order_id, exchange_id=ex,
                market_id=f"m{ex}", side=side, price=price, quantity=qty,
                executed_at=T0 + timedelta(minutes=minutes))


def test_apply_buy_open_add_net_and_flip() -> None:
    q, c, r, n = apply_buy(0, 0, Side.YES, 10, 0.4)
    assert (q, c, r, n) == (10, pytest.approx(4.0), 0, 0)
    q, c, r, n = apply_buy(q, c, Side.YES, 10, 0.5)
    assert q == 20 and c == pytest.approx(9.0)
    # buy NO 5 @0.30: nets 5 pairs, avg 0.45 -> realized 5*(1-0.45-0.30)=1.25
    q, c, r, n = apply_buy(q, c, Side.NO, 5, 0.30)
    assert q == 15 and c == pytest.approx(6.75) and r == pytest.approx(1.25) and n == 5
    # flip: buy NO 20 @0.5 -> nets 15, opens 5 NO at 0.5
    q, c, r, n = apply_buy(q, c, Side.NO, 20, 0.5)
    assert q == -5 and c == pytest.approx(2.5) and n == 15
    q, c, _, _ = apply_buy(q, c, Side.YES, 5, 0.5)
    assert q == 0 and c == 0


def test_position_cost_yes_and_no(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40), position("200", -50, 30)], T0)
    v = env.book.view()
    assert v.capital_at_risk == pytest.approx(70)
    # D market YES +40; R market NO is +1 -> +30
    assert v.d_delta == pytest.approx(70)
    assert v.exchange_worst_cost == {"100": pytest.approx(40), "200": pytest.approx(30)}


def test_covered_orders_add_no_notional(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40)], T0)
    # sell yes 60 @0.70 == buy no 60 @0.30, fully backed -> covered
    reserve(env, intent(action=Action.SELL, price=0.70, qty=60), rr=True)
    v = env.book.view()
    assert v.capital_at_risk == pytest.approx(40)
    # a second closing order of 60 can only claim the remaining 40 shares
    it = intent(side=Side.NO, price=0.30, qty=60)
    assert not env.book.is_risk_reducing(it)
    assert env.book.with_intent(it).intent_uncovered == pytest.approx(20 * 0.30)
    assert env.book.is_risk_reducing(intent(side=Side.NO, price=0.30, qty=40))


def test_uncovered_open_orders_count(env: Env) -> None:
    reserve(env, intent(qty=100, price=0.40))
    reserve(env, intent(side=Side.NO, qty=100, price=0.50))
    v = env.book.view()
    assert v.capital_at_risk == pytest.approx(90)
    # worst exchange cost = max(YES side fills 40, NO side fills 50)
    assert v.exchange_worst_cost["100"] == pytest.approx(50)
    # D worst: max(|+40|, |-50|) -> 50
    assert v.abs_d_delta == pytest.approx(50) and v.d_delta == pytest.approx(-50)


def test_unknown_party_counts_fully(env: Env) -> None:
    env.mapping.add("300", party=None)
    env.book.load_positions([position("300", 100, 40), position("101", 100, 10)], T0)
    v = env.book.view()
    assert v.unknown_party_cost == pytest.approx(40)
    assert v.abs_d_delta == pytest.approx(50)
    assert not env.book.party_known("300") and env.book.party_known("101")


def test_expired_orders_stop_counting(env: Env) -> None:
    reserve(env, intent(qty=100, expiration=T0 + timedelta(seconds=30)))
    assert env.book.view().capital_at_risk == pytest.approx(40)
    env.clock.advance(30)  # still counted for EXPIRY_GRACE_S (SIG's clock may lag ours)
    assert env.book.view().capital_at_risk == pytest.approx(40)
    env.clock.advance(EXPIRY_GRACE_S)
    assert env.book.view().capital_at_risk == 0


def test_response_then_fills_no_double_count(env: Env) -> None:
    key = reserve(env, intent(qty=100))
    env.book.update_from_response(key, order_id="o1", open_=True, traded=40, remaining=60,
                                  status=OrderStatus.RESTING)
    # 40 traded but fill not yet applied: virtual fill keeps exposure whole
    assert env.book.view().capital_at_risk == pytest.approx(40)
    assert env.book.expected_positions() == {"100": pytest.approx(40)}
    assert env.book.apply_fill(fill("100", Side.YES, 0.40, 40, order_id="o1"))
    assert env.book.view().capital_at_risk == pytest.approx(40)
    assert env.book.position_qty("100") == 40
    # duplicate fill ignored
    f = fill("100", Side.YES, 0.40, 10, order_id="o1", fill_id="dup")
    assert env.book.apply_fill(f) and not env.book.apply_fill(f)
    # fill beyond reported reduces remaining
    e = env.book.entry_by_order_id("o1")
    assert e is not None and e.remaining == pytest.approx(50)


def test_order_closes_and_spend_moves_to_ledger(env: Env) -> None:
    key = reserve(env, intent(qty=100))
    env.book.update_from_response(key, order_id="o1", open_=False, traded=100, remaining=0,
                                  status=OrderStatus.FILLED)
    assert key in env.book.orders  # waits for the fill
    env.book.apply_fill(fill("100", Side.YES, 0.40, 100, order_id="o1"))
    assert key not in env.book.orders
    assert env.ledger.spend("sniper", "100") == pytest.approx(40)
    assert env.book.view().bucket_spend["sniper"] == pytest.approx(40)
    # a late fill on the closed order is still attributed
    env.book.apply_fill(fill("100", Side.YES, 0.40, 10, order_id="o1"))
    assert env.ledger.spend("sniper") == pytest.approx(44)


def test_sell_fill_uses_order_side(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40)], T0)
    key = reserve(env, intent(action=Action.SELL, price=0.70, qty=50), rr=True)
    env.book.update_from_response(key, order_id="o2", open_=True, traded=0, remaining=50,
                                  status=OrderStatus.RESTING)
    # SIG reports the fill as side yes @0.70 (YES-normalized); we hold the canonical NO buy
    env.book.apply_fill(fill("100", Side.YES, 0.70, 50, order_id="o2"))
    assert env.book.position_qty("100") == 50
    assert env.ledger.data.realized_pnl == pytest.approx(50 * (0.70 - 0.40))


def test_unknown_order_fill_assumed_buy(env: Env) -> None:
    env.book.apply_fill(fill("100", Side.NO, 0.30, 10, order_id="zzz"))
    assert env.book.position_qty("100") == -10


def test_fills_before_snapshot_ignored(env: Env) -> None:
    env.book.load_positions([position("100", 10, 4)], T0 + timedelta(minutes=5))
    assert not env.book.apply_fill(fill("100", Side.YES, 0.4, 10, minutes=4))
    assert env.book.apply_fill(fill("100", Side.YES, 0.4, 10, minutes=6))


def test_skipped_fill_tracked_as_not_applied_and_force_applies_once(env: Env) -> None:
    """A parked realtime fill flushed AFTER a REST adoption that did not include it is
    skipped by the positions_as_of rule; reconciliation must see it as not applied and
    can force it (once) when REST later shows it."""
    env.book.load_positions([], T0 + timedelta(minutes=5))
    f = fill("100", Side.YES, 0.4, 10, minutes=4, order_id="o1")
    assert not env.book.apply_fill(f) and not env.book.fill_applied(f)
    assert env.book.apply_fill(f, force=True) and env.book.fill_applied(f)
    assert env.book.position_qty("100") == 10
    assert not env.book.apply_fill(f, force=True) and not env.book.apply_fill(f)
    assert env.book.position_qty("100") == 10


def test_sniper_lots_tracking(env: Env) -> None:
    key = reserve(env, intent(qty=100))
    env.book.update_from_response(key, order_id="s1", open_=False, traded=100, remaining=0,
                                  status=OrderStatus.FILLED)
    env.book.apply_fill(fill("100", Side.YES, 0.40, 100, order_id="s1"))
    st = env.book.positions["100"]
    assert st.sniper_qty == 100 and st.sniper_cost == pytest.approx(40)
    env.book.apply_fill(fill("100", Side.NO, 0.50, 50))  # non-sniper netting halves lots
    assert st.sniper_qty == pytest.approx(50) and st.sniper_cost == pytest.approx(20)
    env.book.load_positions([position("100", 25, 10)], T0 + timedelta(hours=1))
    assert env.book.positions["100"].sniper_qty == pytest.approx(25)
    env.book.apply_fill(fill("100", Side.NO, 0.5, 25, minutes=90))
    assert env.book.positions["100"].sniper_qty == 0


def test_pnl_inputs(env: Env) -> None:
    key = reserve(env, intent(qty=100))
    env.book.update_from_response(key, order_id="s1", open_=False, traded=100, remaining=0,
                                  status=OrderStatus.FILLED)
    env.book.apply_fill(fill("100", Side.YES, 0.40, 100, order_id="s1"))
    env.book.apply_fill(fill("200", Side.NO, 0.70, 10))  # NO cost 0.30
    marks = {"100": 0.35}
    p = env.book.pnl_inputs(marks.get)
    assert p.unrealized == pytest.approx(-5) and p.sniper_unrealized == pytest.approx(-5)
    assert p.missing_marks == ["200"]


def test_order_update_and_cancel_scope(env: Env) -> None:
    k1 = reserve(env, intent("100", qty=100))
    k2 = reserve(env, intent("101", qty=100, market_id="mX"))
    for k, oid in ((k1, "a"), (k2, "b")):
        env.book.update_from_response(k, order_id=oid, open_=True, traded=0, remaining=100,
                                      status=OrderStatus.RESTING)
    env.book.on_order_update("a", open_=True, quantity_traded=30)
    e = env.book.entry_by_order_id("a")
    assert e is not None and e.remaining == 70 and e.pending_traded == 30
    env.book.on_order_update("zzz", open_=False, quantity_traded=1)  # ignored
    assert env.book.cancel_scope(market_id="mX") == 1
    assert env.book.entry_by_order_id("b") is None
    assert env.book.cancel_scope(exchange_id="100") == 1
    env.book.on_order_update("a", open_=False, quantity_traded=30)


def test_paper_and_external_entries(env: Env) -> None:
    key = reserve(env, intent(qty=100), paper=True)
    env.book.sweep()
    assert key in env.book.orders  # paper entries are released by the executor
    env.book.release(key)
    assert key not in env.book.orders
    env.book.add_external_order(order_id="x1", exchange_id="100", market_id="m100",
                                side=Side.YES, price=0.4, remaining=10, expiration=None)
    v = env.book.view()
    assert v.capital_at_risk == pytest.approx(4) and "external" not in v.bucket_spend
    assert env.book.market_id_for("100") == "m100"
    assert env.book.market_id_for("nope") == ""


def test_snapshot_model(env: Env) -> None:
    reserve(env, intent(qty=100))
    snap = env.book.snapshot()
    assert snap.capital_at_risk == pytest.approx(40) and snap.strategy_spent["sniper"] == 40


def test_set_status_close_entry_and_release_unknown_keys(env: Env) -> None:
    k = uuid.uuid4()
    env.book.set_status(k, OrderStatus.UNKNOWN)
    env.book.close_entry(k, OrderStatus.CANCELLED)
    env.book.update_from_response(k, order_id=None, open_=True, traded=0, remaining=None,
                                  status=OrderStatus.RESTING)
    env.book.bind_order_id(k, "q")
    key = reserve(env, intent(qty=10))
    env.book.update_from_response(key, order_id="r", open_=True, traded=0, remaining=None,
                                  status=OrderStatus.RESTING)
    assert env.book.orders[key].remaining == 10
    env.book.release(key)
    assert env.book.entry_by_order_id("r") is None


def test_book_without_ledger(env: Env) -> None:
    b = ExposureBook(env.mapping, env.clock)
    b.load_positions([position("100", 0, 0)], T0)
    assert b.positions == {}
    assert env.mapping.party("100") is Party.DEM
    assert KeyName.SNIPER.value == "sniper"


def test_d3_sniper_exclusion_is_entry_spread_only(env: Env) -> None:
    """Nate's D3: only the spread paid at entry is excluded; later moves count."""
    key = reserve(env, intent(qty=100))
    env.book.update_from_response(key, order_id="s1", open_=False, traded=100, remaining=0,
                                  status=OrderStatus.FILLED)
    env.book.apply_fill(fill("100", Side.YES, 0.40, 100, order_id="s1"))
    first = env.book.pnl_inputs(lambda _ex: 0.36)  # SIG mid right after fill: -4 spread
    assert first.unrealized == pytest.approx(-4.0)
    assert first.sniper_unrealized == pytest.approx(-4.0)
    later = env.book.pnl_inputs(lambda _ex: 0.20)  # the market then falls 16 points
    assert later.unrealized == pytest.approx(-20.0)
    assert later.sniper_unrealized == pytest.approx(-4.0)  # still only the entry spread
    # hourly value = total - excluded = -16: the real move counts toward the stop
    assert later.unrealized - later.sniper_unrealized == pytest.approx(-16.0)


def test_same_execution_from_realtime_and_rest_counts_once(env: Env) -> None:
    """16:47 incident: recon force-applied the REST copy (fill id, different price
    convention), then the parked realtime copy arrived: must not double count."""
    key = reserve(env, intent(qty=240))
    env.book.update_from_response(key, order_id="783502", open_=True, traded=0,
                                  remaining=240, status=OrderStatus.RESTING)
    rest = Fill(fill_id="9001", order_id="783502", exchange_id="100", market_id="m100",
                side=Side.YES, price=0.625, quantity=240,
                executed_at=T0 + timedelta(minutes=1, seconds=0.4))
    rt = Fill(fill_id=None, order_id="783502", exchange_id="100", market_id="m100",
              side=Side.YES, price=0.375, quantity=240,
              executed_at=T0 + timedelta(minutes=1))
    assert env.book.apply_fill(rest, force=True)
    assert env.book.fill_applied(rt)
    assert not env.book.apply_fill(rt)
    assert env.book.positions["100"].qty == pytest.approx(240)
    # and the other order of arrival
    key2 = reserve(env, intent(ex="101", qty=50))
    env.book.update_from_response(key2, order_id="o2", open_=True, traded=0, remaining=50,
                                  status=OrderStatus.RESTING)
    rt2 = rt.model_copy(update={"order_id": "o2", "exchange_id": "101", "quantity": 50})
    rest2 = rest.model_copy(update={"order_id": "o2", "exchange_id": "101", "quantity": 50,
                                    "fill_id": "9002"})
    assert env.book.apply_fill(rt2)
    assert env.book.fill_applied(rest2) and not env.book.apply_fill(rest2, force=True)
    assert env.book.positions["101"].qty == pytest.approx(50)


def test_partial_pieces_of_one_order_are_not_confused(env: Env) -> None:
    """14:17 incident: order filled 528 then 222; the REST copy of the 222 piece must not
    be treated as already applied because the 528 piece was applied via realtime."""
    key = reserve(env, intent(side=Side.NO, qty=750, price=0.84))
    env.book.update_from_response(key, order_id="882117", open_=True, traded=0,
                                  remaining=750, status=OrderStatus.RESTING)
    rt528 = Fill(fill_id=None, order_id="882117", exchange_id="100", market_id="m100",
                 side=Side.NO, price=0.16, quantity=528, executed_at=T0 + timedelta(minutes=1))
    rest222 = Fill(fill_id="77", order_id="882117", exchange_id="100", market_id="m100",
                   side=Side.NO, price=0.16, quantity=222,
                   executed_at=T0 + timedelta(minutes=1, seconds=27))
    assert env.book.apply_fill(rt528)
    assert not env.book.fill_applied(rest222)
    assert env.book.apply_fill(rest222, force=True)
    assert env.book.positions["100"].qty == pytest.approx(-750)
