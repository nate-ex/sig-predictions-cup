"""Incident 2026-10-01 21:09 ET (false kill on 1062).

The recycler (extra2) sent a closing SELL 140 YES @0.905 on 1062 while we held 140 YES
@0.895. SIG never acked it (the executor gave up: UNKNOWN), the fill arrived over
realtime with an unknown order id (parked), and reconciliation saw ours=140 sig=0 with
two unapplied REST fill candidates but "no attribution" -> KILL.

Root cause: ``_match_orders`` closes UNKNOWN entries without an order id once they are
older than ``unknown_grace_s`` (120 s) -- in the SAME run, right BEFORE ``_explain_drift``.
With no order id, closing dropped the entry without a trace, so the attribution step had
no order of ours to match the fill to. (A rejection after sending -- ``OrderNotSent`` --
dropped it the same way.) Fix: the book remembers such dropped orders for 10 min, and
reconciliation also uses realtime-parked fills as evidence.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.clients._sig_write import BatchResult
from sigcup.clients.sig_errors import OrderNotSent, RequestInFlight
from sigcup.core.models import Action, AlertEvent, AlertLevel, Fill, OrderStatus, Side
from sigcup.ops.reconcile import Reconciler
from sigcup.risk.exposure import UNACKED_KEEP_S
from tests.ops.test_reconcile import FakeKill, FakeReader
from tests.risk.fakes import T0, Env, intent, make_env, position

EX = "1062"
OID = "1295161"
LATE_TITLE = "Position corrected from SIG (our own fill arrived late)"


@pytest.fixture
def env(tmp_path: Path) -> Env:
    e = make_env(tmp_path, live_strategies=frozenset({"sniper", "recycler"}))
    for ex in (EX, "1063"):
        e.mapping.add(ex)
        e.fv.set(ex, 0.90)
    # We hold 140 YES @0.895 (adopted from REST earlier).
    e.book.load_positions([position(EX, 140, 125.3)], T0 - timedelta(minutes=5))
    return e


def closing_sell(qty: int = 140, price: float = 0.905, ex: str = EX) -> Any:
    return intent(ex, side=Side.YES, action=Action.SELL, qty=qty, price=price,
                  strategy="recycler", risk_reducing=True)


async def send_sell(env: Env, outcome: str, qty: int = 140) -> uuid.UUID:
    """The recycler's closing sell through the real gateway -> executor (batch path)."""
    sell = closing_sell(qty)
    if outcome == "still_sent":  # request still in flight: no response at all yet
        d = env.manager.decide(sell)
        assert d.approved and d.idempotency_key is not None
        env.book.set_status(d.idempotency_key, OrderStatus.SENT)
        return d.idempotency_key
    if outcome == "request_in_flight":  # SIG held it under its 90 s lease
        env.client.script("place_batch", RequestInFlight(409, "REQUEST_IN_FLIGHT", "busy"))
        want = OrderStatus.UNKNOWN
    elif outcome == "network_gave_up":  # every same-key retry timed out
        env.client.script("place_batch", *[BatchResult(http_status=0, complete=False,
                                                       error_code="NETWORK_ERROR")] * 3)
        want = OrderStatus.UNKNOWN
    else:  # "not_sent": the transport claimed it never reached SIG
        env.client.script("place_batch", OrderNotSent(0, "NETWORK_NOT_SENT", "pool"))
        want = OrderStatus.REJECTED
    [(d, rec)] = await env.gateway.submit_batch([sell])
    assert d.approved and rec is not None and rec.status is want and rec.order_id is None
    return rec.idempotency_key


def rest_fill(*, oid: str = OID, ex: str = EX, side: Side = Side.YES, qty: float = 140,
              price: float = 0.905, at: datetime, fid: str = "r1") -> Fill:
    return Fill(fill_id=fid, order_id=oid, exchange_id=ex, market_id=f"m{ex}", side=side,
                price=price, quantity=qty, executed_at=at)


def old_buy_fill() -> Fill:
    """The second candidate: our original buy, included in an earlier REST snapshot
    (skipped, so never in the book's applied set)."""
    return rest_fill(oid="1200000", price=0.895, fid="r0", at=T0 - timedelta(minutes=30))


def raw_parked(*, oid: str = OID, ex: str = EX, qty: float = 140, price: float = 0.905,
               at: datetime, **kw: Any) -> dict[str, Any]:
    return {"orderId": int(oid), "exchangeId": ex, "marketId": f"m{ex}", "price": price,
            "quantity": qty, "executedAt": at.isoformat(), **kw}


def make_recon(env: Env, reader: FakeReader, kill: FakeKill,
               parked: list[tuple[dict[str, Any], datetime]] | None = None) -> Reconciler:
    return Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock,
                      storage=env.storage, bus=env.bus, sleep=lambda s: asyncio.sleep(0),
                      parked_fills=(lambda: list(parked)) if parked is not None else None)


def alerts(env: Env, sub: Any) -> list[tuple[AlertLevel, str, str]]:
    out = []
    while (ev := sub.get_nowait()) is not None:
        assert isinstance(ev, AlertEvent)
        out.append((ev.level, ev.title, ev.body))
    return out


def timeline(env: Env) -> datetime:
    """Sell at T0 (21:04:34), fill 90 s later (21:06:04), recon at +158 s (21:07:12)."""
    env.clock.advance(90)
    fill_at = env.clock.now()
    env.clock.advance(68)
    return fill_at


# ------------------------------------------------------------------ the incident


@pytest.mark.parametrize("outcome", ["request_in_flight", "network_gave_up", "not_sent",
                                     "still_sent"])
async def test_incident_closing_sell_ack_never_arrived_adopts(env: Env, outcome: str) -> None:
    sub = env.bus.subscribe(AlertEvent, name="t")
    key = await send_sell(env, outcome)
    fill_at = timeline(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([])  # SIG: position closed
    reader.fills[EX] = [rest_fill(at=fill_at), old_buy_fill()]
    res = await make_recon(env, reader, kill).run("timer")
    assert not kill.calls and not res.killed and res.ok
    assert res.corrected == [EX]
    assert env.book.position_qty(EX) == 0
    assert env.book.order_buy_side(OID) is Side.NO  # bound to our sell, direction known
    assert env.book.recent_unacked(EX) == []  # consumed
    got = alerts(env, sub)
    warn = [a for a in got if a[1] == LATE_TITLE]
    assert warn and warn[0][0] is AlertLevel.WARN and OID in warn[0][2]
    e = env.book.entry_by_order_id(OID)
    assert e is None or e.key == key


async def test_grace_close_happens_before_explanation_in_same_run(env: Env) -> None:
    """Pins the mechanism: the UNKNOWN entry IS closed by this run (grace), and the
    explanation still finds it."""
    key = await send_sell(env, "request_in_flight")
    fill_at = timeline(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    reader.fills[EX] = [rest_fill(at=fill_at)]
    res = await make_recon(env, reader, kill).run()
    assert str(key) in res.closed_orders and res.corrected == [EX] and not kill.calls


async def test_parked_realtime_fill_alone_explains(env: Env) -> None:
    """REST fills projection lags (no REST fill yet); the realtime fill parked with an
    unknown order id (no side in the raw message) is the evidence."""
    await send_sell(env, "request_in_flight")
    fill_at = timeline(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    parked = [(raw_parked(at=fill_at), fill_at)]
    res = await make_recon(env, reader, kill, parked).run()
    assert not kill.calls and res.corrected == [EX]
    assert env.book.position_qty(EX) == 0 and env.book.order_buy_side(OID) is Side.NO
    # The REST copy arriving later is recognized as the same execution (no double count).
    late = rest_fill(at=fill_at)
    assert env.book.fill_applied(late) or not env.book.apply_fill(late)
    assert env.book.position_qty(EX) == 0


async def test_parked_and_rest_copy_are_not_double_counted(env: Env) -> None:
    await send_sell(env, "network_gave_up")
    fill_at = timeline(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    reader.fills[EX] = [rest_fill(at=fill_at)]
    parked = [(raw_parked(at=fill_at), fill_at)]
    res = await make_recon(env, reader, kill, parked).run()
    assert not kill.calls and res.corrected == [EX]


async def test_parked_fill_explains_with_still_pending_order(env: Env) -> None:
    await send_sell(env, "still_sent")
    fill_at = timeline(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    res = await make_recon(env, reader, kill, [(raw_parked(at=fill_at), fill_at)]).run()
    assert not kill.calls and res.corrected == [EX]


# ----------------------------------------------------------- the kill is kept


async def test_no_order_of_ours_still_kills(env: Env) -> None:
    env.clock.advance(158)
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    at = env.clock.now() - timedelta(seconds=60)
    reader.fills[EX] = [rest_fill(at=at)]
    res = await make_recon(env, reader, kill, [(raw_parked(at=at), at)]).run()
    assert kill.calls and res.killed and res.corrected == []


async def test_wrong_exchange_still_kills(env: Env) -> None:
    """Our dropped sell is on 1062; the drift and fill are on 1063."""
    env.book.load_positions([position(EX, 140, 125.3), position("1063", 140, 125.3)],
                            T0 - timedelta(minutes=5))
    await send_sell(env, "request_in_flight")
    fill_at = timeline(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 140, 125.3)])  # 1062 unchanged, 1063 gone
    reader.fills["1063"] = [rest_fill(ex="1063", at=fill_at)]
    parked = [(raw_parked(ex="1063", at=fill_at), fill_at)]
    res = await make_recon(env, reader, kill, parked).run()
    assert kill.calls and res.killed and "1063" in kill.calls[0][0]


async def test_wrong_direction_still_kills(env: Env) -> None:
    """SIG shows MORE YES (280): a fill of our YES sell cannot explain that."""
    await send_sell(env, "request_in_flight")
    fill_at = timeline(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 280, 250.6)])
    reader.fills[EX] = [rest_fill(at=fill_at)]
    res = await make_recon(env, reader, kill, [(raw_parked(at=fill_at), fill_at)]).run()
    assert kill.calls and res.killed


async def test_bigger_size_than_our_order_still_kills(env: Env) -> None:
    env.book.load_positions([position(EX, 300, 268.5)], T0 - timedelta(minutes=5))
    await send_sell(env, "request_in_flight")  # sell 140
    fill_at = timeline(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 100, 89.5)])  # 200 gone
    reader.fills[EX] = [rest_fill(qty=200, at=fill_at)]
    res = await make_recon(env, reader, kill,
                           [(raw_parked(qty=200, at=fill_at), fill_at)]).run()
    assert kill.calls and res.killed


async def test_worse_price_than_our_limit_still_kills(env: Env) -> None:
    await send_sell(env, "request_in_flight")  # sell @0.905 limit
    fill_at = timeline(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    reader.fills[EX] = [rest_fill(price=0.85, at=fill_at)]  # sold below our limit
    res = await make_recon(env, reader, kill,
                           [(raw_parked(price=0.85, at=fill_at), fill_at)]).run()
    assert kill.calls and res.killed


async def test_dropped_order_forgotten_after_keep_window(env: Env) -> None:
    await send_sell(env, "not_sent")
    env.clock.advance(UNACKED_KEEP_S + 1)
    fill_at = env.clock.now() - timedelta(seconds=30)
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    reader.fills[EX] = [rest_fill(at=fill_at)]
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed


async def test_never_sent_order_is_not_evidence(env: Env) -> None:
    """Rejected before reaching the wire (kill switch / persist failure): not ours."""
    env.executor.add_blocker(lambda: True)  # kill engaged between decision and send
    [(d, rec)] = await env.gateway.submit_batch([closing_sell()])
    assert d.approved and rec is not None and rec.status is OrderStatus.REJECTED
    assert not env.client.calls["place_batch"] and env.book.recent_unacked(EX) == []
    fill_at = timeline(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    reader.fills[EX] = [rest_fill(at=fill_at)]
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed


async def test_each_dropped_order_explains_once(env: Env) -> None:
    """A second, identical foreign fill cannot reuse the same dropped order."""
    await send_sell(env, "request_in_flight")
    fill_at = timeline(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    reader.fills[EX] = [rest_fill(at=fill_at)]
    res = await make_recon(env, reader, kill).run()
    assert not kill.calls and res.corrected == [EX]
    # Later: SIG shows another 140 YES sold by an order that is not ours.
    env.book.load_positions([position(EX, 140, 125.3)], env.clock.now())
    env.clock.advance(60)
    reader2, kill2 = FakeReader(), FakeKill()
    reader2.push([])
    reader2.fills[EX] = [rest_fill(oid="1299999", fid="r9", at=env.clock.now())]
    res2 = await make_recon(env, reader2, kill2).run()
    assert kill2.calls and res2.killed


async def test_paper_order_is_not_evidence(tmp_path: Path) -> None:
    env = make_env(tmp_path)  # recycler is PAPER here
    env.mapping.add(EX)
    env.fv.set(EX, 0.90)
    env.book.load_positions([position(EX, 140, 125.3)], T0 - timedelta(minutes=5))
    [(_d, rec)] = await env.gateway.submit_batch([closing_sell()])
    assert rec is not None and rec.status is OrderStatus.PAPER
    fill_at = timeline(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    reader.fills[EX] = [rest_fill(at=fill_at)]
    res = await make_recon(env, reader, kill, [(raw_parked(at=fill_at), fill_at)]).run()
    assert kill.calls and res.killed


# ------------------------------------- dropped order seen RESTING on SIG (open orders)


def rest_open(oid: str = OID, *, ex: str = EX, side: Side = Side.YES,
              action: Action = Action.SELL, qty: float = 140,
              price: float | None = 0.905) -> Any:
    from tests.risk.fakes import order_info

    o = order_info(oid, ex, side=side, action=action, qty=qty, price=price or 0.5)
    return o if price is not None else o.model_copy(update={"price_limit": None})


async def drop_by_grace(env: Env) -> uuid.UUID:
    """UNKNOWN sell closed by an earlier run's grace rule (REST showed nothing yet)."""
    key = await send_sell(env, "request_in_flight")
    env.clock.advance(130)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 140, 125.3)])
    res = await make_recon(env, reader, kill).run()
    assert str(key) in res.closed_orders and not kill.calls
    assert [e.key for e in env.book.recent_unacked(EX)] == [key]
    return key


@pytest.mark.parametrize("rest", [
    {},                    # exact: SELL 140 YES @0.905
    {"qty": 100},          # partially filled already: smaller remaining size
    {"price": None},       # SIG listed it without a limit price
    {"side": Side.NO, "action": Action.BUY, "price": 0.095},  # SIG's canonical form
])
async def test_dropped_order_resting_on_sig_is_readopted(env: Env, rest: dict[str, Any]
                                                         ) -> None:
    key = await drop_by_grace(env)
    sub = env.bus.subscribe(AlertEvent, name="t")
    env.clock.advance(30)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 140, 125.3)], [rest_open(**rest)])
    res = await make_recon(env, reader, kill).run()
    assert not kill.calls and not res.killed and res.unknown_orders == []
    assert res.revived_orders == [OID]
    e = env.book.entry_by_order_id(OID)
    assert e is not None and e.key == key and e.status is OrderStatus.RESTING and e.open
    assert e.remaining == rest.get("qty", 140) and env.book.recent_unacked(EX) == []
    got = alerts(env, sub)
    assert (AlertLevel.WARN, "Re-adopted our own order (ack never arrived)") in [
        (a[0], a[1]) for a in got]
    # Next run: it is simply our resting order (no second WARN, no kill).
    res2 = await make_recon(env, reader, kill).run()
    assert not kill.calls and res2.revived_orders == []


async def test_rejected_after_send_order_resting_on_sig_is_readopted(env: Env) -> None:
    await send_sell(env, "not_sent")
    env.clock.advance(20)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 140, 125.3)], [rest_open()])
    res = await make_recon(env, reader, kill).run()
    assert not kill.calls and res.revived_orders == [OID]


@pytest.mark.parametrize("rest", [
    {"ex": "1063"},                    # wrong exchange
    {"side": Side.NO},                 # SELL NO = canonical buy YES: wrong direction
    {"action": Action.BUY},            # BUY YES: wrong direction
    {"qty": 200},                      # bigger than our 140
    {"price": 0.85},                   # other price
])
async def test_open_order_matching_nothing_of_ours_still_kills(env: Env,
                                                               rest: dict[str, Any]) -> None:
    await drop_by_grace(env)
    env.clock.advance(30)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 140, 125.3)], [rest_open("1299999", **rest)])
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed and res.unknown_orders == ["1299999"]
    assert res.revived_orders == []


async def test_open_order_with_no_order_of_ours_kills(env: Env) -> None:
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 140, 125.3)], [rest_open("1299999")])
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.unknown_orders == ["1299999"]


async def test_dropped_order_too_old_resting_on_sig_kills(env: Env) -> None:
    await drop_by_grace(env)
    env.clock.advance(UNACKED_KEEP_S + 1)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 140, 125.3)], [rest_open()])
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.unknown_orders == [OID]


async def test_one_dropped_order_readopts_only_one_rest_order(env: Env) -> None:
    await drop_by_grace(env)
    env.clock.advance(30)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 140, 125.3)], [rest_open(), rest_open("1299999")])
    res = await make_recon(env, reader, kill).run()
    assert res.revived_orders == [OID] and res.unknown_orders == ["1299999"] and kill.calls


# ------------- incident 2026-10-02 06:59 (false kill on 1021): identical re-offered sell
# The recycler's sell 10 YES (5 min expiry) timed out: no order id, but SIG had created it
# and it filled. After its expiry an identical sell was sent, which rested. The REST open
# order of the SECOND sell fit both in-flight records; the size-only tie-break bound it to
# the FIRST (expired) one, the fill lost its owner -> "ours=10 sig=0" unexplained -> KILL.

OLD_OID, NEW_OID = "1535506", "1538732"
TTL = timedelta(seconds=300)


async def sell_with_expiry(env: Env, outcome: str = "still_sent", qty: int = 10,
                           price: float = 0.905) -> uuid.UUID:
    """A recycler closing sell expiring in 5 min; ``outcome`` as in ``send_sell``."""
    sell = intent(EX, side=Side.YES, action=Action.SELL, qty=qty, price=price,
                  strategy="recycler", risk_reducing=True,
                  expiration=env.clock.now() + TTL)
    if outcome == "still_sent":
        d = env.manager.decide(sell)
        assert d.approved and d.idempotency_key is not None
        env.book.set_status(d.idempotency_key, OrderStatus.SENT)
        return d.idempotency_key
    if outcome == "request_in_flight":
        env.client.script("place_batch", RequestInFlight(409, "REQUEST_IN_FLIGHT", "busy"))
    else:  # "not_sent"
        env.client.script("place_batch", OrderNotSent(0, "NETWORK_NOT_SENT", "pool"))
    [(d, rec)] = await env.gateway.submit_batch([sell])
    assert d.approved and rec is not None and rec.order_id is None
    return rec.idempotency_key


def rest_resting(env: Env, key: uuid.UUID | None = None, oid: str = NEW_OID, *,
                 created_at: datetime | None = None, expiration: datetime | None = None,
                 **kw: Any) -> Any:
    """REST open order as SIG lists it: created now, expiring when record ``key`` does."""
    if key is not None:
        e = env.book.orders.get(key) or next(
            u for u in env.book.recent_unacked(EX) if u.key == key)
        expiration = e.expiration
    return rest_open(oid, **{"qty": 10, **kw}).model_copy(update={
        "created_at": created_at or env.clock.now(), "expiration_date": expiration})


async def replay_1021(env: Env, *, held: float = 10, first: str = "still_sent",
                      ) -> tuple[uuid.UUID, uuid.UUID, datetime, Any]:
    """Sell A at T0 (ack never arrives; filled at +200 s), identical sell B at +310 s
    (A expired), resting on SIG; reconciliation runs at +320 s."""
    env.book.load_positions([position(EX, held, held * 0.895)], T0 - timedelta(minutes=5))
    a = await sell_with_expiry(env, first)
    env.clock.advance(200)
    fill_at = env.clock.now()
    env.clock.advance(110)
    b = await sell_with_expiry(env)
    order = rest_resting(env, b)
    env.clock.advance(10)
    return a, b, fill_at, order


@pytest.mark.parametrize("first", ["still_sent", "request_in_flight"])
async def test_incident_1021_identical_reoffer_binds_new_and_explains_fill(
        env: Env, first: str) -> None:
    a, b, fill_at, order = await replay_1021(env, first=first)
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [order])  # SIG: position sold, the second sell rests
    reader.fills[EX] = [rest_fill(oid=OLD_OID, qty=10, at=fill_at)]
    res = await make_recon(env, reader, kill).run("timer")
    assert not kill.calls and not res.killed and res.ok and res.unknown_orders == []
    bound = env.book.entry_by_order_id(NEW_OID)
    assert bound is not None and bound.key == b and bound.status is OrderStatus.RESTING
    assert res.resolved_unknown == [str(b)] and res.corrected == [EX]
    assert env.book.position_qty(EX) == 0
    assert env.book.order_buy_side(OLD_OID) is Side.NO  # the fill is the FIRST sell's
    old = env.book.entry_by_order_id(OLD_OID)
    assert old is None or old.key == a


async def test_identical_in_flight_orders_bind_by_expiry(env: Env) -> None:
    """Both alive when SIG created the order: the record with the order's expiration
    wins; the other (UNKNOWN) is closed after the grace period and kept as evidence."""
    env.book.load_positions([position(EX, 20, 17.9)], T0 - timedelta(minutes=5))
    a = await sell_with_expiry(env, "request_in_flight")
    env.clock.advance(60)
    b = await sell_with_expiry(env)
    order = rest_resting(env, b)
    env.clock.advance(70)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 20, 17.9)], [order])
    res = await make_recon(env, reader, kill).run()
    assert not kill.calls and res.unknown_orders == []
    bound = env.book.entry_by_order_id(NEW_OID)
    assert bound is not None and bound.key == b
    assert str(a) in res.closed_orders
    assert [e.key for e in env.book.recent_unacked(EX)] == [a]


@pytest.mark.parametrize("stamps", ["sig", "none"])
async def test_single_expired_in_flight_order_still_binds(env: Env, stamps: str) -> None:
    """Ordering, not a filter: the only candidate binds even if it had expired before
    the REST order's ``created_at`` (and with no REST timestamps at all)."""
    env.book.load_positions([position(EX, 10, 8.95)], T0 - timedelta(minutes=5))
    a = await sell_with_expiry(env)
    env.clock.advance(400)
    order = rest_resting(env, expiration=env.clock.now() + TTL)
    if stamps == "none":
        order = order.model_copy(update={"created_at": None, "expiration_date": None})
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 10, 8.95)], [order])
    res = await make_recon(env, reader, kill).run()
    assert not kill.calls and res.unknown_orders == []
    # Bound to it (then swept as expired: the order id is remembered as ours).
    assert res.resolved_unknown == [str(a)] and env.book.was_ours(NEW_OID)


async def test_incident_1021_fill_bigger_than_the_order_still_kills(env: Env) -> None:
    _a, b, fill_at, order = await replay_1021(env, held=20)
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [order])  # 20 gone; each of our sells is 10
    reader.fills[EX] = [rest_fill(oid=OLD_OID, qty=20, at=fill_at)]
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed and res.corrected == []
    bound = env.book.entry_by_order_id(NEW_OID)
    assert bound is not None and bound.key == b  # the bind itself is still right


async def test_incident_1021_wrong_direction_still_kills(env: Env) -> None:
    """SIG shows MORE YES: a fill of our YES sell cannot explain that."""
    _a, _b, fill_at, order = await replay_1021(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 20, 17.9)], [order])
    reader.fills[EX] = [rest_fill(oid=OLD_OID, qty=10, at=fill_at)]
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed and res.corrected == []


async def test_incident_1021_fill_before_the_old_order_existed_still_kills(env: Env) -> None:
    _a, _b, _fill_at, order = await replay_1021(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [order])
    reader.fills[EX] = [rest_fill(oid=OLD_OID, qty=10, at=T0 - timedelta(seconds=60))]
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed and res.corrected == []


@pytest.mark.parametrize("rest", [
    {"price": 0.85},                   # other price
    {"qty": 11},                       # bigger than either record
    {"action": Action.BUY},            # BUY YES: wrong direction
    {"ex": "1063"},                    # other exchange
])
async def test_incident_1021_open_order_matching_no_record_still_kills(
        env: Env, rest: dict[str, Any]) -> None:
    _a, b, fill_at, order = await replay_1021(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [order, rest_resting(env, b, "1299999", **rest)])
    reader.fills[EX] = [rest_fill(oid=OLD_OID, qty=10, at=fill_at)]
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed and res.unknown_orders == ["1299999"]


async def test_two_records_adopt_at_most_two_identical_rest_orders(env: Env) -> None:
    """A third identical REST order has no record of ours left: unknown -> kill."""
    _a, b, _fill_at, order = await replay_1021(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 10, 8.95)],
                [order, rest_resting(env, b, "1299998"), rest_resting(env, b, "1299999")])
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.unknown_orders == ["1299999"]


async def test_dropped_orders_readopt_by_expiry(env: Env) -> None:
    """Same tie-break on the dropped-order path: two identical dropped sells, the REST
    order carries the newer one's expiration."""
    env.book.load_positions([position(EX, 10, 8.95)], T0 - timedelta(minutes=5))
    a = await sell_with_expiry(env, "not_sent")
    env.clock.advance(310)
    b = await sell_with_expiry(env, "not_sent")
    assert [e.key for e in env.book.recent_unacked(EX)] == [a, b]
    order = rest_resting(env, b)
    env.clock.advance(10)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 10, 8.95)], [order])
    res = await make_recon(env, reader, kill).run()
    assert not kill.calls and res.revived_orders == [NEW_OID]
    e = env.book.entry_by_order_id(NEW_OID)
    assert e is not None and e.key == b
    assert [u.key for u in env.book.recent_unacked(EX)] == [a]


async def test_single_expired_dropped_order_is_still_readopted(env: Env) -> None:
    env.book.load_positions([position(EX, 10, 8.95)], T0 - timedelta(minutes=5))
    a = await sell_with_expiry(env, "not_sent")
    env.clock.advance(400)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, 10, 8.95)],
                [rest_resting(env, expiration=env.clock.now() + TTL)])
    res = await make_recon(env, reader, kill).run()
    assert not kill.calls and res.revived_orders == [NEW_OID] and res.unknown_orders == []
    assert a not in [u.key for u in env.book.recent_unacked(EX)]
    assert env.book.was_ours(NEW_OID)  # revived, then swept as expired


# ------------------------------------- an expired order cannot claim a later fill


@pytest.mark.parametrize(("after_expiry_s", "kills"), [(3.0, False), (100.0, True)])
async def test_expired_order_cannot_claim_a_fill_after_expiry(
        env: Env, after_expiry_s: float, kills: bool) -> None:
    env.book.load_positions([position(EX, 10, 8.95)], T0 - timedelta(minutes=5))
    await sell_with_expiry(env)  # expires at T0 + 300 s
    env.clock.advance(300 + after_expiry_s)
    fill_at = env.clock.now()
    env.clock.advance(20)
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    reader.fills[EX] = [rest_fill(oid=OLD_OID, qty=10, at=fill_at)]
    res = await make_recon(env, reader, kill).run()
    assert bool(kill.calls) is kills and res.killed is kills
    assert res.corrected == ([] if kills else [EX])


async def test_parked_fill_without_sig_time_is_not_judged_by_receive_time(env: Env) -> None:
    """A realtime fill with no execution time is stamped with OUR receive time (an upper
    bound; here after the order's expiry): still explained, as before."""
    env.book.load_positions([position(EX, 10, 8.95)], T0 - timedelta(minutes=5))
    await sell_with_expiry(env)
    env.clock.advance(400)
    received = env.clock.now()
    env.clock.advance(20)
    raw = raw_parked(oid=OLD_OID, qty=10, at=received)
    del raw["executedAt"]
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    res = await make_recon(env, reader, kill, [(raw, received)]).run()
    assert not kill.calls and res.corrected == [EX]


# ------------- incident 2026-10-02 07:33 (false kill on 1037): fills read failed
# The recycler's sell NO 662 @0.86 (order id known, resting) filled in full; SIG's position
# went to 0 before the fill reached us, and the REST fills read that would have explained
# it failed with a 5xx -> "ours=-662 sig=0" -> KILL. A failed read is not evidence.

SELL_OID = "1558934"
DEFER_TITLE = "Position drift not judged yet (SIG fills read failed)"


class FlakyReader(FakeReader):
    """``fills_fail``: the fills read raises. ``fail_after``: positions read number
    ``fail_after + 1`` (and later) raises (a confirm pass with no fresh data)."""

    def __init__(self) -> None:
        super().__init__()
        self.fills_fail = False
        self.fail_after: int | None = None

    async def get_positions(self, slug: str | None = None) -> Any:
        if self.fail_after is not None and self.calls >= self.fail_after:
            self.calls += 1
            raise RuntimeError("SIG 503")
        return await super().get_positions(slug)

    async def get_fills(self, **kw: Any) -> list[Fill]:
        if self.fills_fail:
            self.fill_calls.append(kw.get("exchange_id"))
            raise RuntimeError("SIG 503")
        return await super().get_fills(**kw)


async def resting_no_sell(env: Env, *, held: float = 662, qty: int = 662) -> uuid.UUID:
    """We hold ``held`` NO @0.80; the recycler's sell NO ``qty`` @0.86 is acked, resting."""
    from sigcup.clients._sig_write import BatchItemResult
    from tests.risk.fakes import ack

    env.fv.set(EX, 0.14)
    env.book.load_positions([position(EX, -held, held * 0.80)], T0 - timedelta(minutes=5))
    sell = intent(EX, side=Side.NO, action=Action.SELL, qty=qty, price=0.86,
                  strategy="recycler", risk_reducing=True, expiration=env.clock.now() + TTL)
    env.client.script("place_batch", BatchResult(http_status=200, complete=True, items=[
        BatchItemResult(index=0, ok=True, status=200, ack=ack(
            EX, order_id=SELL_OID, qty=qty, side=Side.NO, action=Action.SELL, price=0.86))]))
    [(d, rec)] = await env.gateway.submit_batch([sell])
    assert d.approved and rec is not None and rec.order_id == SELL_OID
    e = env.book.entry_by_order_id(SELL_OID)
    assert e is not None and e.status is OrderStatus.RESTING
    env.clock.advance(140)  # 07:31:11 -> 07:33:33
    return e.key


def no_fill(env: Env, qty: float = 662) -> Fill:
    return rest_fill(oid=SELL_OID, side=Side.NO, qty=qty, price=0.14,
                     at=env.clock.now() - timedelta(seconds=30))


async def test_incident_1037_fills_read_failed_defers_then_explains(env: Env) -> None:
    await resting_no_sell(env)
    sub = env.bus.subscribe(AlertEvent, name="t")
    reader, kill = FlakyReader(), FakeKill()
    reader.push([])  # SIG: position 0, the sell no longer open
    reader.fills_fail = True
    r = make_recon(env, reader, kill)
    res = await r.run("timer")
    assert not kill.calls and not res.killed and res.drift == []
    assert [d.exchange_id for d in res.deferred] == [EX] and res.corrected == []
    assert env.book.position_qty(EX) == -662  # NOT adopted
    assert env.book.drift_deferred == {EX}
    assert [a[0] for a in alerts(env, sub) if a[1] == DEFER_TITLE] == [AlertLevel.WARN]
    assert "deferred" in env.storage.tables["reconciliation_runs"][-1]["detail"]
    # Next run: the read works and the fill of our own order explains the drift.
    env.clock.advance(60)
    reader.fills_fail = False
    reader.fills[EX] = [no_fill(env)]
    res2 = await r.run("timer")
    assert not kill.calls and res2.ok and res2.deferred == [] and res2.corrected == [EX]
    assert env.book.position_qty(EX) == 0 and env.book.drift_deferred == set()
    # A later failed read on a new drift starts a new streak (count reset).
    assert r._deferred == {}


async def test_deferred_drift_cleared_when_the_fill_arrives_by_itself(env: Env) -> None:
    await resting_no_sell(env)
    reader, kill = FlakyReader(), FakeKill()
    reader.push([])
    reader.fills_fail = True
    r = make_recon(env, reader, kill)
    assert (await r.run()).deferred
    env.book.apply_fill(no_fill(env))  # the realtime / REST fill feed catches up
    assert env.book.position_qty(EX) == 0
    env.clock.advance(60)
    res = await r.run()
    assert not kill.calls and res.ok and res.deferred == [] and not res.discrepancies
    assert env.book.drift_deferred == set() and r._deferred == {}


async def test_deferred_drift_kills_after_max_runs(env: Env) -> None:
    await resting_no_sell(env)
    sub = env.bus.subscribe(AlertEvent, name="t")
    reader, kill = FlakyReader(), FakeKill()
    reader.push([])
    reader.fills_fail = True
    r = Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock,
                   storage=env.storage, bus=env.bus, sleep=lambda s: asyncio.sleep(0),
                   defer_max_runs=2)
    for _ in range(2):
        res = await r.run()
        assert not kill.calls and [d.exchange_id for d in res.deferred] == [EX]
        assert env.book.position_qty(EX) == -662
        env.clock.advance(60)
    res = await r.run()
    assert kill.calls and res.killed and res.deferred == []
    assert "1062 ours=-662 sig=0" in kill.calls[0][0]
    assert env.book.position_qty(EX) == 0 and env.book.drift_deferred == set()  # adopted
    assert len([a for a in alerts(env, sub) if a[1] == DEFER_TITLE]) == 1  # one WARN


@pytest.mark.parametrize(("held", "sig"), [
    (1000, 0.0),      # 1,000 gone, our sell is 662: too big
    (662, -1324.0),   # MORE NO at SIG: a fill of our NO sell cannot do that
    (662, 300.0),     # flipped to YES: beyond our sell
])
async def test_fills_read_failed_gap_not_coverable_kills_at_once(
        env: Env, held: float, sig: float) -> None:
    await resting_no_sell(env, held=held)
    reader, kill = FlakyReader(), FakeKill()
    reader.push([position(EX, sig, abs(sig) * 0.8)] if sig else [])
    reader.fills_fail = True
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed and res.deferred == []
    assert env.book.drift_deferred == set()


async def test_fills_read_failed_without_own_orders_kills_at_once(env: Env) -> None:
    env.book.load_positions([position(EX, -662, 529.6)], T0 - timedelta(minutes=5))
    env.clock.advance(140)
    reader, kill = FlakyReader(), FakeKill()
    reader.push([])
    reader.fills_fail = True
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed and res.deferred == []


async def test_fills_read_failed_partial_fill_of_resting_order_defers(env: Env) -> None:
    """The sell still rests with 300 left; SIG shows -300: 362 can be its fill. A gap
    beyond what left the order (SIG shows -200) is not coverable."""
    await resting_no_sell(env)
    reader, kill = FlakyReader(), FakeKill()
    still = rest_open(SELL_OID, side=Side.NO, qty=300, price=0.86)
    reader.push([position(EX, -300, 240.0)], [still])
    reader.fills_fail = True
    res = await make_recon(env, reader, kill).run()
    assert not kill.calls and [d.exchange_id for d in res.deferred] == [EX]
    reader2, kill2 = FlakyReader(), FakeKill()
    reader2.push([position(EX, -200, 160.0)], [still])
    reader2.fills_fail = True
    res2 = await make_recon(env, reader2, kill2).run()
    assert kill2.calls and res2.killed


@pytest.mark.parametrize(("held", "kills"), [(662, False), (1000, True)])
async def test_confirm_read_failed_defers_only_a_coverable_drift(
        env: Env, held: float, kills: bool) -> None:
    """First pass: fills read fine but (projection lag) nothing explains; the confirm
    pass's REST read raises. Coverable by our own sell -> since 10-02 18:53 explained on
    the first pass by our own order (SIG adopted, no confirm pass needed); else kill as
    before."""
    await resting_no_sell(env, held=held)
    reader, kill = FlakyReader(), FakeKill()
    reader.push([])
    reader.fail_after = 1
    res = await make_recon(env, reader, kill).run()
    assert bool(kill.calls) is kills and res.killed is kills
    assert res.deferred == []
    assert res.corrected == ([] if kills else [EX])
    assert env.book.position_qty(EX) == 0


# ------------------------ own orders, SIG's fills list lagging (963, 10-02 18:53 ET)


async def resting_no_buy(env: Env, oid: str, qty: int, price: float) -> uuid.UUID:
    """Our bucket BUY of NO ``qty`` @``price``, acked with ``oid`` and resting (reserved on
    the book directly: the test env's risk limits are far below the live ones)."""
    env.mapping.add(EX)
    key = uuid.uuid4()
    env.book.reserve(intent(EX, side=Side.NO, action=Action.BUY, qty=qty, price=price,
                            strategy="bucket", expiration=env.clock.now() + timedelta(hours=2)),
                     key, family="bucket", bucket="bucket", risk_reducing=False, paper=False)
    env.book.set_status(key, OrderStatus.SENT)
    env.book.update_from_response(key, order_id=oid, open_=True, traded=0, remaining=qty,
                                  status=OrderStatus.RESTING)
    return key


async def replay_963(env: Env) -> None:
    """The 0.76 rung (72,631) and a near-ladder order (11,087) both fill on SIG; the
    near-ladder order's re-price cancel answers NOT_FOUND (closed, 0 traded as far as we
    know) and the rung vanishes from REST; SIG's fills list shows none of it."""
    env.book.load_positions([], T0 - timedelta(minutes=5))
    near = await resting_no_buy(env, "3098866", 11_087, 0.79)
    rung = await resting_no_buy(env, "3361059", 72_631, 0.76)
    env.clock.advance(600)
    env.book.close_entry(near, OrderStatus.CANCELLED, uncertain=True)  # NOT_FOUND
    env.book.close_entry(rung, OrderStatus.CANCELLED, uncertain=True)  # vanished


async def test_incident_963_own_orders_explain_drift_when_fills_list_lags(env: Env) -> None:
    await replay_963(env)
    sub = env.bus.subscribe(AlertEvent, name="t")
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, -83_718, 63_947.6)])
    reader.fills[EX] = []  # read succeeds, SIG's list is missing the fills
    res = await make_recon(env, reader, kill).run()
    assert not kill.calls and not res.killed and res.corrected == [EX]
    assert env.book.position_qty(EX) == -83_718
    assert any("SIG's fills list lags" in t for _, t, _ in alerts(env, sub))
    # Each closed order explains once: a second, new gap is not covered again.
    reader2 = FakeReader()
    reader2.push([position(EX, -167_436, 127_895.2)])
    res2 = await make_recon(env, reader2, kill).run()
    assert kill.calls and res2.killed


@pytest.mark.parametrize("sig_qty", [-90_000, 83_718])  # too big; wrong direction (YES)
async def test_963_gap_our_orders_cannot_cover_still_kills(env: Env, sig_qty: int) -> None:
    await replay_963(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, sig_qty, 60_000.0)])
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed and res.corrected == []


async def test_963_closed_orders_forgotten_after_keep_window_kill(env: Env) -> None:
    from sigcup.risk.exposure import RECENT_CLOSED_KEEP_S

    await replay_963(env)
    env.clock.advance(RECENT_CLOSED_KEEP_S + 1)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, -83_718, 63_947.6)])
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed


async def test_963_recent_contradicting_fill_still_kills(env: Env) -> None:
    """SIG's list does show a recent fill on the exchange that is not ours: evidence."""
    await replay_963(env)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, -83_718, 63_947.6)])
    reader.fills[EX] = [rest_fill(oid="9999999", side=Side.NO, qty=83_718, price=0.24,
                                  at=env.clock.now() - timedelta(seconds=60))]
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed


async def test_963_confirmed_cancels_do_not_cover(env: Env) -> None:
    """Reviewer H2: an order whose cancel SIG confirmed cannot have filled unseen."""
    env.book.load_positions([], T0 - timedelta(minutes=5))
    for i in range(5):  # a ladder re-priced five times: 5 x 20,000 of confirmed cancels
        k = await resting_no_buy(env, f"40000{i}", 20_000, 0.76)
        env.book.close_entry(k, OrderStatus.CANCELLED)
    assert env.book.recent_closed(EX) == []
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, -20_000, 15_200.0)])
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed


async def test_963_confirm_pass_still_explains_after_other_drift(env: Env) -> None:
    """Reviewer H1: another exchange's drift forces the confirm pass; 963 must be
    re-explained there (closed orders are consumed only at the end of the run)."""
    await replay_963(env)
    env.mapping.add("1063")
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, -83_718, 63_947.6), position("1063", 500, 200.0)])
    res = await make_recon(env, reader, kill).run()
    assert kill.calls and res.killed  # 1063 is unexplained
    assert [d.exchange_id for d in res.drift] == ["1063"]
    assert "1062" not in kill.calls[0][0]


async def test_963_recent_closed_pruned_without_drift(env: Env) -> None:
    from sigcup.risk.exposure import RECENT_CLOSED_KEEP_S

    await replay_963(env)
    assert len(env.book.recent_closed(EX)) == 2
    env.clock.advance(RECENT_CLOSED_KEEP_S + 1)
    env.book.sweep()
    assert env.book._recent_closed == {}
