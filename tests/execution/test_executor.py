"""Executor + RiskGatedExecutor: persist-before-send, paper mode, outcome mapping,
unknown handling, batch/multi-leg semantics, cancels."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.clients._sig_write import BatchItemResult, BatchResult, CancelResult
from sigcup.clients.sig_errors import (
    BadRequest,
    CancelAllIncomplete,
    Forbidden,
    NotFound,
    OrderNotSent,
    OrderStatusUnknown,
    RateLimited,
    RequestInFlight,
    ServiceUnavailable,
)
from sigcup.core.models import (
    Action,
    AlertEvent,
    AlertLevel,
    ExecMode,
    KeyName,
    MultiLegIntent,
    OrderRecordEvent,
    OrderStatus,
    RejectReason,
    ResyncRequired,
    Side,
)
from sigcup.execution.executor import Executor, ExecutorPolicy, ack_fields
from sigcup.risk.gateway import RiskGatedExecutor
from tests.risk.fakes import Env, ack, intent, make_env, position


def unknown_exc() -> OrderStatusUnknown:
    return OrderStatusUnknown(502, "ORDER_STATUS_UNKNOWN", "engine did not confirm")


@pytest.fixture
def env(tmp_path: Path) -> Env:
    e = make_env(tmp_path, live_strategies=frozenset({"sniper", "probe"}))
    for ex in ("100", "101", "102", "103", "200", "201"):
        e.fv.set(ex, 0.5)
    return e


# ----------------------------------------------------------------- single orders


async def test_key_persisted_before_send(env: Env) -> None:
    d, rec = await env.gateway.submit(intent())
    assert d.approved and rec is not None
    kinds = env.log.kinds()
    assert kinds.index("persist") < kinds.index("send:place_order")
    sent = env.client.calls["place_order"][0]
    assert sent["key"] == d.idempotency_key
    assert env.log.items[kinds.index("persist")][1] == str(d.idempotency_key)
    stored = await env.storage.get_order(str(d.idempotency_key))
    assert stored is not None and stored.status is OrderStatus.RESTING
    assert env.storage.tables["order_intents"]  # intent persisted too


async def test_persist_failure_means_nothing_sent(env: Env) -> None:
    env.storage.fail_durable = True
    d, rec = await env.gateway.submit(intent())
    assert d.approved and rec is not None
    assert rec.status is OrderStatus.REJECTED and rec.error_code == "PERSIST_FAILED"
    assert not env.client.calls["place_order"]
    assert not env.book.orders


async def test_persist_order_failure_after_intent(env: Env) -> None:
    async def boom(_r: object) -> None:
        raise RuntimeError("disk")

    env.storage.persist_order_now = boom  # type: ignore[method-assign]
    _, rec = await env.gateway.submit(intent())
    assert rec is not None and rec.error_code == "PERSIST_FAILED"
    assert not env.client.calls["place_order"]


async def test_paper_mode_never_calls_client(tmp_path: Path) -> None:
    e = make_env(tmp_path, mode=ExecMode.PAPER)
    e.fv.set("100", 0.5)
    d, rec = await e.gateway.submit(intent())
    assert d.approved and d.mode is ExecMode.PAPER
    assert rec is not None and rec.status is OrderStatus.PAPER
    assert all(not v for v in e.client.calls.values())
    assert not e.book.orders  # paper reservation released
    stored = await e.storage.get_order(str(d.idempotency_key))
    assert stored is not None


async def test_paper_for_strategies_not_live(env: Env) -> None:
    from sigcup.risk.limits import DEFAULT_STRATEGIES, StrategyConfig

    e = make_env(env.state.path.parent / "x", strategies={**DEFAULT_STRATEGIES,
                                                          "mm": StrategyConfig(name="mm")})
    e.fv.set("100", 0.5)
    gw = RiskGatedExecutor(e.manager, e.executor, KeyName.OPS)
    d, rec = await gw.submit(intent(strategy="mm", bot=KeyName.OPS))
    assert d.mode is ExecMode.PAPER and rec is not None and rec.status is OrderStatus.PAPER
    assert not e.client.calls["place_order"]


async def test_rejected_intent_not_sent(env: Env) -> None:
    d, rec = await env.gateway.submit(intent(price=0.6))
    assert not d.approved and rec is None
    assert not env.client.calls["place_order"]


async def test_wrong_key_rejected(env: Env) -> None:
    d, rec = await env.gateway.submit(intent(bot=KeyName.OPS))
    assert not d.approved and d.reasons == [RejectReason.BOT_DISABLED] and rec is None


async def test_ack_mapping_and_book_update(env: Env) -> None:
    env.client.script("place_order", ack(order_id="77", open_=True, qty=10, traded=4,
                                         remaining=6))
    sub = env.bus.subscribe(OrderRecordEvent)
    _, rec = await env.gateway.submit(intent())
    assert rec is not None and rec.status is OrderStatus.RESTING and rec.order_id == "77"
    assert rec.quantity_traded == 4 and rec.http_status == 200 and rec.attempts == 1
    assert rec.sent_at is not None and rec.updated_at >= rec.sent_at
    e = env.book.entry_by_order_id("77")
    assert e is not None and e.remaining == 6 and e.pending_traded == 4
    assert env.executor.order_side_lookup("77") is Side.YES
    assert env.gateway.order_side_lookup("nope") is None
    assert sub.get_nowait() is not None


def test_ack_fields_statuses() -> None:
    assert ack_fields(ack(open_=False, qty=10, traded=10))["status"] is OrderStatus.FILLED
    assert ack_fields(ack(open_=False, qty=10, traded=3))["status"] is OrderStatus.PARTIAL
    stp = ack(open_=False, qty=10, traded=0, trc="SelfTradePrevented")
    assert ack_fields(stp)["status"] is OrderStatus.CANCELLED
    exp = ack(open_=False, qty=10, traded=0, trc="Expired")
    assert ack_fields(exp)["status"] is OrderStatus.EXPIRED
    noq = ack(open_=False, qty=10, traded=5).model_copy(update={"quantity": None,
                                                                "remaining_quantity": 0.0})
    assert ack_fields(noq)["status"] is OrderStatus.FILLED


async def test_canonical_conversion_updates_book(env: Env) -> None:
    # sell yes 10@0.6 with no holdings -> SIG reports buy no 10@0.4
    env.client.script("place_order", ack(side=Side.NO, action=Action.BUY, price=0.40, qty=10))
    _, rec = await env.gateway.submit(intent(action=Action.SELL, price=0.60))
    assert rec is not None and rec.side is Side.NO and rec.action is Action.BUY
    e = next(iter(env.book.orders.values()))
    assert e.side is Side.NO and e.price == pytest.approx(0.40)


async def test_unknown_keeps_reservation_and_counts(env: Env) -> None:
    env.client.script("place_order", unknown_exc())
    _, rec = await env.gateway.submit(intent())
    assert rec is not None and rec.status is OrderStatus.UNKNOWN
    assert env.unknown.count == 1
    e = next(iter(env.book.orders.values()))
    assert e.status is OrderStatus.UNKNOWN and e.remaining == 10
    # a definitive outcome resets the counter
    await env.gateway.submit(intent())
    assert env.unknown.count == 0


async def test_more_than_five_unknown_kills(env: Env) -> None:
    for _ in range(6):
        env.client.script("place_order", unknown_exc())
    for _ in range(5):
        await env.gateway.submit(intent(qty=1))
    assert not env.state.killed
    await env.gateway.submit(intent(qty=1))
    assert env.state.killed  # trigger blocks synchronously
    await asyncio.sleep(0)
    if env.kill._engage_task is not None:
        await env.kill._engage_task
    assert env.client.calls["cancel_all"]
    d, _ = await env.gateway.submit(intent(qty=1))
    assert not d.approved and RejectReason.KILL_SWITCH in d.reasons


async def test_rate_limited_rejected_and_released(env: Env) -> None:
    env.client.script("place_order", RateLimited(429, "RATE_LIMITED", "slow down"))
    _, rec = await env.gateway.submit(intent())
    assert rec is not None and rec.status is OrderStatus.REJECTED
    assert rec.error_code == "RATE_LIMITED" and not env.book.orders


async def test_request_in_flight_is_unknown(env: Env) -> None:
    env.client.script("place_order", RequestInFlight(409, "REQUEST_IN_FLIGHT", "busy"))
    _, rec = await env.gateway.submit(intent())
    assert rec is not None and rec.status is OrderStatus.UNKNOWN


async def test_4xx_rejected_and_403_alerts(env: Env) -> None:
    sub = env.bus.subscribe(AlertEvent)
    env.client.script("place_order", BadRequest(400, "VALIDATION_ERROR", "bad"),
                      Forbidden(403, "FORBIDDEN", "closed"))
    _, r1 = await env.gateway.submit(intent())
    assert r1 is not None and r1.status is OrderStatus.REJECTED and r1.http_status == 400
    assert sub.get_nowait() is None
    _, r2 = await env.gateway.submit(intent())
    assert r2 is not None and r2.error_code == "FORBIDDEN"
    ev = sub.get_nowait()
    # 403 FORBIDDEN is most likely "not open yet" at 12:00: WARN, deduped for 30 s
    assert isinstance(ev, AlertEvent) and ev.level is AlertLevel.WARN
    assert not env.book.orders
    env.client.script("place_order", Forbidden(403, "FORBIDDEN", "closed"),
                      Forbidden(403, "INSUFFICIENT_SCOPES", "scope"))
    await env.gateway.submit(intent())
    assert sub.get_nowait() is None  # deduped within 30 s
    await env.gateway.submit(intent())
    ev = sub.get_nowait()  # any other 403 code is still CRITICAL
    assert isinstance(ev, AlertEvent) and ev.level is AlertLevel.CRITICAL


async def test_unexpected_error_is_unknown(env: Env) -> None:
    env.client.script("place_order", RuntimeError("boom"))
    _, rec = await env.gateway.submit(intent())
    assert rec is not None and rec.status is OrderStatus.UNKNOWN
    assert rec.error_code == "UNEXPECTED_ERROR" and len(env.book.orders) == 1


async def test_kill_between_decision_and_send(env: Env) -> None:
    d = await env.manager.evaluate(intent())
    env.state.set_killed("race", "test")
    rec = await env.executor.execute(intent(), d)
    assert rec.status is OrderStatus.REJECTED and rec.error_code == "KILL_SWITCH"
    assert not env.client.calls["place_order"] and not env.book.orders


async def test_missing_client(env: Env) -> None:
    ex = Executor(clients={}, storage=env.storage, book=env.book, clock=env.clock)
    d = env.manager.decide(intent())
    rec = await ex.execute(intent(), d)
    assert rec.error_code == "NO_CLIENT"
    with pytest.raises(ValueError):
        await ex.execute(intent(), env.manager.decide(intent(price=0.6)))


# ------------------------------------------------------------------------- batch


def item(i: int, *, ok: bool = True, status: int = 200, code: str | None = None,
         order_id: str | None = None) -> BatchItemResult:
    return BatchItemResult(index=i, ok=ok, status=status,
                           ack=ack(order_id=order_id or f"b{i}") if ok else None,
                           error_code=code)


async def test_batch_207_failed_items_not_resubmitted(env: Env) -> None:
    env.client.script("place_batch", BatchResult(http_status=207, complete=True, items=[
        item(0), item(1, ok=False, status=400, code="VALIDATION_ERROR")]))
    out = await env.gateway.submit_batch([intent("100"), intent("101")])
    assert [r.status for _, r in out if r] == [OrderStatus.RESTING, OrderStatus.REJECTED]
    assert len(env.client.calls["place_batch"]) == 1
    kinds = env.log.kinds()
    assert kinds[:kinds.index("send:place_batch")].count("persist") == 2  # both keys first
    binds = [r for r in env.storage.tables["api_calls"] if r["method"] == "BIND"]
    assert len(binds[0]["request"]["members"]) == 2


async def test_batch_incomplete_resumes_with_same_key(env: Env) -> None:
    env.client.script(
        "place_batch",
        BatchResult(http_status=503, complete=False, items=[item(0)], retry_after=2.0),
        BatchResult(http_status=200, complete=True, items=[item(0), item(1)]),
    )
    out = await env.gateway.submit_batch([intent("100"), intent("101")])
    keys = [c["key"] for c in env.client.calls["place_batch"]]
    assert len(keys) == 2 and keys[0] == keys[1]
    assert all(r is not None and r.status is OrderStatus.RESTING for _, r in out)
    assert env.sleeps == [2.0]


async def test_batch_complete_with_transient_item_resumes(env: Env) -> None:
    env.client.script(
        "place_batch",
        BatchResult(http_status=207, complete=True,
                    items=[item(0), item(1, ok=False, status=503, code="SERVICE_UNAVAILABLE")]),
        BatchResult(http_status=200, complete=True, items=[item(0), item(1)]),
    )
    out = await env.gateway.submit_batch([intent("100"), intent("101")])
    assert len({c["key"] for c in env.client.calls["place_batch"]}) == 1
    assert all(r is not None and r.status is OrderStatus.RESTING for _, r in out)


async def test_batch_exhausted_marks_unknown(env: Env) -> None:
    res = BatchResult(http_status=502, complete=False, items=[
        item(0), item(1, ok=False, status=502, code="ORDER_STATUS_UNKNOWN")])
    env.client.script("place_batch", res, res, res)
    out = await env.gateway.submit_batch([intent("100"), intent("101")])
    statuses = [r.status for _, r in out if r]
    assert statuses == [OrderStatus.RESTING, OrderStatus.UNKNOWN]
    assert env.unknown.count == 3


async def test_batch_final_item_outcomes(env: Env) -> None:
    env.client.script("place_batch", BatchResult(http_status=207, complete=True, items=[
        item(0, ok=False, status=429, code="RATE_LIMITED"),
        item(1, ok=False, status=502, code="ORDER_STATUS_UNKNOWN"),
        item(2, ok=True, status=200).model_copy(update={"ack": None}),
    ]))
    env.executor.policy = type(env.executor.policy)(batch_max_calls=1)
    out = await env.gateway.submit_batch([intent("100"), intent("101"), intent("102"),
                                          intent("103")])
    st = [r.status for _, r in out if r]
    assert st == [OrderStatus.REJECTED, OrderStatus.UNKNOWN, OrderStatus.UNKNOWN,
                  OrderStatus.UNKNOWN]  # index 3 missing from results


async def test_batch_rate_limited_first_call_rejects(env: Env) -> None:
    env.client.script("place_batch", RateLimited(429, "RATE_LIMITED", "x"))
    out = await env.gateway.submit_batch([intent("100")])
    assert out[0][1] is not None and out[0][1].status is OrderStatus.REJECTED


async def test_batch_engine_429_all_items_rejects(env: Env) -> None:
    env.client.script("place_batch", BatchResult(
        http_status=429, complete=False, error_code="RATE_LIMITED",
        items=[item(0, ok=False, status=429, code="RATE_LIMITED")]))
    out = await env.gateway.submit_batch([intent("100")])
    assert out[0][1] is not None and out[0][1].status is OrderStatus.REJECTED


async def test_batch_errors_after_first_call_are_unknown(env: Env) -> None:
    inc = BatchResult(http_status=503, complete=False, items=[])
    for exc in (RateLimited(429, "RATE_LIMITED", "x"), RequestInFlight(409, "REQUEST_IN_FLIGHT"),
                BadRequest(400, "VALIDATION_ERROR"), RuntimeError("x")):
        env.client.script("place_batch", inc, exc)
        out = await env.gateway.submit_batch([intent("100", qty=1)])
        assert out[0][1] is not None and out[0][1].status is OrderStatus.UNKNOWN, exc


async def test_batch_api_error_first_call_rejects(env: Env) -> None:
    env.client.script("place_batch", Forbidden(403, "FORBIDDEN", "x"))
    out = await env.gateway.submit_batch([intent("100"), intent("101")])
    assert all(r is not None and r.status is OrderStatus.REJECTED for _, r in out)


async def test_batch_chunks_of_50_and_mixed_modes(env: Env) -> None:
    def ok_all(**kw: object) -> BatchResult:
        n = len(kw["items"])  # type: ignore[arg-type]
        return BatchResult(http_status=200, complete=True, items=[item(i) for i in range(n)])

    env.client.script("place_batch", ok_all, ok_all, ok_all)
    intents = [intent("100", qty=1) for _ in range(120)]
    out = await env.gateway.submit_batch(intents)
    assert sorted(len(c["items"]) for c in env.client.calls["place_batch"]) == [20, 50, 50]
    assert all(r is not None for _, r in out)


async def test_batch_with_rejections_and_paper(tmp_path: Path) -> None:
    e = make_env(tmp_path, mode=ExecMode.PAPER)
    e.fv.set("100", 0.5)
    out = await e.gateway.submit_batch([intent("100"), intent("100", price=0.6)])
    assert out[0][1] is not None and out[0][1].status is OrderStatus.PAPER
    assert out[1][1] is None and not out[1][0].approved


async def test_execute_batch_validation(env: Env) -> None:
    assert await env.executor.execute_batch([]) == []
    d = env.manager.decide(intent())
    with pytest.raises(ValueError):
        await env.executor.execute_batch([(intent(), d)] * 51)
    d2 = env.manager.decide(intent(bot=KeyName.PROBES, strategy="probe", qty=1))
    with pytest.raises(ValueError):
        await env.executor.execute_batch([(intent(), d), (intent(bot=KeyName.PROBES), d2)])
    bad = env.manager.decide(intent(price=0.6))
    with pytest.raises(ValueError):
        await env.executor.execute_batch([(intent(), bad)])
    paper = d.model_copy(update={"mode": ExecMode.PAPER})
    with pytest.raises(ValueError):
        await env.executor.execute_batch([(intent(), d), (intent(), paper)])


async def test_batch_persist_failure(env: Env) -> None:
    env.storage.fail_durable = True
    out = await env.gateway.submit_batch([intent("100")])
    assert out[0][1] is not None and out[0][1].error_code == "PERSIST_FAILED"
    assert not env.client.calls["place_batch"]


# --------------------------------------------------------------------- multi-leg


async def test_multi_leg_success(env: Env) -> None:
    group = MultiLegIntent(legs=[intent("100"), intent("200")])
    ds, recs = await env.gateway.submit_multi_leg(group)
    assert all(d.approved for d in ds) and [r.status for r in recs] == [OrderStatus.RESTING] * 2
    assert env.client.calls["place_multi_leg"][0]["key"] not in {d.idempotency_key for d in ds}


async def test_multi_leg_one_leg_fails_risk_rejects_all(env: Env) -> None:
    group = MultiLegIntent(legs=[intent("100"), intent("200", price=0.6)])
    ds, recs = await env.gateway.submit_multi_leg(group)
    assert not any(d.approved for d in ds) and recs == []
    assert not env.client.calls["place_multi_leg"] and not env.book.orders


async def test_multi_leg_wrong_key(env: Env) -> None:
    group = MultiLegIntent(legs=[intent("100"), intent("200", bot=KeyName.OPS)])
    ds, recs = await env.gateway.submit_multi_leg(group)
    assert not any(d.approved for d in ds) and recs == []


@pytest.mark.parametrize(("exc", "status"), [
    (unknown_exc(), OrderStatus.UNKNOWN),
    (RateLimited(429, "RATE_LIMITED"), OrderStatus.REJECTED),
    (RequestInFlight(409, "REQUEST_IN_FLIGHT"), OrderStatus.UNKNOWN),
    (BadRequest(422, "RELATIONSHIP_VIOLATION"), OrderStatus.REJECTED),
    (RuntimeError("x"), OrderStatus.UNKNOWN),
])
async def test_multi_leg_errors(env: Env, exc: BaseException, status: OrderStatus) -> None:
    env.client.script("place_multi_leg", exc)
    _, recs = await env.gateway.submit_multi_leg(MultiLegIntent(legs=[intent("100"),
                                                                      intent("200")]))
    assert [r.status for r in recs] == [status, status]


async def test_multi_leg_missing_ack_and_paper(env: Env, tmp_path: Path) -> None:
    env.client.script("place_multi_leg", [ack("100")])
    _, recs = await env.gateway.submit_multi_leg(MultiLegIntent(legs=[intent("100"),
                                                                      intent("200")]))
    assert [r.status for r in recs] == [OrderStatus.RESTING, OrderStatus.UNKNOWN]
    e = make_env(tmp_path / "p", mode=ExecMode.PAPER)
    e.fv.set("100", 0.5)
    e.fv.set("200", 0.5)
    _, recs = await e.gateway.submit_multi_leg(MultiLegIntent(legs=[intent("100"),
                                                                    intent("200")]))
    assert [r.status for r in recs] == [OrderStatus.PAPER] * 2
    with pytest.raises(ValueError):
        await e.executor.execute_multi_leg(MultiLegIntent(legs=[intent("100")]), [])


# ------------------------------------------------------------------------ cancels


async def test_cancel_all_allowed_under_kill_and_updates_book(env: Env) -> None:
    await env.gateway.submit(intent())
    env.state.set_killed("x", "t")
    env.client.script("cancel_all", 1)
    n = await env.gateway.cancel_all(reason="test")
    assert n == 1 and not env.book.orders
    call = env.client.calls["cancel_all"][0]
    assert call["tournament_id"] == "t-1"
    with pytest.raises(ValueError):
        await env.gateway.cancel_all(exchange_id="1", market_id="2", reason="x")


async def test_cancel_all_incomplete_alerts_and_raises(env: Env) -> None:
    sub = env.bus.subscribe(AlertEvent)
    env.client.script("cancel_all", CancelAllIncomplete(2, None))
    with pytest.raises(CancelAllIncomplete):
        await env.gateway.cancel_all(exchange_id="100", reason="test")
    assert isinstance(sub.get_nowait(), AlertEvent)
    ex = Executor(clients={}, storage=env.storage, book=env.book, clock=env.clock)
    with pytest.raises(CancelAllIncomplete):
        await ex.cancel_all("sniper", reason="x")


async def test_cancel_order(env: Env) -> None:
    env.client.script("place_order", ack(order_id="55"), ack(order_id="56", qty=10, traded=10,
                                                             open_=True, remaining=0))
    await env.gateway.submit(intent())
    await env.gateway.submit(intent())
    env.state.set_killed("x", "t")  # still allowed
    assert await env.gateway.cancel_order("55", reason="test")
    assert env.book.entry_by_order_id("55") is None
    rec = env.executor.record_for_order("55")
    assert rec is not None and rec.status is OrderStatus.CANCELLED
    env.client.script("cancel_order", CancelResult(order_id="56", cancelled=False,
                                                   already_closed=True))
    assert not await env.gateway.cancel_order("56", reason="test")
    rec = env.executor.record_for_order("56")
    assert rec is not None and rec.status is OrderStatus.FILLED
    env.client.script("cancel_order", CancelResult(order_id="zz", cancelled=False,
                                                   already_closed=True))
    assert not await env.gateway.cancel_order("zz", reason="t")
    ex = Executor(clients={}, storage=env.storage, book=env.book, clock=env.clock)
    assert not await ex.cancel_order("sniper", "1", reason="x")  # never raises
    env.client.script("cancel_order", NotFound(404, "NOT_FOUND"),
                      ServiceUnavailable(503, "SERVICE_UNAVAILABLE"))
    assert not await env.gateway.cancel_order("x1", reason="t")
    assert not await env.gateway.cancel_order("x2", reason="t")


async def test_cancel_order_partial_record(env: Env) -> None:
    env.client.script("place_order", ack(order_id="57", traded=4, remaining=6))
    await env.gateway.submit(intent())
    assert await env.gateway.cancel_order("57", reason="t")
    rec = env.executor.record_for_order("57")
    assert rec is not None and rec.status is OrderStatus.PARTIAL


async def test_storage_failures_do_not_break_execution(env: Env) -> None:
    async def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("db")

    env.storage.upsert_order = boom  # type: ignore[method-assign]
    env.storage.record_api_call = boom  # type: ignore[method-assign]
    env.storage.record_event = boom  # type: ignore[method-assign]
    env.client.script("place_order", unknown_exc())
    _, rec = await env.gateway.submit(intent())
    assert rec is not None and rec.status is OrderStatus.UNKNOWN


# ------------------------------------------------------- latency / reliability (perf)


async def _drain() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def test_unknown_requests_early_reconciliation(env: Env) -> None:
    sub = env.bus.subscribe(ResyncRequired)
    env.client.script("place_order", unknown_exc())
    _, rec = await env.gateway.submit(intent())
    assert rec is not None and rec.status is OrderStatus.UNKNOWN
    await _drain()
    ev = sub.get_nowait()
    # account-level (market_id None): the Reconciler's follow_resyncs runs on it
    assert isinstance(ev, ResyncRequired) and ev.market_id is None
    assert ev.reason == "account_order_unknown"
    assert 3.0 in env.sleeps  # delayed so SIG has finished processing
    assert env.executor.unknown_resyncs == 1


async def test_batch_unknowns_request_a_single_resync(env: Env) -> None:
    sub = env.bus.subscribe(ResyncRequired)
    res = BatchResult(http_status=502, complete=False, items=[
        item(0, ok=False, status=502, code="ORDER_STATUS_UNKNOWN"),
        item(1, ok=False, status=502, code="ORDER_STATUS_UNKNOWN")])
    env.client.script("place_batch", res, res, res)
    out = await env.gateway.submit_batch([intent("100"), intent("101")])
    assert all(r is not None and r.status is OrderStatus.UNKNOWN for _, r in out)
    await _drain()
    assert isinstance(sub.get_nowait(), ResyncRequired)
    assert sub.get_nowait() is None  # debounced: one pending request at a time


async def test_definitive_outcome_requests_no_resync(env: Env) -> None:
    sub = env.bus.subscribe(ResyncRequired)
    await env.gateway.submit(intent())
    await _drain()
    assert sub.get_nowait() is None


async def test_unknown_resync_can_be_disabled(env: Env) -> None:
    env.executor.policy = ExecutorPolicy(unknown_resync=False)
    sub = env.bus.subscribe(ResyncRequired)
    env.client.script("place_order", unknown_exc())
    await env.gateway.submit(intent())
    await _drain()
    assert sub.get_nowait() is None


async def test_order_not_sent_is_rejected_and_released(env: Env) -> None:
    env.client.script("place_order", OrderNotSent(0, "NETWORK_NOT_SENT", "refused"))
    _, rec = await env.gateway.submit(intent())
    assert rec is not None and rec.status is OrderStatus.REJECTED
    assert rec.error_code == "NETWORK_NOT_SENT"
    assert not env.book.orders  # nothing placed: reservation freed
    assert env.unknown.count == 0


async def test_batch_not_sent_first_call_rejects_all(env: Env) -> None:
    env.client.script("place_batch", OrderNotSent(0, "NETWORK_NOT_SENT", "refused"))
    out = await env.gateway.submit_batch([intent("100"), intent("101")])
    assert all(r is not None and r.status is OrderStatus.REJECTED for _, r in out)
    assert not env.book.orders


async def test_sent_status_persisted_while_request_in_flight(env: Env) -> None:
    seen: list[OrderStatus] = []
    real = env.client.place_order

    async def slow_place(order: Any, idempotency_key: Any) -> Any:
        await _drain()  # the network round trip
        stored = await env.storage.get_order(str(idempotency_key))
        assert stored is not None
        seen.append(stored.status)
        return await real(order, idempotency_key)

    env.client.place_order = slow_place  # type: ignore[method-assign]
    _, rec = await env.gateway.submit(intent())
    assert seen == [OrderStatus.SENT]  # no longer "pending: saved, about to send"
    assert rec is not None and rec.status is OrderStatus.RESTING
    stored = await env.storage.get_order(str(rec.idempotency_key))
    assert stored is not None and stored.status is OrderStatus.RESTING
    assert stored.sent_at is not None


async def test_slow_sent_write_never_overrides_final_status(env: Env) -> None:
    real_upsert = env.storage.upsert_order

    async def slow_upsert(record: Any) -> None:
        if record.status is OrderStatus.SENT:
            await asyncio.sleep(0.02)  # DB slower than SIG's answer
        await real_upsert(record)

    env.storage.upsert_order = slow_upsert  # type: ignore[method-assign]
    _, rec = await env.gateway.submit(intent())
    assert rec is not None
    stored = await env.storage.get_order(str(rec.idempotency_key))
    assert stored is not None and stored.status is OrderStatus.RESTING
    assert not env.executor._sent_writes  # no dangling tasks


async def test_sent_write_failure_does_not_break_send(env: Env) -> None:
    real_upsert = env.storage.upsert_order

    async def flaky(record: Any) -> None:
        if record.status is OrderStatus.SENT:
            raise RuntimeError("db hiccup")
        await real_upsert(record)

    env.storage.upsert_order = flaky  # type: ignore[method-assign]
    _, rec = await env.gateway.submit(intent())
    assert rec is not None and rec.status is OrderStatus.RESTING


async def test_pre_send_persists_run_concurrently_and_before_send(env: Env) -> None:
    active = peak = 0
    real = env.storage.persist_order_now

    async def tracked(record: Any) -> None:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        await real(record)
        active -= 1

    env.storage.persist_order_now = tracked  # type: ignore[method-assign]
    env.client.script("place_batch", BatchResult(http_status=200, complete=True,
                                                 items=[item(0), item(1), item(2)]))
    out = await env.gateway.submit_batch([intent("100"), intent("101"), intent("102")])
    assert all(r is not None and r.status is OrderStatus.RESTING for _, r in out)
    assert peak >= 3  # concurrent, not 3 sequential round trips
    kinds = env.log.kinds()
    assert kinds[:kinds.index("send:place_batch")].count("persist") == 3  # all keys first


async def test_one_persist_failure_in_batch_sends_nothing(env: Env) -> None:
    real = env.storage.persist_order_now
    n = [0]

    async def second_fails(record: Any) -> None:
        n[0] += 1
        if n[0] == 2:
            raise RuntimeError("disk")
        await real(record)

    env.storage.persist_order_now = second_fails  # type: ignore[method-assign]
    out = await env.gateway.submit_batch([intent("100"), intent("101"), intent("102")])
    assert all(r is not None and r.error_code == "PERSIST_FAILED" for _, r in out)
    assert not env.client.calls["place_batch"] and not env.book.orders


async def test_risk_reducing_close_flow(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40)], env.clock.now() - timedelta(hours=1))
    env.fv.values.clear()
    d, rec = await env.gateway.submit(intent(side=Side.NO, price=0.6, qty=100,
                                             risk_reducing=True))
    assert d.approved and rec is not None
