"""Adversarial review (2026-10-01): one regression test per BLOCKER/MAJOR/MINOR finding in
risk / execution / kill switch / reconciliation. Each test failed before its fix."""

from __future__ import annotations

import asyncio
import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.clients.sig_errors import RequestInFlight
from sigcup.core.models import (
    FairValue,
    Fill,
    KillEvent,
    OrderStatus,
    RejectReason,
    Side,
)
from sigcup.ops.reconcile import Reconciler
from sigcup.risk.state import RiskState
from tests.ops.test_kill_switch import make_ks
from tests.ops.test_reconcile import FakeKill, FakeReader
from tests.risk.fakes import (
    T0,
    Env,
    FakeWriteClient,
    ack,
    intent,
    make_env,
    order_info,
    position,
)

R = RejectReason


@pytest.fixture
def env(tmp_path: Path) -> Env:
    e = make_env(tmp_path)
    for ex in ("100", "101", "102", "103", "200", "201"):
        e.fv.set(ex, 0.5)
    return e


def _raw_fv(env: Env, ex: str, p: float, confidence: float = 0.9) -> None:
    ts = env.clock.now()
    # A buggy FV engine can hand us NaN / out-of-range values (the model allows them).
    env.fv.values[ex] = FairValue(exchange_id=ex, p=p, confidence=confidence, ts=ts,
                                  input_ts=ts)


# ------------------------------------------------- F1: non-finite numbers bypass checks


@pytest.mark.parametrize(("p", "conf"), [(float("nan"), 0.9), (0.5, float("nan")),
                                         (float("inf"), 0.9), (1.7, 0.9), (-0.2, 0.9)])
def test_non_finite_or_out_of_range_fv_rejected(env: Env, p: float, conf: float) -> None:
    _raw_fv(env, "100", p, conf)
    d = env.manager.decide(intent(price=0.40))
    assert not d.approved
    assert not env.book.orders


def test_nan_min_edge_does_not_disable_edge_check(env: Env) -> None:
    env.fv.set("100", 0.41)
    it = intent(price=0.40).model_copy(update={"min_edge": float("nan")})
    d = env.manager.decide(it)  # sniper floor is 0.04; edge is 0.01
    assert not d.approved and (R.EDGE_BELOW_MIN in d.reasons or R.OTHER in d.reasons)


# ------------------------------- F2: risk-reducing orders may not dump below fair value


def test_risk_reducing_sell_below_fresh_fair_value_rejected(env: Env) -> None:
    env.book.load_positions([position("100", 1000, 500)], env.clock.now() - timedelta(hours=1))
    env.fv.set("100", 0.50)
    # closing YES at 0.005 == buying NO at 0.995 while NO is worth 0.50
    d = env.manager.decide(intent(side=Side.NO, price=0.995, qty=1000, risk_reducing=True))
    assert not d.approved and R.WRONG_SIDE_OF_FV in d.reasons
    # at fair value (no min edge required for closing) it is fine
    d2 = env.manager.decide(intent(side=Side.NO, price=0.50, qty=1000, risk_reducing=True))
    assert d2.approved


# --------------------------- F3: kill engaged between approval and send (blocker unwired)


async def test_kill_between_decision_and_send_blocks_even_if_blocker_unwired(env: Env) -> None:
    env.executor.set_blocker(lambda: False)  # integration forgot to wire the kill switch
    orig = env.storage.record_event

    async def record_event(event: Any) -> None:
        if getattr(event, "kind", "") == "decision":
            env.state.set_killed("killed mid-flight", "test")
        await orig(event)

    env.storage.record_event = record_event  # type: ignore[method-assign]
    d, rec = await env.gateway.submit(intent())
    assert d.approved and rec is not None
    assert rec.status is OrderStatus.REJECTED and rec.error_code == "KILL_SWITCH"
    assert not env.client.calls["place_order"]
    assert not env.book.orders  # reservation released


# ------------------- F4: watch_state_file must see a CLI kill even if refresh() was eaten


async def test_watch_state_file_engages_after_other_reader_consumed_change(
    tmp_path: Path,
) -> None:
    c = FakeWriteClient()
    ks, bus, _ = make_ks(tmp_path, {"sniper": c})
    sub = bus.subscribe(KillEvent)
    cli_state = RiskState(tmp_path / "k.json")
    steps = 0

    async def stepper(_s: float) -> None:
        nonlocal steps
        steps += 1
        if steps == 1:
            cli_state.set_killed("from cli", "manual:cli")
            # the risk manager / executor blocker refreshes first and eats the change
            assert ks.state.refresh() is True
        elif steps == 2:
            cli_state.enable_all("cli enable", "manual:cli")
            assert ks.is_blocked() is False
        else:
            raise asyncio.CancelledError

    ks._sleep = stepper
    with pytest.raises(asyncio.CancelledError):
        await ks.watch_state_file(0.0)
    events = []
    while (e := sub.get_nowait()) is not None:
        events.append(e)
    assert [e.active for e in events if isinstance(e, KillEvent)] == [True, False]
    assert c.calls["cancel_all"]


# ------------------------- F5: state-file change detection must not rely on mtime alone


def test_refresh_detects_change_with_identical_mtime(tmp_path: Path) -> None:
    proc = RiskState(tmp_path / "k.json")
    proc.set_paused("hourly", "auto")
    st = proc.path.stat()
    cli = RiskState(tmp_path / "k.json")
    cli.set_killed("cli kill", "manual:cli")
    # coarse-mtime filesystem: both writes land in the same mtime tick
    os.utime(proc.path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert proc.refresh() is True
    assert proc.killed


# --------- F6: reconciliation must not drop a live order because REST lags a few seconds


async def test_recon_keeps_recent_resting_order_missing_from_lagging_rest(env: Env) -> None:
    await env.gateway.submit(intent(qty=10))
    env.clock.advance(5)  # REST projection lag > old 2 s threshold
    reader, kill = FakeReader(), FakeKill()
    reader.push([])
    r = Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock,
                   storage=env.storage, bus=env.bus, sleep=lambda s: asyncio.sleep(0))
    res = await r.run()
    assert not res.closed_orders and len(env.book.orders) == 1
    assert env.book.view().capital_at_risk == pytest.approx(4.0)


async def test_recon_readopts_our_closed_order_instead_of_killing(env: Env) -> None:
    await env.gateway.submit(intent(qty=10))  # fake ack: order_id 9001, resting
    env.clock.advance(120)
    reader, kill = FakeReader(), FakeKill()
    reader.push([], [])
    r = Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock,
                   storage=env.storage, bus=env.bus, sleep=lambda s: asyncio.sleep(0))
    await r.run()
    assert not env.book.orders  # closed: absent from REST long enough
    # ...but it was only lagging: it shows up open on the next run. Ours, not unknown.
    reader2 = FakeReader()
    reader2.push([], [order_info("9001", "100", qty=10, price=0.40)])
    r2 = Reconciler(reader=reader2, book=env.book, kill=kill, clock=env.clock,
                    storage=env.storage, bus=env.bus, sleep=lambda s: asyncio.sleep(0))
    res = await r2.run()
    assert not kill.calls and not res.unknown_orders
    assert env.book.view().capital_at_risk == pytest.approx(4.0)


# ----------------- F7: SIG expires on ITS clock; keep counting through the drift window


def test_order_counts_through_clock_skew_grace(env: Env) -> None:
    d = env.manager.decide(intent(qty=100, expiration=T0 + timedelta(seconds=30)))
    assert d.approved
    env.clock.advance(31)  # our clock may run up to 2 s ahead of SIG's
    assert env.book.view().capital_at_risk == pytest.approx(40)
    env.clock.advance(5)
    assert env.book.view().capital_at_risk == 0


# --------------------- F8: REST cost basis sign must never reduce exposure (verify item)


def test_negative_rest_cost_basis_counts_as_cost(env: Env) -> None:
    env.book.load_positions([position("100", -1000, -600)], env.clock.now())
    assert env.book.view().capital_at_risk == pytest.approx(600)


# ---- F9 (revised 10-01): REQUEST_IN_FLIGHT exhausted -> UNKNOWN, not counted to the kill


async def test_request_in_flight_marks_unknown_without_counting_toward_kill(
        env: Env) -> None:
    # SIG holds the request under our key, so the outcome is pending, not lost: the order
    # is UNKNOWN (reconciliation resolves it) but a 503 storm must not trip the
    # consecutive-unknown kill (batches already behaved this way).
    n = 6  # more than the consecutive-unknown kill threshold would tolerate
    env.client.script("place_order",
                      *[RequestInFlight(409, "REQUEST_IN_FLIGHT", "busy") for _ in range(n)])
    for _ in range(n):
        _, rec = await env.gateway.submit(intent())
        assert rec is not None and rec.status is OrderStatus.UNKNOWN
    assert env.unknown.count == 0
    assert not env.state.killed
    assert all(e.status is OrderStatus.UNKNOWN for e in env.book.orders.values())


# ------ F10: a fill applied twice around a REST snapshot must not cause a false kill


async def test_ambiguous_fill_around_snapshot_does_not_false_kill(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40)], T0 - timedelta(hours=1))
    # our order fills fully (ack says traded 10); the realtime fill is not here yet
    env.client.script("place_order", ack("100", order_id="9001", open_=False, qty=10,
                                         traded=10, price=0.40))
    await env.gateway.submit(intent(qty=10))
    assert env.book.expected_positions()["100"] == pytest.approx(110)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 110, 44)])  # REST already includes the fill
    r = Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock,
                   storage=env.storage, bus=env.bus, sleep=lambda s: asyncio.sleep(0))
    res = await r.run()
    assert res.ok and not kill.calls
    as_of = env.book.positions_as_of
    assert as_of is not None
    # SIG stamps the execution 0.3 s after our as_of (its clock / read timing), and the
    # realtime batch delivers it after the REST adoption.
    fill = Fill(order_id="9001", exchange_id="100", market_id="m100",
                side=Side.YES, price=0.40, quantity=10,
                executed_at=as_of + timedelta(milliseconds=300), origin="realtime")
    env.book.apply_fill(fill)
    env.clock.advance(300)
    res = await r.run()
    assert not kill.calls and not res.drift
    assert res.discrepancies  # still alerted, and REST adopted
    assert env.book.position_qty("100") == pytest.approx(110)


async def test_real_drift_still_kills(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40)], T0 - timedelta(hours=1))
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 150, 60)])
    r = Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock,
                   storage=env.storage, bus=env.bus, sleep=lambda s: asyncio.sleep(0))
    res = await r.run()
    assert kill.calls and res.drift


# ------------- F11: a missing live mark must not value a losing position at cost


def test_missing_mark_falls_back_to_rest_valuation(env: Env) -> None:
    p = position("100", 1000, 600).model_copy(update={"current_price": 0.20})
    env.book.load_positions([p], env.clock.now())
    inputs = env.book.pnl_inputs(lambda _ex: None)
    assert inputs.unrealized == pytest.approx(1000 * 0.20 - 600)
    assert not inputs.missing_marks


# ---------- F12: a failing post-cancel hook must not stop engage() from stopping bots


async def test_engage_survives_on_cancelled_failure(tmp_path: Path) -> None:
    def boom() -> None:
        raise RuntimeError("bookkeeping bug")

    c = FakeWriteClient()
    ks, bus, _ = make_ks(tmp_path, {"sniper": c}, on_cancelled=boom)
    sub = bus.subscribe(KillEvent)
    report = await ks.engage("test", "test")
    assert report.confirmed and isinstance(sub.get_nowait(), KillEvent)
