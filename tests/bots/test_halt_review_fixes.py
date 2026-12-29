"""10-03 review fixes in the bucket bot and the recycler:

1. a QuarantineEvent cancels our RESTING opening orders on that exchange (URGENT);
2. a CONFIRMED kill closes live orders locally (no per-order cancel storm), and a
   resume drops kill cancels not sent yet;
6. KILL_SWITCH + LOSS_STOP_PAUSED (or a loss-stop pause alone) pauses, never exits;
   hard reasons (bot / strategy disabled) still stop;
7. recycler ``confirmed_holding``: sales stamped within ``sale_skew_s`` BEFORE the
   snapshot still count against it (our clock vs SIG's ``executed_at``).
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.core.models import (
    KillEvent,
    OrderIntent,
    PauseEvent,
    QuarantineEvent,
    RejectReason,
    RiskDecision,
    Side,
)
from tests.bots.test_recycler import make as make_recycler
from tests.bots.test_sweep_buckets import Env


def _placed(env: Env) -> dict[str, str]:
    """order id -> exchange of every live bucket order."""
    return {o.record.order_id: o.intent.exchange_id for o in env.bot.live_orders()
            if o.record is not None and o.record.order_id}


# --------------------------------------------------------------------------- bucket bot


async def test_confirmed_kill_closes_orders_locally_without_cancels() -> None:
    env = Env()
    env.add()
    env.seed()
    await env.run_for(2)
    n = len(env.bot.live_orders())
    assert n >= 1
    env.bus.publish_nowait(KillEvent(active=True, reason="t", actor="t",
                                     cancel_all_confirmed=True))
    await env.run_for(20)
    assert env.bot.kill_paused and not env.bot.stopped
    assert env.bot.live_orders() == []
    assert env.gw.cancels == []  # no NOT_FOUND storm: SIG's cancel-all already did it
    assert env.bot.closed_by_cancel_all == n
    assert env.bot.summary()["closed_by_cancel_all"] == n


async def test_unconfirmed_kill_then_confirmation_stops_the_cancel_queue() -> None:
    env = Env()
    env.add()
    env.seed()
    await env.run_for(2)
    n = len(env.bot.live_orders())
    env.bus.publish_nowait(KillEvent(active=True, reason="t", actor="t"))
    await env.bot.step()  # unconfirmed: per-order cleanup starts (<= one per lane)
    sent = len(env.gw.cancels)
    assert sent <= len(env.bot.lanes)
    env.bus.publish_nowait(KillEvent(active=True, reason="t", actor="t",
                                     cancel_all_confirmed=True))
    await env.run_for(20)
    assert env.bot.live_orders() == [] and len(env.gw.cancels) == sent
    assert env.bot.closed_by_cancel_all == n - sent


async def test_resume_drops_unsent_kill_cancels() -> None:
    env = Env()
    env.add()
    env.seed()
    await env.run_for(2)
    live = env.bot.live_orders()
    assert live
    env.bot.handle_event(KillEvent(active=True, reason="t", actor="t"))
    assert all(o.cancel_requested and o.cancel_reason == "kill switch" for o in live)
    env.bot.handle_event(KillEvent(active=False, reason="ok", actor="nate"))
    assert not any(o.cancel_requested for o in live)
    assert env.bot.cancel_queue(env.clock.now()) == []
    await env.bot.step()
    assert env.gw.cancels == []  # nothing drained after the release


async def test_quarantine_event_cancels_resting_orders_on_that_exchange_only() -> None:
    env = Env()
    for ex in ("1077", "1078"):
        env.add(ex)
        env.seed(ex)
    await env.run_for(2)
    placed = _placed(env)
    on_q = {oid for oid, ex in placed.items() if ex == "1077"}
    other = {oid for oid, ex in placed.items() if ex == "1078"}
    assert on_q and other
    env.bus.publish_nowait(QuarantineEvent(exchange_id="1077", reason="drift",
                                           until=env.clock.now() + timedelta(minutes=30)))
    env.bot._drain()
    q = env.bot.cancel_queue(env.clock.now())
    # URGENT: the quarantine cancels come first.
    assert q and {o.cancel_reason for o in q} == {"quarantined"}
    await env.run_for(10)
    assert on_q <= set(env.gw.cancels)
    assert not (other & set(env.gw.cancels))
    assert env.bot.quarantine_cancels == len(on_q)


class _Rejecting:
    """Gateway whose every intent is rejected with ``reasons``."""

    def __init__(self, base: Any, reasons: Sequence[RejectReason]) -> None:
        self._base = base
        self.reasons = list(reasons)
        self.bot = base.bot

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    async def submit_batch(self, intents: Sequence[OrderIntent]) -> list[Any]:
        return [(RiskDecision(intent_id=i.intent_id, approved=False, reasons=self.reasons,
                              detail="test", idempotency_key=None), None) for i in intents]


@pytest.mark.parametrize(("reasons", "cause", "stopped"), [
    ([RejectReason.KILL_SWITCH, RejectReason.LOSS_STOP_PAUSED], "kill", False),
    ([RejectReason.LOSS_STOP_PAUSED], "pause", False),
    ([RejectReason.KILL_SWITCH, RejectReason.BOT_DISABLED], "", True),
    ([RejectReason.STRATEGY_DISABLED], "", True),
])
async def test_bucket_halt_rejections_pause_unless_hard(
        reasons: list[RejectReason], cause: str, stopped: bool) -> None:
    env = Env()
    env.add()
    env.seed()
    gw = _Rejecting(env.gw, reasons)
    for lane in env.bot.lanes:
        lane.gateway = gw
    env.bot.gateway = gw
    await env.run_for(2)
    assert env.bot.stopped is stopped
    assert env.bot.kill_paused is (not stopped)
    assert env.bot.pause_cause == cause


async def test_bucket_loss_pause_event_pauses_cancels_and_resumes() -> None:
    env = Env()
    env.add()
    env.seed()
    paused = [False]
    env.bot.kill_active = lambda: False
    env.bot.pause_active = lambda: paused[0]
    await env.run_for(2)
    ids = set(_placed(env))
    assert ids
    paused[0] = True
    env.bus.publish_nowait(PauseEvent(active=True, scope="all", reason="hourly loss"))
    await env.run_for(10)
    assert env.bot.kill_paused and env.bot.pause_cause == "pause" and not env.bot.stopped
    assert ids <= set(env.gw.cancels)  # nobody cancelled them: the bot does (URGENT)
    n = len(env.gw.intents)
    await env.run_for(5)
    assert len(env.gw.intents) == n
    assert "trading pause" in env.bot.status()
    paused[0] = False  # the poll sees the pause cleared (sigcup enable)
    await env.run_for(5)
    assert not env.bot.kill_paused and len(env.gw.intents) > n


# --------------------------------------------------------------------------- recycler


async def test_recycler_confirmed_kill_closes_offers_locally(tmp_path: Path) -> None:
    h = make_recycler(tmp_path)
    h.hold(("100", 100, 40.0), ("101", 50, 20.0))
    h.fv("100", 0.50)
    h.fv("101", 0.50)
    await h.rec.step()
    assert len(h.live()) == 2
    h.env.state.set_killed("t", "auto:test")
    h.env.bus.publish_nowait(KillEvent(active=True, reason="t", actor="t",
                                       cancel_all_confirmed=True))
    await h.run_for(30)
    assert h.rec.kill_paused and h.live() == [] and h.cancels == []
    assert h.rec.closed_by_cancel_all == 2


async def test_recycler_resume_drops_unsent_kill_cancels(tmp_path: Path) -> None:
    h = make_recycler(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.rec.step()
    [o] = h.live()
    h.rec.handle_event(KillEvent(active=True, reason="t", actor="t"))
    assert o.cancel_requested and o.cancel_reason == "kill switch"
    h.rec.handle_event(KillEvent(active=False, reason="ok", actor="nate"))
    assert not o.cancel_requested and h.rec.cancel_queue(h.env.clock.now()) == []


@pytest.mark.parametrize(("reasons", "paused"), [
    ({RejectReason.KILL_SWITCH, RejectReason.LOSS_STOP_PAUSED}, True),
    ({RejectReason.LOSS_STOP_PAUSED}, True),
    ({RejectReason.KILL_SWITCH, RejectReason.BOT_DISABLED}, False),
])
async def test_recycler_halt_rejections_pause_unless_hard(
        tmp_path: Path, reasons: set[RejectReason], paused: bool) -> None:
    from sigcup.bots.recycler import Leg

    h = make_recycler(tmp_path)
    leg = Leg(exchange_id="100", market_id="m100", title="t", side=Side.YES,
              price=0.5, qty=10, fair=0.5, avg_cost=0.4, held=100.0)
    intent = h.rec._intent(leg, 10, h.env.clock.now())
    dec = RiskDecision(intent_id=uuid.uuid4(), approved=False, reasons=sorted(reasons),
                       detail="t")
    h.rec._handle_result(leg, intent, dec, None, h.env.clock.now())
    assert h.rec.kill_paused is paused and h.rec.stopped is (not paused)


async def test_recycler_confirmed_holding_skew_margin(tmp_path: Path) -> None:
    h = make_recycler(tmp_path)
    h.hold(("100", 100, 40.0))  # adopted snapshot one minute ago
    rec = h.rec
    as_of = h.env.book.positions_as_of
    assert as_of is not None
    # A sale stamped 3 s BEFORE the snapshot (SIG's clock) may be missing from it:
    # counted (default margin 5 s).
    rec.sales.append(("100", as_of - timedelta(seconds=3), 20.0))
    assert rec.confirmed_holding("100", Side.YES, 100.0) == pytest.approx(80.0)
    # Older than the margin: in the snapshot, not subtracted twice.
    rec.sales.append(("100", as_of - timedelta(seconds=30), 10.0))
    assert rec.confirmed_holding("100", Side.YES, 100.0) == pytest.approx(80.0)
    # ROLLBACK (margin 0): only sales after the snapshot count.
    h0 = make_recycler(tmp_path / "zero", sale_skew_s=0.0)
    h0.hold(("100", 100, 40.0))
    t0 = h0.env.book.positions_as_of
    assert t0 is not None
    h0.rec.sales.append(("100", t0 - timedelta(seconds=3), 20.0))
    assert h0.rec.confirmed_holding("100", Side.YES, 100.0) == pytest.approx(100.0)


# --------------------------------------------------------------- catcher / market maker


async def test_catcher_and_mm_cancel_resting_opening_orders_on_quarantine() -> None:
    from tests.bots import test_catcher as tc
    from tests.bots import test_market_maker as tm

    cenv = tc.make_env(tc._base_cfg(min_write_spacing_s=0.1))
    for i in range(2):
        cenv.add(tc.ex_id(i), 0.5)
    await cenv.run_for(1)
    menv = tm.make_env()
    menv.add("1", 0.50)
    menv.add("2", 0.50)
    await menv.run_for(2)
    for bot, ex in ((cenv.cat, tc.ex_id(0)), (menv.mm, "1")):
        live = bot.live_orders()
        assert any(o.intent.exchange_id == ex for o in live)
        assert any(o.intent.exchange_id != ex for o in live)
        bot.handle_event(QuarantineEvent(exchange_id=ex, reason="drift",
                                         until=cenv.clock.now() + timedelta(minutes=30)))
        for o in live:
            hit = o.intent.exchange_id == ex and not o.intent.risk_reducing
            assert o.cancel_requested is hit or (not hit and o.cancel_reason != "quarantined")
            if hit:
                assert o.cancel_reason == "quarantined"
