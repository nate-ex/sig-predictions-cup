"""10-03 review fixes outside the bots and the reconciler:

- the kill switch's KillEvent says whether its cancel-all is confirmed, and a late
  confirmation publishes a second, confirmed KillEvent (bots close orders locally);
- the executor skips the NOT_FOUND -> reconciliation request while killed;
- the loss guard's cash cross-check values the fast position poll when it is newer;
- only TIMER reconciliation runs refresh SIG's P&L / cash (app).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sigcup.clients.sig_errors import NotFound
from sigcup.core.models import KillEvent, ResyncRequired
from sigcup.ops.position_poll import PositionSnapshot
from tests.execution.test_executor_fast_recon import _drain, _resting, reasons
from tests.ops.test_kill_switch import make_ks
from tests.risk.fakes import FakeWriteClient, make_env, position
from tests.risk.test_loss_rest_snapshot import EX, LIMITS
from tests.risk.test_risk_reform import _guard, _setup

# ------------------------------------------------------------------ kill switch


def _kill_events(sub: Any) -> list[KillEvent]:
    out = []
    while (e := sub.get_nowait()) is not None:
        if isinstance(e, KillEvent):
            out.append(e)
    return out


async def test_kill_event_carries_confirmed_cancel_all(tmp_path: Path) -> None:
    c = FakeWriteClient()
    c.script("cancel_all", 3)
    ks, bus, _ = make_ks(tmp_path, {"sniper": c})
    sub = bus.subscribe(KillEvent)
    rep = await ks.engage("t", "manual:cli")
    assert rep.confirmed and rep.event_published
    [ev] = _kill_events(sub)
    assert ev.active and ev.cancel_all_confirmed
    for _ in range(5):
        await asyncio.sleep(0)
    assert _kill_events(sub) == []  # no second event when confirmed in time


async def test_late_cancel_all_publishes_confirmed_kill_event(tmp_path: Path) -> None:
    gate = asyncio.Event()

    class Slow:
        async def cancel_all(self, tournament_id: str | None = None, **kw: Any) -> int:
            await gate.wait()
            return 2

    ks, bus, _ = make_ks(tmp_path, {"sniper": Slow()}, confirm_wait_s=0.01)
    sub = bus.subscribe(KillEvent)
    rep = await ks.engage("t", "auto:test")
    assert not rep.confirmed
    [first] = _kill_events(sub)
    assert first.active and not first.cancel_all_confirmed
    gate.set()
    await ks.wait_cancels()
    for _ in range(5):
        await asyncio.sleep(0)
    [second] = _kill_events(sub)
    assert second.active and second.cancel_all_confirmed and rep.confirmed


async def test_late_confirmation_after_release_publishes_nothing(tmp_path: Path) -> None:
    gate = asyncio.Event()

    class Slow:
        async def cancel_all(self, tournament_id: str | None = None, **kw: Any) -> int:
            await gate.wait()
            return 1

    ks, bus, _ = make_ks(tmp_path, {"sniper": Slow()}, confirm_wait_s=0.01)
    await ks.engage("t", "auto:test")
    sub = bus.subscribe(KillEvent)
    ks.state.enable_all("ok", "nate")
    gate.set()
    await ks.wait_cancels()
    for _ in range(5):
        await asyncio.sleep(0)
    assert _kill_events(sub) == []  # never re-pause bots after Nate re-enabled


# ------------------------------------------------------------------ executor


async def test_not_found_while_killed_requests_no_reconciliation(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    env.fv.set("100", 0.5)
    sub = env.bus.subscribe(ResyncRequired)
    await _resting(env, "61")
    env.state.set_killed("t", "auto:test")
    env.client.script("cancel_order", NotFound(404, "NOT_FOUND"))
    assert not await env.gateway.cancel_order("61", reason="t")
    await _drain()
    assert reasons(sub) == []
    assert env.executor.closed_resyncs == 0 and env.executor.closed_resyncs_skipped == 1
    assert env.book.entry_by_order_id("61") is None  # still stops counting as open


# ------------------------------------------------------------------ loss guard


async def test_cash_cross_check_uses_newer_poll_snapshot(tmp_path: Path) -> None:
    """Montana again, but the 64k catch is only in the fast poll (no reconciliation
    adoption yet): the cash cross-check must not see a 64k loss."""
    env, clock = _setup(tmp_path)
    g, _, kill, _ = _guard(env, clock, LIMITS)
    env.fv.set(EX, 0.5)
    env.book.load_positions([], clock.now() - timedelta(minutes=10))
    env.book.set_cash_balance(100_000, clock.now() - timedelta(minutes=10))
    await g.tick()
    clock.advance(60)
    snap: list[PositionSnapshot | None] = [PositionSnapshot(clock.now(), {EX: -128_000.0})]
    g._position_poll = lambda: snap[0]
    env.book.set_cash_balance(36_000, clock.now())
    clock.advance(30)
    env.fv.set(EX, 0.5)
    st = await g.tick()
    assert not kill.calls and st.daily_pnl == pytest.approx(0)
    assert g.last_cash_total == pytest.approx(0)
    # An OLDER poll than the adopted snapshot is ignored (adopted: flat -> the loss).
    snap[0] = PositionSnapshot(clock.now() - timedelta(hours=1), {EX: -128_000.0})
    await g.tick()
    assert g.last_cash_total == pytest.approx(-64_000)


def test_rest_value_poll_quantities_with_snapshot_prices(tmp_path: Path) -> None:
    env, clock = _setup(tmp_path)
    p = position(EX, -1_000, 300.0).model_copy(update={"current_price": 0.6})
    env.book.load_positions([p, position("101", 500, 100.0)], clock.now())
    newer = (clock.now() + timedelta(seconds=25), {EX: -2_000.0, "101": 500.0})
    # 100: NO 2,000 at SIG's snapshot mark 0.6 -> 800; 101: no mark -> average cost 100.
    assert env.book.rest_position_value(lambda ex: None, poll=newer) == pytest.approx(900)
    older = (clock.now() - timedelta(seconds=25), {EX: -2_000.0})
    assert env.book.rest_position_value(lambda ex: None, poll=older) == pytest.approx(500)
    # No adopted snapshot yet: the poll alone.
    env.book.rest_snapshot_as_of = None
    assert env.book.rest_position_value(lambda ex: 0.5, poll=newer) == pytest.approx(1_250)


# ------------------------------------------------------------------ app P&L loop


async def test_pnl_refresh_only_after_timer_runs() -> None:
    from sigcup.app import App

    calls: list[datetime] = []
    rec = SimpleNamespace(last_timer_run=None, last_run=None)

    async def refresh() -> None:
        calls.append(datetime.now())

    fake = SimpleNamespace(reconciler=rec, _refresh_external_pnl=refresh)
    task = asyncio.create_task(App._pnl_cross_check_loop(fake, poll_s=0))  # type: ignore[arg-type]
    for _ in range(5):
        await asyncio.sleep(0)
    rec.last_run = datetime(2026, 10, 3, 12, 0)  # a triggered run
    for _ in range(5):
        await asyncio.sleep(0)
    assert calls == []
    rec.last_timer_run = rec.last_run = datetime(2026, 10, 3, 12, 5)
    for _ in range(5):
        await asyncio.sleep(0)
    task.cancel()
    assert len(calls) == 1
