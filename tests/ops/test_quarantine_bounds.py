"""10-03 review: overall bounds on the per-exchange quarantine (global kill instead),
the QuarantineEvent that makes bots cancel resting opening orders there, and the
spacing of triggered reconciliation runs (position poll / NOT_FOUND cancels)."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.core.models import QuarantineEvent, ResyncRequired
from sigcup.ops.reconcile import Reconciler
from tests.ops.test_reconcile import FakeKill, FakeReader
from tests.risk.fakes import T0, Env, make_env, position

EXS = ("100", "101", "102", "103")


@pytest.fixture
def env(tmp_path: Path) -> Env:
    e = make_env(tmp_path, live_strategies=frozenset({"sniper", "recycler"}))
    for ex in EXS:
        e.fv.set(ex, 0.5)
    return e


def make(env: Env, reader: Any, kill: FakeKill, **kw: Any) -> Reconciler:
    kw.setdefault("drift_action", "quarantine")
    return Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock,
                      storage=env.storage, bus=env.bus, sleep=lambda s: asyncio.sleep(0),
                      **kw)


def hold_all(env: Env) -> None:
    env.book.load_positions([position(ex, 100, 40) for ex in EXS], T0 - timedelta(hours=1))


def sig_rows(**qty: float) -> list[Any]:
    """SIG's positions: 100 shares each unless overridden (``e100=50``)."""
    return [position(ex, qty.get(f"e{ex}", 100), 0.4 * qty.get(f"e{ex}", 100))
            for ex in EXS]


async def test_quarantine_publishes_event_for_bots(env: Env) -> None:
    hold_all(env)
    sub = env.bus.subscribe(QuarantineEvent, name="t")
    reader, kill = FakeReader(), FakeKill()
    reader.push(sig_rows(e100=50))
    res = await make(env, reader, kill).run()
    assert [d.exchange_id for d in res.quarantined] == ["100"] and not kill.calls
    ev = sub.get_nowait()
    assert isinstance(ev, QuarantineEvent) and ev.exchange_id == "100"
    assert ev.until == env.clock.now() + timedelta(seconds=1800)
    assert sub.get_nowait() is None


@pytest.mark.parametrize("requarantine_kill", [True, False])
async def test_new_drift_on_quarantined_exchange_kills(env: Env,
                                                       requarantine_kill: bool) -> None:
    hold_all(env)
    reader, kill = FakeReader(), FakeKill()
    rec = make(env, reader, kill, requarantine_kill=requarantine_kill)
    reader.push(sig_rows(e100=50))
    await rec.run()
    assert env.book.quarantine.active("100", env.clock.now()) is not None
    env.clock.advance(60)
    reader.positions, reader.orders = [], []
    reader.push(sig_rows(e100=20))  # another unexplained gap on the same exchange
    res = await rec.run()
    if requarantine_kill:
        assert res.killed and kill.calls
        assert "already-quarantined exchange(s) 100" in kill.calls[0][0]
    else:  # ROLLBACK: extended, no kill
        assert not res.killed and [d.exchange_id for d in res.quarantined] == ["100"]


async def test_too_many_distinct_quarantines_per_hour_kill(env: Env) -> None:
    hold_all(env)
    reader, kill = FakeReader(), FakeKill()
    rec = make(env, reader, kill, quarantine_max_per_hour=2)
    seen: dict[str, float] = {}
    for i, ex in enumerate(("100", "101", "102")):
        env.clock.advance(60)
        seen[f"e{ex}"] = 50
        reader.positions, reader.orders = [], []
        reader.push(sig_rows(**seen))
        res = await rec.run()
        if i < 2:
            assert not res.killed and [d.exchange_id for d in res.quarantined] == [ex]
        else:
            assert res.killed
            assert "3 exchanges quarantined within 60 min > 2" in kill.calls[0][0]
    # Outside the window the count starts again.
    env.clock.advance(3600 + 1)
    env.book.quarantine.clear()
    reader.positions, reader.orders = [], []
    seen["e103"] = 50
    reader.push(sig_rows(**seen))
    kill.calls.clear()
    res = await rec.run()
    assert not res.killed and [d.exchange_id for d in res.quarantined] == ["103"]


@pytest.mark.parametrize(("frac", "kills"), [(0.5, False), (0.01, True)])
async def test_drift_worth_more_than_bankroll_fraction_kills(env: Env, frac: float,
                                                             kills: bool) -> None:
    hold_all(env)
    env.book.set_cash_balance(1_000.0, env.clock.now())  # bankroll ~1,000 + 200 holdings
    reader, kill = FakeReader(), FakeKill()
    reader.push(sig_rows(e100=50))  # gap 50 x 0.40 (SIG's average cost) = 20
    res = await make(env, reader, kill, quarantine_max_bankroll_frac=frac).run()
    assert res.killed is kills
    if kills:
        assert "drift worth 20 > 0.01 x bankroll" in kill.calls[0][0]
    else:
        assert [d.exchange_id for d in res.quarantined] == ["100"]


async def test_unknown_bankroll_skips_the_value_bound(env: Env) -> None:
    hold_all(env)  # no cash read: bankroll unknown
    reader, kill = FakeReader(), FakeKill()
    reader.push(sig_rows(e100=50))
    res = await make(env, reader, kill, quarantine_max_bankroll_frac=1e-9).run()
    assert not res.killed and [d.exchange_id for d in res.quarantined] == ["100"]


def test_drift_value_prices() -> None:
    from sigcup.ops.reconcile import Drift

    assert Reconciler._drift_value(Drift("x", 100, 50, ours_cost=40, sig_cost=30)) == \
        pytest.approx(50 * 0.6)  # SIG's average cost
    assert Reconciler._drift_value(Drift("x", 100, 0, ours_cost=40, sig_cost=0)) == \
        pytest.approx(100 * 0.4)  # SIG flat: ours
    assert Reconciler._drift_value(Drift("x", 100, 0)) == pytest.approx(100)  # $1 a share


# ------------------------------------------------------------- triggered-run spacing


async def _one_resync(env: Env, reason: str, since_last_s: float, **kw: Any) -> list[float]:
    sleeps: list[float] = []

    async def sleep(s: float) -> None:
        sleeps.append(s)
        await asyncio.sleep(0)

    reader = FakeReader()
    reader.push(sig_rows())
    rec = Reconciler(reader=reader, book=env.book, kill=FakeKill(), clock=env.clock,
                     bus=env.bus, sleep=sleep, **kw)
    rec.last_run = env.clock.now() - timedelta(seconds=since_last_s)
    sub = env.bus.subscribe(ResyncRequired, name="recon")
    await env.bus.publish(ResyncRequired(market_id=None, reason=reason))
    task = asyncio.create_task(rec.follow_resyncs(sub))
    for _ in range(50):
        await asyncio.sleep(0)
        if rec.last_result is not None:
            break
    task.cancel()
    assert rec.last_result is not None and rec.last_result.trigger == f"resync:{reason}"
    assert rec.last_timer_run is None  # triggered runs never count as timer runs
    return sleeps


@pytest.mark.parametrize("reason", ["account_position_change",
                                    "account_cancel_found_closed"])
async def test_triggered_runs_spaced_30s(env: Env, reason: str) -> None:
    hold_all(env)
    assert await _one_resync(env, reason, 5.0) == [pytest.approx(25.0)]


async def test_other_resyncs_keep_the_10s_floor(env: Env) -> None:
    hold_all(env)
    assert await _one_resync(env, "account_order_unknown", 5.0) == [pytest.approx(5.0)]


async def test_triggered_spacing_configurable(env: Env) -> None:
    hold_all(env)
    sleeps = await _one_resync(env, "account_position_change", 5.0,
                               triggered_min_interval_s=10.0)
    assert sleeps == [pytest.approx(5.0)]


async def test_timer_run_sets_last_timer_run(env: Env) -> None:
    hold_all(env)
    reader = FakeReader()
    reader.push(sig_rows())
    rec = make(env, reader, FakeKill())
    await rec.run("resync:x")
    assert rec.last_run is not None and rec.last_timer_run is None
    await rec.run("timer")
    assert rec.last_timer_run == rec.last_run
