"""Per-exchange quarantine instead of the global kill (2026-10-02: ~5 h lost to halts),
and the own-order coverage cost check (SIG auto-cancels orders it can no longer fund when
one fills, so vanished orders are common after a catch and coverage is easily inflated).
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.core.models import AlertEvent, AlertLevel, Position, RejectReason, Side
from sigcup.ops.reconcile import Reconciler
from tests.ops.test_reconcile import FakeKill, FakeReader
from tests.ops.test_reconcile_unacked import EX, alerts, replay_963
from tests.risk.fakes import T0, Env, intent, make_env, order_info, position

QTITLE = "Position drift: exchange(s) QUARANTINED (no kill)"


@pytest.fixture
def env(tmp_path: Path) -> Env:
    e = make_env(tmp_path, live_strategies=frozenset({"sniper", "recycler"}))
    for ex in ("100", "101", "102", "103"):
        e.fv.set(ex, 0.5)
    return e


def make(env: Env, reader: Any, kill: FakeKill, **kw: Any) -> Reconciler:
    kw.setdefault("drift_action", "quarantine")
    return Reconciler(reader=reader, book=env.book, kill=kill, clock=env.clock,
                      storage=env.storage, bus=env.bus, sleep=lambda s: asyncio.sleep(0),
                      **kw)


async def test_single_exchange_drift_quarantines_not_kills(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40), position("101", 10, 4)],
                            T0 - timedelta(hours=1))
    sub = env.bus.subscribe(AlertEvent, name="t")
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 50, 20), position("101", 10, 4)])
    res = await make(env, reader, kill).run()
    assert not kill.calls and not res.killed and res.drift == []
    assert [d.exchange_id for d in res.quarantined] == ["100"]
    assert env.book.position_qty("100") == 50  # SIG adopted
    q = env.book.quarantine.active("100", env.clock.now())
    assert q is not None and q.ours == 100 and q.sig == 50
    assert q.until == env.clock.now() + timedelta(seconds=1800)
    assert env.book.quarantine.active("101", env.clock.now()) is None
    crit = [(t, b) for lvl, t, b in alerts(env, sub) if lvl is AlertLevel.CRITICAL]
    assert crit and crit[0][0] == QTITLE and "100 ours=100 sig=50" in crit[0][1]
    assert not res.ok
    assert "quarantined=['100']" in env.storage.tables["reconciliation_runs"][0]["detail"]


async def test_unknown_order_still_kills_globally(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40)], T0 - timedelta(hours=1))
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 50, 20)], [order_info("o-x", "101")])
    res = await make(env, reader, kill).run()
    assert kill.calls and res.killed and res.quarantined == []
    assert "unknown open orders" in kill.calls[0][0]
    assert env.book.quarantine.entries(env.clock.now()) == []
    # Unknown order alone: kill as before.
    reader2, kill2 = FakeReader(), FakeKill()
    reader2.push([position("100", 50, 20)], [order_info("o-y", "101")])
    res2 = await make(env, reader2, kill2).run()
    assert kill2.calls and res2.killed


@pytest.mark.parametrize(("n", "kills"), [(3, False), (4, True)])
async def test_drift_on_more_than_n_exchanges_kills(env: Env, n: int, kills: bool) -> None:
    exs = ["100", "101", "102", "103"][:n]
    env.book.load_positions([position(ex, 100, 40) for ex in exs], T0 - timedelta(hours=1))
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(ex, 50, 20) for ex in exs])
    res = await make(env, reader, kill, quarantine_max_exchanges=3).run()
    assert bool(kill.calls) is kills and res.killed is kills
    if kills:
        assert "not quarantined: drift on 4 exchanges > 3" in kill.calls[0][0]
        assert res.quarantined == []
    else:
        assert sorted(d.exchange_id for d in res.quarantined) == exs


async def test_rollback_switch_kills(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40)], T0 - timedelta(hours=1))
    reader, kill = FakeReader(), FakeKill()
    reader.push([position("100", 50, 20)])
    res = await make(env, reader, kill, drift_action="kill").run()
    assert kill.calls and res.killed and res.quarantined == []
    assert "not quarantined" not in kill.calls[0][0]  # legacy kill text


class ConfirmFails(FakeReader):
    async def get_positions(self, slug: str | None = None) -> list[Position]:
        if self.calls >= 1:
            self.calls += 1
            raise RuntimeError("503")
        return await super().get_positions(slug)


async def test_failed_confirm_read_kills(env: Env) -> None:
    """No fresh positions to confirm the drift: global kill as before."""
    env.book.load_positions([position("100", 100, 40)], T0 - timedelta(hours=1))
    reader, kill = ConfirmFails(), FakeKill()
    reader.push([position("100", 50, 20)])
    res = await make(env, reader, kill).run()
    assert kill.calls and res.killed and "confirm read failed" in kill.calls[0][0]


async def test_quarantine_blocks_opening_allows_closing_and_expires(env: Env) -> None:
    env.book.load_positions([position("100", 100, 40)], T0 - timedelta(hours=1))
    now = env.clock.now()
    env.book.quarantine.add("100", now, 1800, "test", ours=100, sig=50)
    d = env.manager.decide(intent("100", qty=10, price=0.40), reserve=False)
    assert not d.approved and RejectReason.QUARANTINED in d.reasons
    assert "quarantined" in d.detail
    # Other exchanges trade normally.
    assert env.manager.decide(intent("101", qty=10, price=0.40), reserve=False).approved
    # A verified closing order (recycler sells part of the held YES) passes.
    from sigcup.core.models import Action
    close = intent("100", side=Side.YES, action=Action.SELL, qty=50, price=0.55,
                   strategy="recycler", risk_reducing=True)
    assert env.manager.decide(close, reserve=False).approved
    # A false risk-reducing claim does not get through the quarantine.
    fake = intent("100", qty=10, price=0.40, risk_reducing=True)
    assert RejectReason.QUARANTINED in env.manager.decide(fake, reserve=False).reasons
    env.clock.advance(1801)
    env.fv.set("100", 0.5)
    assert env.manager.decide(intent("100", qty=10, price=0.40), reserve=False).approved
    assert env.book.quarantine.entries(env.clock.now()) == []


async def test_new_drift_extends_quarantine(env: Env) -> None:
    now = env.clock.now()
    env.book.quarantine.add("100", now, 1800, "a")
    env.book.quarantine.add("100", now + timedelta(minutes=10), 600, "b")  # earlier end
    q = env.book.quarantine.active("100", now)
    assert q is not None and q.until == now + timedelta(seconds=1800) and q.since == now
    env.book.quarantine.add("100", now + timedelta(minutes=20), 1800, "c")
    q = env.book.quarantine.active("100", now + timedelta(minutes=20))
    assert q is not None and q.until == now + timedelta(minutes=50)


# --------------------------------------------------- own-order coverage: cost check


@pytest.fixture
def env963(tmp_path: Path) -> Env:
    e = make_env(tmp_path, live_strategies=frozenset({"sniper", "recycler"}))
    e.mapping.add(EX)
    e.fv.set(EX, 0.25)
    return e


async def test_cost_consistent_coverage_still_adopted(env963: Env) -> None:
    """963 itself: 72,631 @0.76 + 11,087 @0.79 = 63,958 NO cost; SIG says 63,947.6."""
    await replay_963(env963)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, -83_718, 63_947.6)])
    reader.fills[EX] = []
    res = await make(env963, reader, kill, cost_check_tol=0.02).run()
    assert not kill.calls and res.corrected == [EX] and res.quarantined == []
    assert res.cost_inconsistent == {}


@pytest.mark.parametrize("sig_cost", [41_859.0, 75_000.0])  # 0.50/sh; 0.896/sh
async def test_cost_inconsistent_coverage_not_adopted_silently(env963: Env,
                                                               sig_cost: float) -> None:
    """The orders (0.76-0.79 NO) could cover the size, but SIG's cost says the shares
    were bought at another price: not our vanished orders (most were auto-cancelled)."""
    await replay_963(env963)
    sub = env963.bus.subscribe(AlertEvent, name="t")
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, -83_718, sig_cost)])
    reader.fills[EX] = []
    res = await make(env963, reader, kill, cost_check_tol=0.02).run()
    assert res.corrected == [] and EX in res.cost_inconsistent
    assert "0.760-0.790" in res.cost_inconsistent[EX]
    assert not kill.calls and [d.exchange_id for d in res.quarantined] == [EX]
    got = alerts(env963, sub)
    assert not any("SIG's fills list lags" in t for _, t, _ in got)
    crit = [b for lvl, t, b in got if lvl is AlertLevel.CRITICAL and t == QTITLE]
    assert crit and "SIG cost" in crit[0]
    q = env963.book.quarantine.active(EX, env963.clock.now())
    assert q is not None and "SIG cost" in q.reason
    # The closed orders were not consumed by a silent adoption.
    assert len(env963.book.recent_closed(EX)) == 2


async def test_cost_inconsistent_with_rollback_kills(env963: Env) -> None:
    await replay_963(env963)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, -83_718, 41_859.0)])
    reader.fills[EX] = []
    res = await make(env963, reader, kill, cost_check_tol=0.02, drift_action="kill").run()
    assert kill.calls and res.killed


async def test_cost_check_off_by_default_keeps_old_rule(env963: Env) -> None:
    await replay_963(env963)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, -83_718, 41_859.0)])
    reader.fills[EX] = []
    res = await make(env963, reader, kill).run()
    assert res.corrected == [EX] and not kill.calls


@pytest.mark.parametrize(("cost", "ok"), [(22_200.0, True), (22_550.0, True),
                                          (21_750.0, False), (23_000.0, False)])
async def test_cost_check_on_top_of_existing_position(env963: Env, cost: float,
                                                      ok: bool) -> None:
    """We already hold 10,000 NO @0.70 (7,000); one vanished 20,000 NO @0.76 order:
    SIG's 30,000 NO must cost 7,000 + 20,000 x 0.76 = 22,200 (+/- 0.02 x 20,000)."""
    from sigcup.core.models import OrderStatus
    from tests.ops.test_reconcile_unacked import resting_no_buy

    env963.book.load_positions([position(EX, -10_000, 7_000.0)], T0 - timedelta(minutes=5))
    k = await resting_no_buy(env963, "5000001", 20_000, 0.76)
    env963.clock.advance(60)
    env963.book.close_entry(k, OrderStatus.CANCELLED, uncertain=True)
    reader, kill = FakeReader(), FakeKill()
    reader.push([position(EX, -30_000, cost)])
    reader.fills[EX] = []
    res = await make(env963, reader, kill, cost_check_tol=0.02).run()
    assert (res.corrected == [EX]) is ok
    assert (EX in res.cost_inconsistent) is (not ok)
    assert not kill.calls
    assert env963.book.position_qty(EX) == -30_000  # SIG adopted either way
