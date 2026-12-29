"""Recycler: closing sells at/above fair on held positions.

Most tests run the bot against the REAL risk stack (RiskManager + ExposureBook +
Executor + RiskGatedExecutor from tests/risk/fakes, fake SIG write client), so "the risk
manager accepts the closing sell" and "never oversell" are checked against the real
accounting, not a stub. One test runs the full app against the in-process mock SIG.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Callable, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from sigcup.bots.recycler import Recycler, RecyclerConfig, recycle_price
from sigcup.clients._sig_write import BatchItemResult, BatchResult, OrderPayload
from sigcup.core.models import (
    TICK,
    Action,
    AlertEvent,
    AlertLevel,
    ExecMode,
    Fill,
    FillEvent,
    KeyName,
    KillEvent,
    OrderIntent,
    OrderStatus,
    PauseEvent,
    RejectReason,
    Side,
    is_on_tick,
)
from tests.risk.fakes import Env, ack, intent, make_env, position

LIVE = frozenset({"sniper", "probe", "catcher", "recycler"})


# --------------------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------------------


class Harness:
    def __init__(self, env: Env, rec: Recycler) -> None:
        self.env = env
        self.rec = rec
        self.fresh: dict[str, float] = {}

    def fv(self, ex: str, p: float, conf: float = 0.9) -> None:
        self.fresh[ex] = p
        self.env.fv.set(ex, p, confidence=conf, age_s=0.5)

    def hold(self, *rows: tuple[str, float, float]) -> None:
        """(exchange, signed qty, side-relative cost basis) -> REST positions."""
        self.env.book.load_positions(
            [position(ex, q, c) for ex, q, c in rows],
            as_of=self.env.clock.now() - timedelta(minutes=1))

    async def run_for(self, seconds: float, tick: float = 0.5, refresh: bool = True) -> None:
        end = self.env.clock.now() + timedelta(seconds=seconds)
        while self.env.clock.now() < end and not self.rec.stopped:
            if refresh:
                for ex, p in self.fresh.items():
                    self.env.fv.set(ex, p, confidence=0.9, age_s=0.5)
            await self.rec.step()
            self.env.clock.advance(tick)

    def resnap(self) -> None:
        """What reconciliation does every few minutes: SIG's REST positions (here: the
        same as the book's) adopted as a snapshot taken now. The recycler re-offers
        after an expired / cancelled order only once such a snapshot is newer."""
        from sigcup.core.models import Position

        book = self.env.book
        book.load_positions(
            [Position(exchange_id=ex, market_id=st.market_id, quantity=st.qty,
                      avg_cost=st.cost / abs(st.qty), cost_basis=st.cost,
                      current_price=st.rest_mark)
             for ex, st in book.positions.items() if abs(st.qty) > 1e-9],
            as_of=self.env.clock.now())

    @property
    def sent(self) -> list[OrderPayload]:
        return [p for c in self.env.client.calls["place_batch"] for p in c["items"]]

    @property
    def cancels(self) -> list[str]:
        return [c["order_id"] for c in self.env.client.calls["cancel_order"]]

    def live(self) -> list[Any]:
        return self.rec.live_orders()


def auto_ack(env: Env) -> None:
    ids = itertools.count(1)

    def respond(items: Sequence[OrderPayload], key: Any) -> BatchResult:
        return BatchResult(http_status=200, complete=True, items=[
            BatchItemResult(index=i, ok=True, status=200, ack=ack(
                p.exchange_id, order_id=f"r{next(ids)}", qty=p.quantity, side=p.side,
                action=p.action, price=p.price))
            for i, p in enumerate(items)])

    env.client.script("place_batch", *([respond] * 200))


def make(tmp_path: Path, **cfg: Any) -> Harness:
    env = make_env(tmp_path, live_strategies=LIVE)
    auto_ack(env)
    # These tests pin the original at/above-fair rule ("premium" mode); the take-profit
    # default is covered by test_recycler_take_profit.py.
    base: dict[str, Any] = dict(max_order_cost=env.config.limits.max_order_cost,
                                mode="premium")
    base.update(cfg)
    rec = Recycler(gateway=env.gateway, fair_values=env.fv, mappings=env.mapping,
                   holdings=env.book, clock=env.clock, config=RecyclerConfig(**base),
                   bus=env.bus)
    return Harness(env, rec)


def fill_for(h: Harness, order_id: str, ex: str, side: Side, yes_price: float,
             qty: float) -> Fill:
    return Fill(order_id=order_id, exchange_id=ex, market_id=f"m{ex}", side=side,
                price=yes_price, quantity=qty, executed_at=h.env.clock.now(),
                origin="realtime")


# --------------------------------------------------------------------------------------
# Pricing
# --------------------------------------------------------------------------------------


def test_recycle_price_never_below_fair_and_on_tick() -> None:
    for i in range(0, 1001):
        fair_side = i / 1000
        for premium in (0.0, 0.002, 0.005, 0.01):
            p = recycle_price(fair_side, premium)
            if p is None:
                assert fair_side + premium > 0.995
                continue
            assert is_on_tick(p)
            assert p >= fair_side - 1e-9
            assert p < fair_side + premium + TICK + 1e-9  # rounded UP by < one tick
    assert recycle_price(0.503, 0.0) == 0.505
    assert recycle_price(0.50, 0.0) == 0.50
    assert recycle_price(0.998, 0.0) is None


# --------------------------------------------------------------------------------------
# Placement through the real risk manager
# --------------------------------------------------------------------------------------


async def test_yes_holding_offered_at_fair_and_risk_manager_accepts(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))  # 100 YES @ 0.40
    h.fv("100", 0.503)
    await h.rec.step()
    assert len(h.sent) == 1
    p = h.sent[0]
    assert (p.side, p.action, p.quantity, p.price) == (Side.YES, Action.SELL, 100, 0.505)
    o = h.live()[0]
    assert o.intent.risk_reducing and o.intent.strategy == "recycler"
    assert o.intent.bot is KeyName.SNIPER
    assert o.record is not None and o.record.status is OrderStatus.RESTING
    # The risk layer recorded it as a verified closing order (no strategy spend).
    entry = h.env.book.entry_by_order_id(o.record.order_id)
    assert entry is not None and entry.risk_reducing
    assert h.env.book.view().bucket_spend.get("recycler", 0.0) == 0.0


async def test_no_holding_sells_no_at_or_above_no_fair(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("200", -200, 60.0))  # 200 NO @ 0.30
    h.fv("200", 0.598)  # NO fair 0.402 -> sell NO @ 0.405
    await h.rec.step()
    p = h.sent[0]
    assert (p.side, p.action, p.quantity, p.price) == (Side.NO, Action.SELL, 200, 0.405)
    assert p.price >= 1 - 0.598


async def test_premium_is_added_and_rounded_up(tmp_path: Path) -> None:
    h = make(tmp_path, premium=0.01)
    h.hold(("100", 50, 20.0))
    h.fv("100", 0.501)
    await h.rec.step()
    assert h.sent[0].price == 0.515  # ceil_tick(0.511)


async def test_min_locked_edge_gate(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 48.0), ("101", 100, 47.0))  # locked 0.02 vs 0.03 at fair 0.50
    h.fv("100", 0.50)
    h.fv("101", 0.50)
    await h.rec.step()
    assert [p.exchange_id for p in h.sent] == ["101"]
    assert {s.exchange_id: s.reason for s in h.rec.last_skips} == {"100": "edge_below_min"}


async def test_untradable_exchanges_skipped(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.env.mapping.add("103", verified=False)
    h.hold(("100", 100, 30.0), ("101", 100, 30.0), ("102", 100, 30.0), ("103", 100, 30.0))
    h.env.fv.set("100", 0.5, confidence=0.6)  # low confidence
    h.env.fv.set("101", 0.5, age_s=61)  # stale
    h.fv("103", 0.5)  # unverified mapping; 102 has no FV
    await h.rec.step()
    assert h.sent == []
    assert {s.exchange_id: s.reason for s in h.rec.last_skips} == {
        "100": "low_confidence", "101": "fv_stale", "102": "fv_missing",
        "103": "mapping_not_verified"}


async def test_split_by_max_order_cost(tmp_path: Path) -> None:
    h = make(tmp_path)  # max_order_cost 1,500 in the test env
    h.hold(("100", 10_000, 2_000.0))  # 10,000 YES @ 0.20
    h.fv("100", 0.50)  # canonical NO 0.50/share -> 3,000 shares per order
    await h.rec.step()
    assert sorted(p.quantity for p in h.sent) == [1_000, 3_000, 3_000, 3_000]
    assert len(h.env.client.calls["place_batch"]) == 1  # one write
    assert all(o.record is not None and o.record.status is OrderStatus.RESTING
               for o in h.live())


# --------------------------------------------------------------------------------------
# Never oversell
# --------------------------------------------------------------------------------------


async def test_capped_by_other_open_closing_orders(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    # Another closing order (any bot) already claims 60 of the 100 YES.
    other = intent("100", side=Side.YES, action=Action.SELL, qty=60, price=0.55,
                   risk_reducing=True, strategy="sniper")
    d = h.env.manager.decide(other)
    assert d.approved and d.detail == "risk_reducing"
    await h.rec.step()
    assert [p.quantity for p in h.sent] == [40]
    # A second pass with everything claimed offers nothing more.
    h.env.clock.advance(15)
    h.fv("100", 0.50)
    await h.rec.step()
    assert [p.quantity for p in h.sent] == [40]


async def test_recycle_fraction(tmp_path: Path) -> None:
    h = make(tmp_path, recycle_fraction=0.5)
    h.hold(("100", 101, 40.4))
    h.fv("100", 0.50)
    await h.rec.step()
    assert [p.quantity for p in h.sent] == [50]


async def test_opposite_opening_bid_does_not_block_recycling(tmp_path: Path) -> None:
    """Risk-layer fix (2026-10-01 PM): an earlier OPENING bid on the opposite side (e.g.
    the catcher's NO bid) no longer absorbs our YES holding ahead of a closing order, so
    the recycler offers the full position (the catcher bid counts as uncovered)."""
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    catcher_no = intent("100", side=Side.NO, action=Action.BUY, qty=70, price=0.40,
                        strategy="catcher", bot=KeyName.PROBES, min_edge=0.10)
    assert h.env.manager.decide(catcher_no).approved
    await h.rec.step()
    assert [p.quantity for p in h.sent] == [100]
    o = h.live()[0]
    assert o.record is not None and o.record.status is OrderStatus.RESTING
    assert h.env.book.view().capital_at_risk == pytest.approx(40 + 70 * 0.40)


async def test_risk_manager_rejects_oversized_closing_claim(tmp_path: Path) -> None:
    from sigcup.risk.limits import DEFAULT_STRATEGIES

    # Pin the original take-profit exception (75% / 2 pts); live default is cost + 1 pt
    # since Nate ~21:15 ET 10-01 (tests/bots/test_recycler_take_profit.py).
    strats = dict(DEFAULT_STRATEGIES)
    strats["sniper"] = strats["sniper"].model_copy(update={"budget": 35_000,
                                                            "exchange_cap": 3_000})
    strats["recycler"] = strats["recycler"].model_copy(update={
        "close_below_fair_take_frac": 0.75, "close_below_fair_min_profit": 0.02})
    env = make_env(tmp_path, live_strategies=LIVE, strategies=strats)
    env.book.load_positions([position("100", 100, 40.0)], as_of=env.clock.now())
    env.fv.set("100", 0.50)
    too_big = intent("100", side=Side.YES, action=Action.SELL, qty=101, price=0.50,
                     risk_reducing=True, strategy="recycler")
    d = env.manager.decide(too_big, reserve=False)
    assert not d.approved and RejectReason.OTHER in d.reasons
    # The recycler strategy's 0 budget also blocks it as an opening order.
    as_open = too_big.model_copy(update={"risk_reducing": False})
    d2 = env.manager.decide(as_open, reserve=False)
    assert not d2.approved and RejectReason.STRATEGY_BUDGET in d2.reasons
    # Below fair is rejected for a verified closing order unless it takes >= 75% of the
    # expected profit (take-profit exception: cost 0.40, fair 0.50 -> >= 0.475).
    below = intent("100", side=Side.YES, action=Action.SELL, qty=100, price=0.47,
                   risk_reducing=True, strategy="recycler")
    d3 = env.manager.decide(below, reserve=False)
    assert not d3.approved and RejectReason.WRONG_SIDE_OF_FV in d3.reasons
    for px in (0.475, 0.495, 0.50):
        ok = below.model_copy(update={"price": px})
        assert env.manager.decide(ok, reserve=False).approved, px


async def test_net_position_after_netting(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold()
    h.env.clock.advance(1)
    # Catcher bought 100 YES @ 0.40, then 30 NO @ 0.50: 30 pairs paid out -> net 70 YES.
    h.env.book.apply_fill(fill_for(h, "c1", "100", Side.YES, 0.40, 100))
    h.env.book.apply_fill(fill_for(h, "c2", "100", Side.NO, 0.50, 30))
    assert h.env.book.position_qty("100") == pytest.approx(70)
    h.fv("100", 0.50)
    await h.rec.step()
    p = h.sent[0]
    assert (p.side, p.action, p.quantity, p.price) == (Side.YES, Action.SELL, 70, 0.50)


async def test_holdings_reduced_cancels(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.rec.step()
    oid = h.live()[0].record.order_id
    # Holdings drop to 60 under our 100-share offer (e.g. another order netted them).
    h.hold(("100", 60, 24.0))
    await h.run_for(11)
    assert h.cancels == [oid]
    assert h.env.client.calls["cancel_all"] == []
    # Re-offered at the reduced size once a newer REST snapshot confirms the position.
    await h.run_for(5)
    h.resnap()
    await h.run_for(11)
    assert [p.quantity for p in h.sent] == [100, 60]


# --------------------------------------------------------------------------------------
# Refresh / reprice / stop
# --------------------------------------------------------------------------------------


async def test_fv_move_reprices_via_cancel_order(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.rec.step()
    first = h.live()[0].record.order_id
    h.fv("100", 0.507)  # < 0.01: no reprice
    await h.run_for(15)
    assert h.cancels == []
    h.fv("100", 0.51)  # moved 0.01 -> cancel, then (position re-confirmed) re-place at 0.51
    await h.run_for(12)
    h.resnap()
    await h.run_for(13)
    assert h.cancels == [first]
    assert [p.price for p in h.sent] == [0.50, 0.51]
    assert h.env.client.calls["cancel_all"] == []
    assert h.rec.cancel_all_calls == 0


async def test_adverse_fv_stops_recycling_and_keeps_position(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.rec.step()
    first = h.live()[0].record.order_id
    h.fv("100", 0.425)  # fair - cost = 0.025 < 0.03
    await h.run_for(60)
    assert h.cancels == [first]
    assert len(h.sent) == 1  # never re-placed
    assert h.env.book.position_qty("100") == pytest.approx(100)  # position kept
    assert not h.rec.stopped


async def test_stale_fv_cancels(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.rec.step()
    first = h.live()[0].record.order_id
    await h.run_for(70, refresh=False)  # FV goes > 60 s old
    assert h.cancels == [first]
    assert len(h.sent) == 1


async def test_orders_expire_and_are_replaced(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.rec.step()
    o = h.live()[0]
    assert o.intent.expiration == h.env.clock.now() + timedelta(seconds=300)
    await h.run_for(299)
    assert len(h.sent) == 1
    await h.run_for(5)  # 300 s + ExposureBook grace, then a newer snapshot -> re-placed
    assert len(h.sent) == 1
    h.resnap()
    await h.run_for(5)
    assert len(h.sent) == 2
    assert h.cancels == []


async def test_write_rate_capped_at_6_per_minute(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(*[(ex, 100, 30.0) for ex in ("100", "101", "102", "103", "200", "201")])
    times: list[Any] = []
    real_cancel = h.env.gateway.cancel_order
    real_batch = h.env.gateway.submit_batch

    async def spy_cancel(order_id: str, *, reason: str) -> bool:
        times.append(h.env.clock.now())
        return await real_cancel(order_id, reason=reason)

    async def spy_batch(intents: Sequence[OrderIntent]) -> Any:
        times.append(h.env.clock.now())
        return await real_batch(intents)

    h.env.gateway.cancel_order = spy_cancel  # type: ignore[method-assign]
    h.env.gateway.submit_batch = spy_batch  # type: ignore[method-assign]
    p = 0.50
    for _ in range(40):  # FV jumps 0.01 every 3 s on every exchange: maximum churn
        p = 0.52 if p == 0.50 else 0.50
        for ex in ("100", "101", "102", "103", "200", "201"):
            h.fv(ex, p)
        h.resnap()  # positions re-confirmed all the time: only the pacer limits writes
        await h.run_for(3)
    assert len(times) >= 10
    for t in times:
        in_window = [x for x in times if t <= x < t + timedelta(seconds=60)]
        assert len(in_window) <= 6
    for a, b in itertools.pairwise(times):
        assert (b - a).total_seconds() >= 10 - 1e-9


async def test_key_token_headroom_respected(tmp_path: Path) -> None:
    h = make(tmp_path)
    tokens = [2.0]
    h.rec._key_tokens = lambda: tokens[0]
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.rec.step()
    assert h.sent == []  # sniper keeps its burst room
    tokens[0] = 3.0
    await h.rec.step()
    assert len(h.sent) == 1


# --------------------------------------------------------------------------------------
# Kill / pause
# --------------------------------------------------------------------------------------


async def test_kill_pauses_cancels_and_resumes_on_release(tmp_path: Path) -> None:
    """10-02: a kill used to make the recycler EXIT (one-shot task: `sigcup enable` + a
    9-min restart). Now it pauses: own offers cancelled, nothing new while killed, and
    it resumes on KillEvent(active=False) without a restart."""
    h = make(tmp_path)
    h.hold(("100", 100, 40.0), ("101", 50, 20.0))
    h.fv("100", 0.50)
    h.fv("101", 0.50)
    await h.rec.step()
    ids = sorted(o.record.order_id for o in h.live())
    assert len(ids) == 2
    h.env.state.set_killed("test", "manual:cli")
    h.env.bus.publish_nowait(KillEvent(active=True, reason="test", actor="manual:cli"))
    await h.run_for(60)
    assert not h.rec.stopped and h.rec.kill_paused
    assert sorted(h.cancels) == ids
    assert h.env.client.calls["cancel_all"] == []
    assert h.live() == []
    assert len(h.sent) == 2  # nothing new while killed
    assert "kill switch" in h.rec.status()
    h.env.state.enable_all("ok", "nate")
    h.env.bus.publish_nowait(KillEvent(active=False, reason="ok", actor="nate"))
    h.resnap()  # (the recycler re-offers a cancelled exchange after a newer snapshot)
    await h.run_for(60)
    assert not h.rec.kill_paused and not h.rec.stopped
    assert len(h.sent) > 2 and h.live()  # offers again, same task, no restart
    assert any(a.title == "Recycler resumed" for a in h.rec.alerts)


async def test_kill_poll_pauses_and_resumes_without_events(tmp_path: Path) -> None:
    """Backup path: the wired ``kill_active`` poll (app: the kill switch's state)."""
    h = make(tmp_path)
    h.rec.kill_active = lambda: h.env.state.killed
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.rec.step()
    assert len(h.live()) == 1
    h.env.state.set_killed("x", "auto:test")
    await h.run_for(60)
    assert h.rec.kill_paused and h.live() == []
    h.env.state.enable_all("ok", "nate")
    h.resnap()
    await h.run_for(60)
    assert not h.rec.kill_paused and h.live()


async def test_kill_switch_rejection_pauses_not_stops(tmp_path: Path) -> None:
    """A KILL_SWITCH rejection (kill landed before its KillEvent) pauses the bot."""
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    h.env.state.set_killed("x", "auto:test")
    await h.rec.step()
    assert h.rec.kill_paused and not h.rec.stopped and h.sent == []


async def test_pause_all_pauses_keeps_offers_and_resumes(tmp_path: Path) -> None:
    """10-03 review: a loss-stop pause (PauseEvent "all") used to make the recycler EXIT.
    Now it pauses: no new offers, its live (risk-reducing) offers stay, and it resumes
    on release without a restart."""
    h = make(tmp_path)
    h.hold(("100", 100, 40.0), ("101", 50, 20.0))
    h.fv("100", 0.50)
    await h.rec.step()
    assert len(h.live()) == 1
    h.env.state.set_paused("hourly loss stop", "auto:hourly_loss")
    h.env.bus.publish_nowait(PauseEvent(active=True, scope="all", reason="loss stop"))
    await h.rec.step()
    assert h.rec.kill_paused and h.rec.pause_cause == "pause" and not h.rec.stopped
    h.fv("101", 0.50)
    await h.run_for(30)
    assert h.cancels == [] and len(h.live()) == 1 and len(h.sent) == 1
    assert "trading pause" in h.rec.status()
    h.env.state.enable_all("ok", "nate")
    h.env.bus.publish_nowait(KillEvent(active=False, reason="ok", actor="nate"))
    await h.run_for(30)
    assert not h.rec.kill_paused and len(h.sent) > 1


async def test_key_pause_suspends_new_offers_only(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    h.env.bus.publish_nowait(PauseEvent(active=True, scope="sniper", reason="sniper paused"))
    await h.run_for(5)
    assert h.sent == [] and not h.rec.stopped
    h.env.bus.publish_nowait(PauseEvent(active=False, scope="sniper", reason="resume"))
    await h.run_for(1)
    assert len(h.sent) == 1


# --------------------------------------------------------------------------------------
# Fills (real risk stack, simulated taker)
# --------------------------------------------------------------------------------------


async def test_e2e_fill_reduces_position_and_banks_cash(tmp_path: Path) -> None:
    h = make(tmp_path)
    alerts = h.env.bus.subscribe(AlertEvent)
    h.hold()
    h.env.clock.advance(1)
    # A catcher fill puts us long 100 YES @ 0.40.
    h.env.book.apply_fill(fill_for(h, "c1", "100", Side.YES, 0.40, 100))
    h.fv("100", 0.50)
    realized0 = h.env.book.ledger.data.realized_pnl
    car0 = h.env.book.view().capital_at_risk
    await h.rec.step()
    o = h.live()[0]
    oid = o.record.order_id
    assert (h.sent[0].action, h.sent[0].price, h.sent[0].quantity) == (Action.SELL, 0.50, 100)
    # A taker lifts 60, then the rest.
    h.env.clock.advance(2)
    for q in (60, 40):
        f = fill_for(h, oid, "100", Side.YES, 0.50, q)
        assert h.env.book.apply_fill(f)
        h.env.bus.publish_nowait(FillEvent(fill=f))
        h.env.clock.advance(1)
        await h.rec.step()
    assert h.env.book.position_qty("100") == pytest.approx(0)
    assert h.env.book.ledger.data.realized_pnl - realized0 == pytest.approx(10.0)
    assert h.env.book.view().capital_at_risk < car0 - 39.9  # limit room freed
    assert h.live() == []
    titles = []
    while (ev := alerts.get_nowait()) is not None:
        if isinstance(ev, AlertEvent) and ev.level is AlertLevel.INFO:
            titles.append(ev.title)
    assert "Recycled: race 100 sold 60 YES @ 0.500 (cost 0.400, locked 10.0 pts, +6.00)" \
        in titles
    assert "Recycled: race 100 sold 40 YES @ 0.500 (cost 0.400, locked 10.0 pts, +4.00)" \
        in titles
    assert h.rec.summary()["recycled_profit"] == pytest.approx(10.0)
    # Nothing left to recycle.
    await h.run_for(30)
    assert len(h.sent) == 1


async def test_no_side_fill_alert_uses_no_price(tmp_path: Path) -> None:
    h = make(tmp_path)
    alerts = h.env.bus.subscribe(AlertEvent)
    h.hold(("200", -100, 30.0))  # 100 NO @ 0.30
    h.fv("200", 0.60)  # sell NO @ 0.40
    await h.rec.step()
    oid = h.live()[0].record.order_id
    h.env.clock.advance(1)
    f = fill_for(h, oid, "200", Side.NO, 0.60, 100)  # YES-normalized 0.60 = NO 0.40
    h.env.book.apply_fill(f)
    h.env.bus.publish_nowait(FillEvent(fill=f))
    await h.rec.step()
    titles = [ev.title for ev in iter(alerts.get_nowait, None) if isinstance(ev, AlertEvent)]
    assert "Recycled: race 200 sold 100 NO @ 0.400 (cost 0.300, locked 10.0 pts, +10.00)" \
        in titles
    assert h.env.book.position_qty("200") == pytest.approx(0)


async def test_same_execution_from_both_feeds_alerts_once(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await h.rec.step()
    oid = h.live()[0].record.order_id
    h.env.clock.advance(1)
    rt = fill_for(h, oid, "100", Side.YES, 0.50, 60)
    rest = rt.model_copy(update={"fill_id": "f1", "origin": "rest",
                                 "executed_at": rt.executed_at + timedelta(milliseconds=3)})
    for f in (rt, rest):
        h.env.bus.publish_nowait(FillEvent(fill=f))
    await h.rec.step()
    recycled = [a for a in h.rec.alerts if a.title.startswith("Recycled:")]
    assert len(recycled) == 1 and h.rec.recycled_qty == pytest.approx(60)
    # A realtime fill without an order id is matched by exchange + YES price.
    no_id = fill_for(h, oid, "100", Side.YES, 0.50, 40).model_copy(update={"order_id": None})
    h.env.bus.publish_nowait(FillEvent(fill=no_id))
    await h.rec.step()
    assert h.rec.recycled_qty == pytest.approx(100)


async def test_gateway_key_mismatch_rejected(tmp_path: Path) -> None:
    env = make_env(tmp_path, live_strategies=LIVE)
    with pytest.raises(ValueError):
        Recycler(gateway=env.gateway, fair_values=env.fv, mappings=env.mapping,
                 holdings=env.book, clock=env.clock,
                 config=RecyclerConfig(key=KeyName.PROBES))


def test_cli_accepts_recycler() -> None:
    from sigcup.app import KNOWN_BOTS, options_from_args, parse_args

    assert "recycler" in KNOWN_BOTS
    _, opts = options_from_args(parse_args([
        "--mock", "--live-trading", "--bots", "sniper,catcher,recycler",
        "--live-strategies", "sniper,probe,catcher,recycler"]))
    assert "recycler" in opts.bots and "recycler" in opts.live_strategies


# --------------------------------------------------------------------------------------
# End to end against the mock SIG server
# --------------------------------------------------------------------------------------


async def test_e2e_mock_recycler(tmp_path: Path) -> None:
    from sigcup.app import App, AppOptions, mock_settings
    from sigcup.mock.engine import ParsedOrder
    from sigcup.mock.scenario import build_scenario, mock_state_for
    from sigcup.mock.server import ME, create_app

    sc = build_scenario(open_in_s=-60.0, plan=((0.50, 0.50), (0.30, 0.30)))
    state = mock_state_for(sc)
    for leg in sc.legs:  # SIG-like MM: one level, 1000 shares, fair +- 0.04
        state.engine.requote(leg.exchange_id, leg.ext_fv, spread=0.08, levels=1, depth=1000)
    a = sc.legs[0]
    # Before the app starts we already hold 200 YES @ 0.40 on leg a: a careless market
    # sell walks through the MM's 1,000 @ 0.46 into our resting 0.40 bid (a catcher fill).
    state.engine.place(ME, ParsedOrder(a.exchange_id, "yes", "buy", 200, 0.40, None),
                       enforce_open=False)
    state.engine.place("counterparty-0001", ParsedOrder(
        a.exchange_id, "yes", "sell", 1_200, None, None), enforce_open=False)
    assert state.engine.net_quantity(ME, a.exchange_id) == pytest.approx(200)
    state.engine.requote(a.exchange_id, a.ext_fv, spread=0.08, levels=1, depth=1000)
    settings = mock_settings("http://mock/api/v1",
                             state_file=str(tmp_path / "kill_switch.json"))
    rcfg = RecyclerConfig(mode="premium", min_write_spacing_s=0.05, tick_s=0.05,
                          full_check_s=0.2,
                          writes_per_min=600)
    opts = AppOptions(
        target="mock", mode=ExecMode.LIVE, live_strategies=frozenset({"recycler"}),
        bots=frozenset({"recycler"}), storage="memory",
        transport=httpx.ASGITransport(app=create_app(state)), control_api=False,
        telegram=False, heartbeat=False, reads_per_min=6_000, seed_reads_per_min=6_000,
        install_signal_handlers=False, mapping=sc.mapping, open_at=sc.open_at,
        sniper_report_path=None, rest_fill_poll_s=0.3, loss_tick_s=1.0,
        recycler_config=rcfg,
    )
    app = App(settings=settings, options=opts)
    alerts = app.bus.subscribe(AlertEvent)
    sc.start_quotes(app.bus, every_s=0.3)

    async def wait_for(cond: Callable[[], bool], limit_s: float = 20.0) -> None:
        end = asyncio.get_running_loop().time() + limit_s
        while not cond():
            assert asyncio.get_running_loop().time() < end, "timed out"
            await asyncio.sleep(0.05)

    def mine() -> list[Any]:
        return list(state.engine.open_orders(ME))

    try:
        await app.start()
        assert app.mode_label() == "live:recycler"
        rec = app.recycler
        assert rec is not None
        await wait_for(lambda: len(mine()) == 1)
        o = mine()[0]
        # Resting as a SELL of our YES at fair (0.50), canonically a NO bid at 0.50,
        # inside the MM's 0.46 / 0.54.
        assert o.exchange_id == a.exchange_id and o.reported_action == "sell"
        assert o.side == "no" and o.price == pytest.approx(0.50)
        assert o.quantity == 200
        bal0 = state.engine.ensure_account(ME).balance
        # A taker buys 150 YES at market: lifts our 0.50 offer before the MM's 0.54.
        state.engine.place("counterparty-0002", ParsedOrder(
            a.exchange_id, "yes", "buy", 150, None, None), enforce_open=False)
        assert state.engine.net_quantity(ME, a.exchange_id) == pytest.approx(50)
        assert state.engine.ensure_account(ME).balance == pytest.approx(bal0 + 150 * 0.50)
        await wait_for(lambda: rec.recycled_qty >= 150 - 1e-9)
        texts: list[str] = []
        while (ev := alerts.get_nowait()) is not None:
            if isinstance(ev, AlertEvent):
                texts.append(ev.title)
        assert any(t.startswith(f"Recycled: {a.title} sold 150 YES @ 0.500 (cost 0.400, "
                                "locked 10.0 pts, +15.00)") for t in texts), texts
        assert rec.recycled_profit == pytest.approx(15.0)
        book = app.exposure
        assert book is not None
        await wait_for(lambda: book.position_qty(a.exchange_id) == pytest.approx(50))
        # The remaining 50 stay offered; never more than we hold.
        assert sum(x.remaining for x in mine()) <= 50 + 1e-9
    finally:
        await sc.stop_quotes()
        await app.shutdown()


# --------------------------------------------------------------------------------------
# 2026-10-01 14:28 incident (exchange 979): sell fills, oversell guard, valuation floor
# --------------------------------------------------------------------------------------


def hold_marked(h: Harness, ex: str, qty: float, cost: float, mark: float | None,
                as_of_s: float = -60) -> None:
    from sigcup.core.models import Position

    h.env.book.load_positions(
        [Position(exchange_id=ex, market_id=f"m{ex}", quantity=qty,
                  avg_cost=cost / abs(qty), cost_basis=cost, current_price=mark)],
        as_of=h.env.clock.now() + timedelta(seconds=as_of_s))


def taker_lifts_before_ack(h: Harness) -> dict[str, float]:
    """Every child order is lifted in full BEFORE SIG's ack reaches us (the 979
    sequence): the realtime fill (side NO, YES-normalized price) hits the book first,
    then the ack reports it closed and fully traded. Returns SIG's own tally."""
    ids = itertools.count(1)
    sig = {"sold": 0.0}

    def respond(items: Sequence[OrderPayload], key: Any) -> BatchResult:
        out = []
        for i, p in enumerate(items):
            oid = f"t{next(ids)}"
            yes_px = p.price if p.side is Side.YES else round(1 - p.price, 3)
            f = Fill(order_id=oid, exchange_id=p.exchange_id, market_id=f"m{p.exchange_id}",
                     side=p.side, price=yes_px, quantity=p.quantity,
                     executed_at=h.env.clock.now(), origin="realtime")
            h.env.book.apply_fill(f)  # the ExposureFeeder sees the fill first
            h.env.bus.publish_nowait(FillEvent(fill=f))
            sig["sold"] += p.quantity
            out.append(BatchItemResult(index=i, ok=True, status=200, ack=ack(
                p.exchange_id, order_id=oid, qty=p.quantity, side=p.side, action=p.action,
                price=p.price, open_=False, traded=p.quantity)))
        return BatchResult(http_status=200, complete=True, items=out)

    h.env.client.script("place_batch", *([respond] * 200))
    return sig


async def test_979_sequence_never_resells_filled_shares(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.env.client.scripts["place_batch"].clear()
    sig = taker_lifts_before_ack(h)
    h.env.mapping.add("979")
    hold_marked(h, "979", -20_000, 500.0, None)  # 20,000 NO @ 0.025
    h.fv("979", 0.87)  # NO fair 0.13
    await h.run_for(15 * 60)
    sent = sum(p.quantity for p in h.sent)
    assert sent == 20_000 and sig["sold"] == 20_000  # never more than we held
    assert all(p.action is Action.SELL and p.side is Side.NO for p in h.sent)
    # The book tracks SIG: flat, cash realized at 0.13 - 0.025.
    assert h.env.book.expected_positions().get("979", 0.0) == pytest.approx(0)
    assert h.env.book.position_qty("979") == pytest.approx(0)
    assert h.env.book.ledger.data.realized_pnl == pytest.approx(20_000 * 0.105)
    assert h.rec.recycled_qty == pytest.approx(20_000)


async def test_979_partial_lifts_track_sig(tmp_path: Path) -> None:
    """Offers of ~2,285 filling repeatedly (recycle 1/8 of the holding per pass)."""
    h = make(tmp_path, recycle_fraction=0.125)
    h.env.client.scripts["place_batch"].clear()
    sig = taker_lifts_before_ack(h)
    h.env.mapping.add("979")
    hold_marked(h, "979", -20_000, 500.0, None)
    h.fv("979", 0.87)
    await h.run_for(30 * 60)
    remaining = 20_000 - sig["sold"]
    assert sig["sold"] <= 20_000
    assert h.env.book.expected_positions().get("979", 0.0) == pytest.approx(-remaining)
    assert len({p.quantity for p in h.sent}) >= 2  # shrinking offers, never re-offered


class FrozenHoldings:
    """A broken book: always reports the original 20,000 NO and calls every sell
    risk-reducing (what the recycler saw during the incident)."""

    def __init__(self, real: Any) -> None:
        self.real = real
        self.frozen = {ex: st for ex, st in real.positions.items()}
        self.positions_as_of = real.positions_as_of

    @property
    def positions(self) -> dict[str, Any]:
        return self.frozen

    def expected_positions(self) -> dict[str, float]:
        return {ex: st.qty for ex, st in self.frozen.items()}

    def is_risk_reducing(self, intent: OrderIntent) -> bool:
        return True

    def entry_by_order_id(self, order_id: str) -> Any:
        return None


async def test_oversell_guard_independent_of_book_accounting(tmp_path: Path) -> None:
    env = make_env(tmp_path, live_strategies=LIVE)
    env.mapping.add("979")
    rec = Recycler(gateway=env.gateway, fair_values=env.fv, mappings=env.mapping,
                   holdings=FrozenHoldings(env.book), clock=env.clock,
                   config=RecyclerConfig(mode="premium",
                                         max_order_cost=env.config.limits.max_order_cost,
                                         recycle_fraction=0.125), bus=env.bus)
    h = Harness(env, rec)
    sig = taker_lifts_before_ack(h)
    hold_marked(h, "979", -20_000, 500.0, None)
    rec.holdings = FrozenHoldings(env.book)
    h.fv("979", 0.87)
    await h.run_for(30 * 60)
    assert sig["sold"] <= 20_000
    assert not rec.rejections  # the recycler itself never over-asked (not the risk layer)
    # Sales log (acks / fills) caps each offer at REST qty minus our sales since then.
    assert rec.sold_since("979", env.book.positions_as_of) == pytest.approx(sig["sold"])


async def test_pause_after_fill(tmp_path: Path) -> None:
    h = make(tmp_path, recycle_fraction=0.5)
    h.hold(("100", 200, 80.0))
    h.fv("100", 0.50)
    await h.rec.step()
    oid = h.live()[0].record.order_id
    assert h.sent[0].quantity == 100
    h.env.clock.advance(1)
    f = fill_for(h, oid, "100", Side.YES, 0.50, 100)
    h.env.book.apply_fill(f)
    h.env.bus.publish_nowait(FillEvent(fill=f))
    await h.run_for(30)
    assert len(h.sent) == 1 and h.rec.cooldown["100"][1] == "fill_settle"
    await h.run_for(35)
    assert len(h.sent) == 2 and h.sent[1].quantity == 50


async def test_unsettled_parked_fill_blocks_offers(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    # An in-flight order of ours + a fill for an unbound order id -> parked in the book.
    key = __import__("uuid").uuid4()
    h.env.book.reserve(intent("100", qty=5, price=0.30), key, family="catcher",
                       bucket="catcher", risk_reducing=False, paper=False)
    h.env.book.set_status(key, OrderStatus.SENT)
    h.env.book.apply_fill(fill_for(h, "x1", "100", Side.YES, 0.30, 5))
    assert h.env.book.has_parked("100")
    await h.rec.step()
    assert h.sent == [] and any(s.reason == "fills_unsettled" for s in h.rec.last_skips)


# -- pricing floors -------------------------------------------------------------------


def test_recycle_price_floors() -> None:
    assert recycle_price(0.50, 0.0, valuation_side=0.58) == 0.58
    assert recycle_price(0.50, 0.0, valuation_side=0.42) == 0.50  # never below fair
    assert recycle_price(0.50, 0.0, valuation_side=0.5812) == 0.585  # rounded UP
    assert recycle_price(0.50, 0.0, best_bid_side=0.60) == 0.605
    assert recycle_price(0.50, 0.0, valuation_side=0.70, best_bid_side=0.60) == 0.70
    assert recycle_price(0.50, 0.0, valuation_side=0.998) is None
    assert recycle_price(0.50, 0.0, best_bid_side=0.995) == 0.995


async def test_yes_offer_floored_at_sig_valuation(tmp_path: Path) -> None:
    h = make(tmp_path)
    hold_marked(h, "100", 100, 40.0, 0.58)  # SIG values YES at 0.58, fair 0.50
    h.fv("100", 0.50)
    await h.rec.step()
    assert (h.sent[0].side, h.sent[0].price) == (Side.YES, 0.58)


async def test_no_offer_floored_at_sig_valuation(tmp_path: Path) -> None:
    """979: fair NO 0.13 but SIG valued NO at ~0.43 -> offer at 0.43, not 0.13."""
    h = make(tmp_path)
    h.env.mapping.add("979")
    hold_marked(h, "979", -20_000, 500.0, 0.57)  # YES mark 0.57 -> NO valued 0.43
    h.fv("979", 0.87)
    await h.rec.step()
    assert {(p.side, p.price) for p in h.sent} == {(Side.NO, 0.43)}


async def test_valuation_below_fair_offers_at_fair(tmp_path: Path) -> None:
    h = make(tmp_path)
    hold_marked(h, "200", -100, 30.0, 0.70)  # NO valued 0.30 < NO fair 0.40
    h.fv("200", 0.60)
    await h.rec.step()
    assert (h.sent[0].side, h.sent[0].price) == (Side.NO, 0.40)


async def test_valuation_floor_can_be_disabled(tmp_path: Path) -> None:
    h = make(tmp_path, use_sig_valuation_floor=False)
    hold_marked(h, "100", 100, 40.0, 0.58)
    h.fv("100", 0.50)
    await h.rec.step()
    assert h.sent[0].price == 0.50


async def test_best_bid_plus_tick(tmp_path: Path) -> None:
    env = make_env(tmp_path, live_strategies=LIVE)
    auto_ack(env)
    rec = Recycler(gateway=env.gateway, fair_values=env.fv, mappings=env.mapping,
                   holdings=env.book, clock=env.clock,
                   config=RecyclerConfig(mode="premium",
                                         max_order_cost=env.config.limits.max_order_cost),
                   bus=env.bus, best_bid=lambda ex, side: 0.52 if side is Side.YES else None)
    h = Harness(env, rec)
    h.hold(("100", 100, 40.0))
    h.fv("100", 0.50)
    await rec.step()
    assert h.sent[0].price == 0.525


async def test_valuation_rise_cancels_underpriced_offer(tmp_path: Path) -> None:
    h = make(tmp_path)
    hold_marked(h, "100", 100, 40.0, 0.50)
    h.fv("100", 0.50)
    await h.rec.step()
    oid = h.live()[0].record.order_id
    assert h.sent[0].price == 0.50
    hold_marked(h, "100", 100, 40.0, 0.60, as_of_s=0)  # next REST snapshot: SIG says 0.60
    await h.run_for(15)
    assert h.cancels == [oid]
    await h.run_for(5)
    h.resnap()
    await h.run_for(30)
    assert h.sent[-1].price == 0.60


# -- incident 2026-10-02 06:59 (1021): no re-offer while a prior sell's outcome is unknown


async def test_no_reoffer_while_prior_sell_outcome_unknown(tmp_path: Path) -> None:
    from sigcup.clients.sig_errors import RequestInFlight
    from sigcup.risk.exposure import UNACKED_KEEP_S

    env = make_env(tmp_path, live_strategies=LIVE)
    # The first sell's ack never arrives (SIG may still have created it, and fill it).
    env.client.script("place_batch", RequestInFlight(409, "REQUEST_IN_FLIGHT", "busy"))
    auto_ack(env)
    rec = Recycler(gateway=env.gateway, fair_values=env.fv, mappings=env.mapping,
                   holdings=env.book, clock=env.clock, bus=env.bus,
                   config=RecyclerConfig(max_order_cost=env.config.limits.max_order_cost,
                                         mode="premium"))
    h = Harness(env, rec)
    h.hold(("100", 10, 4.0), ("101", 10, 4.0))
    h.fv("100", 0.50)
    await h.rec.step()
    assert len(h.sent) == 1
    [key] = [e.key for e in env.book.open_entries()]
    assert env.book.orders[key].status is OrderStatus.UNKNOWN
    assert rec.unresolved_sell("100") == str(key) and rec.unresolved_sell("101") is None
    # Past its expiration (+grace) the old rule re-offered the same shares.
    await h.run_for(320)
    assert len(h.sent) == 1
    assert [s.reason for s in rec.last_skips if s.exchange_id == "100"] == [
        "prior_sell_unresolved"]
    # Reconciliation's grace close drops it without an order id: still unresolved.
    env.book.close_entry(key, OrderStatus.CANCELLED)
    assert [e.key for e in env.book.recent_unacked("100")] == [key]
    await h.run_for(30)
    assert len(h.sent) == 1 and rec.unresolved_sell("100") == str(key)
    # The keep window ends with no fill and no resting order: offered again.
    await h.run_for(UNACKED_KEEP_S)
    assert rec.unresolved_sell("100") is None and len(h.sent) == 2


@pytest.mark.parametrize("resolution", ["bound_resting", "late_fill"])
async def test_reoffer_once_prior_sell_is_resolved(tmp_path: Path, resolution: str) -> None:
    from sigcup.clients.sig_errors import RequestInFlight

    env = make_env(tmp_path, live_strategies=LIVE)
    env.client.script("place_batch", RequestInFlight(409, "REQUEST_IN_FLIGHT", "busy"))
    auto_ack(env)
    rec = Recycler(gateway=env.gateway, fair_values=env.fv, mappings=env.mapping,
                   holdings=env.book, clock=env.clock, bus=env.bus,
                   config=RecyclerConfig(max_order_cost=env.config.limits.max_order_cost,
                                         mode="premium", recycle_fraction=0.5))
    h = Harness(env, rec)
    h.hold(("100", 20, 8.0))
    h.fv("100", 0.50)
    await h.rec.step()
    [key] = [e.key for e in env.book.open_entries()]
    await h.run_for(320)
    assert len(h.sent) == 1
    if resolution == "bound_resting":
        # Reconciliation found it resting on SIG and bound the order id; it then expired.
        env.book.bind_order_id(key, "s1")
        env.book.close_entry(key, OrderStatus.EXPIRED)
    else:
        # Dropped, then reconciliation attributed a late fill to it (revived + applied).
        env.book.close_entry(key, OrderStatus.CANCELLED)
        assert env.book.revive_unacked(key, "s1") is not None
        env.book.apply_fill(fill_for(h, "s1", "100", Side.YES, 0.50, 10), force=True)
        assert env.book.position_qty("100") == 10
    assert rec.unresolved_sell("100") is None
    await h.run_for(30)
    # Half of what is still held: 20 (nothing sold) or 10 (the late fill sold 10).
    assert len(h.sent) == 2
    assert h.sent[1].quantity == (10 if resolution == "bound_resting" else 5)


async def test_no_offer_while_reconciliation_defers_a_drift(tmp_path: Path) -> None:
    """Incident 2026-10-02 07:33 (1037): the position on the exchange is unconfirmed."""
    h = make(tmp_path)
    h.hold(("100", 10, 4.0), ("101", 10, 4.0))
    h.fv("100", 0.50)
    h.fv("101", 0.50)
    h.env.book.drift_deferred = {"100"}
    await h.run_for(30)
    assert [p.exchange_id for p in h.sent] == ["101"]
    assert "drift_deferred" in [s.reason for s in h.rec.last_skips if s.exchange_id == "100"]
    h.env.book.drift_deferred = set()
    await h.run_for(30)
    assert sorted(p.exchange_id for p in h.sent) == ["100", "101"]
