"""Deep catcher (Nate ~15:35 ET): deep ladder 40/60/80/95 pts, bucket-front one tick ahead
of competitor buckets, cost-based sizing without a share cap, decided-market
auto-inclusion, 4 h TTL with fast re-arm, 0.05 FV-move threshold, per-exchange caps from
the risk config, after-sweep refill, hot-hours size multiplier, write pacing at full scale,
and one end-to-end run against the in-process mock SIG server (a 50,000-share market sell
sweeps the MM and the shallow ladder and fills our bucket-front bid before the competitor
bucket behind it)."""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from sigcup.bots.catcher import (
    BUCKET_FRONT_LEVEL,
    DEEP_LEVEL_BASE,
    DEEP_STRATEGY,
    DEFAULT_DEEP_EXCHANGES,
    REFILL_LEVEL,
    Budget,
    Catcher,
    CatcherConfig,
    CatcherPlanner,
    Leg,
    RiskCaps,
    bucket_front_price,
    deep_price,
    deep_size,
    swept_through,
)
from sigcup.core.bus import EventBus
from sigcup.core.clock import FakeClock
from sigcup.core.models import (
    BookUpdate,
    ExecMode,
    Fill,
    FillEvent,
    KeyName,
    OrderBook,
    Side,
)
from tests.bots.test_catcher import T0, FakeBooks, FakeFV, FakeGateway, FakeMappings

D1, D2, D3, D4 = (DEEP_LEVEL_BASE + k for k in range(4))
BF = BUCKET_FRONT_LEVEL


def deep_cfg(**kw: object) -> CatcherConfig:
    """Shallow: one small level at 0.10 (test-independent of production sizing);
    deep enabled on exchanges A/B, fast pacing unless overridden."""
    base: dict[str, object] = dict(
        levels=((0.10, 1.0),), max_shares=2_000, per_order_notional=150.0,
        resting_budget=200_000.0, strategy_budget=200_000.0, exchange_cap=5_000.0,
        capital_limit=1e9, capital_reserve=0.0,
        deep_enabled=True, deep_exchanges=("A", "B"), deep_resting_budget=150_000.0,
        min_write_spacing_s=0.0, writes_per_min=1_000,
    )
    base.update(kw)
    return CatcherConfig(**base)  # type: ignore[arg-type]


@dataclass
class Env:
    clock: FakeClock
    fv: FakeFV
    maps: FakeMappings
    books: FakeBooks
    gw: FakeGateway
    bus: EventBus
    cat: Catcher

    def add(self, ex: str, fair: float, conf: float = 1.0, **kw: Any) -> None:
        self.maps.add(ex, **kw)
        self.fv.set(ex, fair, conf)
        self.books.mm(ex, fair)

    async def run_for(self, seconds: float, tick: float = 0.5) -> None:
        end = self.clock.now() + timedelta(seconds=seconds)
        while self.clock.now() < end and not self.cat.stopped:
            await self.cat.step()
            self.clock.advance(tick)

    def intents_at(self, ex: str, side: Side, level: int) -> list[Any]:
        return [o.intent for o in self.cat.orders if o.slot == (ex, side, level)]


def make_env(config: CatcherConfig | None = None, **kw: Any) -> Env:
    clock = FakeClock(T0)
    fv, maps, books = FakeFV(clock), FakeMappings(), FakeBooks()
    gw = FakeGateway(clock)
    bus = EventBus()
    cat = Catcher(gateway=gw, fair_values=fv, mappings=maps, books=books, clock=clock,
                  config=config or deep_cfg(), bus=bus, **kw)
    return Env(clock, fv, maps, books, gw, bus, cat)


def _deep(legs: list[Leg]) -> dict[tuple[Side, int], Leg]:
    return {(lg.side, lg.level): lg for lg in legs}


# --------------------------------------------------------------------------------------
# Defaults
# --------------------------------------------------------------------------------------


def test_defaults_target_set_and_off_by_default() -> None:
    cfg = CatcherConfig()
    assert cfg.deep_enabled is False  # opt-in: app --catcher-deep
    assert DEFAULT_DEEP_EXCHANGES == (*(str(i) for i in range(1066, 1078)),
                                      "840", "979", "1049", "1058")
    assert cfg.deep_offsets == (0.40, 0.60, 0.80, 0.95)
    assert cfg.deep_level_cost == 1_500 and cfg.deep_ttl_s == 4 * 3600
    assert cfg.deep_fv_move_cancel == 0.05 and cfg.deep_rearm_s <= 5
    assert cfg.deep_exchange_cap is None  # follow the risk config
    assert cfg.exchange_cap == 5_000  # shallow cap unchanged
    with pytest.raises(ValueError):
        CatcherConfig(deep_offsets=(0.6, 0.4))


# --------------------------------------------------------------------------------------
# Pricing and sizing
# --------------------------------------------------------------------------------------


def test_deep_price_levels_and_min_price() -> None:
    assert deep_price(0.99, 0.40) == 0.59
    assert deep_price(0.99, 0.95) == 0.04
    assert deep_price(0.537, 0.40) == 0.135  # rounded DOWN to the tick
    assert deep_price(0.40, 0.40) is None  # 0.00 < 0.005
    assert deep_price(0.01, 0.40) is None


def test_deep_size_by_cost_without_share_cap() -> None:
    assert deep_size(0.04, 1.0, 1_500) == 37_500  # > the 20,000 shallow share cap
    assert deep_size(0.59, 1.0, 1_500) == 2_542
    assert deep_size(0.04, 0.75, 1_500) == 18_750  # confidence factor 0.5
    assert deep_size(0.04, 0.5, 1_500) == 0
    for p in (0.005, 0.015, 0.135, 0.333, 0.59):
        assert deep_size(p, 1.0, 1_500) * p <= 1_500 + 1e-9


def test_decided_market_levels_both_sides() -> None:
    """FV 0.99 (decided): YES bids at 0.59 / 0.39 / 0.19 / 0.04; the 1c NO side has no
    deep level (all below 0.005)."""
    env = make_env()
    env.add("A", 0.99)
    legs, skips = env.cat.planner.deep_legs_for("A", env.clock.now())
    by = _deep(legs)
    assert [by[(Side.YES, k)].price for k in (D1, D2, D3, D4)] == [0.59, 0.39, 0.19, 0.04]
    assert by[(Side.YES, D4)].qty == 37_500
    assert all(lg.deep and lg.strategy == DEEP_STRATEGY for lg in legs)
    assert all(lg.side is Side.YES for lg in legs)
    assert {(s.side, s.level, s.reason) for s in skips if s.side is Side.NO
            and s.level in (D1, D2, D3, D4)} == {
        (Side.NO, k, "price_below_min") for k in (D1, D2, D3, D4)}
    for lg in legs:
        assert lg.offset == pytest.approx(lg.fair - lg.price, abs=0.005)
        assert lg.offset >= 0.40 - 1e-9


def test_mid_market_levels_and_no_bid_needed() -> None:
    env = make_env()
    env.maps.add("A")
    env.fv.set("A", 0.50)  # no book at all: deep levels do not need a bid to hide behind
    legs, _ = env.cat.planner.deep_legs_for("A", env.clock.now())
    by = _deep(legs)
    assert {k: lg.price for k, lg in by.items()} == {(Side.YES, D1): 0.10,
                                                     (Side.NO, D1): 0.10}


# --------------------------------------------------------------------------------------
# Bucket-front
# --------------------------------------------------------------------------------------


def test_bucket_front_one_tick_ahead_of_best_qualifying_bucket() -> None:
    books = FakeBooks()
    books.set("A", [(0.46, 1_000), (0.35, 50_000), (0.25, 25_000), (0.10, 30_000)], [])
    book = books.get("A")
    # 0.35 is only 0.15 through fair 0.50 -> not a bucket we front; 0.25 is.
    assert bucket_front_price(0.50, book, Side.YES, None, min_qty=20_000, min_through=0.20,
                              edge_floor=0.06) == (0.255, 0.25, "ok")
    # Too small -> no bucket.
    books.set("A", [(0.46, 1_000), (0.25, 19_999)], [])
    assert bucket_front_price(0.50, books.get("A"), Side.YES, None, min_qty=20_000,
                              min_through=0.20, edge_floor=0.06)[2] == "no_bucket"
    # Our own size is not a competitor bucket.
    books.set("A", [(0.25, 25_000)], [])
    assert bucket_front_price(0.50, books.get("A"), Side.YES, {0.25: 25_000},
                              min_qty=20_000, min_through=0.20,
                              edge_floor=0.06)[2] == "no_bucket"
    # NO side: YES asks are NO bids; a 100k YES ask at 0.99 = NO bid 0.01 on a FV-0.99
    # market is only fair-side 0.01 - 0.01 = 0 through -> nothing; on FV 0.50 the NO bid
    # 0.01 (YES ask 0.99) is a bucket -> front at NO 0.015.
    books.set("A", [], [(0.99, 100_000)])
    assert bucket_front_price(0.50, books.get("A"), Side.NO, None, min_qty=20_000,
                              min_through=0.20, edge_floor=0.06)[:2] == (0.015, 0.01)


def test_bucket_front_leg_in_plan_and_duplicate_skip() -> None:
    env = make_env()
    env.maps.add("A")
    env.fv.set("A", 0.50)
    env.books.set("A", [(0.46, 1_000), (0.25, 25_000)], [(0.54, 1_000)])
    legs, _ = env.cat.planner.deep_legs_for("A", env.clock.now())
    bf = _deep(legs)[(Side.YES, BF)]
    assert (bf.price, bf.bucket, bf.qty) == (0.255, 0.25, 5_882)  # 1,500 / 0.255
    assert bf.offset == pytest.approx(0.245)
    # Bucket at 0.095 -> front 0.10 = exactly the D1 price: skipped as duplicate.
    env.books.set("A", [(0.46, 1_000), (0.095, 25_000)], [(0.54, 1_000)])
    legs, skips = env.cat.planner.deep_legs_for("A", env.clock.now())
    assert (Side.YES, BF) not in _deep(legs)
    assert any(s.level == BF and s.reason == "bucket_front_duplicate" for s in skips)


async def test_bucket_front_reprices_when_a_bucket_jumps_ahead() -> None:
    env = make_env()
    env.maps.add("A")
    env.fv.set("A", 0.50)
    env.books.set("A", [(0.46, 1_000), (0.25, 25_000)], [(0.54, 1_000)])
    await env.run_for(1)
    first = env.cat.current[("A", Side.YES, BF)]
    assert first.intent.price == 0.255
    # A competitor jumps one tick AHEAD of us with 30k.
    env.books.set("A", [(0.46, 1_000), (0.26, 30_000), (0.255, first.intent.quantity),
                        (0.25, 25_000)], [(0.54, 1_000)])
    await env.run_for(30)  # younger than deep_bucket_reprice_min_s: no churn
    assert not first.cancel_requested
    await env.run_for(40)
    assert first.cancel_reason == "bucket_ahead" and first.closed
    new = env.cat.current[("A", Side.YES, BF)]
    assert new is not first and new.intent.price == 0.265


# --------------------------------------------------------------------------------------
# Target set
# --------------------------------------------------------------------------------------


def test_decided_auto_inclusion() -> None:
    env = make_env()
    env.add("A", 0.50)  # explicit target
    env.add("X", 0.03)  # decided low
    env.add("Y", 0.97)  # decided high
    env.add("Z", 0.50)  # not decided, not a target
    env.add("U", 0.02, verified=False)
    env.add("S", 0.02)
    env.fv.set("S", 0.02, stale_s=120)  # stale FV: not usable -> not included
    now = env.clock.now()
    got = {ex: env.cat.planner.deep_target(ex, now) for ex in "AXYZUS"}
    assert got == {"A": False, "X": True, "Y": True, "Z": None, "U": None, "S": None}
    env.cat.set_config(env.cat.cfg.model_copy(update={"deep_include_decided": False}))
    assert env.cat.planner.deep_target("X", now) is None
    env.cat.set_config(env.cat.cfg.model_copy(update={"deep_enabled": False}))
    assert env.cat.planner.deep_target("A", now) is None


async def test_deep_disabled_places_only_shallow() -> None:
    env = make_env(deep_cfg(deep_enabled=False))
    env.add("A", 0.50)
    await env.run_for(1)
    assert all(i.strategy == "catcher" for i in env.gw.intents)
    assert len(env.gw.intents) == 2


async def test_plan_funds_explicit_then_decided_then_shallow() -> None:
    env = make_env(deep_cfg(deep_resting_budget=3_000.0))
    env.add("A", 0.50)  # explicit: YES D1 + NO D1 (1,500 each) = 3,000
    env.add("X", 0.03)  # decided: NO side deep levels
    funded = env.cat.plan()
    deep = [lg for lg in funded if lg.deep]
    assert {lg.exchange_id for lg in deep} == {"A"}  # explicit first, deep budget used up
    assert any(not lg.deep for lg in funded)  # shallow still funded from the rest


# --------------------------------------------------------------------------------------
# Intent contents, TTL, FV-move threshold, re-arm
# --------------------------------------------------------------------------------------


async def test_deep_intents_ttl_strategy_min_edge() -> None:
    env = make_env()
    env.add("A", 0.99)
    await env.run_for(1)
    deep = [i for i in env.gw.intents if i.strategy == DEEP_STRATEGY]
    shallow = [i for i in env.gw.intents if i.strategy == "catcher"]
    assert len(deep) == 4 and shallow
    t0 = env.gw.batches[0][0]
    for i in deep:
        assert i.expiration is not None and (i.expiration - t0).total_seconds() == 4 * 3600
        assert i.min_edge in (0.40, 0.60, 0.80, 0.95)
        assert i.edge() is not None and i.edge() >= i.min_edge - 1e-9
        assert i.max_cost <= 1_500 + 1e-9
    for i in shallow:
        assert i.expiration is not None and (i.expiration - t0).total_seconds() == 210


async def test_long_ttl_rolling_replacement() -> None:
    env = make_env()
    env.add("A", 0.99)
    await env.run_for(1)
    n = len(env.intents_at("A", Side.YES, D1))
    assert n == 1
    await env.run_for(3_600)
    assert len(env.intents_at("A", Side.YES, D1)) == 1  # still resting (4 h TTL)
    env.clock.advance(3 * 3600)
    await env.run_for(10)
    assert len(env.intents_at("A", Side.YES, D1)) == 2  # re-placed after expiry


async def test_fv_move_threshold_005_for_deep_only() -> None:
    env = make_env()
    env.add("A", 0.50)
    await env.run_for(1)
    deep = env.cat.current[("A", Side.YES, D1)]
    shallow = env.cat.current[("A", Side.YES, 0)]
    env.fv.set("A", 0.53)  # 0.03: shallow (0.02) cancels, deep (0.05) stays
    await env.run_for(6)
    assert shallow.cancel_requested and shallow.cancel_reason == "fv_moved"
    assert not deep.cancel_requested
    env.fv.set("A", 0.55)  # 0.05 from the deep order's FV
    await env.run_for(6)
    assert deep.cancel_requested and deep.cancel_reason == "fv_moved"


async def test_deep_rearm_within_seconds_shallow_keeps_cooldown() -> None:
    env = make_env()
    env.add("A", 0.50)
    await env.run_for(1)
    for slot in (("A", Side.YES, D1), ("A", Side.YES, 0)):
        o = env.cat.current[slot]
        await env.bus.publish(FillEvent(fill=Fill(
            fill_id=f"f{slot[2]}", order_id=o.record.order_id, exchange_id="A",
            market_id="mA", side=Side.YES, price=o.intent.price,
            quantity=o.intent.quantity, executed_at=env.clock.now())))
    await env.run_for(4)
    assert len(env.intents_at("A", Side.YES, D1)) == 2  # re-armed within ~2-3 s
    assert len(env.intents_at("A", Side.YES, 0)) == 1  # shallow: 60 s cooldown
    assert any("Catcher deep filled: Race A D1 YES" in a.title for a in env.cat.alerts)
    await env.run_for(60)
    assert len(env.intents_at("A", Side.YES, 0)) == 2


# --------------------------------------------------------------------------------------
# Budgets and caps (from the risk config)
# --------------------------------------------------------------------------------------


@dataclass
class View:
    capital_at_risk: float = 0.0
    bucket_spend: dict[str, float] = field(default_factory=dict)
    bucket_exchange_spend: dict[tuple[str, str], float] = field(default_factory=dict)
    exchange_worst_cost: dict[str, float] = field(default_factory=dict)


def _sum_cost(legs: list[Leg], ex: str, deep: bool | None = None) -> float:
    return sum(lg.cost for lg in legs if lg.exchange_id == ex
               and (deep is None or lg.deep is deep))


def test_per_exchange_deep_cap_from_risk_config() -> None:
    caps = {"v": RiskCaps(catcher_exchange_cap=4_000.0, max_order_cost=5_000.0)}
    env = make_env(risk_caps=lambda: caps["v"])
    env.add("A", 0.99)
    funded = env.cat.plan()
    assert _sum_cost(funded, "A", deep=True) <= 4_000 + 1e-6
    assert len([lg for lg in funded if lg.deep]) == 2  # 2 x 1,500 fit, the 3rd does not
    caps["v"] = RiskCaps(catcher_exchange_cap=15_000.0, max_order_cost=5_000.0)
    funded = env.cat.plan()
    assert len([lg for lg in funded if lg.deep]) == 4
    # Deep cap = min(risk, config) when the config sets one.
    env.cat.set_config(env.cat.cfg.model_copy(update={"deep_exchange_cap": 3_000.0}))
    assert len([lg for lg in env.cat.plan() if lg.deep]) == 2
    # No risk cap known: the default (15,000).
    assert env.cat.deep_exchange_cap(RiskCaps()) == 3_000
    env.cat.set_config(env.cat.cfg.model_copy(update={"deep_exchange_cap": None}))
    assert env.cat.deep_exchange_cap(RiskCaps()) == 15_000


def test_bucket_and_account_caps_and_shallow_not_charged_for_deep() -> None:
    holder: dict[str, Any] = {}

    def view() -> View:
        # catcher bucket on A: 9,000 of which 6,000 is our deep spend (open orders).
        return View(bucket_exchange_spend={("catcher", "A"): 9_000.0},
                    exchange_worst_cost={"A": 9_000.0})
    env = make_env(exposure_view=view,
                   risk_caps=lambda: RiskCaps(catcher_exchange_cap=15_000.0,
                                              account_exchange_cap=12_000.0,
                                              max_order_cost=5_000.0))
    holder["cat"] = env.cat
    env.add("A", 0.50)
    b = env.cat.budget(env.clock.now(), env.cat.caps())
    assert b.bucket_room["A"] == 6_000
    assert b.account_room[("A", Side.YES)] == 3_000
    # Shallow room: 5,000 - (9,000 bucket - 0 deep of ours known) -> none left.
    assert b.exchange_room["A"] == pytest.approx(-4_000.0)


def test_allocate_respects_deep_budget_bucket_and_account_rooms() -> None:
    def leg(ex: str, price: float, qty: int, deep: bool, level: int,
            side: Side = Side.YES) -> Leg:
        return Leg(ex, f"m{ex}", ex, side, price, qty, 0.99, 1.0, 0.0, level, 0.4,
                   0, deep=deep)
    legs = [leg("A", 0.04, 37_500, True, D4), leg("A", 0.19, 7_894, True, D3),
            leg("A", 0.59, 2_542, True, D1), leg("A", 0.89, 168, False, 0)]
    funded, _ = CatcherPlanner.allocate(
        legs, Budget(resting=1e9, strategy=1e9, capital=1e9, deep_resting=3_000))
    assert [lg.level for lg in funded] == [D4, D3, 0]  # deep budget: 2 deep legs
    funded, _ = CatcherPlanner.allocate(
        legs, Budget(resting=1e9, strategy=1e9, capital=1e9, bucket_cap=3_200))
    assert [lg.level for lg in funded] == [D4, D3, 0]  # 1,500 + 1,500 + 150 <= 3,200
    funded, _ = CatcherPlanner.allocate(
        legs, Budget(resting=1e9, strategy=1e9, capital=1e9,
                     account_room={("A", Side.YES): 1_600.0}))
    assert [lg.level for lg in funded] == [D4]


def test_order_cost_caps_and_size_multiplier() -> None:
    mult = {"v": 1.0}
    caps = RiskCaps(catcher_exchange_cap=15_000.0, max_order_cost=5_000.0)
    env = make_env(risk_caps=lambda: caps, size_multiplier=lambda ex, now: mult["v"])
    env.add("A", 0.99)
    d1 = _deep(env.cat.plan())[(Side.YES, D1)]
    assert d1.cost == pytest.approx(1_500, abs=0.6)
    mult["v"] = 2.0
    d1 = _deep(env.cat.plan())[(Side.YES, D1)]
    assert d1.qty == deep_size(0.59, 1.0, 3_000)
    mult["v"] = 4.0  # 6,000 > the 5,000 per-order cap from the risk config
    d4 = _deep(env.cat.plan())[(Side.YES, D4)]  # cheapest first (D1 no longer fits 15k)
    assert d4.cost <= 5_000 + 1e-9 and d4.qty == deep_size(0.04, 1.0, 5_000)
    # A deep-order cap from the risk layer applies to >= 0.40-deep orders.
    caps = RiskCaps(catcher_exchange_cap=15_000.0, max_order_cost=5_000.0,
                    deep_order_cost=3_000.0)
    d1 = _deep(env.cat.plan())[(Side.YES, D1)]
    assert d1.qty == deep_size(0.59, 1.0, 3_000)
    # A failing multiplier never crashes planning (1.0).
    env.cat._size_multiplier = lambda ex, now: 1 / 0
    assert env.cat.multiplier("A", env.clock.now()) == 1.0


# --------------------------------------------------------------------------------------
# After-sweep refill
# --------------------------------------------------------------------------------------


def _book(ex: str, bids: list[tuple[float, float]],
          asks: list[tuple[float, float]] | None = None) -> OrderBook:
    b = FakeBooks()
    b.set(ex, bids, asks or [])
    book = b.get(ex)
    assert book is not None
    return book


def test_swept_through_counts_only_top_of_book_removals() -> None:
    prev = _book("A", [(0.46, 1_000), (0.40, 3_000), (0.30, 2_000), (0.10, 9_000)])
    new = _book("A", [(0.30, 500), (0.10, 1_000)])  # 0.10 shrank too (a cancel below best)
    removed, levels = swept_through(prev, new, Side.YES)
    assert removed == 5_500 and levels == frozenset({0.46, 0.40, 0.30})


async def test_sweep_detection_arms_refill_one_tick_ahead() -> None:
    env = make_env()
    env.maps.add("A")
    env.fv.set("A", 0.50)
    before = [(0.46, 1_000), (0.44, 3_000), (0.42, 3_000), (0.22, 4_000), (0.05, 50_000)]
    env.books.set("A", before, [(0.54, 1_000)])
    await env.bus.publish(BookUpdate(book=env.books.get("A")))
    await env.run_for(1)
    assert not env.cat.sweeps
    # A 7,000-share market sell eats 0.46 / 0.44 / 0.42.
    env.books.set("A", before[3:], [(0.54, 1_000)])
    await env.bus.publish(BookUpdate(book=env.books.get("A")))
    await env.run_for(1)
    assert [(ex, sd) for _, ex, sd, _ in env.cat.sweeps] == [("A", Side.YES)]
    refill = env.intents_at("A", Side.YES, REFILL_LEVEL)
    assert len(refill) == 1
    r = refill[0]
    assert r.price == 0.225  # one tick better than the new best competitor bid 0.22
    assert r.strategy == DEEP_STRATEGY
    assert r.expiration is not None
    assert (r.expiration - env.clock.now()).total_seconds() == pytest.approx(600, abs=2)
    # One-shot: after expiry it is not re-placed without a new sweep.
    await env.run_for(620)
    assert len(env.intents_at("A", Side.YES, REFILL_LEVEL)) == 1


async def test_small_or_single_level_moves_are_not_sweeps() -> None:
    env = make_env()
    env.maps.add("A")
    env.fv.set("A", 0.50)
    env.books.set("A", [(0.46, 1_000), (0.44, 3_000)], [(0.54, 1_000)])
    await env.bus.publish(BookUpdate(book=env.books.get("A")))
    env.books.set("A", [(0.44, 1_000)], [(0.54, 1_000)])  # 3,000 removed: too small
    await env.bus.publish(BookUpdate(book=env.books.get("A")))
    env.books.set("A", [(0.44, 1_000), (0.43, 9_000)], [(0.54, 1_000)])
    await env.bus.publish(BookUpdate(book=env.books.get("A")))
    env.books.set("A", [(0.44, 1_000)], [(0.54, 1_000)])  # 9,000 below the best: a cancel
    await env.bus.publish(BookUpdate(book=env.books.get("A")))
    await env.run_for(1)
    assert env.cat.sweeps == []
    # Non-target exchanges are ignored.
    env.add("Z", 0.50)
    env.books.set("Z", [(0.46, 9_000), (0.44, 9_000)], [])
    await env.bus.publish(BookUpdate(book=env.books.get("Z")))
    env.books.set("Z", [], [])
    await env.bus.publish(BookUpdate(book=env.books.get("Z")))
    await env.run_for(1)
    assert env.cat.sweeps == []


async def test_deep_fill_is_a_sweep_and_rearms_side() -> None:
    env = make_env()
    env.maps.add("A")
    env.fv.set("A", 0.50)
    env.books.set("A", [(0.46, 1_000), (0.30, 2_000)], [(0.54, 1_000)])
    await env.run_for(1)
    o = env.cat.current[("A", Side.YES, D1)]
    await env.bus.publish(FillEvent(fill=Fill(
        fill_id="f", order_id=o.record.order_id, exchange_id="A", market_id="mA",
        side=Side.YES, price=0.10, quantity=o.intent.quantity,
        executed_at=env.clock.now())))
    await env.run_for(4)
    assert env.cat.sweeps and "deep fill" in env.cat.sweeps[0][3]
    assert len(env.intents_at("A", Side.YES, D1)) == 2
    assert env.intents_at("A", Side.YES, REFILL_LEVEL)[0].price == 0.305


# --------------------------------------------------------------------------------------
# Write pacing at full scale (two lanes: PROBES + EXTRA1)
# --------------------------------------------------------------------------------------


async def test_write_pacing_full_scale_two_lanes() -> None:
    cfg = deep_cfg(deep_exchanges=DEFAULT_DEEP_EXCHANGES, min_write_spacing_s=2.6,
                   writes_per_min=20, resting_budget=90_000.0,
                   deep_resting_budget=60_000.0)
    clock = FakeClock(T0)
    fv, maps, books = FakeFV(clock), FakeMappings(), FakeBooks()
    gw1 = FakeGateway(clock)
    gw2 = FakeGateway(clock)
    gw2.bot = KeyName.EXTRA1  # type: ignore[assignment]
    bus = EventBus()
    cat = Catcher(gateway=gw1, fair_values=fv, mappings=maps, books=books, clock=clock,
                  config=cfg, bus=bus, extra_gateways={KeyName.EXTRA1: gw2},
                  risk_caps=lambda: RiskCaps(catcher_exchange_cap=15_000.0,
                                             max_order_cost=5_000.0))
    env = Env(clock, fv, maps, books, gw1, bus, cat)
    for ex in DEFAULT_DEEP_EXCHANGES:
        env.add(ex, 0.97 if int(ex) % 2 else 0.60)
    for i in range(150):  # the rest of the universe (shallow + some decided)
        env.add(str(5_000 + i), 0.02 if i % 10 == 0 else 0.20 + (i % 60) * 0.01)
    await env.run_for(180)
    deep = [i for g in (gw1, gw2) for i in g.intents if i.strategy == DEEP_STRATEGY]
    assert sum(i.max_cost for i in deep) <= 60_000 + 1e-6
    assert sum(i.max_cost for i in deep) > 55_000  # the deep budget is used
    for g in (gw1, gw2):
        times = [t for t, _ in g.batches] + [t for t, _ in g.cancels]
        times.sort()
        assert times, "both lanes write"
        gaps = [(b - a).total_seconds() for a, b in itertools.pairwise(times)]
        assert not gaps or min(gaps) >= 2.6 - 1e-9
        for t in times:
            assert sum(1 for u in times if t <= u < t + timedelta(seconds=60)) <= 20
    # A deep fill under full load re-arms within one write slot per lane (~3 s).
    o = next(o for o in cat.orders if o.leg.deep and o.record is not None)
    await bus.publish(FillEvent(fill=Fill(
        fill_id="ff", order_id=o.record.order_id, exchange_id=o.intent.exchange_id,
        market_id=o.intent.market_id, side=o.intent.side,
        price=o.intent.price if o.intent.side is Side.YES else 1 - o.intent.price,
        quantity=o.intent.quantity, executed_at=clock.now())))
    t_fill = clock.now()
    n = len(env.intents_at(o.intent.exchange_id, o.intent.side, o.leg.level))
    await env.run_for(8)
    again = env.intents_at(o.intent.exchange_id, o.intent.side, o.leg.level)
    assert len(again) == n + 1
    assert (again[-1].created_at - t_fill).total_seconds() <= 6.0


# --------------------------------------------------------------------------------------
# End to end against the mock SIG server
# --------------------------------------------------------------------------------------


async def test_e2e_mock_50k_sweep_fills_bucket_front_before_competitor(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sigcup.app import App, AppOptions, mock_settings
    from sigcup.mock.engine import ParsedOrder
    from sigcup.mock.scenario import build_scenario, mock_state_for
    from sigcup.mock.server import ME, create_app
    from sigcup.risk import limits as risk_limits

    # Stage-1 risk config (catcher 15,000 per exchange), independent of the defaults.
    monkeypatch.setitem(risk_limits.DEFAULT_STRATEGIES, "catcher",
                        risk_limits.DEFAULT_STRATEGIES["catcher"].model_copy(
                            update={"exchange_cap": 15_000}))
    sc = build_scenario(open_in_s=-60.0, plan=((0.50, 0.50),))
    state = mock_state_for(sc)
    a = sc.legs[0]
    state.engine.requote(a.exchange_id, a.ext_fv, spread=0.08, levels=1, depth=1000)
    # Competitor bucket: 25,000 YES @ 0.25 (25 pts through fair).
    state.engine.place("competitor-0001", ParsedOrder(
        a.exchange_id, "yes", "buy", 25_000, 0.25, None), enforce_open=False)
    settings = mock_settings("http://mock/api/v1",
                             state_file=str(tmp_path / "kill_switch.json"))
    lim = settings.limits.model_copy(update={"max_exchange_position_cost": 15_000})
    settings = settings.model_copy(update={"limits": lim})
    ccfg = CatcherConfig(min_write_spacing_s=0.05, tick_s=0.05, full_check_s=0.2,
                         deep_enabled=True, deep_exchanges=(a.exchange_id,),
                         deep_include_decided=False)
    opts = AppOptions(
        target="mock", mode=ExecMode.LIVE, live_strategies=frozenset({"catcher"}),
        bots=frozenset({"catcher"}), storage="memory",
        transport=httpx.ASGITransport(app=create_app(state)), control_api=False,
        telegram=False, heartbeat=False, reads_per_min=6_000, seed_reads_per_min=6_000,
        install_signal_handlers=False, mapping=sc.mapping, open_at=sc.open_at,
        sniper_report_path=None, rest_fill_poll_s=0.3, loss_tick_s=1.0,
        catcher_config=ccfg,
    )
    app = App(settings=settings, options=opts)
    sc.start_quotes(app.bus, every_s=0.3)

    async def wait_for(cond: Callable[[], bool], limit_s: float = 20.0) -> None:
        end = asyncio.get_running_loop().time() + limit_s
        while not cond():
            assert asyncio.get_running_loop().time() < end, "timed out"
            await asyncio.sleep(0.05)

    def mine_yes() -> dict[float, float]:
        out: dict[float, float] = {}
        for o in state.engine.open_orders(ME):
            if o.exchange_id == a.exchange_id and o.side == "yes":
                out[round(o.price, 3)] = out.get(round(o.price, 3), 0) + o.quantity
        return out

    try:
        await app.start()
        cat = app.catcher
        assert cat is not None
        # Shallow 0.44 / 0.40 / 0.34, bucket-front 0.255, deep D1 0.10.
        await wait_for(lambda: set(mine_yes()) >= {0.44, 0.40, 0.34, 0.255, 0.10})
        bf = cat.current[(a.exchange_id, Side.YES, BF)]
        assert bf.intent.strategy == DEEP_STRATEGY and bf.intent.price == 0.255
        bf_qty = bf.intent.quantity
        assert bf_qty == deep_size(0.255, 1.0, 1_500)
        shallow_qty = sum(q for p, q in mine_yes().items() if p > 0.3)
        state.engine.place("counterparty-0001", ParsedOrder(
            a.exchange_id, "yes", "sell", 50_000, None, None), enforce_open=False)

        def fills_at(price: float) -> float:
            return sum(t.fill.quantity for t in cat.markouts.fills
                       if t.fill.exchange_id == a.exchange_id and t.fill.side is Side.YES
                       and round(t.fill.price, 3) == price)
        await wait_for(lambda: fills_at(0.255) >= bf_qty)
        await wait_for(lambda: fills_at(0.10) > 0)
        # Price priority: our bucket-front got all of its size BEFORE the competitor's
        # bucket was touched; the competitor's 25,000 then filled in full; what was left
        # of the 50,000 reached our D1 at 0.10.
        comp = [o for o in state.engine.open_orders("competitor-0001")
                if o.exchange_id == a.exchange_id]
        assert comp == []  # fully filled
        left = 50_000 - 1_000 - shallow_qty - bf_qty - 25_000
        assert fills_at(0.10) == pytest.approx(left)
        edge = 0.50 - 0.255
        assert any("Catcher deep filled" in x.title and "BF" in x.title
                   and f"edge +{edge:.3f}" in x.title for x in cat.alerts)
        # The sweep re-arms the bucket side: refill armed / deep slots re-placed.
        assert any(ex == a.exchange_id for _, ex, _, _ in cat.sweeps)
    finally:
        await sc.stop_quotes()
        await app.shutdown()
