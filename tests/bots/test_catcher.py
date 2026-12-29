"""Catcher quotes: FakeClock + fake gateway/providers (no network), plus one end-to-end
run of the full app against the in-process mock SIG server."""

from __future__ import annotations

import asyncio
import itertools
import math
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from sigcup.bots.catcher import (
    Budget,
    Catcher,
    CatcherConfig,
    CatcherPlanner,
    Leg,
    best_other_bid,
    catcher_price,
    d_sign_for,
    size_for,
)
from sigcup.core.bus import EventBus
from sigcup.core.clock import FakeClock
from sigcup.core.models import (
    AlertEvent,
    AlertLevel,
    BookLevel,
    ExecMode,
    FairValue,
    FairValueEvent,
    Fill,
    FillEvent,
    KeyName,
    KillEvent,
    MappingRow,
    MappingStatus,
    OrderBook,
    OrderIntent,
    OrderRecord,
    OrderStatus,
    Party,
    PauseEvent,
    RejectReason,
    RiskDecision,
    Side,
    Speed,
)

T0 = datetime(2026, 10, 1, 17, 0, 0, tzinfo=UTC)


# --------------------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------------------


class FakeFV:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.vals: dict[str, tuple[float, float, float]] = {}  # p, conf, stale_s

    def set(self, ex: str, p: float, conf: float = 1.0, stale_s: float = 0.0) -> None:
        self.vals[ex] = (p, conf, stale_s)

    def get(self, exchange_id: str) -> FairValue | None:
        v = self.vals.get(exchange_id)
        if v is None:
            return None
        ts = self.clock.now() - timedelta(seconds=v[2])
        return FairValue(exchange_id=exchange_id, p=v[0], confidence=v[1], ts=ts, input_ts=ts)


class FakeMappings:
    def __init__(self) -> None:
        self._rows: dict[str, MappingRow] = {}

    def add(self, ex: str, party: Party | None = Party.DEM, verified: bool = True) -> None:
        self._rows[ex] = MappingRow(
            sig_market_id=f"m{ex}", sig_exchange_id=ex, title=f"Race {ex}", party=party,
            office=None, state=None,
            status=MappingStatus.VERIFIED if verified else MappingStatus.AUTO)

    def get(self, exchange_id: str) -> MappingRow | None:
        return self._rows.get(exchange_id)

    def is_verified(self, exchange_id: str) -> bool:
        r = self._rows.get(exchange_id)
        return r is not None and r.tradable

    def party(self, exchange_id: str) -> Party | None:
        r = self._rows.get(exchange_id)
        return r.party if r else None

    def rows(self) -> Sequence[MappingRow]:
        return list(self._rows.values())


class FakeBooks:
    def __init__(self) -> None:
        self.books: dict[str, OrderBook] = {}

    def mm(self, ex: str, fair: float, half: float = 0.04, qty: float = 1000) -> None:
        """SIG MM: one level each side at fair +- 0.04."""
        self.set(ex, [(round(fair - half, 3), qty)], [(round(fair + half, 3), qty)])

    def set(self, ex: str, bids: list[tuple[float, float]],
            asks: list[tuple[float, float]]) -> None:
        self.books[ex] = OrderBook(
            exchange_id=ex, market_id=f"m{ex}",
            bids=[BookLevel(price=p, quantity=q) for p, q in bids],
            asks=[BookLevel(price=p, quantity=q) for p, q in asks])

    def get(self, exchange_id: str) -> OrderBook | None:
        return self.books.get(exchange_id)


Responder = Callable[[OrderIntent], tuple[RiskDecision, OrderRecord | None]]



def _base_cfg(**kw: object) -> CatcherConfig:
    """Original (option A) sizing, single level (pre-ladder behaviour), so tests don't
    depend on production defaults."""
    base: dict[str, object] = dict(levels=((0.10, 1.0),), max_shares=2_000,
                                   per_order_notional=150.0,
                                   resting_budget=30_000.0, strategy_budget=30_000.0,
                                   exchange_cap=1_500.0, capital_reserve_frac=0.0)
    base.update(kw)
    return CatcherConfig(**base)  # type: ignore[arg-type]

def accept(intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
    key = uuid.uuid4()
    dec = RiskDecision(intent_id=intent.intent_id, approved=True, idempotency_key=key,
                       mode=ExecMode.LIVE)
    rec = OrderRecord(idempotency_key=key, intent_id=intent.intent_id, key_name=intent.bot,
                      exchange_id=intent.exchange_id, status=OrderStatus.RESTING,
                      order_id=f"o{uuid.uuid4().hex[:10]}", side=intent.side,
                      action=intent.action, price=intent.price, quantity=intent.quantity,
                      remaining_quantity=float(intent.quantity))
    return dec, rec


def reject(*reasons: RejectReason) -> Responder:
    def r(intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        return RiskDecision(intent_id=intent.intent_id, approved=False,
                            reasons=list(reasons), detail="test"), None
    return r


class FakeGateway:
    bot = KeyName.PROBES

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.batches: list[tuple[datetime, list[OrderIntent]]] = []
        self.cancels: list[tuple[datetime, str]] = []
        self.cancel_all_calls = 0
        self.responder: Responder = accept
        self.records: dict[str, OrderRecord] = {}

    @property
    def intents(self) -> list[OrderIntent]:
        return [i for _, b in self.batches for i in b]

    async def submit(self, intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        raise AssertionError("catcher must use submit_batch")

    async def submit_batch(
        self, intents: Sequence[OrderIntent]
    ) -> list[tuple[RiskDecision, OrderRecord | None]]:
        self.batches.append((self.clock.now(), list(intents)))
        out = [self.responder(i) for i in intents]
        for _, rec in out:
            if rec is not None and rec.order_id:
                self.records[rec.order_id] = rec
        return out

    async def submit_multi_leg(self, group: Any) -> Any:
        raise AssertionError("not used")

    async def cancel_all(self, *, exchange_id: str | None = None,
                         market_id: str | None = None, reason: str) -> int:
        self.cancel_all_calls += 1
        raise AssertionError("catcher must never call cancel_all")

    async def cancel_order(self, order_id: str, *, reason: str) -> bool:
        self.cancels.append((self.clock.now(), order_id))
        return True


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

    def order_for(self, ex: str, side: Side, level: int = 0) -> Any:
        return self.cat.current[(ex, side, level)]


def make_env(config: CatcherConfig | None = None,
             exposure_view: Callable[[], Any] | None = None) -> Env:
    clock = FakeClock(T0)
    fv, maps, books = FakeFV(clock), FakeMappings(), FakeBooks()
    gw = FakeGateway(clock)
    bus = EventBus()
    cat = Catcher(gateway=gw, fair_values=fv, mappings=maps, books=books, clock=clock,
                  config=config or _base_cfg(), exposure_view=exposure_view, bus=bus)
    return Env(clock, fv, maps, books, gw, bus, cat)


def ex_id(i: int) -> str:
    return f"{1000 + i}"


# --------------------------------------------------------------------------------------
# Pricing
# --------------------------------------------------------------------------------------


def test_price_both_sides_with_tick_rounding() -> None:
    # YES: 0.537 - 0.10 = 0.437 -> 0.435 (down); NO: 0.463 - 0.10 = 0.363 -> 0.36
    assert catcher_price(0.537, 0.495, 0.10) == (0.435, "ok")
    assert catcher_price(1 - 0.537, 0.42, 0.10) == (0.36, "ok")
    # Exactly on tick stays.
    assert catcher_price(0.50, 0.46, 0.10) == (0.40, "ok")


def test_behind_the_mm_rule() -> None:
    # MM best bid 0.40 (wide): our 0.40 would tie it -> one tick below.
    assert catcher_price(0.50, 0.40, 0.10) == (0.395, "ok")
    # MM bid below our level -> one tick below MM bid (still >= offset through fair).
    price, _ = catcher_price(0.50, 0.30, 0.10)
    assert price == 0.295 and 0.50 - price >= 0.10
    # Nothing to hide behind -> skip.
    assert catcher_price(0.50, None, 0.10) == (None, "no_bid_to_hide_behind")
    # Behind a 0.005 bid there is no tick left.
    assert catcher_price(0.50, 0.005, 0.10) == (None, "price_below_min")


def test_best_other_bid_sides_and_own_size_excluded() -> None:
    books = FakeBooks()
    books.set("1", [(0.46, 1000), (0.40, 300)], [(0.54, 1000)])
    book = books.get("1")
    assert best_other_bid(book, Side.YES) == 0.46
    assert best_other_bid(book, Side.NO) == 0.46  # 1 - 0.54
    # Our own 300 @ 0.40 is the whole level: it is not "another" bid.
    books.set("1", [(0.40, 300)], [])
    assert best_other_bid(books.get("1"), Side.YES, {0.40: 300}) is None
    assert best_other_bid(books.get("1"), Side.NO) is None


def test_price_below_min_skips_side() -> None:
    env = make_env()
    env.add("1", 0.08)  # YES raw = -0.02 -> skip; NO = 0.92 - 0.10 = 0.82 (< MM NO bid 0.88)
    legs, skips = env.cat.planner.legs_for("1", env.clock.now())
    assert [(lg.side, lg.price) for lg in legs] == [(Side.NO, 0.82)]
    assert [(s.side, s.reason) for s in skips] == [(Side.YES, "price_below_min")]


def test_skip_rules() -> None:
    env = make_env()
    env.add("1", 0.5, verified=False)
    env.add("2", 0.5, conf=0.69)
    env.add("3", 0.5)
    env.fv.set("3", 0.5, stale_s=61)
    env.add("4", 0.5, party=None)
    env.maps.add("5")  # no FV
    env.add("6", 0.5)
    del env.books.books["6"]  # no book: nothing to hide behind
    env.add("7", 0.5, conf=0.7)  # exactly at the floor: tradable
    reasons = {}
    for ex in ("1", "2", "3", "4", "5", "6", "7"):
        legs, skips = env.cat.planner.legs_for(ex, env.clock.now())
        reasons[ex] = (len(legs), sorted({s.reason for s in skips}))
    assert reasons == {
        "1": (0, ["mapping_not_verified"]), "2": (0, ["low_confidence"]),
        "3": (0, ["fv_stale"]), "4": (0, ["party_unknown"]), "5": (0, ["fv_missing"]),
        "6": (0, ["no_bid_to_hide_behind"]), "7": (2, []),
    }


# --------------------------------------------------------------------------------------
# Sizing and budget
# --------------------------------------------------------------------------------------


def test_sizing() -> None:
    cfg = _base_cfg()
    assert size_for(0.40, 1.0, cfg) == 375  # 150 / 0.40
    assert size_for(0.01, 1.0, cfg) == 2000  # capped at max_shares
    assert size_for(0.40, 0.75, cfg) == 187  # policy: confidence factor 0.5
    assert size_for(0.40, 0.5, cfg) == 0
    assert size_for(0.995, 1.0, cfg) == 150


def _leg(ex: str, price: float, qty: int, side: Side = Side.YES) -> Leg:
    return Leg(ex, f"m{ex}", ex, side, price, qty, 0.9, 1.0, price + 0.05)


def test_allocation_cheapest_first_ties_by_exchange_and_cap() -> None:
    legs = [_leg("3", 0.40, 250), _leg("2", 0.05, 2000), _leg("1", 0.05, 2000),
            _leg("4", 0.20, 500)]
    funded, unfunded = CatcherPlanner.allocate(
        legs, Budget(resting=310, strategy=1e9, capital=1e9))
    # 0.05 x2 (100 each, ex 1 before 2), then 0.20 (100) = 300; 0.40 (100) does not fit.
    assert [(lg.exchange_id, lg.price) for lg in funded] == [("1", 0.05), ("2", 0.05),
                                                              ("4", 0.20)]
    assert [lg.exchange_id for lg in unfunded] == ["3"]
    # Binding constraint is the minimum of the three budgets; per-exchange room applies.
    funded, _ = CatcherPlanner.allocate(
        legs, Budget(resting=1e9, strategy=1e9, capital=150,
                     exchange_room={"1": 50.0}, exchange_cap=1500))
    assert [lg.exchange_id for lg in funded] == ["2"]


class _RaceRoom:
    """Fake risk.exposure.RaceRoom: remaining SUSQies per race (missing = inf); exchange
    ids map to races via ``race_of`` (default: the exchange id itself)."""

    def __init__(self, rooms: dict[str, float], race_of: dict[str, str] | None = None) -> None:
        self.rooms = dict(rooms)
        self.race_of = dict(race_of or {})

    def take(self, exchange_id: str, side: Side, price: float, qty: float) -> bool:
        race = self.race_of.get(exchange_id, exchange_id)
        r = self.rooms.get(race, math.inf)
        if price * qty > r + 1e-9:
            return False
        self.rooms[race] = r - price * qty
        return True

    def copy(self) -> _RaceRoom:
        return _RaceRoom(self.rooms, self.race_of)


def test_allocation_skips_legs_on_a_capped_race() -> None:
    """Per-race cap (Nate ~21:00 ET 10-01): legs that do not fit their race's room stay
    unfunded; the room is deducted as legs are funded (2 and 3 share race B); the
    caller's room is untouched."""
    legs = [_leg("1", 0.05, 2000), _leg("2", 0.05, 2000), _leg("3", 0.10, 1000),
            _leg("4", 0.10, 1000)]
    room = _RaceRoom({"A": 0.0, "B": 150.0}, {"1": "A", "2": "B", "3": "B"})
    funded, unfunded = CatcherPlanner.allocate(
        legs, Budget(resting=1e9, strategy=1e9, capital=1e9, race_room=room))
    assert [lg.exchange_id for lg in funded] == ["2", "4"]  # 4: no race (unlimited)
    assert sorted(lg.exchange_id for lg in unfunded) == ["1", "3"]
    assert room.rooms == {"A": 0.0, "B": 150.0}


def test_budget_reads_race_rooms_from_view() -> None:
    @dataclass
    class View:
        capital_at_risk: float = 0.0
        bucket_spend: dict[str, float] = field(default_factory=dict)
        bucket_exchange_spend: dict[tuple[str, str], float] = field(default_factory=dict)

        def race_rooms(self) -> _RaceRoom:
            return _RaceRoom({"1": 0.0})

    clock = FakeClock(T0)
    cat = Catcher(gateway=FakeGateway(clock), fair_values=FakeFV(clock),
                  mappings=FakeMappings(), books=FakeBooks(), clock=clock,
                  config=_ladder_cfg(), exposure_view=lambda: View())
    b = cat.budget(clock.now())
    assert isinstance(b.race_room, _RaceRoom) and b.race_room.rooms == {"1": 0.0}


async def test_budget_30k_cap_across_many_exchanges() -> None:
    env = make_env(_base_cfg(min_write_spacing_s=0.0, writes_per_min=1000))
    for i in range(300):
        env.add(ex_id(i), 0.20 + (i % 60) * 0.01)
    await env.run_for(20)
    intents = env.gw.intents
    total = sum(i.max_cost for i in intents)
    assert 29_000 < total <= 30_000 + 1e-6
    assert env.cat.open_notional() == pytest.approx(total)
    # Cheapest first: every funded price <= every unfunded price.
    funded_max = max(i.price for i in intents)
    assert env.cat.last_unfunded
    assert funded_max <= min(lg.price for lg in env.cat.last_unfunded) + 1e-9


async def test_capital_reserve_leaves_room_for_sniper() -> None:
    @dataclass
    class View:
        capital_at_risk: float
        bucket_spend: dict[str, float]
        bucket_exchange_spend: dict[tuple[str, str], float]

    holder: dict[str, Any] = {}

    def view() -> View:  # like the ExposureBook: our open orders count too
        return View(capital_at_risk=49_000 + holder["cat"].open_notional(),
                    bucket_spend={}, bucket_exchange_spend={})
    env = make_env(_base_cfg(min_write_spacing_s=0.0), exposure_view=view)
    holder["cat"] = env.cat
    for i in range(20):
        env.add(ex_id(i), 0.5)
    b = env.cat.budget(env.clock.now())
    assert b.total == pytest.approx(1_000)  # 60k - 10k reserve - 49k
    await env.run_for(2)
    assert sum(i.max_cost for i in env.gw.intents) <= 1_000 + 1e-6


async def test_live_capital_limit_and_taker_reserve_frac() -> None:
    """The catcher plans against the LIVE (bankroll-scaled) limit, not the static config
    value, and keeps capital_reserve_frac of it free for the sniper/mm (2026-10-01:
    planning against a stale 120k while the manager enforced ~99k starved the sniper)."""
    @dataclass
    class View:
        capital_at_risk: float
        bucket_spend: dict[str, float]
        bucket_exchange_spend: dict[tuple[str, str], float]

    clock = FakeClock(T0)
    cat = Catcher(gateway=FakeGateway(clock), fair_values=FakeFV(clock),
                  mappings=FakeMappings(), books=FakeBooks(), clock=clock,
                  config=_base_cfg(capital_limit=120_000.0, capital_reserve=10_000.0,
                                   capital_reserve_frac=0.25,
                                   resting_budget=1e9, strategy_budget=None),
                  exposure_view=lambda: View(50_000.0, {}, {}), bus=EventBus(),
                  capital_limit=lambda: 100_000.0)
    assert cat.capital_limit() == pytest.approx(100_000.0)
    # 100k live limit - max(10k, 25% x 100k) reserve - 50k at risk = 25k
    assert cat.budget(clock.now()).capital == pytest.approx(25_000.0)

    def boom() -> float:
        raise RuntimeError("risk read failed")
    cat._capital_limit = boom
    assert cat.capital_limit() == pytest.approx(120_000.0)  # falls back to config
    cat._capital_limit = lambda: None
    assert cat.capital_limit() == pytest.approx(120_000.0)


# --------------------------------------------------------------------------------------
# Batching, pacing, intent contents
# --------------------------------------------------------------------------------------


async def test_batches_and_write_pacing() -> None:
    env = make_env()
    for i in range(90):  # 180 orders x 150 = 27k (< 30k budget)
        env.add(ex_id(i), 0.5)
    await env.run_for(30)
    sizes = [len(b) for _, b in env.gw.batches]
    assert sum(sizes) == 180 and max(sizes) <= 50 and len(sizes) == 4
    times = [t for t, _ in env.gw.batches]
    gaps = [(b - a).total_seconds() for a, b in itertools.pairwise(times)]
    assert min(gaps) >= 2.6 - 1e-9
    for t in times:  # never more than 20 writes in any 60 s window
        assert sum(1 for u in times if t <= u < t + timedelta(seconds=60)) <= 20
    i = env.gw.intents[0]
    assert i.strategy == "catcher" and i.bot is KeyName.PROBES and i.speed is Speed.FAST
    assert i.min_edge == 0.10 and i.fair_value == 0.5
    assert i.expiration is not None
    assert (i.expiration - env.gw.batches[0][0]).total_seconds() == 210
    assert {(x.side, x.price) for x in env.gw.intents} == {(Side.YES, 0.40), (Side.NO, 0.40)}
    assert all(x.edge() is not None and x.edge() >= 0.10 - 1e-9 for x in env.gw.intents)


async def test_rolling_replacement_after_expiry() -> None:
    env = make_env()
    env.add("1", 0.5)
    await env.run_for(1)
    assert len(env.gw.intents) == 2
    await env.run_for(212)  # 210 s TTL + 3.5 s grace not yet reached
    assert len(env.gw.intents) == 2
    await env.run_for(3)
    assert len(env.gw.intents) == 4  # re-placed right after the old ones stop counting


def test_wrong_key_gateway_rejected() -> None:
    clock = FakeClock(T0)
    gw = FakeGateway(clock)
    gw.bot = KeyName.LOGGER  # type: ignore[assignment]
    with pytest.raises(ValueError):
        Catcher(gateway=gw, fair_values=FakeFV(clock), mappings=FakeMappings(),
                books=FakeBooks(), clock=clock)


# --------------------------------------------------------------------------------------
# Guards
# --------------------------------------------------------------------------------------


async def test_fv_move_cancels_with_cancel_order_and_replaces() -> None:
    env = make_env()
    env.add("1", 0.50)
    env.add("2", 0.50)
    await env.run_for(1)
    first = {o.slot: o for o in env.cat.orders}
    env.fv.set("1", 0.515)  # < 0.02: no cancel
    await env.bus.publish(FairValueEvent(fair_value=env.fv.get("1")))  # type: ignore[arg-type]
    await env.run_for(6)
    assert env.gw.cancels == []
    env.fv.set("1", 0.47)  # moved 0.03 against the YES bid
    await env.bus.publish(FairValueEvent(fair_value=env.fv.get("1")))  # type: ignore[arg-type]
    await env.run_for(12)
    cancelled = {oid for _, oid in env.gw.cancels}
    ex1 = {first[("1", s, 0)].record.order_id for s in (Side.YES, Side.NO)}
    assert cancelled == ex1  # both sides of exchange 1, nothing on exchange 2
    assert env.gw.cancel_all_calls == 0
    # YES (adverse: edge shrank) is cancelled before NO (edge grew).
    assert env.gw.cancels[0][1] == first[("1", Side.YES, 0)].record.order_id
    new = [i for i in env.gw.intents[4:] if i.exchange_id == "1"]
    assert {(i.side, i.price, i.fair_value) for i in new} == {
        (Side.YES, 0.37, 0.47), (Side.NO, 0.43, 0.47)}


async def test_low_confidence_and_stale_fv_cancel() -> None:
    env = make_env()
    env.add("1", 0.5)
    env.add("2", 0.5)
    await env.run_for(1)
    env.fv.set("1", 0.5, conf=0.6)
    env.fv.set("2", 0.5, stale_s=61)
    await env.run_for(15)
    assert len(env.gw.cancels) == 4
    assert len(env.gw.intents) == 4  # not re-placed while FV is unusable


async def test_fill_alert_and_60s_cooldown() -> None:
    env = make_env()
    env.add("1", 0.50)
    await env.run_for(1)
    o = env.order_for("1", Side.YES)
    alerts = env.bus.subscribe(AlertEvent)
    fill = Fill(fill_id="f1", order_id=o.record.order_id, exchange_id="1", market_id="m1",
                side=Side.YES, price=0.40, quantity=o.intent.quantity,
                executed_at=env.clock.now())
    await env.bus.publish(FillEvent(fill=fill))
    await env.bus.publish(FillEvent(fill=fill))  # duplicate (REST + realtime): ignored
    await env.run_for(1)
    ev = alerts.get_nowait()
    while ev is not None and "filled" not in ev.title:  # type: ignore[attr-defined]
        ev = alerts.get_nowait()
    assert isinstance(ev, AlertEvent) and ev.level is AlertLevel.INFO
    assert ev.title == (f"Catcher filled: Race 1 YES {o.intent.quantity} @ 0.400, "
                        "fair 0.500, edge +0.100")
    assert o.closed and o.filled_qty == o.intent.quantity
    n = len(env.gw.intents)
    await env.run_for(55)
    assert len(env.gw.intents) == n  # cooldown: YES slot not re-placed
    await env.run_for(10)
    yes_new = [i for i in env.gw.intents[n:] if i.side is Side.YES]
    assert len(yes_new) == 1


async def test_markout_guard_stops_and_cancels() -> None:
    env = make_env(_base_cfg(min_write_spacing_s=0.0, writes_per_min=1000))
    for i in range(6):
        env.add(ex_id(i), 0.50)
    await env.run_for(1)
    alerts = env.bus.subscribe(AlertEvent)
    for i in range(5):
        o = env.order_for(ex_id(i), Side.YES)
        await env.bus.publish(FillEvent(fill=Fill(
            fill_id=f"f{i}", order_id=o.record.order_id, exchange_id=ex_id(i),
            market_id=f"m{ex_id(i)}", side=Side.YES, price=0.40, quantity=10,
            executed_at=env.clock.now())))
    await env.run_for(1)
    for i in range(6):  # fair value falls 0.05 on every filled exchange
        env.fv.set(ex_id(i), 0.45)
    await env.run_for(300)
    assert env.cat.stopped and "markout" in env.cat.stop_reason
    seen = []
    while (ev := alerts.get_nowait()) is not None:
        seen.append(ev)
    assert any(isinstance(e, AlertEvent) and e.level is AlertLevel.CRITICAL for e in seen)
    await env.cat.wind_down()
    assert env.cat.live_orders() == [] or all(o.cancel_sent for o in env.cat.live_orders())
    assert env.gw.cancel_all_calls == 0


@pytest.mark.parametrize("event", [
    KillEvent(active=True, reason="test", actor="manual:cli"),
    PauseEvent(active=True, scope="all", reason="hourly loss"),
    PauseEvent(active=True, scope="catcher", reason="manual"),
])
async def test_kill_and_pause_stop_and_cancel(event: Any) -> None:
    env = make_env(_base_cfg(min_write_spacing_s=0.1))
    for i in range(3):
        env.add(ex_id(i), 0.5)
    await env.run_for(1)
    n = len(env.gw.intents)
    await env.bus.publish(event)
    await env.cat.step()
    assert env.cat.stopped
    await env.cat.wind_down()
    assert len(env.gw.cancels) == n == 6
    assert env.gw.cancel_all_calls == 0
    await env.run_for(30)
    assert len(env.gw.intents) == n


async def test_pause_of_other_scope_does_not_stop() -> None:
    env = make_env()
    env.add("1", 0.5)
    await env.bus.publish(PauseEvent(active=True, scope="sniper", reason="x"))
    await env.run_for(1)
    assert not env.cat.stopped and len(env.gw.intents) == 2


async def test_risk_rejection_not_retried_with_changed_params() -> None:
    env = make_env()
    env.add("1", 0.5)
    env.gw.responder = reject(RejectReason.MAX_CAPITAL_AT_RISK)
    await env.run_for(1)
    first = list(env.gw.intents)
    assert len(first) == 2
    env.gw.responder = accept
    await env.run_for(590)
    assert len(env.gw.intents) == 2  # not re-sent during the cooldown
    await env.run_for(15)
    again = env.gw.intents[2:]
    assert [(i.side, i.price, i.quantity) for i in again] == [
        (i.side, i.price, i.quantity) for i in first]  # same parameters, not shrunk


async def test_halt_rejection_stops() -> None:
    env = make_env()
    env.add("1", 0.5)
    env.gw.responder = reject(RejectReason.KILL_SWITCH)
    await env.run_for(1)
    assert env.cat.stopped


async def test_sig_rejection_cools_slot_and_alerts_once() -> None:
    env = make_env()
    env.add("1", 0.5)
    env.add("2", 0.5)

    def sig_reject(intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        dec, rec = accept(intent)
        assert rec is not None
        return dec, rec.model_copy(update={"status": OrderStatus.REJECTED, "order_id": None,
                                           "http_status": 400, "error_code": "BAD"})
    env.gw.responder = sig_reject
    await env.run_for(30)
    assert len(env.gw.intents) == 4
    warns = [a for a in env.cat.alerts if a.level is AlertLevel.WARN]
    assert len(warns) == 1


# --------------------------------------------------------------------------------------
# End to end against the mock SIG server
# --------------------------------------------------------------------------------------


async def test_e2e_mock_catcher(tmp_path: Path) -> None:
    from sigcup.app import App, AppOptions, mock_settings
    from sigcup.mock.engine import ParsedOrder
    from sigcup.mock.scenario import build_scenario, mock_state_for
    from sigcup.mock.server import ME, create_app

    sc = build_scenario(open_in_s=-60.0, plan=((0.50, 0.50), (0.30, 0.30), (0.70, 0.70)))
    state = mock_state_for(sc)
    for leg in sc.legs:  # SIG-like MM: one level, 1000 shares, fair +- 0.04
        state.engine.requote(leg.exchange_id, leg.ext_fv, spread=0.08, levels=1, depth=1000)
    settings = mock_settings("http://mock/api/v1",
                             state_file=str(tmp_path / "kill_switch.json"))
    ccfg = _base_cfg(min_write_spacing_s=0.05, tick_s=0.05, full_check_s=0.2)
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
        assert app.mode_label() == "live:catcher"
        cat = app.catcher
        assert cat is not None
        await wait_for(lambda: len(mine()) == 6)
        by = {(o.exchange_id, o.side): o for o in mine()}
        a = sc.legs[0]  # fair 0.50: YES bid 0.40, NO bid 0.40 (= sell YES 0.60)
        assert by[(a.exchange_id, "yes")].price == pytest.approx(0.40)
        assert by[(a.exchange_id, "no")].price == pytest.approx(0.40)
        mm_bid, mm_ask = state.engine.top(a.exchange_id)
        assert mm_bid == pytest.approx(0.46) and mm_ask == pytest.approx(0.54)

        # A careless 1,500-share market sell walks through the MM's 1,000 @ 0.46 and
        # fills our resting YES bid at 0.40 (fair 0.50).
        state.engine.place("counterparty-0001", ParsedOrder(
            a.exchange_id, "yes", "sell", 1500, None, None), enforce_open=False)
        await wait_for(lambda: any(f.exchange_id == a.exchange_id and f.side is Side.YES
                                   for f in (t.fill for t in cat.markouts.fills)))
        texts: list[str] = []
        while (ev := alerts.get_nowait()) is not None:
            if isinstance(ev, AlertEvent):
                texts.append(ev.title)
        assert any(t.startswith(f"Catcher filled: {a.title} YES ") and "@ 0.400" in t
                   and "edge +0.100" in t for t in texts), texts
        assert state.engine.net_quantity(ME, a.exchange_id) > 0

        # FV move on another exchange: cancel that exchange's orders (cancel_order, not
        # cancel-all) and re-place at the new price.
        b = sc.legs[1]  # fair 0.30 -> 0.35
        old_b = {o.order_id for o in mine() if o.exchange_id == b.exchange_id}
        others = {o.order_id for o in mine() if o.exchange_id != b.exchange_id}
        assert len(old_b) == 2
        gw = app.gateways[KeyName.PROBES]
        calls = {"cancel_all": 0}
        real_cancel_all = gw.cancel_all

        async def spy_cancel_all(**kw: Any) -> int:
            calls["cancel_all"] += 1
            return await real_cancel_all(**kw)
        gw.cancel_all = spy_cancel_all  # type: ignore[method-assign]
        import dataclasses
        sc.legs[1] = dataclasses.replace(b, ext_fv=0.35)
        await wait_for(lambda: not (old_b & {o.order_id for o in mine()}))
        await wait_for(lambda: len([o for o in mine() if o.exchange_id == b.exchange_id]) == 2)
        new_b = {o.side: o.price for o in mine() if o.exchange_id == b.exchange_id}
        assert new_b["yes"] == pytest.approx(0.25)  # round_down(0.35 - 0.10)
        assert new_b["no"] == pytest.approx(0.55)  # round_down(0.65 - 0.10)
        assert others <= {o.order_id for o in mine()} | {
            str(o.record.order_id) for o in cat.orders if o.closed}
        assert calls["cancel_all"] == 0
        assert cat.cancel_all_calls == 0
    finally:
        await sc.stop_quotes()
        await app.shutdown()


# --------------------------------------------------------------------------------------
# Ladder (Nate ~14:00 ET): several levels per side
# --------------------------------------------------------------------------------------

LADDER = ((0.10, 0.25), (0.14, 0.35), (0.20, 0.40))


def _ladder_cfg(**kw: object) -> CatcherConfig:
    base: dict[str, object] = dict(levels=LADDER)
    base.update(kw)
    return _base_cfg(**base)


def _by_level(legs: Sequence[Leg]) -> dict[tuple[Side, int], Leg]:
    return {(lg.side, lg.level): lg for lg in legs}


def test_default_levels_and_edge_floor() -> None:
    from sigcup.bots.catcher import DEFAULT_LEVELS, FLOOR_010_LEVELS

    cfg = CatcherConfig()
    assert cfg.ladder() == DEFAULT_LEVELS == ((0.06, 0.20), (0.10, 0.35), (0.16, 0.45))
    assert cfg.edge_floor == 0.06
    assert sum(w for _, w in cfg.ladder()) == pytest.approx(1.0)
    assert sum(w for _, w in FLOOR_010_LEVELS) == pytest.approx(1.0)
    # Floor pinned at 0.10 (risk floor not lowered): L1 (0.06) is skipped, never sent.
    env = make_env(_base_cfg(levels=DEFAULT_LEVELS, edge_floor=0.10))
    env.add("1", 0.5)
    legs, skips = env.cat.planner.legs_for("1", env.clock.now())
    assert sorted({lg.level for lg in legs}) == [1, 2]
    assert {(s.level, s.reason) for s in skips} == {(0, "offset_below_floor")}
    # Floor pinned at 0.06: L1 rests 0.06 through fair, behind the MM's 0.46 bid.
    env = make_env(_base_cfg(levels=DEFAULT_LEVELS, edge_floor=0.06))
    env.add("1", 0.5)
    legs, _ = env.cat.planner.legs_for("1", env.clock.now())
    assert {(lg.side, lg.level, lg.price) for lg in legs} == {
        (sd, k, p) for sd in (Side.YES, Side.NO)
        for k, p in ((0, 0.44), (1, 0.40), (2, 0.34))}


@pytest.mark.parametrize("levels", [
    ((0.10, 0.5), (0.10, 0.5)),  # not increasing
    ((0.14, 0.5), (0.10, 0.5)),
    ((0.10, 0.6), (0.14, 0.6)),  # weights sum > 1
    ((0.10, 0.0), (0.14, 0.5)),
    ((0.0, 1.0),),
])
def test_bad_ladders_rejected(levels: Any) -> None:
    with pytest.raises(ValueError):
        CatcherConfig(levels=levels)


def test_ladder_pricing_and_rounding() -> None:
    env = make_env(_ladder_cfg())
    env.add("1", 0.537)  # MM 0.497 / 0.577
    legs, skips = env.cat.planner.legs_for("1", env.clock.now())
    assert skips == []
    got = {k: (lg.price, lg.offset) for k, lg in _by_level(legs).items()}
    assert got == {
        (Side.YES, 0): (0.435, 0.10), (Side.YES, 1): (0.395, 0.14),
        (Side.YES, 2): (0.335, 0.20),  # 0.437 / 0.397 / 0.337 rounded down
        (Side.NO, 0): (0.36, 0.10), (Side.NO, 1): (0.32, 0.14),
        (Side.NO, 2): (0.26, 0.20),  # 0.363 / 0.323 / 0.263
    }
    for lg in legs:
        assert lg.edge >= lg.offset - 1e-9


def test_ladder_behind_mm_per_level_never_crosses() -> None:
    env = make_env(_ladder_cfg())
    env.maps.add("1")
    env.fv.set("1", 0.50)
    env.books.set("1", [(0.40, 1000)], [(0.65, 1000)])  # wide YES bid 0.40; NO bid 0.35
    legs, skips = env.cat.planner.legs_for("1", env.clock.now())
    got = {k: lg.price for k, lg in _by_level(legs).items()}
    # YES: L1 0.40 ties the MM -> skipped (not stepped behind: L2 already sits there).
    # NO: L1 0.40 and L2 0.36 are above the MM's 0.35 -> skipped; L3 0.30 rests.
    assert got == {(Side.YES, 1): 0.36, (Side.YES, 2): 0.30, (Side.NO, 2): 0.30}
    assert {(s.side, s.level, s.reason) for s in skips} == {
        (Side.YES, 0, "at_or_above_best_bid"), (Side.NO, 0, "at_or_above_best_bid"),
        (Side.NO, 1, "at_or_above_best_bid")}
    for lg in legs:
        assert lg.price < lg.best_bid - 1e-9
    # Pure function: ladder mode skips, legacy mode steps one tick behind.
    assert catcher_price(0.50, 0.40, 0.10, step_behind=False) == (None, "at_or_above_best_bid")
    assert catcher_price(0.50, 0.40, 0.10) == (0.395, "ok")


def test_ladder_weights_and_sizing() -> None:
    # Production sizing (per order 2,000, exchange cap 5,000), floor pinned at 0.06.
    cfg = CatcherConfig(edge_floor=0.06)
    assert cfg.side_budget == pytest.approx(2_500)  # min(2,000 x 3, 5,000 / 2)
    assert [cfg.level_notional(k) for k in range(3)] == pytest.approx([500, 875, 1_125])
    env = make_env(cfg)
    env.add("1", 0.50)
    legs, _ = env.cat.planner.legs_for("1", env.clock.now())
    got = {k: (lg.price, lg.qty) for k, lg in _by_level(legs).items()}
    assert got[(Side.YES, 0)] == (0.44, 1136)  # 500 / 0.44
    assert got[(Side.YES, 1)] == (0.40, 2187)  # 875 / 0.40
    assert got[(Side.YES, 2)] == (0.34, 3308)  # 1,125 / 0.34
    assert sum(lg.cost for lg in legs) <= cfg.exchange_cap + 1e-6  # type: ignore[operator]
    # No exchange cap: side budget = per_order x levels.
    assert CatcherConfig(exchange_cap=None).side_budget == pytest.approx(6_000)
    # max_shares caps; confidence scales (policy section 2).
    env = make_env(_ladder_cfg(max_shares=300))
    env.add("1", 0.50, conf=0.75)
    legs, _ = env.cat.planner.legs_for("1", env.clock.now())
    q = {k: lg.qty for k, lg in _by_level(legs).items()}
    # _base_cfg: side budget min(150 x 3, 1,500 / 2) = 450; x conf factor 0.5.
    assert q[(Side.YES, 0)] == 140  # 112.5 * 0.5 / 0.40
    assert q[(Side.YES, 2)] == 300  # 90 / 0.30 = 300 (= max_shares)
    # Levels below 0.005 are skipped: fair 0.12 -> YES L2 = -0.02, L3 = -0.08.
    env = make_env(_ladder_cfg())
    env.add("1", 0.12)
    legs, skips = env.cat.planner.legs_for("1", env.clock.now())
    assert {lg.level for lg in legs if lg.side is Side.YES} == {0}
    assert {(s.side, s.level, s.reason) for s in skips} == {
        (Side.YES, 1, "price_below_min"), (Side.YES, 2, "price_below_min")}


def test_single_level_backward_compatible() -> None:
    legacy = _base_cfg(levels=None)
    one = _base_cfg(levels=((0.10, 1.0),))
    assert legacy.ladder() == one.ladder() == ((0.10, 1.0),)
    # Single level: side budget is exactly per_order_notional, even with a small cap.
    assert _base_cfg(exchange_cap=200.0).side_budget == 150.0
    out = []
    for cfg in (legacy, one):
        env = make_env(cfg)
        env.add("1", 0.537)
        env.maps.add("2")
        env.fv.set("2", 0.50)
        env.books.set("2", [(0.40, 1000)], [(0.60, 1000)])  # legacy: step behind MM
        legs = env.cat.planner.legs_for("1", env.clock.now())[0] + \
            env.cat.planner.legs_for("2", env.clock.now())[0]
        out.append([(lg.exchange_id, lg.side, lg.price, lg.qty, lg.level) for lg in legs])
    assert out[0] == out[1]
    assert ("2", Side.YES, 0.395, 379, 0) in out[0]  # one tick behind, 150 / 0.395


async def test_ladder_orders_have_own_slots_and_min_edge() -> None:
    env = make_env(_ladder_cfg())
    env.add("1", 0.50)
    await env.run_for(1)
    intents = env.gw.intents
    assert len(intents) == 6 and len(env.gw.batches) == 1
    assert {(i.side, i.price, i.min_edge) for i in intents} == {
        (s, p, e) for s in (Side.YES, Side.NO)
        for p, e in ((0.40, 0.10), (0.36, 0.14), (0.30, 0.20))}
    assert set(env.cat.current) == {("1", s, k) for s in (Side.YES, Side.NO)
                                    for k in range(3)}
    assert all(i.reason.startswith("catcher L") for i in intents)
    # No re-placement while live; rolling re-placement of every level after expiry.
    await env.run_for(212)
    assert len(env.gw.intents) == 6
    await env.run_for(3)
    assert len(env.gw.intents) == 12


async def test_ladder_fill_cooldown_is_per_level() -> None:
    env = make_env(_ladder_cfg())
    env.add("1", 0.50)
    await env.run_for(1)
    l2 = env.order_for("1", Side.YES, 1)
    await env.bus.publish(FillEvent(fill=Fill(
        fill_id="f1", order_id=l2.record.order_id, exchange_id="1", market_id="m1",
        side=Side.YES, price=0.36, quantity=l2.intent.quantity,
        executed_at=env.clock.now())))
    await env.run_for(1)
    assert l2.closed
    assert env.cat.cooldown[("1", Side.YES, 1)][1] == "fill"
    assert ("1", Side.YES, 0) not in env.cat.cooldown
    assert ("1", Side.YES, 2) not in env.cat.cooldown
    assert any("edge +0.140" in a.title for a in env.cat.alerts)
    n = len(env.gw.intents)
    await env.run_for(55)
    assert len(env.gw.intents) == n  # L2 in cooldown, L1/L3 still live
    await env.run_for(10)
    new = env.gw.intents[n:]
    assert [(i.side, i.price) for i in new] == [(Side.YES, 0.36)]  # only L2 YES re-placed


async def test_ladder_fv_move_cancels_every_level() -> None:
    env = make_env(_ladder_cfg())
    env.add("1", 0.50)
    env.add("2", 0.50)
    await env.run_for(1)
    ex1 = {o.record.order_id for o in env.cat.orders
           if o.record is not None and o.intent.exchange_id == "1"}
    assert len(ex1) == 6
    env.fv.set("1", 0.47)
    fv1 = env.fv.get("1")
    assert fv1 is not None
    await env.bus.publish(FairValueEvent(fair_value=fv1))
    await env.run_for(20)
    assert {oid for _, oid in env.gw.cancels} == ex1  # one cancel per order, none on ex 2
    assert env.gw.cancel_all_calls == 0
    # Adverse (YES, edge shrank to 0.07 / 0.11 / 0.17) before favourable (NO).
    first3 = [oid for _, oid in env.gw.cancels[:3]]
    yes = {o.record.order_id for o in env.cat.orders[:12] if o.record is not None
           and o.intent.exchange_id == "1" and o.intent.side is Side.YES}
    assert set(first3) == yes
    await env.run_for(10)  # 6 cancels x 2.6 s spacing, then one re-placement batch
    new = {(i.side, i.price) for i in env.gw.intents[12:] if i.exchange_id == "1"}
    assert new == {(Side.YES, 0.37), (Side.YES, 0.33), (Side.YES, 0.27),
                   (Side.NO, 0.43), (Side.NO, 0.39), (Side.NO, 0.33)}


async def test_ladder_rejection_cooldown_per_level() -> None:
    env = make_env(_ladder_cfg())
    env.add("1", 0.50)

    def d_delta_on_l1(intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        if intent.min_edge == 0.10:
            return reject(RejectReason.MAX_D_DELTA)(intent)
        return accept(intent)
    env.gw.responder = d_delta_on_l1
    await env.run_for(1)
    assert len(env.gw.intents) == 6
    assert {k for k, (_, why) in env.cat.cooldown.items()} == {
        ("1", Side.YES, 0), ("1", Side.NO, 0)}
    assert all("max_d_delta" in why.lower() for _, why in env.cat.cooldown.values())
    env.gw.responder = accept
    await env.run_for(200)  # L2/L3 live, L1 cooling (600 s): nothing new
    assert len(env.gw.intents) == 6


async def test_ladder_write_pacing_full_scale_within_ttl() -> None:
    """234 exchanges x 2 sides x 3 levels with an unlimited budget: every order is placed
    in batches <= 50, <= 20 writes per 60 s, and the whole cycle finishes well before the
    first orders expire (210 s)."""
    cfg = CatcherConfig(resting_budget=1e9, strategy_budget=None, edge_floor=0.06)
    env = make_env(cfg)
    for i in range(234):
        env.add(ex_id(i), 0.30 + (i % 41) * 0.01)  # every level prices >= 0.005
    await env.run_for(150)
    sizes = [len(b) for _, b in env.gw.batches]
    times = [t for t, _ in env.gw.batches]
    assert sum(sizes) == 234 * 2 * 3 == 1404
    assert max(sizes) <= 50 and len(sizes) == 29  # ceil(1404 / 50)
    for t in times:
        assert sum(1 for u in times if t <= u < t + timedelta(seconds=60)) <= 20
    gaps = [(b - a).total_seconds() for a, b in itertools.pairwise(times)]
    assert min(gaps) >= cfg.min_write_spacing_s - 1e-9
    cycle = (times[-1] - times[0]).total_seconds()
    assert cycle < 90 < cfg.order_ttl_s  # ~84 s: 20 writes in the first minute, 9 after


async def test_ladder_production_budget_cycle() -> None:
    """Production defaults (90k resting): cheapest-first across levels, budget respected,
    a handful of writes per cycle."""
    env = make_env(CatcherConfig(edge_floor=0.06))
    for i in range(234):
        env.add(ex_id(i), 0.20 + (i % 61) * 0.01)
    await env.run_for(30)
    intents = env.gw.intents
    total = sum(i.max_cost for i in intents)
    assert 85_000 < total <= 90_000 + 1e-6
    assert len(env.gw.batches) <= 4
    per_ex: dict[str, float] = {}
    for it in intents:
        per_ex[it.exchange_id] = per_ex.get(it.exchange_id, 0.0) + it.max_cost
    assert max(per_ex.values()) <= 5_000 + 1e-6
    # Cheapest first: a cheaper leg is left out only if it no longer fit the budget.
    left = 90_000 - total
    funded_max = max(it.price for it in intents)
    assert all(lg.cost > left for lg in env.cat.last_unfunded if lg.price < funded_max)


def test_ladder_autoscaler_set_config() -> None:
    from sigcup.risk.autoscale import scale_catcher_config, scale_risk_config
    from sigcup.risk.limits import RiskConfig

    env = make_env(CatcherConfig(edge_floor=0.06))
    env.add("1", 0.50)
    base = env.cat.cfg
    before = _by_level(env.cat.planner.legs_for("1", env.clock.now())[0])
    limits = scale_risk_config(RiskConfig(), 1.25).limits
    env.cat.set_config(scale_catcher_config(base, 1.25, limits))
    cfg = env.cat.cfg
    assert cfg.ladder() == base.ladder()  # offsets / weights never scaled
    assert cfg.side_budget == pytest.approx(base.side_budget * 1.25)  # 3,125
    after = _by_level(env.cat.planner.legs_for("1", env.clock.now())[0])
    for k, lg in before.items():
        assert after[k].price == lg.price
        assert after[k].qty == pytest.approx(lg.qty * 1.25, abs=1)
        assert after[k].cost <= limits.max_order_cost


async def test_e2e_mock_big_sell_walks_mm_then_l1_then_l2(tmp_path: Path) -> None:
    from sigcup.app import App, AppOptions, mock_settings
    from sigcup.mock.engine import ParsedOrder
    from sigcup.mock.scenario import build_scenario, mock_state_for
    from sigcup.mock.server import ME, create_app

    sc = build_scenario(open_in_s=-60.0, plan=((0.50, 0.50), (0.30, 0.30), (0.70, 0.70)))
    state = mock_state_for(sc)
    for leg in sc.legs:
        state.engine.requote(leg.exchange_id, leg.ext_fv, spread=0.08, levels=1, depth=1000)
    settings = mock_settings("http://mock/api/v1",
                             state_file=str(tmp_path / "kill_switch.json"))
    ccfg = _ladder_cfg(min_write_spacing_s=0.05, tick_s=0.05, full_check_s=0.2)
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

    def mine() -> list[Any]:
        return list(state.engine.open_orders(ME))

    try:
        await app.start()
        cat = app.catcher
        assert cat is not None
        await wait_for(lambda: len(mine()) == 18)  # 3 exchanges x 2 sides x 3 levels
        a = sc.legs[0]
        yes = sorted(((o.price, o.quantity) for o in mine()
                      if o.exchange_id == a.exchange_id and o.side == "yes"), reverse=True)
        assert [p for p, _ in yes] == pytest.approx([0.40, 0.36, 0.30])
        l1_qty = cat.current[(a.exchange_id, Side.YES, 0)].intent.quantity
        assert l1_qty == 281  # 0.25 x min(150 x 3, 5,000 / 2) / 0.40
        # 1,000 (MM @ 0.46) + all of L1 @ 0.40 + 200 of L2 @ 0.36.
        state.engine.place("counterparty-0001", ParsedOrder(
            a.exchange_id, "yes", "sell", 1000 + l1_qty + 200, None, None),
            enforce_open=False)

        def fills() -> list[Fill]:
            return [t.fill for t in cat.markouts.fills
                    if t.fill.exchange_id == a.exchange_id and t.fill.side is Side.YES]
        await wait_for(lambda: sum(f.quantity for f in fills()) >= l1_qty + 200)
        by_price: dict[float, float] = {}
        for f in fills():
            by_price[round(f.price, 3)] = by_price.get(round(f.price, 3), 0) + f.quantity
        assert by_price == {0.40: l1_qty, 0.36: 200}
        titles = [x.title for x in cat.alerts]
        assert any("@ 0.400" in t and "edge +0.100" in t for t in titles), titles
        assert any("@ 0.360" in t and "edge +0.140" in t for t in titles), titles
        # L1 fully filled -> its slot cools; L3 untouched and still resting.
        assert cat.cooldown[(a.exchange_id, Side.YES, 0)][1] == "fill"
        assert any(o.exchange_id == a.exchange_id and o.side == "yes"
                   and o.price == pytest.approx(0.30) for o in mine())
        assert state.engine.net_quantity(ME, a.exchange_id) == pytest.approx(l1_qty + 200)
    finally:
        await sc.stop_quotes()
        await app.shutdown()


# --------------------------------------------------------------------------------------
# D-delta budget (plan within ``d_delta_share`` of the account |D-delta| limit)
# --------------------------------------------------------------------------------------


@dataclass
class DView:
    capital_at_risk: float = 0.0
    bucket_spend: dict[str, float] = field(default_factory=dict)
    bucket_exchange_spend: dict[tuple[str, str], float] = field(default_factory=dict)
    d_pro_d: float = 0.0
    d_pro_r: float = 0.0
    unknown_party_cost: float = 0.0


def test_d_sign_per_policy() -> None:
    assert d_sign_for(Party.DEM, Side.YES) == 1
    assert d_sign_for(Party.DEM, Side.NO) == -1
    assert d_sign_for(Party.REP, Side.YES) == -1
    assert d_sign_for(Party.REP, Side.NO) == 1
    assert d_sign_for(None, Side.YES) is None


def test_legs_carry_d_sign() -> None:
    env = make_env(_ladder_cfg())
    env.add("1", 0.5, party=Party.DEM)
    env.add("2", 0.5, party=Party.REP)
    legs = env.cat.planner.legs_for("1", env.clock.now())[0] + \
        env.cat.planner.legs_for("2", env.clock.now())[0]
    for lg in legs:
        pro_d = (lg.exchange_id == "1") == (lg.side is Side.YES)
        assert lg.d_sign == (1 if pro_d else -1)
        assert lg.d_delta == pytest.approx(lg.d_sign * lg.price * lg.qty)


def test_allocate_respects_d_room_per_direction() -> None:
    def leg(ex: str, price: float, qty: int, sign: int, level: int = 0) -> Leg:
        return Leg(ex, f"m{ex}", ex, Side.YES, price, qty, 0.9, 1.0, price + 0.05,
                   level, 0.10, sign)
    legs = [leg("1", 0.10, 1000, 1), leg("2", 0.20, 1000, 1), leg("3", 0.30, 100, 1),
            leg("4", 0.10, 1000, -1), leg("5", 0.50, 1000, -1)]
    funded, unfunded = CatcherPlanner.allocate(
        legs, Budget(resting=1e9, strategy=1e9, capital=1e9, d_room={1: 250.0, -1: 1e9}))
    # Pro-D room 250: 0.10 x 1000 = 100 fits, 0.20 x 1000 = 200 does not, 30 fits.
    assert sorted(lg.exchange_id for lg in funded) == ["1", "3", "4", "5"]
    assert [lg.exchange_id for lg in unfunded] == ["2"]
    # Zero room in a direction: nothing in that direction; unsigned legs unconstrained.
    funded, _ = CatcherPlanner.allocate(
        [*legs, leg("6", 0.4, 10, 0)],
        Budget(resting=1e9, strategy=1e9, capital=1e9, d_room={1: 0.0, -1: 0.0}))
    assert [lg.exchange_id for lg in funded] == ["6"]


def test_d_room_from_view_and_live_limit() -> None:
    limit = {"v": 25_000.0}
    view = DView(d_pro_d=20_000.0, d_pro_r=-3_000.0, unknown_party_cost=500.0)
    clock = FakeClock(T0)
    cat = Catcher(gateway=FakeGateway(clock), fair_values=FakeFV(clock),
                  mappings=FakeMappings(), books=FakeBooks(), clock=clock,
                  config=_ladder_cfg(d_delta_share=0.95), exposure_view=lambda: view,
                  d_limit=lambda: limit["v"])
    room = cat.budget(clock.now()).d_room
    assert room == {1: pytest.approx(3_250), -1: pytest.approx(20_250)}  # 23,750 - 500 - |.|
    limit["v"] = 30_000.0  # a risk-config change flows through on the next plan
    assert cat.budget(clock.now()).d_room[1] == pytest.approx(28_500 - 500 - 20_000)
    view.d_pro_d = 30_000.0  # already over: no room, never negative
    assert cat.budget(clock.now()).d_room[1] == 0.0
    # No callable: config fallback. No view / view without D fields: unconstrained.
    cat2 = Catcher(gateway=FakeGateway(clock), fair_values=FakeFV(clock),
                   mappings=FakeMappings(), books=FakeBooks(), clock=clock,
                   config=_ladder_cfg(d_delta_limit=10_000.0, d_delta_share=0.95),
                   exposure_view=lambda: view)
    view.d_pro_d = 0.0
    assert cat2.budget(clock.now()).d_room[1] == pytest.approx(9_500 - 500)
    assert make_env(_ladder_cfg()).cat.budget(T0).d_room == {}


async def test_d_delta_room_planned_not_rejected() -> None:
    """Pro-D side nearly full: the catcher only sends what fits (and pro-R legs), so the
    risk manager never has to reject with MAX_D_DELTA."""
    holder: dict[str, Any] = {}

    def view() -> DView:  # like the ExposureBook: our open orders count in the worst cases
        cat = holder["cat"]
        live = cat.live_orders()
        return DView(d_pro_d=23_000.0 + sum(o.leg.d_delta for o in live if o.leg.d_sign > 0),
                     d_pro_r=sum(o.leg.d_delta for o in live if o.leg.d_sign < 0))

    limit = 25_000.0

    def risk(intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        v = view()
        sign = 1 if intent.side is Side.YES else -1  # all exchanges are DEM
        after = (v.d_pro_d + intent.max_cost) if sign > 0 else (abs(v.d_pro_r)
                                                               + intent.max_cost)
        if after > limit:
            return reject(RejectReason.MAX_D_DELTA)(intent)
        return accept(intent)

    env = make_env(_ladder_cfg(min_write_spacing_s=0.0, writes_per_min=1000,
                               d_delta_share=0.95),
                   exposure_view=view)
    holder["cat"] = env.cat
    env.gw.responder = risk
    for i in range(10):
        env.add(ex_id(i), 0.50, party=Party.DEM)
    await env.run_for(5)
    assert env.cat.rejections == {}
    yes_cost = sum(i.max_cost for i in env.gw.intents if i.side is Side.YES)
    assert 0 < yes_cost <= 25_000 * 0.95 - 23_000 + 1e-6  # 750 of pro-D room
    assert len([i for i in env.gw.intents if i.side is Side.NO]) == 30  # pro-R unaffected


# --------------------------------------------------------------------------------------
# D-delta share for the sniper (2026-10-01 PM: catcher plans within 70% of the limit)
# --------------------------------------------------------------------------------------


def test_d_delta_share_default_and_validation() -> None:
    assert CatcherConfig().d_delta_share == pytest.approx(0.70)
    assert CatcherConfig().skip_opposite_when_holding is True
    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            CatcherConfig(d_delta_share=bad)


def test_d_room_uses_share_of_live_limit() -> None:
    view = DView(d_pro_d=30_000.0, d_pro_r=-10_000.0, unknown_party_cost=1_000.0)
    clock = FakeClock(T0)
    cat = Catcher(gateway=FakeGateway(clock), fair_values=FakeFV(clock),
                  mappings=FakeMappings(), books=FakeBooks(), clock=clock,
                  config=_ladder_cfg(), exposure_view=lambda: view,
                  d_limit=lambda: 50_000.0)
    # 50,000 x 0.70 = 35,000 - 1,000 unknown - |.|
    assert cat.budget(clock.now()).d_room == {1: pytest.approx(4_000),
                                              -1: pytest.approx(24_000)}
    view.d_pro_d = 34_000.0  # at the share (incl. unknown): no pro-D room
    assert cat.budget(clock.now()).d_room[1] == 0.0
    view.d_pro_d = 45_000.0  # over the share (e.g. limit lowered): still 0, never < 0
    assert cat.budget(clock.now()).d_room[1] == 0.0


async def test_catcher_over_share_adds_nothing_that_way_and_cancels_nothing() -> None:
    """Existing catcher legs over the share (after a limit/positions change): no new
    legs in that direction, other direction unaffected, resting orders left to expire."""
    holder: dict[str, Any] = {}
    base = {"pro_d": 0.0}

    def view() -> DView:
        live = holder["cat"].live_orders()
        return DView(d_pro_d=base["pro_d"] + sum(o.leg.d_delta for o in live
                                                 if o.leg.d_sign > 0),
                     d_pro_r=sum(o.leg.d_delta for o in live if o.leg.d_sign < 0))

    limit = {"v": 50_000.0}
    clock = FakeClock(T0)
    fv, maps, books, gw = FakeFV(clock), FakeMappings(), FakeBooks(), FakeGateway(clock)
    cat = Catcher(gateway=gw, fair_values=fv, mappings=maps, books=books, clock=clock,
                  config=_ladder_cfg(min_write_spacing_s=0.0, writes_per_min=1000),
                  exposure_view=view, d_limit=lambda: limit["v"])
    holder["cat"] = cat
    env = Env(clock, fv, maps, books, gw, EventBus(), cat)
    for i in range(4):
        env.add(ex_id(i), 0.50, party=Party.DEM)
    await env.run_for(2)
    yes_before = [i for i in gw.intents if i.side is Side.YES]
    assert yes_before
    # Positions move pro-D: the account is now over the catcher's 70% share.
    base["pro_d"] = 36_000.0
    for i in range(4, 8):
        env.add(ex_id(i), 0.50, party=Party.DEM)
    n_before = len(gw.intents)
    await env.run_for(5)
    new = gw.intents[n_before:]
    assert new and all(i.side is Side.NO for i in new)  # pro-R legs only
    assert gw.cancels == [] and gw.cancel_all_calls == 0


def test_d_delta_share_flows_through_set_config_and_autoscaler() -> None:
    from sigcup.risk.autoscale import scale_catcher_config, scale_risk_config
    from sigcup.risk.limits import RiskConfig

    view = DView(d_pro_d=10_000.0)
    clock = FakeClock(T0)
    cat = Catcher(gateway=FakeGateway(clock), fair_values=FakeFV(clock),
                  mappings=FakeMappings(), books=FakeBooks(), clock=clock,
                  config=_ladder_cfg(), exposure_view=lambda: view,
                  d_limit=lambda: 50_000.0)
    assert cat.budget(clock.now()).d_room[1] == pytest.approx(25_000)
    cat.set_config(cat.cfg.model_copy(update={"d_delta_share": 0.5}))
    assert cat.budget(clock.now()).d_room[1] == pytest.approx(15_000)
    # The autoscaler never scales the share (it scales sizes only).
    limits = scale_risk_config(RiskConfig(), 1.25).limits
    cat.set_config(scale_catcher_config(cat.cfg, 1.25, limits))
    assert cat.cfg.d_delta_share == pytest.approx(0.5)
    assert cat.budget(clock.now()).d_room[1] == pytest.approx(15_000)


def _risk_env_with_catcher(tmp_path: Path, catcher_pro_d: float) -> Any:
    """Real risk stack, limit 50,000, with ``catcher_pro_d`` of resting catcher pro-D
    bids (YES on D / NO on R) spread over 25 exchanges."""
    from sigcup.core.models import Action
    from sigcup.risk.limits import RiskLimits
    from tests.risk.fakes import intent as risk_intent
    from tests.risk.fakes import make_env as make_risk_env

    lim = RiskLimits(max_order_cost=2_000, max_capital_at_risk=120_000,
                     max_abs_d_delta=50_000, sniper_budget=70_000, sniper_exchange_cap=5_000,
                     # pre-reform semantics: cost-based D-delta (d_pro_d == cost)
                     d_delta_mode="cost", car_mode="full", cash_floor=0.0,
                     # FakeMapping = one race for every exchange: race cap off here
                     max_race_cost=10_000_000, bankroll_race_frac=1_000.0)
    renv = make_risk_env(tmp_path, limits=lim)
    for i in range(25):
        renv.mapping.add(f"c{i}", Party.DEM if i % 2 == 0 else Party.REP)
        side = Side.YES if i % 2 == 0 else Side.NO
        it = risk_intent(f"c{i}", side=side, action=Action.BUY,
                         qty=round(catcher_pro_d / 25 / 0.40), price=0.40,
                         strategy="catcher", bot=KeyName.PROBES)
        renv.book.reserve(it, uuid.uuid4(), family="catcher", bucket="catcher",
                          risk_reducing=False, paper=False)
    for i in range(10):
        renv.mapping.add(f"s{i}", Party.DEM)
        renv.fv.set(f"s{i}", 0.60, confidence=0.9, age_s=0.5)
    assert renv.book.view().d_pro_d == pytest.approx(catcher_pro_d)
    return renv


def _sniper_trades_approved(renv: Any) -> int:
    """Sequential 2,000-SUSQie pro-D sniper buys (YES on D, 20 pts of edge) on fresh
    exchanges until the first rejection; returns how many were approved."""
    from tests.risk.fakes import intent as risk_intent

    n = 0
    for i in range(10):
        d = renv.manager.decide(risk_intent(f"s{i}", side=Side.YES, qty=5_000, price=0.40))
        if not d.approved:
            assert RejectReason.MAX_D_DELTA in d.reasons, d.detail
            break
        renv.clock.advance(3)  # write-token pacing is not the subject here
        n += 1
    return n


def test_sniper_approved_while_catcher_sits_at_its_share(tmp_path: Path) -> None:
    """Catcher resting pro-D legs fill exactly its 70% share of the 50,000 limit -> the
    catcher plans no more pro-D legs, and the sniper still gets 7 x 2,000 of pro-D
    trades through the risk manager (at the old 95% share: only 1)."""
    renv = _risk_env_with_catcher(tmp_path / "a", 35_000.0)
    clock = renv.clock
    books = FakeBooks()
    books.mm("s9", 0.50)
    renv.fv.set("s9", 0.50, confidence=1.0, age_s=0.0)
    cat = Catcher(gateway=FakeGateway(clock), fair_values=renv.fv, mappings=renv.mapping,
                  books=books, clock=clock,
                  config=_ladder_cfg(capital_limit=120_000.0, exchange_cap=5_000.0,
                                     strategy_budget=90_000.0, resting_budget=90_000.0),
                  exposure_view=renv.book.view, d_limit=lambda: 50_000.0)
    assert cat.budget(clock.now()).d_room[1] == pytest.approx(0.0)
    planned = cat.plan()
    assert planned and all(lg.side is Side.NO for lg in planned)  # NO on D = pro-R
    assert any(lg.side is Side.YES for lg in cat.last_unfunded)  # pro-D legs unfunded
    renv.fv.set("s9", 0.60, confidence=0.9, age_s=0.5)

    assert _sniper_trades_approved(renv) == 7  # 35,000 + 7 x 2,000 = 49,000 <= 50,000
    old = _risk_env_with_catcher(tmp_path / "b", 47_500.0)  # the old 95% share
    assert _sniper_trades_approved(old) == 1


# --------------------------------------------------------------------------------------
# Holding guard: no bid opposite to a position we hold
# --------------------------------------------------------------------------------------


def _held_env(held: dict[str, float], **cfg: object) -> Env:
    env = make_env(_ladder_cfg(**cfg))
    env.cat._positions = lambda: held
    return env


@pytest.mark.parametrize(("qty", "skipped"), [(500.0, Side.NO), (-500.0, Side.YES)])
def test_skip_opposite_side_when_holding(qty: float, skipped: Side) -> None:
    env = _held_env({"1": qty})
    env.add("1", 0.50)
    env.add("2", 0.50)
    legs = env.cat.plan()
    on1 = {lg.side for lg in legs if lg.exchange_id == "1"}
    on2 = {lg.side for lg in legs if lg.exchange_id == "2"}
    assert skipped not in on1 and on1  # the held side's bids are still placed
    assert on2 == {Side.YES, Side.NO}  # no holding: both sides
    assert any(s.exchange_id == "1" and s.side is skipped and s.reason == "opposite_of_holding"
               for s in env.cat.last_skips)


def test_skip_opposite_flag_off_and_failing_source() -> None:
    env = _held_env({"1": 500.0}, skip_opposite_when_holding=False)
    env.add("1", 0.50)
    assert {lg.side for lg in env.cat.plan()} == {Side.YES, Side.NO}

    env2 = make_env(_ladder_cfg())

    def boom() -> dict[str, float]:
        raise RuntimeError("x")

    env2.cat._positions = boom
    env2.add("1", 0.50)
    assert {lg.side for lg in env2.cat.plan()} == {Side.YES, Side.NO}  # never crashes
