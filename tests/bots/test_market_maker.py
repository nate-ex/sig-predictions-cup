"""Market maker: FakeClock + fake gateways/providers (no network), plus a check that its
intents pass the REAL risk manager."""

from __future__ import annotations

import asyncio
import itertools
import random
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.bots.market_maker import (
    STRATEGY,
    Inventory,
    MarketMaker,
    MMConfig,
    build_market_maker,
    half_widths,
    price_side,
    read_limits,
    required_edge,
    resting_from_exposure,
    size_for,
    tilt_amount,
)
from sigcup.core.bus import EventBus
from sigcup.core.clock import FakeClock
from sigcup.core.models import (
    AlertLevel,
    BookLevel,
    ExecMode,
    FairValue,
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
    is_on_tick,
)
from sigcup.risk.limits import DEFAULT_STRATEGIES, RiskConfig, StrategyConfig

T0 = datetime(2026, 10, 1, 20, 0, 0, tzinfo=UTC)


# --------------------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------------------


class FakeFV:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.vals: dict[str, tuple[float, float, float]] = {}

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

    def set(self, ex: str, bids: list[tuple[float, float]],
            asks: list[tuple[float, float]]) -> None:
        self.books[ex] = OrderBook(
            exchange_id=ex, market_id=f"m{ex}",
            bids=[BookLevel(price=p, quantity=q) for p, q in bids],
            asks=[BookLevel(price=p, quantity=q) for p, q in asks])

    def get(self, exchange_id: str) -> OrderBook | None:
        return self.books.get(exchange_id)


Responder = Callable[[OrderIntent], tuple[RiskDecision, OrderRecord | None]]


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
    def __init__(self, clock: FakeClock, bot: KeyName = KeyName.EXTRA4) -> None:
        self.clock = clock
        self.bot = bot
        self.batches: list[tuple[datetime, list[OrderIntent]]] = []
        self.cancels: list[tuple[datetime, str]] = []
        self.responder: Responder = accept
        self.by_order: dict[str, OrderIntent] = {}
        self.gate: asyncio.Event | None = None  # set -> submit waits (slow ack)
        self.cancel_result = True

    @property
    def intents(self) -> list[OrderIntent]:
        return [i for _, b in self.batches for i in b]

    @property
    def writes(self) -> list[datetime]:
        return sorted([t for t, _ in self.batches] + [t for t, _ in self.cancels])

    async def submit(self, intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        raise AssertionError("mm must use submit_batch")

    async def submit_batch(
        self, intents: Sequence[OrderIntent]
    ) -> list[tuple[RiskDecision, OrderRecord | None]]:
        assert len(intents) <= 50
        self.batches.append((self.clock.now(), list(intents)))
        if self.gate is not None:
            await self.gate.wait()
        out = [self.responder(i) for i in intents]
        for i, (_, rec) in zip(intents, out, strict=True):
            if rec is not None and rec.order_id:
                self.by_order[rec.order_id] = i
        return out

    async def submit_multi_leg(self, group: Any) -> Any:
        raise AssertionError("not used")

    async def cancel_all(self, *, exchange_id: str | None = None,
                         market_id: str | None = None, reason: str) -> int:
        raise AssertionError("mm must never call cancel_all")

    async def cancel_order(self, order_id: str, *, reason: str) -> bool:
        self.cancels.append((self.clock.now(), order_id))
        return self.cancel_result


@dataclass
class Env:
    clock: FakeClock
    fv: FakeFV
    maps: FakeMappings
    books: FakeBooks
    gws: dict[KeyName, FakeGateway]
    bus: EventBus
    mm: MarketMaker

    @property
    def gw(self) -> FakeGateway:
        return next(iter(self.gws.values()))

    def add(self, ex: str, fair: float, conf: float = 1.0, *,
            book: tuple[list[tuple[float, float]], list[tuple[float, float]]] | None = None,
            **kw: Any) -> None:
        self.maps.add(ex, **kw)
        self.fv.set(ex, fair, conf)
        bids, asks = book if book is not None else ([], [])
        self.books.set(ex, bids, asks)

    async def tick(self, seconds: float = 0.5) -> None:
        await self.mm.step()
        await self.mm.settle()
        self.clock.advance(seconds)

    async def run_for(self, seconds: float, tick: float = 0.5) -> None:
        end = self.clock.now() + timedelta(seconds=seconds)
        while self.clock.now() < end and not self.mm.stopped:
            await self.tick(tick)

    def live(self, ex: str, side: Side) -> Any:
        o = self.mm.current.get((ex, side))
        return o if o is not None and o.live(self.clock.now(), self.mm._grace) else None

    def fill(self, ex: str, side: Side, qty: float, at: datetime | None = None) -> None:
        o = self.live(ex, side)
        assert o is not None and o.order_id
        yes_price = o.intent.price if side is Side.YES else round(1 - o.intent.price, 3)
        self.bus.publish_nowait(FillEvent(fill=Fill(
            order_id=o.order_id, exchange_id=ex, market_id=f"m{ex}", side=side,
            price=yes_price, quantity=qty, executed_at=at or self.clock.now())))


def make_env(config: MMConfig | None = None, *, keys: Sequence[KeyName] = (KeyName.EXTRA4,),
             limits_provider: Callable[[], Any] | None = None,
             resting: Callable[[], Any] | None = None,
             exposure_view: Callable[[], Any] | None = None) -> Env:
    clock = FakeClock(T0)
    fv, maps, books = FakeFV(clock), FakeMappings(), FakeBooks()
    gws = {k: FakeGateway(clock, k) for k in keys}
    bus = EventBus()
    cfg = config or MMConfig(keys=tuple(keys))
    mm = build_market_maker(gateways=gws, fair_values=fv, mappings=maps, books=books,
                            clock=clock, bus=bus, config=cfg,
                            limits_provider=limits_provider, resting_orders=resting,
                            exposure_view=exposure_view)
    return Env(clock, fv, maps, books, gws, bus, mm)


def quotes(env: Env, ex: str) -> dict[Side, float]:
    lim = env.mm.limits()
    legs, _, _ = env.mm.quote_exchange(ex, env.clock.now(), lim, None, env.mm._other_resting())
    return {lg.side: lg.price for lg in legs}


def skips(env: Env, ex: str) -> dict[Side | None, str]:
    lim = env.mm.limits()
    _, sk, _ = env.mm.quote_exchange(ex, env.clock.now(), lim, None,
                                     env.mm._other_resting())
    return {s.side: s.reason for s in sk}


# --------------------------------------------------------------------------------------
# Pricing: tilt, skew, never through fair
# --------------------------------------------------------------------------------------


def test_tilt_direction_and_scale() -> None:
    cfg = MMConfig()
    assert tilt_amount(0.5, cfg) == 0.0
    assert tilt_amount(0.15, cfg) == pytest.approx(0.01)  # long-shot YES: widen bid
    assert tilt_amount(0.85, cfg) == pytest.approx(-0.01)  # favourite YES: tighten bid
    assert tilt_amount(0.35, cfg) == pytest.approx(0.005)  # half way to full tilt
    assert half_widths(0.15, 0.0, cfg) == pytest.approx((0.03, 0.01))
    assert half_widths(0.85, 0.0, cfg) == pytest.approx((0.01, 0.03))


def test_quotes_empty_book_with_tilt() -> None:
    env = make_env()
    env.add("1", 0.50)
    env.add("2", 0.15)  # YES long shot: bid 3c below, offer 1c above (we sell long shots)
    env.add("3", 0.85)  # YES favourite: bid 1c below (we buy favourites), offer 3c above
    env.add("4", 0.30)
    assert quotes(env, "1") == {Side.YES: 0.48, Side.NO: 0.48}  # 0.48 / 0.52
    assert quotes(env, "2") == {Side.YES: 0.12, Side.NO: 0.84}  # 0.12 / 0.16
    assert quotes(env, "3") == {Side.YES: 0.84, Side.NO: 0.12}  # 0.84 / 0.88
    # 0.30: tilt 0.0067 -> bid 0.30 - 0.0267 = 0.2733 -> 0.27; NO 0.70 - 0.0133 -> 0.685
    assert quotes(env, "4") == {Side.YES: 0.27, Side.NO: 0.685}


def test_inventory_skew_moves_quotes_to_reduce() -> None:
    env = make_env()
    env.add("1", 0.50)
    env.mm.inv("1").apply(Side.YES, 3000, 0.50)  # long 1,500 cost = half the limit
    q = quotes(env, "1")
    assert q == {Side.YES: 0.47, Side.NO: 0.49}  # bid wider, offer tighter (0.51)
    env.mm.inventory["1"] = Inventory()
    env.mm.inv("1").apply(Side.NO, 3000, 0.50)  # short YES (long NO) 1,500
    assert quotes(env, "1") == {Side.YES: 0.49, Side.NO: 0.47}


def test_never_at_or_through_fair_and_never_crossing_fuzz() -> None:
    rng = random.Random(7)
    cfg = MMConfig()
    for _ in range(3000):
        fair = rng.uniform(0.06, 0.94)
        frac = rng.uniform(-1.5, 1.5)
        widen = rng.choice([1.0, 2.0])
        hb, ha = half_widths(fair, frac, cfg, widen=widen)
        for fair_side, h in ((fair, hb), (1 - fair, ha)):
            req = required_edge(h, cfg, widen=widen)
            comp = rng.choice([None, round(rng.uniform(0.005, 0.99) / 0.005) * 0.005])
            offer = rng.choice([None, round(rng.uniform(0.01, 0.995) / 0.005) * 0.005])
            ps = price_side(fair_side, h, req, comp, offer, cfg, cfg.min_edge)
            if ps.price is None:
                continue
            assert is_on_tick(ps.price)
            assert fair_side - ps.price >= cfg.min_edge - 1e-9, (fair_side, ps)
            if offer is not None:
                assert ps.price < offer - 1e-9


def test_never_through_fair_with_strict_live_floor() -> None:
    rc = RiskConfig(strategies={**DEFAULT_STRATEGIES,
                                STRATEGY: StrategyConfig(name=STRATEGY, min_edge=0.02)})
    env = make_env(limits_provider=lambda: rc)
    env.add("1", 0.85)  # favourite bid would be 1c: floor lifts it to 2c
    assert env.mm.limits().min_edge == 0.02
    assert quotes(env, "1") == {Side.YES: 0.83, Side.NO: 0.12}


def test_does_not_cross_existing_offer() -> None:
    env = make_env()
    # Someone offers YES at 0.47 (below our 0.48 target): we never take, bid 0.465.
    env.add("1", 0.50, book=([], [(0.47, 100)]))
    q = quotes(env, "1")
    assert q[Side.YES] == 0.465


# --------------------------------------------------------------------------------------
# SIG MM present: inside / join / skip / penny
# --------------------------------------------------------------------------------------


def test_mm_present_join_inside_penny() -> None:
    env = make_env()
    env.add("1", 0.50, book=([(0.49, 1000)], [(0.51, 1000)]))  # 2c-wide MM: join
    env.add("2", 0.50, book=([(0.485, 1000)], [(0.515, 1000)]))  # 3c: inside keeps 1c
    env.add("3", 0.50, book=([(0.46, 1000)], [(0.54, 1000)]))  # 8c: penny-improve
    env.add("4", 0.50, book=([(0.50, 1000)], [(0.50, 1000)]))  # locked at fair: skip
    lim = env.mm.limits()
    legs, _, cls = env.mm.quote_exchange("1", env.clock.now(), lim)
    assert cls == "two_sided"
    assert {(lg.side, lg.price, lg.mode) for lg in legs} == {
        (Side.YES, 0.49, "join"), (Side.NO, 0.49, "join")}
    legs, _, _ = env.mm.quote_exchange("2", env.clock.now(), lim)
    assert {(lg.side, lg.price, lg.mode) for lg in legs} == {
        (Side.YES, 0.49, "inside"), (Side.NO, 0.49, "inside")}
    legs, _, _ = env.mm.quote_exchange("3", env.clock.now(), lim)
    assert {(lg.side, lg.price, lg.mode) for lg in legs} == {
        (Side.YES, 0.465, "penny"), (Side.NO, 0.465, "penny")}
    assert skips(env, "4") == {Side.YES: "mm_too_tight", Side.NO: "mm_too_tight"}


def test_mm_present_tilt_keeps_long_shot_side_wider() -> None:
    env = make_env()
    # FV 0.15 with SIG's MM at 0.14 / 0.16: we join the offer (sell the long shot) at 1c
    # but do NOT chase the long-shot bid to 1c (needs 2c on that side).
    env.add("1", 0.15, book=([(0.14, 1000)], [(0.16, 1000)]))
    assert quotes(env, "1") == {Side.NO: 0.84}
    assert skips(env, "1") == {Side.YES: "mm_too_tight"}


def test_one_sided_and_absent_ranked_first_and_two_sided_skippable() -> None:
    env = make_env(MMConfig(max_markets=2))
    env.add("1", 0.50, book=([(0.49, 1000)], [(0.51, 1000)]))  # two-sided
    env.add("2", 0.50, book=([(0.49, 1000)], []))  # one-sided
    env.add("3", 0.50)  # absent
    legs = env.mm.plan()
    assert sorted({lg.exchange_id for lg in legs}) == ["2", "3"]
    assert env.mm.last_classes == {"1": "two_sided", "2": "one_sided", "3": "absent"}
    env2 = make_env(MMConfig(quote_two_sided_mm=False))
    env2.add("1", 0.50, book=([(0.49, 1000)], [(0.51, 1000)]))
    assert env2.mm.plan() == []


def test_universe_filters() -> None:
    env = make_env()
    env.add("1", 0.50, verified=False)
    env.add("2", 0.50, conf=0.69)
    env.add("3", 0.50)
    env.fv.set("3", 0.50, stale_s=61)
    env.add("4", 0.50, party=None)
    env.add("5", 0.05)  # decided
    env.add("6", 0.95)  # decided
    env.add("7", 0.06, conf=0.7)  # boundary: tradable
    reasons = {ex: skips(env, ex).get(None) for ex in "123456"}
    assert reasons == {"1": "mapping_not_verified", "2": "low_confidence", "3": "fv_stale",
                       "4": "party_unknown", "5": "fv_decided", "6": "fv_decided"}
    assert quotes(env, "7") == {Side.YES: 0.03, Side.NO: 0.93}


def test_self_competition_skip() -> None:
    resting = [("1", Side.YES, 0.47), ("1", Side.NO, 0.40)]
    env = make_env(resting=lambda: resting)
    env.add("1", 0.50)
    # YES planned 0.48, our catcher/recycler order at 0.47 (1c) -> skip; NO 0.48 vs 0.40 ok
    assert quotes(env, "1") == {Side.NO: 0.48}
    assert skips(env, "1") == {Side.YES: "own_order_nearby"}


def test_resting_from_exposure_adapter_excludes_mm() -> None:
    clock = FakeClock(T0)

    @dataclass
    class E:
        family: str
        exchange_id: str
        side: Side
        price: float
        rem: float

        def live_remaining(self, now: datetime) -> float:
            return self.rem

    entries = [E("mm", "1", Side.YES, 0.48, 10), E("catcher", "1", Side.YES, 0.40, 10),
               E("recycler", "1", Side.NO, 0.46, 0)]
    read = resting_from_exposure(lambda: entries, clock)
    assert read() == [("1", Side.YES, 0.40)]


# --------------------------------------------------------------------------------------
# Sizing / inventory limits
# --------------------------------------------------------------------------------------


def test_size_by_worst_case_cost() -> None:
    assert size_for(0.48, 1.0, 500, 10_000, 2_000) == 1041
    assert size_for(0.48, 0.75, 500, 10_000, 2_000) == 520  # confidence factor 0.5
    assert size_for(0.02, 1.0, 500, 10_000, 2_000) == 10_000  # share cap
    assert size_for(0.48, 1.0, 5_000, 100_000, 2_000) == 4166  # order cost cap
    assert size_for(0.48, 0.5, 500, 10_000, 2_000) == 0


def test_inventory_limit_blocks_increasing_side_only() -> None:
    env = make_env()
    env.add("1", 0.50)
    env.mm.inv("1").apply(Side.YES, 6000, 0.50)  # 3,000 = the limit
    assert skips(env, "1") == {Side.YES: "inventory_limit"}
    legs, _, _ = env.mm.quote_exchange("1", env.clock.now(), env.mm.limits())
    (no,) = legs
    assert no.side is Side.NO and not no.increasing
    # Near the limit the increasing side is shrunk to the room left.
    env.mm.inventory["1"] = Inventory()
    env.mm.inv("1").apply(Side.YES, 5600, 0.50)  # 2,800 -> 200 room
    legs, _, _ = env.mm.quote_exchange("1", env.clock.now(), env.mm.limits())
    yes = next(lg for lg in legs if lg.side is Side.YES)
    assert yes.cost <= 200 + 1e-6


def test_global_inventory_budget() -> None:
    env = make_env(MMConfig(inventory_budget=1_200))
    for i in range(4):
        env.add(str(i), 0.50)
    legs = env.mm.plan()
    # Each quote ~500 notional, all increasing (flat): only 2 fit in 1,200.
    assert len(legs) == 2
    assert sum(lg.cost for lg in legs) <= 1_200


def test_race_cap_prefilter_skips_capped_race() -> None:
    """Per-race cap (Nate ~21:00 ET 10-01): quotes on a race with no room left are not
    planned (counted as ``race_cap``); other markets are."""

    class Room:
        def take(self, exchange_id: str, side: Side, price: float, qty: float) -> bool:
            return exchange_id != "1"

    @dataclass
    class View:
        capital_at_risk: float = 0.0
        bucket_spend: dict[str, float] | None = None
        bucket_exchange_spend: dict[tuple[str, str], float] | None = None

        def race_rooms(self) -> Room:
            return Room()

    view = View(bucket_spend={}, bucket_exchange_spend={})
    env = make_env(exposure_view=lambda: view)
    env.add("1", 0.50)
    env.add("2", 0.50)
    legs = env.mm.plan()
    assert legs and {lg.exchange_id for lg in legs} == {"2"}
    assert env.mm.skip_counts["race_cap"] == 2


def test_live_risk_limits_flow_through() -> None:
    strat = {"v": StrategyConfig(name=STRATEGY, min_edge=0.0, budget=600.0)}

    def provider() -> RiskConfig:
        return RiskConfig(strategies={**DEFAULT_STRATEGIES, STRATEGY: strat["v"]})

    @dataclass
    class View:
        capital_at_risk: float = 0.0
        bucket_spend: dict[str, float] | None = None
        bucket_exchange_spend: dict[tuple[str, str], float] | None = None

    view = View(bucket_spend={STRATEGY: 0.0}, bucket_exchange_spend={})
    env = make_env(limits_provider=provider, exposure_view=lambda: view)
    env.add("1", 0.50)
    env.add("2", 0.50)
    assert len(env.mm.plan()) == 1  # 600 budget fits one ~500 quote
    strat["v"] = StrategyConfig(name=STRATEGY, budget=10_000.0)
    assert len(env.mm.plan()) == 4
    lim = read_limits(MMConfig(), provider())
    assert lim.strategy_budget == 10_000.0 and lim.max_order_cost == 2_000


# --------------------------------------------------------------------------------------
# Lifecycle: placement, requote, cancel_order only, expiry
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_places_batch_with_correct_intents() -> None:
    env = make_env()
    env.add("1", 0.30)
    await env.tick()
    (batch,) = env.gw.batches
    intents = batch[1]
    assert {(i.side, i.price) for i in intents} == {(Side.YES, 0.27), (Side.NO, 0.685)}
    for i in intents:
        assert i.strategy == "mm" and i.speed is Speed.FAST and i.bot is KeyName.EXTRA4
        assert i.expiration == T0 + timedelta(seconds=300)
        assert i.min_edge == pytest.approx(i.edge(), abs=0.0011)
        edge = i.edge()
        assert edge is not None and i.min_edge >= 0.01 and edge >= i.min_edge - 1e-9
        assert i.fair_value == 0.30


@pytest.mark.asyncio
async def test_requote_on_fv_move_uses_cancel_order_only() -> None:
    env = make_env()
    env.add("1", 0.50)
    await env.tick()
    yes, no = env.live("1", Side.YES), env.live("1", Side.NO)
    env.fv.set("1", 0.505)  # < 1c: nothing happens
    await env.run_for(6)
    assert env.gw.cancels == []
    env.fv.set("1", 0.51)  # 1c: both requoted, the adverse one (NO, edge 1c) first
    await env.run_for(10)
    cancelled = [oid for _, oid in env.gw.cancels]
    assert cancelled[:2] == [no.order_id, yes.order_id]
    # (fair 0.51 > 0.5: a hair of favourite tilt widens the NO bid -> 0.4697 -> 0.465)
    assert quotes(env, "1") == {Side.YES: 0.49, Side.NO: 0.465}
    new_prices = {(o.intent.side, o.intent.price) for o in env.mm.live_orders()}
    assert new_prices == {(Side.YES, 0.49), (Side.NO, 0.465)}


@pytest.mark.asyncio
async def test_no_cancel_when_new_plan_has_same_price() -> None:
    env = make_env()
    # A YES offer at 0.47 caps our bid at 0.465 (never cross) and makes the NO side too
    # tight (that offer is a NO bid at 0.53, above fair). FV 0.50 -> 0.51: the YES
    # quote's fresh price is still 0.465, so it is kept (no write), re-based on 0.51.
    env.add("1", 0.50, book=([], [(0.47, 100)]))
    await env.tick()
    yes = env.live("1", Side.YES)
    assert yes.intent.price == 0.465 and env.live("1", Side.NO) is None
    assert skips(env, "1") == {Side.NO: "mm_too_tight"}
    env.fv.set("1", 0.51)
    await env.run_for(12)
    assert env.gw.cancels == []
    assert env.live("1", Side.YES) is yes and yes.fv_ref == 0.51


@pytest.mark.asyncio
async def test_fv_stale_or_decided_cancels() -> None:
    env = make_env()
    env.add("1", 0.50)
    env.add("2", 0.50)
    await env.tick()
    env.fv.set("1", 0.50, stale_s=120)
    env.fv.set("2", 0.95)
    await env.run_for(15)
    reasons = {o.cancel_reason for o in env.mm.orders if o.cancel_requested}
    assert reasons == {"fv_stale", "fv_decided"}
    assert len(env.gw.cancels) == 4
    assert env.mm.live_orders() == []


@pytest.mark.asyncio
async def test_rolling_replacement_after_expiry() -> None:
    env = make_env()
    env.add("1", 0.50)
    await env.run_for(299)
    assert len(env.gw.batches) == 1
    await env.run_for(10)  # expiry 300 s + 3.5 s grace -> re-placed
    assert len(env.gw.batches) == 2
    assert env.gw.cancels == []


@pytest.mark.asyncio
async def test_slow_ack_no_double_quote_and_cancel_after_ack() -> None:
    env = make_env()
    env.add("1", 0.50)
    env.gw.gate = asyncio.Event()
    await env.mm.step()  # placement in flight (ack pending)
    for _ in range(20):
        env.clock.advance(0.5)
        await env.mm.step()
    assert len(env.gw.batches) == 1  # slot busy: never re-quoted while waiting
    env.fv.set("1", 0.52)
    for _ in range(10):
        env.clock.advance(0.5)
        await env.mm.step()
    assert env.gw.cancels == []  # no order id yet
    env.gw.gate.set()
    await env.mm.settle()
    await env.run_for(10)
    assert len(env.gw.cancels) == 2


@pytest.mark.asyncio
async def test_failed_cancel_keeps_order_counted_and_retries() -> None:
    env = make_env()
    env.add("1", 0.50)
    await env.tick()
    env.gw.cancel_result = False
    env.fv.set("1", 0.52)
    await env.run_for(40)
    # 2 orders x 3 attempts max, 15 s apart; slot not re-quoted while possibly resting.
    assert 2 < len(env.gw.cancels) <= 6
    assert len(env.gw.batches) == 1


@pytest.mark.asyncio
async def test_rejections_cooldown_and_halt() -> None:
    env = make_env()
    env.add("1", 0.50)
    env.gw.responder = reject(RejectReason.MAX_D_DELTA)
    await env.run_for(60)
    assert len(env.gw.batches) == 1  # 600 s cooldown
    env2 = make_env()
    env2.add("1", 0.50)
    env2.gw.responder = reject(RejectReason.KILL_SWITCH)
    await env2.tick()
    assert env2.mm.stopped


# --------------------------------------------------------------------------------------
# Kill / pause, markout guard
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_kill_stops_and_cancels_per_order() -> None:
    env = make_env()
    env.add("1", 0.50)
    env.add("2", 0.30)
    await env.tick()
    env.bus.publish_nowait(KillEvent(active=True, reason="test", actor="manual:cli"))
    await env.tick()
    assert env.mm.stopped and env.mm.killed
    await env.mm.wind_down()
    assert len(env.gw.cancels) == 4
    assert env.mm.live_orders() == []
    n = len(env.gw.batches)
    await env.tick()
    assert len(env.gw.batches) == n


@pytest.mark.asyncio
@pytest.mark.parametrize("scope,stops", [("all", True), ("mm", True), ("extra4", True),
                                         ("catcher", False)])
async def test_pause_scopes(scope: str, stops: bool) -> None:
    env = make_env()
    env.add("1", 0.50)
    await env.tick()
    env.bus.publish_nowait(PauseEvent(active=True, scope=scope, reason="t"))
    await env.tick()
    assert env.mm.stopped is stops


async def _fills_with_markout(env: Env, n: int, drift: float) -> None:
    """n fills on YES bids across exchanges, then FV drifts by ``drift`` (YES terms)."""
    for i in range(n):
        env.add(str(i), 0.50)
    await env.tick()
    for i in range(n):
        env.fill(str(i), Side.YES, 10)
    await env.tick()
    for i in range(n):
        env.fv.set(str(i), 0.50 + drift)
    env.clock.advance(301)
    await env.tick()


@pytest.mark.asyncio
async def test_markout_widen() -> None:
    env = make_env(MMConfig(max_markets=40))
    await _fills_with_markout(env, 20, -0.015)
    assert env.mm.widen == 2.0 and not env.mm.stopped
    assert any(a.level is AlertLevel.WARN and "widened" in a.title for a in env.mm.alerts)
    # Widened quotes: base 2c x2 = 4c at FV 0.485 (inventory skew aside on the filled
    # exchanges: check a fresh exchange).
    env.add("new", 0.50)
    assert quotes(env, "new") == {Side.YES: 0.46, Side.NO: 0.46}


@pytest.mark.asyncio
async def test_markout_needs_min_fills() -> None:
    env = make_env()
    await _fills_with_markout(env, 19, -0.05)
    assert env.mm.widen == 1.0 and not env.mm.stopped


@pytest.mark.asyncio
async def test_markout_stop_critical() -> None:
    env = make_env()
    await _fills_with_markout(env, 20, -0.025)
    assert env.mm.stopped
    assert any(a.level is AlertLevel.CRITICAL for a in env.mm.alerts)
    await env.mm.wind_down()
    assert env.mm.live_orders() == []


# --------------------------------------------------------------------------------------
# Keys / pacing
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_per_key_pacing_two_lanes() -> None:
    keys = (KeyName.EXTRA4, KeyName.EXTRA1)
    env = make_env(MMConfig(keys=keys, batch_size=1, max_markets=200), keys=keys)
    for i in range(100):
        env.add(str(i), 0.50)
    await env.run_for(120, tick=0.1)
    for k, gw in env.gws.items():
        w = gw.writes
        assert w, k
        assert all(b - a >= timedelta(seconds=2.6) for a, b in itertools.pairwise(w))
        for t in w:
            assert sum(1 for x in w if t <= x < t + timedelta(seconds=60)) <= 20
        assert all(i.bot is k for i in gw.intents)
    assert len(env.gws[KeyName.EXTRA1].batches) > 10  # both lanes used


def test_factory_requires_a_gateway() -> None:
    clock = FakeClock(T0)
    with pytest.raises(ValueError):
        build_market_maker(gateways={KeyName.SNIPER: FakeGateway(clock, KeyName.SNIPER)},
                           fair_values=FakeFV(clock), mappings=FakeMappings(),
                           books=FakeBooks(), clock=clock)
    with pytest.raises(ValueError):  # gateway bound to another key
        build_market_maker(gateways={KeyName.EXTRA4: FakeGateway(clock, KeyName.SNIPER)},
                           fair_values=FakeFV(clock), mappings=FakeMappings(),
                           books=FakeBooks(), clock=clock)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        MMConfig(min_edge=0.0)
    with pytest.raises(ValueError):
        MMConfig(writes_per_min=25)
    with pytest.raises(ValueError):
        MMConfig(batch_size=51)
    with pytest.raises(ValueError):
        MMConfig(keys=())


# --------------------------------------------------------------------------------------
# End to end (fake venue): taker hits our ask -> short -> skew moves quotes
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_taker_hits_ask_inventory_short_skews_quotes() -> None:
    env = make_env(MMConfig(notional_per_quote=1_500))
    env.add("1", 0.50)
    await env.tick()
    assert quotes(env, "1") == {Side.YES: 0.48, Side.NO: 0.48}
    ask = env.live("1", Side.NO)
    bid = env.live("1", Side.YES)
    assert ask.intent.quantity == 3125
    # A taker buys 2,500 YES from our offer at 0.52 = our NO bid at 0.48 fills.
    env.fill("1", Side.NO, 2500)
    await env.tick()
    inv = env.mm.inventory["1"]
    assert inv.qty == -2500 and inv.cost == pytest.approx(1200)
    # Skew -0.4 x 2c: bid tightens to 0.485, offer widens to 0.53 (NO 0.47).
    assert quotes(env, "1") == {Side.YES: 0.485, Side.NO: 0.47}
    await env.run_for(20)
    # Inventory change -> the resting bid (0.48) and the rest of the ask were requoted.
    assert bid.order_id in {oid for _, oid in env.gw.cancels}
    assert ask.order_id in {oid for _, oid in env.gw.cancels}
    live = {(o.intent.side, o.intent.price) for o in env.mm.live_orders()}
    assert live == {(Side.YES, 0.485), (Side.NO, 0.47)}
    # The reducing bid is not limited by the inventory budget; buying it back nets out.
    new_bid = env.live("1", Side.YES)
    assert not new_bid.leg.increasing
    env.fill("1", Side.YES, 2500)
    await env.tick()
    assert env.mm.inventory["1"].qty == 0
    assert env.mm.inventory["1"].realized == pytest.approx(2500 * (1 - 0.48 - 0.485))
    s = env.mm.summary()
    assert s["fills"] == 2 and s["cancel_all_calls"] == 0


# --------------------------------------------------------------------------------------
# Real risk manager accepts MM intents
# --------------------------------------------------------------------------------------


def test_intents_pass_real_risk_manager(tmp_path: Path) -> None:
    from tests.risk.fakes import make_env as risk_env

    strategies = {**DEFAULT_STRATEGIES,
                  "mm": StrategyConfig(name="mm", min_edge=0.01, speed=Speed.FAST,
                                       budget=60_000, exchange_cap=10_000)}
    renv = risk_env(tmp_path, strategies=strategies,
                    live_strategies=frozenset({"sniper", "probe", "mm"}))
    gw = FakeGateway(renv.clock, KeyName.EXTRA4)
    mm = MarketMaker(gateways={KeyName.EXTRA4: gw}, fair_values=renv.fv,
                     mappings=renv.mapping, books=FakeBooks(), clock=renv.clock,
                     limits_provider=lambda: renv.manager.config)
    fairs = {"100": 0.50, "101": 0.15, "102": 0.85, "200": 0.30}
    for ex, p in fairs.items():
        renv.fv.set(ex, p, confidence=0.9)
    legs = mm.plan()
    assert len(legs) == 8
    now = renv.clock.now()
    for leg in legs:
        it = mm._intent(leg, now, KeyName.EXTRA4)
        d = renv.manager.decide(it)
        assert d.approved, (leg, d.reasons, d.detail)
        renv.manager.book.release(d.idempotency_key)  # type: ignore[arg-type]
    # FV moving 1c against a 1c-edge quote -> the risk manager rejects it.
    fav = next(lg for lg in legs if lg.exchange_id == "102" and lg.side is Side.YES)
    it = mm._intent(fav, now, KeyName.EXTRA4)
    renv.fv.set("102", 0.845, confidence=0.9)
    d = renv.manager.decide(it)
    assert not d.approved and RejectReason.EDGE_BELOW_MIN in d.reasons


@pytest.mark.asyncio
async def test_wind_down_after_kill_single_attempt_when_already_closed() -> None:
    env = make_env()
    for i in range(5):
        env.add(str(i), 0.50)
    await env.tick()
    env.gw.cancel_result = False  # kill switch's cancel-all already closed them
    env.bus.publish_nowait(KillEvent(active=True, reason="t", actor="manual:cli"))
    await env.tick()
    start = env.clock.now()
    await env.mm.wind_down()
    assert len(env.gw.cancels) == 10  # one attempt per order, no retries
    assert env.clock.now() - start < timedelta(seconds=40)
