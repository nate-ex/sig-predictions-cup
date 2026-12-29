"""Sweep buckets: sweep model, competition map, EV placement, cash sizing, forecasts, the
bot loop (fake gateway), the control-API endpoint and an end-to-end mock SIG run."""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from sigcup.bots.sweep_buckets import BucketConfig as LiveBucketConfig
from sigcup.bots.sweep_buckets import (
    BucketPlanner,
    Candidate,
    ForecastBook,
    ForecastError,
    ForecastFileTail,
    Sample,
    SideInput,
    SweepBuckets,
    SweepEvent,
    SweepModel,
    SweepModelConfig,
    catcher_density,
    competition_map,
    depth_ahead,
    event_from_record,
    events_from_prints,
    expected_fill,
    parse_forecast,
    split_qty,
)
from sigcup.core.bus import EventBus
from sigcup.core.clock import FakeClock
from sigcup.core.models import (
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
    RiskDecision,
    Side,
    Trade,
    TradeEvent,
)
from sigcup.ops.flow_intel import LevelHit, Print, SweepRecord

T0 = datetime(2026, 10, 1, 18, 0, 0, tzinfo=UTC)


class BucketConfig(LiveBucketConfig):
    """The bot's config with the caps Nate removed on 10-02 ~10:45 ET pinned at their
    previous values (the ROLLBACK values in bots/sweep_buckets.py), so the strict
    behaviour stays covered. ``LiveBucketConfig`` is the config with today's defaults."""

    cash_fraction_per_bucket: float = 0.5
    hot_cash_fraction: float = 0.8
    forecast_cash_fraction: float = 0.8
    min_cash: float = 250.0
    max_spend_per_hour_frac: float = 0.75
    near_max_filled_cost_per_hour: float = 25_000.0
    near_max_open_position_cost: float = 50_000.0
    near_max_resting_cost: float = 1_000_000.0

# The tests in this file cover the deep-bucket logic = the bot with the 10-02 ladders
# switched off (the ladders are tested in test_sweep_buckets_ladders.py).
OLD: dict[str, Any] = {"near_ladder_enabled": False, "forecast_ladder_enabled": False}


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

    def add(self, ex: str, party: Party | None = Party.REP, verified: bool = True) -> None:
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


def book(ex: str, bids: list[tuple[float, float]], asks: list[tuple[float, float]]
         ) -> OrderBook:
    return OrderBook(exchange_id=ex, market_id=f"m{ex}",
                     bids=[BookLevel(price=p, quantity=q) for p, q in bids],
                     asks=[BookLevel(price=p, quantity=q) for p, q in asks])


class FakeBooks:
    def __init__(self) -> None:
        self.books: dict[str, OrderBook] = {}

    def get(self, exchange_id: str) -> OrderBook | None:
        return self.books.get(exchange_id)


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


class FakeGateway:
    bot = KeyName.EXTRA4

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.batches: list[list[OrderIntent]] = []
        self.cancels: list[str] = []
        self.cancel_all_calls = 0
        self.records: dict[str, OrderRecord] = {}

    @property
    def intents(self) -> list[OrderIntent]:
        return [i for b in self.batches for i in b]

    async def submit(self, intent: OrderIntent) -> Any:
        raise AssertionError("must use submit_batch")

    async def submit_batch(self, intents: Sequence[OrderIntent]) -> list[Any]:
        self.batches.append(list(intents))
        out = [accept(i) for i in intents]
        for _, rec in out:
            assert rec is not None and rec.order_id
            self.records[rec.order_id] = rec
        return out

    async def submit_multi_leg(self, group: Any) -> Any:
        raise AssertionError("not used")

    async def cancel_all(self, **kw: Any) -> int:
        self.cancel_all_calls += 1
        raise AssertionError("never cancel_all")

    async def cancel_order(self, order_id: str, *, reason: str) -> bool:
        self.cancels.append(order_id)
        return True


def ev(ex: str = "1077", side: Side = Side.NO, ts: datetime = T0, reach: float = 0.9,
       shares: float = 100_000, dollars: float | None = None, fair: float = 0.01,
       levels: tuple[tuple[float, float], ...] = ()) -> SweepEvent:
    return SweepEvent(ex, side, ts, reach, shares,
                      dollars if dollars is not None else shares * 0.5, fair, 1000.0, levels)


# --------------------------------------------------------------------------------------
# Sweep detection
# --------------------------------------------------------------------------------------


def _rec(direction: str, prices: list[tuple[float, float]], fair: float) -> SweepRecord:
    lv = tuple(LevelHit(p, q, 0.0, 0.0, 0.0) for p, q in prices)
    ps = [p for p, _ in prices]
    return SweepRecord("s", "1077", "m", direction, T0, T0, sum(q for _, q in prices),  # type: ignore[arg-type]
                       min(ps), max(ps), 0.5, lv, fair, 1.0, 0.0, 0.0)


def test_event_from_buy_sweep_is_caught_by_no_bids() -> None:
    e = event_from_record(_rec("buy", [(0.50, 1000), (0.90, 2000)], fair=0.10))
    assert e is not None
    assert e.catch_side is Side.NO and e.sweeper_side is Side.YES
    assert e.reach == pytest.approx(0.80)
    assert e.levels == ((0.5, 1000), (0.1, 2000))  # NO prices, nearest fair first
    assert e.dollars == pytest.approx(0.5 * 1000 + 0.9 * 2000)


def test_event_from_sell_sweep_and_min_move() -> None:
    e = event_from_record(_rec("sell", [(0.60, 500), (0.30, 500)], fair=0.80))
    assert e is not None and e.catch_side is Side.YES
    assert e.reach == pytest.approx(0.50)
    assert event_from_record(_rec("sell", [(0.60, 500), (0.58, 500)], fair=0.80),
                             min_move=0.05) is None
    assert event_from_record(SweepRecord("s", "1", "m", "buy", T0, T0, 1, 0.5, 0.5, 0.5, (),
                                         None, 0, 0, 0)) is None


def test_events_from_prints_burst_detection() -> None:
    cfg = SweepModelConfig()
    prints = [Print("1077", "m", p, 3000, T0 + timedelta(milliseconds=i), None, str(i))
              for i, p in enumerate((0.05, 0.30, 0.60, 0.99))]
    # a small normal trade later (not a sweep)
    prints.append(Print("1077", "m", 0.02, 100, T0 + timedelta(minutes=5), None, "x"))
    evs = events_from_prints(prints, lambda ex, t: 0.01, cfg)
    assert len(evs) == 1
    e = evs[0]
    assert e.catch_side is Side.NO and e.shares == 12_000
    assert e.reach == pytest.approx(0.98)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------


def test_model_rate_shrinkage_hot_boost_and_prune() -> None:
    m = SweepModel(SweepModelConfig(rate_prior_h=2.0, hod_prior=1e9))  # hod factor ~1
    m.observe_from(T0 - timedelta(hours=4))
    for i in range(4):
        assert m.add(ev(ts=T0 - timedelta(hours=3 - i)))
    assert not m.add(ev(ts=T0 - timedelta(hours=3)))  # duplicate
    assert not m.add(ev(reach=0.05))  # not far enough through fair
    now = T0 + timedelta(hours=1)  # last sweep 1 h ago: not hot
    r = m.rate(("1077", Side.NO), now, n_keys=10)
    # (4 + 2 * (4/5/10)) / (5 + 2)
    assert r == pytest.approx((4 + 2 * 0.08) / 7, rel=1e-3)
    assert m.rate(("1", Side.YES), now, 10) == pytest.approx(2 * 0.08 / 7, rel=1e-3)
    hot_now = T0 + timedelta(minutes=5)
    assert m.hot(("1077", Side.NO), hot_now)
    assert m.rate(("1077", Side.NO), hot_now, 10) > r + 1.0
    assert 0 < m.cluster_p() < 1
    # Window = history_h, 30 h since 10-02 (was 12): nothing is dropped at +20 h.
    assert m.prune(T0 + timedelta(hours=20)) == 0 and len(m) == 4
    assert m.prune(T0 + timedelta(hours=31)) == 4 and len(m) == 0


def test_model_samples_weights_and_hod_bounds() -> None:
    m = SweepModel(SweepModelConfig(shape_prior_weight=2.0, pool_size=10))
    for i in range(3):
        m.add(ev(ts=T0 + timedelta(minutes=i)))
    for i in range(5):
        m.add(ev(ex="900", side=Side.YES, ts=T0 + timedelta(minutes=10 + i)))
    s = m.samples(("1077", Side.NO))
    assert sum(x.weight for x in s if x.weight == 1.0) == 3
    assert sum(x.weight for x in s if x.weight < 1.0) == pytest.approx(2.0)
    f = m.hod_factor(T0 + timedelta(hours=1))
    assert m.cfg.hod_min <= f <= m.cfg.hod_max


# --------------------------------------------------------------------------------------
# Competition map
# --------------------------------------------------------------------------------------


def test_depth_ahead_yes_and_no_sides_own_excluded() -> None:
    b = book("1", [(0.40, 1000), (0.20, 50_000), (0.10, 7000)],
               [(0.60, 1000), (0.90, 30_000)])
    a = depth_ahead(b, Side.YES, 0.20)  # equal price counts (time priority)
    assert a.shares == 51_000
    assert a.cost == pytest.approx(1000 * 0.60 + 50_000 * 0.80)
    assert depth_ahead(b, Side.YES, 0.20, {0.20: 20_000}).shares == 31_000
    # NO bids = YES asks: 0.60 ask -> NO 0.40; 0.90 ask -> NO 0.10
    assert depth_ahead(b, Side.NO, 0.30).shares == 1000
    assert depth_ahead(b, Side.NO, 0.10).shares == 31_000
    cm = competition_map(b, Side.YES, 0.50)
    assert [(c.price, c.ahead_shares) for c in cm] == [(0.4, 1000), (0.2, 51_000),
                                                       (0.1, 58_000)]
    assert catcher_density(b, Side.YES, 0.50, 0.30) == 51_000


# --------------------------------------------------------------------------------------
# EV placement
# --------------------------------------------------------------------------------------


def test_expected_fill_shares_vs_dollars() -> None:
    s = [Sample(0.9, 10_000, 5_000, 1.0)]
    p, e, useful = expected_fill(s, through=0.3, price=0.5, ahead_shares=4000,
                                 ahead_cost=1000, qty=100_000, size_model="shares")
    assert (p, e, useful) == (1.0, 6000, 6000)
    p, e, _ = expected_fill(s, through=0.3, price=0.5, ahead_shares=4000, ahead_cost=1000,
                            qty=5000, size_model="dollars")
    assert e == 5000  # (5000 - 1000) / 0.5 = 8000, capped by qty
    # stops short of the level: half credit
    _, e2, _ = expected_fill([Sample(0.2, 10_000, 5_000, 1.0)], through=0.3, price=0.5,
                             ahead_shares=0, ahead_cost=0, qty=1000, size_model="shares",
                             beyond_reach_weight=0.5)
    assert e2 == 500


def _planner(cfg: BucketConfig | None = None, events: Sequence[SweepEvent] = ()
             ) -> BucketPlanner:
    m = SweepModel(SweepModelConfig(hod_prior=1e9))
    m.observe_from(T0 - timedelta(hours=2))
    for e in events:
        m.add(e)
    return BucketPlanner(cfg or BucketConfig(size_model="shares"), m, ForecastBook())


def _si(b: OrderBook | None, fair: float = 0.01, side: Side = Side.NO,
        current: float | None = None, conf: float = 1.0) -> SideInput:
    return SideInput("1077", "m1077", "RI", side, fair, conf, b, {}, current)


def test_min_through_respected_and_front_runs_big_bucket() -> None:
    evs = [ev(ts=T0 - timedelta(minutes=30 + i), reach=0.95, shares=200_000,
              fair=0.01) for i in range(3)]
    pl = _planner(events=evs)
    # Competitor NO bucket of 60k at NO 0.30 (YES ask 0.70), fair NO 0.99.
    b = book("1077", [(0.005, 1000)], [(0.02, 1000), (0.70, 60_000)])
    si = _si(b)
    prices = pl.candidate_prices(si, [])
    assert 0.305 in prices and prices[0.305] == 0.30  # one tick in front of the bucket
    assert all(0.99 - p >= 0.20 - 1e-9 for p in prices)
    best = pl.best(si, cash=100_000, now=T0, n_keys=10)
    assert isinstance(best, Candidate)
    assert best.through >= 0.20
    assert best.ev_h > 0 and best.score_h > 0


def test_hysteresis_keeps_current_price() -> None:
    evs = [ev(ts=T0 - timedelta(minutes=30 + i), reach=0.95) for i in range(3)]
    pl = _planner(events=evs)
    free = pl.best(_si(None), cash=50_000, now=T0, n_keys=10)
    assert isinstance(free, Candidate)
    cur = round(free.price + 0.05, 3)
    kept = pl.best(_si(None, current=cur), cash=50_000, now=T0, n_keys=10)
    assert isinstance(kept, Candidate)
    cands = {c.price: c for c in pl.evaluate(_si(None, current=cur), cash=50_000, now=T0,
                                             n_keys=10)}
    if free.score_h <= cands[cur].score_h * 1.25:
        assert kept.price == cur
    else:
        assert kept.price == free.price


# --------------------------------------------------------------------------------------
# Cash sizing
# --------------------------------------------------------------------------------------


def test_bucket_size_from_cash_fraction_and_confidence() -> None:
    evs = [ev(ts=T0 - timedelta(hours=1, minutes=i), reach=0.95, shares=5_000_000)
           for i in range(3)]
    cfg = BucketConfig(size_model="shares", cash_fraction_per_bucket=0.5)
    pl = _planner(cfg, evs)
    for c in pl.evaluate(_si(None), cash=10_000, now=T0, n_keys=10):
        assert c.cost <= 0.5 * 10_000 + 1e-6
    # confidence 0.75 -> half size
    for c in pl.evaluate(_si(None, conf=0.75), cash=10_000, now=T0, n_keys=10):
        assert c.cost <= 0.25 * 10_000 + 1e-6
    # hot (sweep 5 min ago) -> hot fraction
    pl.model.add(ev(ts=T0 - timedelta(minutes=5), reach=0.95, shares=5_000_000))
    hot = pl.evaluate(_si(None), cash=10_000, now=T0, n_keys=10)
    assert hot and all(c.hot for c in hot)
    assert max(c.cost for c in hot) > 0.5 * 10_000
    assert all(c.cost <= 0.8 * 10_000 + 1e-6 for c in hot)


def _cand(ex: str, price: float, qty: int, ev_h: float, fc: tuple[str, ...] = ()
          ) -> Candidate:
    return Candidate(ex, f"m{ex}", ex, Side.NO, price, qty, 0.01, 1.0, 0.99 - price, 0, 0,
                     1.0, 1.0, float(qty), ev_h, 0.0, fc)


def test_allocate_budget_shrink_and_ev_floor() -> None:
    pl = _planner(BucketConfig(min_ev_per_hour=50, min_bucket_cost=100, max_buckets=3))
    cands = [_cand("1", 0.10, 50_000, 900), _cand("2", 0.10, 50_000, 800),
             _cand("3", 0.10, 50_000, 10), _cand("4", 0.10, 50_000, 700),
             _cand("5", 0.10, 50_000, 600)]
    funded, unfunded = pl.allocate(cands, budget=12_000)
    # 5k + 5k, then #4 shrunk to the 2k left; #3 under the EV floor; #5 over max_buckets.
    assert [c.exchange_id for c in funded] == ["1", "2", "4"]
    assert funded[2].qty == 20_000
    assert sum(c.cost for c in funded) <= 12_000 + 1e-6
    assert {c.exchange_id for c in unfunded} == {"3", "5"}


def test_split_qty_respects_order_cost_cap() -> None:
    parts = split_qty(100_000, 0.40, 15_000)
    assert sum(parts) == 100_000
    assert all(p * 0.40 <= 15_000 + 1e-6 for p in parts)
    assert len(parts) == 3
    assert split_qty(0, 0.5, 100) == []


# --------------------------------------------------------------------------------------
# Forecasts
# --------------------------------------------------------------------------------------


def _maps() -> FakeMappings:
    m = FakeMappings()
    m.add("1077")
    m.add("999", verified=False)
    return m


def _fc(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "exchange_id": 1077, "side": "YES",
        "window_start": (T0 + timedelta(minutes=1)).isoformat(),
        "window_end": (T0 + timedelta(minutes=16)).isoformat(),
        "expected_size": 90_000, "max_price": 0.30, "confidence": 0.35,
        "source": "baseline_hawkes_v0"}
    base.update(kw)
    return base


def test_forecast_valid_example_format() -> None:
    f = parse_forecast(json.dumps(_fc()), now=T0, mappings=_maps())
    assert f.exchange_id == "1077" and f.side is Side.YES and f.catch_side is Side.NO
    assert f.reach_price() == pytest.approx(0.70)  # we buy NO at >= 1 - 0.30
    assert f.forecast_id
    no = parse_forecast(_fc(side="no", max_price=0.4), now=T0, mappings=_maps())
    assert no.catch_side is Side.YES and no.reach_price() == pytest.approx(0.4)


@pytest.mark.parametrize("kw,msg", [
    ({"exchange_id": 5}, "unknown exchange"),
    ({"exchange_id": 999}, "not verified"),
    ({"window_start": (T0 - timedelta(hours=2)).isoformat(),
      "window_end": (T0 - timedelta(hours=1)).isoformat()}, "past"),
    ({"window_end": (T0 + timedelta(hours=3)).isoformat()}, "longer than 2 h"),
    ({"window_start": "2026-10-01T18:01:00"}, "timezone"),
    ({"confidence": 1.5}, "confidence"),
    ({"max_price": 1.0}, "max_price"),
    ({"expected_size": -1}, "expected_size"),
    ({"side": "BUY"}, "side"),
    ({"note": "x"}, "unknown field"),
    ({"expected_size": True}, "number"),
    ({"source": ""}, "source"),
])
def test_forecast_rejections(kw: dict[str, Any], msg: str) -> None:
    with pytest.raises(ForecastError, match=msg):
        parse_forecast(_fc(**kw), now=T0, mappings=_maps())


def test_forecast_missing_field_and_bad_json() -> None:
    raw = _fc()
    del raw["confidence"]
    with pytest.raises(ForecastError, match="missing"):
        parse_forecast(raw, now=T0, mappings=_maps())
    with pytest.raises(ForecastError, match="JSON"):
        parse_forecast("{nope", now=T0, mappings=_maps())


def test_forecast_drives_placement_and_reverts() -> None:
    pl = _planner(BucketConfig(size_model="shares"))
    f = parse_forecast(_fc(confidence=0.9), now=T0, mappings=_maps())
    pl.forecasts.add(f)
    b = book("1077", [], [(0.02, 1000)])
    # Before the lead window: no forecast effect, empty model -> nothing.
    assert pl.best(_si(b), cash=50_000, now=T0 - timedelta(minutes=5), n_keys=10) in (
        "no_candidate", "no_ev")
    best = pl.best(_si(b), cash=50_000, now=T0 + timedelta(minutes=2), n_keys=10)
    assert isinstance(best, Candidate)
    assert best.forecast_ids == (f.forecast_id,)
    assert best.price == pytest.approx(0.705)  # one tick in front of the reach price
    assert best.cost <= 0.8 * 50_000 + 1e-6
    assert best.qty <= 90_000
    after = T0 + timedelta(minutes=17)
    pl.forecasts.prune(after)
    assert pl.best(_si(b), cash=50_000, now=after, n_keys=10) in ("no_candidate", "no_ev")


def test_forecast_file_tail(tmp_path: Path) -> None:
    p = tmp_path / "sweeps.jsonl"
    t = ForecastFileTail(p)
    assert t.read_new() == []
    p.write_text('{"a": 1}\n{"b"')
    assert t.read_new() == ['{"a": 1}']
    with p.open("a") as fh:
        fh.write(': 2}\n')
    assert t.read_new() == ['{"b": 2}']
    p.write_text('{"c": 3}\n')  # truncated / replaced
    assert t.read_new() == ['{"c": 3}']


# --------------------------------------------------------------------------------------
# The bot
# --------------------------------------------------------------------------------------


class Env:
    def __init__(self, cfg: BucketConfig | None = None, cash: float | None = 50_000.0) -> None:
        self.clock = FakeClock(T0)
        self.fv = FakeFV(self.clock)
        self.maps = FakeMappings()
        self.books = FakeBooks()
        self.gw = FakeGateway(self.clock)
        self.bus = EventBus()
        self.cash = cash
        self.hc_threshold: float | None = None  # high-confidence exemption off by default
        self.bot = SweepBuckets(
            gateway=self.gw, fair_values=self.fv, mappings=self.maps, books=self.books,
            clock=self.clock, bus=self.bus, cash=lambda: self.cash,
            max_order_cost=lambda: 15_000.0, high_conf_threshold=lambda: self.hc_threshold,
            config=cfg or BucketConfig(size_model="shares", min_write_spacing_s=0.1,
                                       reprice_min_age_s=0.0, **OLD))

    def add(self, ex: str = "1077", fair: float = 0.01) -> None:
        self.maps.add(ex)
        self.fv.set(ex, fair)
        self.books.books[ex] = book(ex, [(max(0.005, fair - 0.005), 1000)],
                                    [(round(fair + 0.01, 3), 1000)])

    def seed(self, ex: str = "1077", n: int = 4, shares: float = 100_000) -> None:
        self.bot.model.observe_from(T0 - timedelta(hours=2))
        for i in range(n):
            self.bot.model.add(ev(ex=ex, ts=T0 - timedelta(minutes=40 + i), shares=shares))

    async def run_for(self, seconds: float, tick: float = 0.5) -> None:
        end = self.clock.now() + timedelta(seconds=seconds)
        while self.clock.now() < end and not self.bot.stopped:
            self.fv.vals = {k: (v[0], v[1], 0.0) for k, v in self.fv.vals.items()}
            await self.bot.step()
            self.clock.advance(tick)


async def test_bot_places_bucket_family_key_and_split() -> None:
    env = Env()
    env.add()
    env.seed()
    await env.run_for(3)
    ints = env.gw.intents
    assert ints, env.bot.summary()
    for i in ints:
        assert i.strategy == "bucket" and i.bot is KeyName.EXTRA4
        assert i.side is Side.NO and i.min_edge == pytest.approx(0.20)
        assert i.max_cost <= 15_000 + 1e-6
        assert 0.99 - i.price >= 0.20 - 1e-9
    total = sum(i.max_cost for i in ints)
    assert total <= 0.8 * 50_000 + 1e-6  # hot fraction at most
    assert env.gw.cancel_all_calls == 0


class _RaceRoom:
    """Fake risk.exposure.RaceRoom with a single shared room (SUSQies)."""

    def __init__(self, room: float) -> None:
        self.left = room

    def max_qty(self, exchange_id: str, side: Side, price: float) -> float:
        return float(math.floor(self.left / price + 1e-9))

    def take(self, exchange_id: str, side: Side, price: float, qty: float) -> bool:
        self.left -= price * qty
        return True


async def test_race_cap_prefilter_trims_and_blocks() -> None:
    """Per-race cap (Nate ~21:00 ET 10-01): placements are trimmed to the race room;
    zero room -> nothing placed."""
    env = Env()
    env.bot._race_rooms = lambda: _RaceRoom(0.0)
    env.add()
    env.seed()
    await env.run_for(3)
    assert env.gw.intents == []
    assert env.bot.race_capped > 0 and env.bot.summary()["race_capped"] > 0
    env2 = Env()
    env2.bot._race_rooms = lambda: _RaceRoom(600.0)
    env2.add()
    env2.seed()
    await env2.run_for(0.5)
    ints = env2.gw.intents
    assert ints and sum(i.max_cost for i in ints) <= 600.0 + 1e-6


async def test_no_cash_no_orders() -> None:
    env = Env(cash=None)
    env.add()
    env.seed()
    await env.run_for(2)
    assert env.gw.intents == []
    assert "cash unknown" in env.bot.status()
    env.cash = 100.0
    await env.run_for(2)
    assert env.gw.intents == []


async def test_fv_move_and_stale_cancel_and_refill_after_fill() -> None:
    env = Env()
    env.add()
    env.seed()
    await env.run_for(2)
    first = env.gw.intents[0]
    oid = next(r.order_id for r in env.gw.records.values()
               if r.intent_id == first.intent_id)
    assert oid is not None
    # Fill it completely -> refilled (same side) shortly after.
    n_before = len(env.gw.intents)
    env.bus.publish_nowait(FillEvent(fill=Fill(
        order_id=oid, exchange_id="1077", market_id="m1077", side=Side.NO,
        price=round(1 - first.price, 3), quantity=first.quantity,
        executed_at=env.clock.now())))
    await env.run_for(3)
    assert len(env.gw.intents) > n_before
    assert any(a.title.startswith("Bucket filled") for a in env.bot.alerts)
    # FV moves 4 pts -> every resting bucket order is cancelled one by one.
    env.fv.set("1077", 0.05)
    await env.run_for(5)
    assert env.gw.cancels
    assert env.gw.cancel_all_calls == 0
    # Stale FV -> cancel, and no new placement.
    env.fv.set("1077", 0.05, stale_s=120)
    for _ in range(10):
        env.fv.vals["1077"] = (0.05, 1.0, 120.0)
        await env.bot.step()
        env.clock.advance(0.5)
    assert all(o.cancel_requested for o in env.bot.live_orders())


async def test_kill_pauses_cancels_and_resumes() -> None:
    """10-02: a kill used to make the bucket bot EXIT (one-shot task: `sigcup enable` +
    a 9-min restart). Now: its orders are cancelled, nothing is placed while killed,
    and it resumes on KillEvent(active=False), same task."""
    env = Env()
    env.add()
    env.seed()
    await env.run_for(2)
    assert env.bot.live_orders()
    env.bus.publish_nowait(KillEvent(active=True, reason="test", actor="test"))
    await env.bot.step()
    assert env.bot.kill_paused and not env.bot.stopped and env.bot.killed
    n = len(env.gw.intents)
    await env.run_for(20)
    assert not env.bot.live_orders()
    assert len(env.gw.intents) == n  # nothing new while killed
    assert env.gw.cancel_all_calls == 0
    assert "kill switch" in env.bot.status()
    env.bus.publish_nowait(KillEvent(active=False, reason="ok", actor="nate"))
    await env.run_for(5)
    assert not env.bot.kill_paused and not env.bot.stopped
    assert len(env.gw.intents) > n and env.bot.live_orders()
    assert any(a.title == "Sweep buckets resumed" for a in env.bot.alerts)


async def test_kill_poll_pauses_and_resumes() -> None:
    env = Env()
    env.add()
    env.seed()
    killed = [False]
    env.bot.kill_active = lambda: killed[0]
    await env.run_for(2)
    assert env.bot.live_orders()
    killed[0] = True
    await env.run_for(20)
    assert env.bot.kill_paused and not env.bot.live_orders()
    killed[0] = False
    await env.run_for(5)
    assert not env.bot.kill_paused and env.bot.live_orders()


async def test_live_trades_feed_the_model() -> None:
    env = Env()
    env.add()
    for i, p in enumerate((0.05, 0.40, 0.80, 0.99)):
        env.bus.publish_nowait(TradeEvent(trade=Trade(
            trade_id=str(i), sequence=i, exchange_id="1077", market_id="m1077", price=p,
            quantity=5000, executed_at=env.clock.now())))
    await env.run_for(6)
    assert env.bot.live_sweeps == 1
    assert env.bot.model.events(("1077", Side.NO))


async def test_spend_brake() -> None:
    env = Env()
    env.add()
    env.bot.spend.append((env.clock.now(), 40_000.0))
    env.cash = 5_000.0
    assert env.bot._check_brake(env.clock.now(), env.cash)
    assert any("spend brake ON" in a.title for a in env.bot.alerts)


async def test_submit_forecast_alerts_and_places(tmp_path: Path) -> None:
    env = Env()
    env.add()
    res = env.bot.submit_forecast(_fc(confidence=0.9))
    assert res["ok"] and "pre-position" in res["action"]
    bad = env.bot.submit_forecast(_fc(exchange_id=4))
    assert not bad["ok"] and "unknown exchange" in bad["error"]
    titles = [a.title for a in env.bot.alerts]
    assert "Sweep forecast received" in titles and "Sweep forecast REJECTED" in titles
    env.clock.advance(30)  # inside the 60 s lead
    await env.run_for(3)
    assert env.gw.intents
    assert any(a.title == "Sweep forecast acted on" for a in env.bot.alerts)
    assert all(i.side is Side.NO for i in env.gw.intents)


async def test_forecast_file_input(tmp_path: Path) -> None:
    p = tmp_path / "sweeps.jsonl"
    p.write_text(json.dumps(_fc()) + "\n" + json.dumps(_fc(exchange_id=4)) + "\n")
    env = Env(BucketConfig(forecast_path=p, size_model="shares"))
    env.add()
    await env.bot.step()
    assert env.bot.forecasts.received == 1 and env.bot.forecasts.rejected == 1


async def test_seed_rows_builds_model() -> None:
    env = Env()
    rows = [{"ts": T0 + timedelta(milliseconds=i), "trade_id": i, "exchange_id": "1077",
             "market_id": "m1077", "price": p, "quantity": 4000}
            for i, p in enumerate((0.05, 0.4, 0.9))]
    fvs = [{"ts": T0 - timedelta(minutes=1), "exchange_id": "1077", "p": 0.01}]
    n = env.bot.seed_rows(rows, fvs, since=T0 - timedelta(hours=12), now=T0)
    assert n == 1 and len(env.bot.model) == 1


class SeedStorage:
    """``storage.fetch`` for the seed: the ``fail_on``-th call times out (the pool's
    10 s command timeout at a busy startup, 10-02 07:30 and 10:14 UTC)."""

    def __init__(self, trades: list[dict[str, Any]], fvs: list[dict[str, Any]],
                 fail_on: set[int]) -> None:
        self.trades, self.fvs, self.fail_on = trades, fvs, fail_on
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        table = "fair_values" if "fair_values" in sql else "trades"
        self.calls.append((table, args))
        if len(self.calls) in self.fail_on:
            raise TimeoutError
        if table == "fair_values":
            return [r for r in self.fvs if args[0] <= r["ts"] < args[1]]
        return [r for r in self.trades if r["ts"] >= args[0]]


def _seed_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Two sweeps on 1077: 60 and 30 minutes before T0 (fair 0.01 a minute earlier)."""
    trades, fvs = [], []
    for k, back in enumerate((60, 30)):
        t = T0 - timedelta(minutes=back)
        trades += [{"ts": t + timedelta(milliseconds=i), "trade_id": 100 * k + i,
                    "exchange_id": "1077", "market_id": "m1077", "price": p,
                    "quantity": 4000} for i, p in enumerate((0.05, 0.4, 0.9))]
        fvs.append({"ts": t - timedelta(minutes=1), "exchange_id": "1077", "p": 0.01})
    return trades, fvs


def _seed_env(fail_on: set[int]) -> tuple[Env, SeedStorage]:
    env = Env(BucketConfig(size_model="shares", min_write_spacing_s=0.1,
                           reprice_min_age_s=0.0, seed_retry_s=0.01, **OLD))
    st = SeedStorage(*_seed_data(), fail_on=fail_on)
    env.bot.storage = st
    return env, st


async def test_seed_failure_is_retried_in_background_and_merges_with_live_sweeps() -> None:
    # Two fair-value chunks read; the third times out at 15, 7.5 and 3.75 minutes (the
    # immediate half-length retries, down to the 3-minute floor), so the attempt fails.
    env, st = _seed_env(fail_on={3, 4, 5})
    bot = env.bot
    assert await bot.seed() == 0
    assert not bot.seed_ok and len(bot.model) == 0 and bot.seed_attempts == 1
    assert bot.model.start == T0  # observing from now: no history yet
    # Meanwhile the live detector adds the T0-30min sweep (its start a hair off the
    # offline replay's) and a newer one.
    assert bot.model.add(ev(ts=T0 - timedelta(minutes=30) + timedelta(milliseconds=2)))
    assert bot.model.add(ev(ts=T0 - timedelta(minutes=5)))
    bot.live_sweeps = 2
    await asyncio.wait_for(bot._seed_retry_loop(), 5)
    assert bot.seed_ok and bot.seed_attempts == 2 and bot.seed_error is None
    # Only the T0-60min sweep is new: the T0-30min one is the live sweep seen again.
    assert bot.seeded == 1 and len(bot.model) == 3
    assert [e.ts for e in bot.model.events()] == sorted(e.ts for e in bot.model.events())
    # History now counts from the seed: the first stored trade (T0 - 60 min), not the
    # start of the 30 h window, which has no data before it.
    assert bot.model.start == T0 - timedelta(minutes=60)
    # 15-minute fair-value chunks over 30 h = 120; the retry resumed at the failed chunk
    # instead of re-reading the first two; trades are read once, at the end.
    fv_calls = [a for tbl, a in st.calls if tbl == "fair_values"]
    assert bot.seed_chunk_splits == 2
    assert len(fv_calls) == 123 and len({lo for lo, _ in fv_calls}) == 120
    assert [tbl for tbl, _ in st.calls].count("trades") == 1
    assert all(hi - lo <= timedelta(minutes=15) for lo, hi in fv_calls)
    titles = [a.title for a in bot.alerts]
    assert titles.count("Sweep buckets seeded") == 1
    assert bot.summary()["model"]["seed_ok"] is True


async def test_slow_seed_chunk_is_split_and_retried_at_once() -> None:
    """2026-10-02: a 15-minute chunk over the 10 s timeout is re-read at half length
    in the same attempt (no 60 s wait, no retry attempt used); the next chunk is full
    length again and nothing is skipped or read twice."""
    env, st = _seed_env(fail_on={3})
    bot = env.bot
    assert await bot.seed() == 2
    assert bot.seed_ok and bot.seed_attempts == 1 and bot.seed_chunk_splits == 1
    fv_calls = [a for tbl, a in st.calls if tbl == "fair_values"]
    ok = fv_calls[:2] + fv_calls[3:]  # the failed call is index 2
    assert fv_calls[3] == (fv_calls[2][0], fv_calls[2][0] + timedelta(minutes=7.5))
    assert fv_calls[4][1] - fv_calls[4][0] == timedelta(minutes=15)
    assert all(a[1] == b[0] for a, b in itertools.pairwise(ok))  # contiguous
    assert ok[0][0] == T0 - timedelta(hours=30) and ok[-1][1] == T0
    # Rollback value: floor = chunk length -> never split, the attempt fails as before.
    env2, _ = _seed_env(fail_on={3})
    env2.bot.cfg = env2.bot.cfg.model_copy(update={"seed_fv_chunk_floor_min": 15.0})
    assert await env2.bot.seed() == 0 and not env2.bot.seed_ok
    assert env2.bot.seed_chunk_splits == 0


def test_default_window_keeps_yesterdays_same_hours() -> None:
    """2026-10-02: seed and model window are 30 h (were 12 h), so at 12:30 ET the model
    still holds yesterday's 13:00-18:00 ET sweeps; observed time starts at the first
    stored trade when the tape begins inside the window."""
    cfg = BucketConfig(**OLD)
    assert cfg.seed_hours == 30.0 and cfg.model.history_h == 30.0
    env = Env(cfg)
    now = datetime(2026, 10, 2, 16, 30, tzinfo=UTC)  # 12:30 ET
    env.clock.advance((now - env.clock.now()).total_seconds())
    since = now - timedelta(hours=cfg.seed_hours)
    tape_start = datetime(2026, 10, 1, 17, 26, tzinfo=UTC)  # 13:26 ET 10-01
    rows: list[dict[str, Any]] = [{"ts": tape_start, "trade_id": 1, "exchange_id": "1077",
                                   "market_id": "m1077", "price": 0.012, "quantity": 10}]
    fvs: list[dict[str, Any]] = []
    for k, t in enumerate((datetime(2026, 10, 1, 19, 5, tzinfo=UTC),    # 15:05 ET 10-01
                           datetime(2026, 10, 1, 21, 40, tzinfo=UTC))):  # 17:40 ET 10-01
        rows += [{"ts": t + timedelta(milliseconds=i), "trade_id": 100 * (k + 1) + i,
                  "exchange_id": "1077", "market_id": "m1077", "price": p,
                  "quantity": 4000} for i, p in enumerate((0.05, 0.4, 0.9))]
        fvs.append({"ts": t - timedelta(minutes=1), "exchange_id": "1077", "p": 0.01})
    fvs.append({"ts": tape_start - timedelta(minutes=1), "exchange_id": "1077", "p": 0.01})
    assert env.bot.seed_rows(rows, fvs, since=since, now=now) == 2
    m = env.bot.model
    assert m.prune(now) == 0 and len(m) == 2  # 19-21.5 h old: kept (12 h dropped both)
    assert m.start == tape_start
    assert m.observed_hours(now) == pytest.approx(23.0 + 4 / 60)  # not 30
    # Rate per hour = (n + prior) / (observed + prior hours) x hour factor: 2 sweeps
    # over ~23 h, not over 30 h.
    key = ("1077", Side.NO)
    hours = m.observed_hours(now)
    rbar = 2 / hours / 2
    assert m.rate(key, now, 2) == pytest.approx(
        (2 + 2.0 * rbar) / (hours + 2.0) * m.hod_factor(now))
    # The old window is still one config away (rollback).
    old = SweepModel(SweepModelConfig(history_h=12.0))
    for e in m.events():
        old.add(e)
    assert old.prune(now) == 2


def test_hod_factor_uses_yesterdays_same_hour_with_30h_window() -> None:
    """At 15:30 ET the 30 h window holds yesterday's 15:00-16:00 ET: a busy hour then
    raises the factor above 1; a 12 h window has no evidence for that hour."""
    now = datetime(2026, 10, 2, 19, 30, tzinfo=UTC)  # 15:30 ET
    evs = [ev(ts=datetime(2026, 10, 1, 19, 0, tzinfo=UTC) + timedelta(minutes=3 * i))
           for i in range(12)]  # 12 sweeps 15:00-15:36 ET yesterday
    evs += [ev(ts=datetime(2026, 10, 2, 8, 0, tzinfo=UTC) + timedelta(hours=i))
            for i in range(6)]  # a thin night and morning
    wide, narrow = SweepModel(SweepModelConfig()), SweepModel(SweepModelConfig(history_h=12.0))
    for m in (wide, narrow):
        m.observe_from(datetime(2026, 10, 1, 17, 26, tzinfo=UTC))
        for e in evs:
            m.add(e)
        m.prune(now)
    assert len(wide) == 18 and len(narrow) == 6
    assert wide.hod_factor(now) > 1.5
    assert narrow.hod_factor(now) < 1.0


# --------------------------------------------------------------------------------------
# Trades read late over REST while the feed is silent (2026-10-02)
# --------------------------------------------------------------------------------------


def _polled(env: Env, ago_s: float, *, ex: str = "1077", base: int = 0,
            prices: Sequence[float] = (0.05, 0.40, 0.80, 0.99)) -> list[Trade]:
    t = env.clock.now() - timedelta(seconds=ago_s)
    return [Trade(trade_id=str(base + i), sequence=base + i, exchange_id=ex,
                  market_id=f"m{ex}", price=p, quantity=5000,
                  executed_at=t + timedelta(milliseconds=10 * i))
            for i, p in enumerate(prices)]


async def test_polled_trades_reach_the_detector_by_execution_time() -> None:
    env = Env()
    env.add()
    bot = env.bot
    key = ("1077", Side.NO)
    # A sweep that happened 4 minutes ago, handed over newest first (as REST returns it).
    assert bot.on_polled_trades(list(reversed(_polled(env, 240)))) == 4
    t_exec = env.clock.now() - timedelta(seconds=240)
    await env.run_for(6)
    assert bot.live_sweeps == 1 and bot.polled_trades == 4
    (sweep,) = bot.model.events(key)
    assert sweep.ts == t_exec  # stamped with the execution time, not the arrival
    assert sweep.reach == pytest.approx(0.98) and sweep.shares == 20_000
    assert bot.model.hot(key, env.clock.now())  # 4 min old: inside the 15-minute window
    # ... and the boost ends 15 minutes after the EXECUTION, not after the arrival.
    assert not bot.model.hot(key, t_exec + timedelta(seconds=901))
    assert bot.summary()["model"]["polled_trades"] == 4


async def test_polled_sweep_older_than_the_hot_window_only_updates_the_model() -> None:
    env = Env()
    env.add()
    bot = env.bot
    key = ("1077", Side.NO)
    n_keys = 2
    bot.model.observe_from(env.clock.now() - timedelta(hours=5))
    before = bot.model.rate(key, env.clock.now(), n_keys)
    assert bot.on_polled_trades(_polled(env, 20 * 60)) == 4  # 20 minutes late
    await env.run_for(6)
    now = env.clock.now()
    assert bot.live_sweeps == 1 and len(bot.model.events(key)) == 1
    assert not bot.model.hot(key, now)  # no hot boost for a stale sweep
    after = bot.model.rate(key, now, n_keys)
    assert after > before  # but the base rate learned it
    assert after < bot.model.cluster_p() / (bot.cfg.model.cluster_window_s / 3600.0)


async def test_polled_trades_dedupe_against_the_feed_both_ways_and_age_cap() -> None:
    env = Env()
    env.add()
    env.add("1076")
    bot = env.bot
    trades = _polled(env, 120)
    assert bot.on_polled_trades(trades) == 4
    # The feed delivers the same prints late (same ids): ignored.
    for t in trades:
        env.bus.publish_nowait(TradeEvent(trade=t))
    # Feed first, poller second, on another exchange.
    other = _polled(env, 1, ex="1076", base=50)
    for t in other:
        env.bus.publish_nowait(TradeEvent(trade=t))
    await env.run_for(1)
    assert bot.on_polled_trades(other) == 0
    assert bot.on_polled_trades(trades) == 0  # a second visit re-reads the overlap
    await env.run_for(6)
    assert bot.live_sweeps == 2 and bot.dup_trades == 12
    assert len(bot.model.events(("1077", Side.NO))) == 1
    assert len(bot.model.events(("1076", Side.NO))) == 1
    # Older than polled_trade_max_age_s (2 h): left to the next seed.
    assert bot.on_polled_trades(_polled(env, 3 * 3600, base=900)) == 0
    assert bot.polled_too_old == 4
    await env.run_for(6)
    assert bot.live_sweeps == 2


async def test_polled_trades_switch_off_and_stopped_bot() -> None:
    env = Env(BucketConfig(size_model="shares", min_write_spacing_s=0.1,
                           reprice_min_age_s=0.0, polled_trades_enabled=False, **OLD))
    env.add()
    assert env.bot.on_polled_trades(_polled(env, 60)) == 0
    await env.run_for(6)
    assert env.bot.live_sweeps == 0 and len(env.bot.model) == 0
    env2 = Env()
    env2.add()
    env2.bot.stopped = True
    assert env2.bot.on_polled_trades(_polled(env2, 60)) == 0


async def test_run_retries_failed_seed_without_blocking_the_loop() -> None:
    env, _ = _seed_env(fail_on={1, 2, 3})
    bot = env.bot
    steps = 0

    async def step() -> None:  # the run loop keeps stepping while the seed is retried
        nonlocal steps
        steps += 1
        await asyncio.sleep(0.01)
        if bot.seed_ok or steps > 300:
            bot.stopped = True

    bot.step = step  # type: ignore[method-assign]
    await asyncio.wait_for(bot.run(), 10)
    assert bot.seed_ok and bot.seed_attempts == 2 and steps >= 1
    assert bot.seeded == 2 and len(bot.model) == 2


async def test_seed_retry_gives_up_after_configured_attempts() -> None:
    env, _ = _seed_env(fail_on=set(range(1, 100)))
    bot = env.bot
    bot.cfg = bot.cfg.model_copy(update={"seed_retry_attempts": 2})
    await bot.seed()
    await asyncio.wait_for(bot._seed_retry_loop(), 5)
    assert not bot.seed_ok and bot.seed_attempts == 3
    assert "Sweep buckets: model seed failed" in [a.title for a in bot.alerts]


# --------------------------------------------------------------------------------------
# High-confidence forecast exemption (Nate 10-02 ~03:45 ET)
# --------------------------------------------------------------------------------------


def _hc_planner(thr: float | None, cfg: BucketConfig | None = None) -> BucketPlanner:
    m = SweepModel(SweepModelConfig(hod_prior=1e9))
    m.observe_from(T0 - timedelta(hours=2))
    return BucketPlanner(cfg or BucketConfig(size_model="shares"), m, ForecastBook(),
                         lambda: thr)


def test_high_conf_sizing_full_cash_and_no_fv_confidence_shrink() -> None:
    b = book("1077", [], [(0.02, 1000)])
    at = T0 + timedelta(minutes=2)
    f = parse_forecast(_fc(confidence=0.9), now=T0, mappings=_maps())
    # Exemption on (threshold 0.8): 100% of cash, even at FV confidence 0.75.
    pl = _hc_planner(0.8)
    pl.forecasts.add(f)
    for conf in (1.0, 0.75):
        best = pl.best(_si(b, conf=conf), cash=50_000, now=at, n_keys=10)
        assert isinstance(best, Candidate) and best.high_conf
        assert best.price == pytest.approx(0.705)
        assert best.cost > 0.8 * 50_000 and best.cost <= 50_000 + 1e-6
        assert best.qty <= 90_000  # never more than the forecast's expected size
    # high_conf_cash_fraction is the knob.
    pl = _hc_planner(0.8, BucketConfig(size_model="shares", high_conf_cash_fraction=0.9))
    pl.forecasts.add(f)
    best = pl.best(_si(b), cash=50_000, now=at, n_keys=10)
    assert isinstance(best, Candidate) and 40_000 < best.cost <= 45_000 + 1e-6
    # Below the threshold, exemption off (None) or unwired: exactly today's sizing.
    for thr in (0.95, None):
        pl = _hc_planner(thr)
        pl.forecasts.add(f)
        full = pl.best(_si(b), cash=50_000, now=at, n_keys=10)
        assert isinstance(full, Candidate) and not full.high_conf
        assert full.cost <= 0.8 * 50_000 + 1e-6
        half = pl.best(_si(b, conf=0.75), cash=50_000, now=at, n_keys=10)
        assert isinstance(half, Candidate) and half.cost <= 0.4 * 50_000 + 1e-6
    # Outside the window nothing is high-confidence.
    pl = _hc_planner(0.8)
    pl.forecasts.add(f)
    assert pl.best(_si(b), cash=50_000, now=T0 - timedelta(minutes=5), n_keys=10) in (
        "no_candidate", "no_ev")


def test_high_conf_allocate_first_and_outside_max_buckets() -> None:
    pl = _planner(BucketConfig(min_ev_per_hour=50, min_bucket_cost=100, max_buckets=1))
    hc = Candidate("9", "m9", "9", Side.NO, 0.10, 50_000, 0.01, 1.0, 0.89, 0, 0, 1.0, 1.0,
                   50_000.0, 100.0, 0.0, ("f",), high_conf=True)
    funded, unfunded = pl.allocate([_cand("1", 0.10, 50_000, 900), hc,
                                    _cand("2", 0.10, 50_000, 800)], budget=7_000)
    # High-confidence first (5k) although its EV/h is lowest; #1 gets the 2k left; #2 is
    # over max_buckets (the high-confidence bucket does not count). Budget still binds.
    assert [c.exchange_id for c in funded] == ["9", "1"]
    assert funded[1].qty == 20_000 and [c.exchange_id for c in unfunded] == ["2"]


def test_forecast_confidence_lookup_window() -> None:
    env = Env()
    env.add()
    assert env.bot.submit_forecast(_fc(confidence=0.9))["ok"]  # window T0+1m .. T0+16m
    fc = env.bot.forecast_confidence
    # Lead is 120 s since 10-02 (was 60): the window opens at T0 + 1 min.
    assert fc("1077", Side.NO, T0 - timedelta(seconds=61)) is None  # before the lead
    assert fc("1077", Side.NO, T0 - timedelta(seconds=60)) == pytest.approx(0.9)  # starts
    assert fc("1077", Side.YES, T0 + timedelta(minutes=2)) is None  # the sweeper's side
    assert fc("1076", Side.NO, T0 + timedelta(minutes=2)) is None
    assert fc("1077", Side.NO, T0 + timedelta(minutes=16)) is None  # window_end excluded
    env.hc_threshold = 0.8
    assert env.bot.high_conf_now(("1077", Side.NO), T0 + timedelta(minutes=2))
    assert not env.bot.high_conf_now(("1077", Side.NO), T0 + timedelta(minutes=16))
    env.hc_threshold = 0.95
    assert not env.bot.high_conf_now(("1077", Side.NO), T0 + timedelta(minutes=2))


async def test_high_conf_bot_one_order_full_cash_ignores_race_room_and_brake() -> None:
    env = Env()
    env.hc_threshold = 0.8
    env.bot._race_rooms = lambda: _RaceRoom(0.0)  # race at its cap
    env.add()
    assert env.bot.submit_forecast(_fc(confidence=0.9))["ok"]
    env.bot.spend.append((env.clock.now(), 400_000.0))  # spend brake ON
    env.clock.advance(30)  # inside the 60 s lead
    await env.run_for(3)
    assert env.bot.brake
    ints = env.gw.intents
    assert len(ints) == 1, env.bot.summary()  # one order, not split at 15k
    i = ints[0]
    assert i.strategy == "bucket" and i.side is Side.NO and i.min_edge == pytest.approx(0.20)
    assert 0.8 * 50_000 < i.max_cost <= 50_000 + 1e-6
    assert "HIGH-CONF" in i.reason
    assert env.bot.high_conf_orders == 1 and env.bot.summary()["targets"][0]["high_conf"]
    # After the window the oversized bucket is cancelled.
    env.clock.advance(16 * 60)
    await env.run_for(3)
    assert env.gw.cancels, env.bot.summary()


async def test_below_threshold_forecast_behaves_as_before() -> None:
    """Same setup, threshold above the forecast's confidence (and exemption off): the
    race room and the spend brake hold the bucket back, and orders stay <= 15k."""
    for thr in (0.95, None):
        env = Env()
        env.hc_threshold = thr
        env.bot._race_rooms = lambda: _RaceRoom(0.0)
        env.add()
        assert env.bot.submit_forecast(_fc(confidence=0.9))["ok"]
        env.clock.advance(30)
        await env.run_for(3)
        assert env.gw.intents == [] and env.bot.race_capped > 0
        env2 = Env()
        env2.hc_threshold = thr
        env2.add()
        assert env2.bot.submit_forecast(_fc(confidence=0.9))["ok"]
        env2.bot.spend.append((env2.clock.now(), 400_000.0))
        env2.clock.advance(30)
        await env2.run_for(3)
        assert env2.bot.brake and env2.gw.intents == []
        env3 = Env()
        env3.hc_threshold = thr
        env3.add()
        assert env3.bot.submit_forecast(_fc(confidence=0.9))["ok"]
        env3.clock.advance(30)
        await env3.run_for(3)
        ints = env3.gw.intents
        assert ints and all(i.max_cost <= 15_000 + 1e-6 for i in ints)
        assert sum(i.max_cost for i in ints) <= 0.8 * 50_000 + 1e-6
        assert all("HIGH-CONF" not in i.reason for i in ints)


# --------------------------------------------------------------------------------------
# Control API
# --------------------------------------------------------------------------------------


async def test_control_api_sweep_forecast_endpoint(tmp_path: Path) -> None:
    from sigcup.ops.control_api import TOKEN_HEADER, create_app

    got: list[dict[str, Any]] = []

    async def handler(body: dict[str, Any]) -> dict[str, Any]:
        got.append(body)
        return {"ok": body.get("confidence", 0) <= 1, "error": "bad"}

    api = create_app(kill_switch=object(), token="tok",  # type: ignore[arg-type]
                     sweep_forecast=handler)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api),
                                 base_url="http://t") as c:
        r = await c.post("/sweep_forecast", json=_fc())
        assert r.status_code == 401
        r = await c.post("/sweep_forecast", json=_fc(), headers={TOKEN_HEADER: "tok"})
        assert r.status_code == 200 and r.json()["ok"]
        r = await c.post("/sweep_forecast", json=_fc(confidence=3),
                         headers={TOKEN_HEADER: "tok"})
        assert r.status_code == 422
    assert len(got) == 2


# --------------------------------------------------------------------------------------
# End to end against the mock SIG server
# --------------------------------------------------------------------------------------


async def test_e2e_mock_forecast_bucket_catches_sweep(tmp_path: Path) -> None:
    from sigcup.app import App, AppOptions, mock_settings
    from sigcup.mock.engine import ParsedOrder
    from sigcup.mock.scenario import build_scenario, mock_state_for
    from sigcup.mock.server import ME, create_app

    sc = build_scenario(open_in_s=-60.0, plan=((0.30, 0.30), (0.50, 0.50)))
    state = mock_state_for(sc)
    for leg in sc.legs:
        state.engine.requote(leg.exchange_id, leg.ext_fv, spread=0.04, levels=1, depth=1000)
    settings = mock_settings("http://mock/api/v1",
                             state_file=str(tmp_path / "kill_switch.json"))
    bcfg = BucketConfig(fixed_cash=20_000.0, size_model="shares", tick_s=0.05,
                        min_write_spacing_s=0.05)
    opts = AppOptions(
        target="mock", mode=ExecMode.LIVE, live_strategies=frozenset({"bucket"}),
        bots=frozenset({"bucket"}), storage="memory",
        transport=httpx.ASGITransport(app=create_app(state)), control_api=False,
        telegram=False, heartbeat=False, reads_per_min=6_000, seed_reads_per_min=6_000,
        install_signal_handlers=False, mapping=sc.mapping, open_at=sc.open_at,
        sniper_report_path=None, rest_fill_poll_s=0.3, loss_tick_s=1.0,
        bucket_config=bcfg,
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
        bot = app.sweep_buckets
        assert bot is not None and app.key_roles["bucket"] == ["extra4"]
        assert app.effective_modes()["bucket"] == "live"
        a = sc.legs[0]  # fair 0.30
        now = app.clock.now()
        res = await app.sweep_forecast({
            "exchange_id": a.exchange_id, "side": "YES",
            "window_start": now.isoformat(),
            "window_end": (now + timedelta(minutes=10)).isoformat(),
            "expected_size": 3000, "max_price": 0.90, "confidence": 0.8,
            "source": "test"})
        assert res["ok"], res
        # NO bucket one tick in front of the reach price: NO 0.105 (= YES ask 0.895).
        await wait_for(lambda: any(o.exchange_id == a.exchange_id and o.side == "no"
                                   for o in mine()))
        o = next(o for o in mine() if o.exchange_id == a.exchange_id and o.side == "no")
        assert o.price == pytest.approx(0.105)
        # A sweeper market-buys YES through the MM's 1,000 and into our bucket.
        state.engine.place("counterparty-0001", ParsedOrder(
            a.exchange_id, "yes", "buy", 1000 + 2000, None, None), enforce_open=False)
        await wait_for(lambda: bot.markouts.fills != [])
        assert state.engine.net_quantity(ME, a.exchange_id) < 0  # we hold NO
        # Confidence 0.8 = the high-confidence exemption, wired through the real app:
        # the bot reads the threshold from the risk limits, the risk manager asks the
        # bot's forecast store.
        assert bot.summary()["high_conf_threshold"] == pytest.approx(0.8)
        assert bot.high_conf_orders >= 1
        assert app.manager is not None
        assert app.manager._forecast_confidence == bot.forecast_confidence
        assert any(t.startswith("Bucket filled") for t in (x.title for x in bot.alerts))
    finally:
        await sc.stop_quotes()
        await app.shutdown()
