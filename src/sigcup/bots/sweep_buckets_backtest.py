"""Offline backtest of the sweep-bucket placement policy.

    python -m sigcup.bots.sweep_buckets backtest --data data/research/sweeps \
        [--cash 70000] [--out reports/sweep-buckets-backtest-2026-10-01.md]

Replays a day of trades, fair values and (top-5) book snapshots against
``BucketPlanner``: the same EV placement, cash sizing, hysteresis and forecast logic the
live bot uses. Read-only; nothing here trades.

Simulation rules (conservative where a choice was needed):

- Sweeps: the live detector definition (``SweepModelConfig``) on the recorded trades.
- Model: WALK-FORWARD by default. A sweep enters the model only ``detect_delay_s`` after
  it ended (what the live bot would know); "in-sample" fits on the whole day first (an
  optimistic upper bound).
- Placement: a full plan every ``full_plan_s``; the swept exchange is re-planned
  ``detect_delay_s + refill_delay_s`` after each sweep (refill); a forecast's exchange is
  re-planned when its window opens (lead included). Order placement / cancel latency and
  the write budget are ignored (orders counted to show the write load).
- Fill of OUR bucket at catch-side price q by a recorded sweep: every print at a price
  better than OR EQUAL to q happened ahead of us (same-price competitors keep time
  priority); we get what the sweep took from strictly deeper levels: those shares
  ("shares" model, the headline) or those dollars at our price ("dollars" model: the
  sweeper spends a dollar amount). Capped by the bucket's remaining size and by cash
  (SIG shrinks resting orders to fit the balance). Cash only goes down (positions are
  held; the recycler is not modelled).
- Perfect-foresight forecast: every sweep that reaches >= ``min_through`` past fair is
  forecast exactly (side, size, deepest price, confidence 1) for a window from the sweep
  start to 30 s after it, delivered ``forecast_lead_s`` before.
- Books are top-5 only offline, so deep competitor buckets are invisible to the
  PLANNER's depth-ahead estimate (the live bot reads full pushed books). The fill rule
  uses the actual prints, so measured fills do not depend on that.

Near ladder (2026-10-02, ``--near-compare``; scenarios with ``near=True``): the levels of
``near_ladder_levels`` (reference = worse of fair and the recorded book's mid) on up to
``near_max_exchanges`` exchanges, re-planned every ``near_plan_s``, re-priced by the live
rule (reference moved >= 2 pts and the order >= 120 s old, or < 3 pts through fair).
Fill events are every burst that printed >= ``near_min_through_fair`` past fair. One
sweep is walked ONCE across the near levels and the deep bucket on that side (what a
nearer order of ours takes is no longer there for a deeper one); for a single order the
walk equals the rule above. The test budget (fills per hour, cost held; nothing is sold
in the simulation, so "held" = everything filled) stops the ladder ``near_cancel_s``
after it is reached. Not modelled: the per-exchange markout stop, write pacing, the
verified-mapping filter, the recycler. Deep-bucket numbers in a near scenario can differ
slightly from the plain scenarios because the fill events are cut at 5 pts, not 20.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import heapq
import io
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from sigcup.bots.sweep_buckets import (
    EPS,
    BucketConfig,
    BucketPlanner,
    Candidate,
    ForecastBook,
    SideInput,
    SideKey,
    SizeModel,
    SweepEvent,
    SweepForecast,
    SweepModel,
    depth_ahead,
    events_from_prints,
    fair_lookup,
    near_ladder_levels,
    sig_mid,
)
from sigcup.core.clock import ET
from sigcup.core.config import PROJECT_ROOT
from sigcup.core.models import MIN_PRICE, BookLevel, OrderBook, Side, round_to_tick
from sigcup.ops.flow_intel import Print

DEFAULT_OUT = PROJECT_ROOT / "reports" / "sweep-buckets-backtest-2026-10-01.md"


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------


def _open(d: Path, *names: str) -> io.TextIOBase | None:
    for n in names:
        for cand in (d / n, d / f"{n}.gz"):
            if cand.exists():
                if cand.suffix == ".gz":
                    return io.TextIOWrapper(gzip.open(cand, "rb"), encoding="utf-8")
                return cand.open(encoding="utf-8")
    return None


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


@dataclass
class BtData:
    prints: list[Print]
    fv: dict[str, list[tuple[datetime, float, float]]]  # ex -> (ts, p, confidence)
    books: dict[str, list[tuple[datetime, str, str]]]  # ex -> (ts, bids json, asks json)
    markets: dict[str, str]  # ex -> market id
    titles: dict[str, str]
    t0: datetime
    t1: datetime


def load_data(d: Path) -> BtData:
    fh = _open(d, "sweeps_trades.csv", "trades.csv")
    if fh is None:
        raise SystemExit(f"no trades csv in {d}")
    prints: list[Print] = []
    markets: dict[str, str] = {}
    with fh:
        for r in csv.DictReader(fh):
            prints.append(Print(r["exchange_id"], r["market_id"], float(r["price"]),
                                float(r["quantity"]), _ts(r["ts"]), None,
                                r.get("trade_id") or None))
            markets[r["exchange_id"]] = r["market_id"]
    prints.sort(key=lambda p: p.ts)
    fv: dict[str, list[tuple[datetime, float, float]]] = defaultdict(list)
    fh = _open(d, "sweeps_fair_values.csv", "fair_values.csv", "fvs.csv")
    if fh is None:
        raise SystemExit(f"no fair values csv in {d}")
    with fh:
        for r in csv.DictReader(fh):
            conf = float(r["confidence"]) if r.get("confidence") else 1.0
            fv[r["exchange_id"]].append((_ts(r["ts"]), float(r["p"]), conf))
    for v in fv.values():
        v.sort(key=lambda x: x[0])
    books: dict[str, list[tuple[datetime, str, str]]] = defaultdict(list)
    fh = _open(d, "sweeps_books.csv", "books.csv")
    if fh is not None:
        with fh:
            for r in csv.DictReader(fh):
                books[r["exchange_id"]].append((_ts(r["ts"]), r["bids"], r["asks"]))
                markets.setdefault(r["exchange_id"], r["market_id"])
        for b in books.values():
            b.sort(key=lambda x: x[0])
    titles: dict[str, str] = {}
    rm = PROJECT_ROOT / "data" / "mappings" / "race_map.csv"
    if rm.exists():
        with rm.open(encoding="utf-8") as f2:
            for r in csv.DictReader(f2):
                ex = r.get("sig_exchange_id") or ""
                if ex and r.get("title"):
                    titles[ex] = r["title"]
    t0 = prints[0].ts if prints else datetime.now().astimezone()
    t1 = prints[-1].ts if prints else t0
    return BtData(prints, dict(fv), dict(books), markets, titles, t0, t1)


def _levels(js: str) -> list[BookLevel]:
    out = []
    for pq in json.loads(js or "[]"):
        if isinstance(pq, dict):
            out.append(BookLevel(price=float(pq["price"]), quantity=float(pq["quantity"])))
        else:
            out.append(BookLevel(price=float(pq[0]), quantity=float(pq[1])))
    return out


class BookTimeline:
    def __init__(self, books: dict[str, list[tuple[datetime, str, str]]],
                 markets: dict[str, str], max_age_s: float = 300.0) -> None:
        self.books = books
        self.markets = markets
        self.keys = {ex: [t for t, _, _ in v] for ex, v in books.items()}
        self.max_age = timedelta(seconds=max_age_s)
        self._cache: dict[tuple[str, int], OrderBook] = {}

    def get(self, ex: str, t: datetime) -> OrderBook | None:
        ks = self.keys.get(ex)
        if not ks:
            return None
        i = bisect.bisect_right(ks, t) - 1
        if i < 0 or t - ks[i] > self.max_age:
            return None
        hit = self._cache.get((ex, i))
        if hit is None:
            ts, bj, aj = self.books[ex][i]
            hit = OrderBook(exchange_id=ex, market_id=self.markets.get(ex, ""),
                            bids=_levels(bj), asks=_levels(aj), received_at=ts)
            if len(self._cache) > 50_000:
                self._cache.clear()
            self._cache[(ex, i)] = hit
        return hit


class FvTimeline:
    def __init__(self, fv: dict[str, list[tuple[datetime, float, float]]]) -> None:
        self.fv = fv
        self.keys = {ex: [t for t, _, _ in v] for ex, v in fv.items()}

    def at(self, ex: str, t: datetime, max_age_s: float) -> tuple[float, float] | None:
        ks = self.keys.get(ex)
        if not ks:
            return None
        i = bisect.bisect_right(ks, t) - 1
        if i < 0 or (t - ks[i]).total_seconds() > max_age_s:
            return None
        _, p, c = self.fv[ex][i]
        return p, c


# --------------------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    name: str
    cash: float
    size_model: SizeModel = "shares"
    foresight: bool = False
    in_sample: bool = False
    # Near ladder (2026-10-02). near_hour / near_open: the test budget (None = the
    # config's, inf = no budget); near_caps False = no exchange cap, no resting cap.
    near: bool = False
    near_hour: float | None = None
    near_open: float | None = None
    near_caps: bool = True


@dataclass
class SimFill:
    ts: datetime
    exchange_id: str
    side: Side
    price: float
    qty: float
    fair_side: float
    forecast: bool
    kind: str = "deep"  # "near" = a near-ladder level

    @property
    def cost(self) -> float:
        return self.qty * self.price

    @property
    def gift(self) -> float:
        return self.qty * (self.fair_side - self.price)


@dataclass
class SimBucket:
    cand: Candidate
    remaining: float


@dataclass
class Result:
    scenario: Scenario
    fills: list[SimFill] = field(default_factory=list)
    placements: int = 0
    cancels: int = 0
    peak_resting: float = 0.0
    resting_samples: list[float] = field(default_factory=list)
    cash_end: float = 0.0
    hours: float = 0.0
    seconds: float = 0.0

    @property
    def gift(self) -> float:
        return sum(f.gift for f in self.fills)

    @property
    def capital(self) -> float:
        return sum(f.cost for f in self.fills)

    @property
    def shares(self) -> float:
        return sum(f.qty for f in self.fills)


def fill_against(ev: SweepEvent, price: float, remaining: float, cash: float,
                 size_model: SizeModel) -> float:
    """Shares of our bucket at catch-side ``price`` the recorded sweep ``ev`` fills."""
    deeper = [(p, q) for p, q in ev.levels if p < price - EPS]
    if not deeper or remaining <= 0 or price <= 0:
        return 0.0
    if size_model == "dollars":
        avail = sum(q * (1 - p) for p, q in deeper) / max(1e-9, 1 - price)
    else:
        avail = sum(q for _, q in deeper)
    return max(0.0, min(remaining, avail, math.floor(cash / price + EPS)))


def walk_fills(ev: SweepEvent, orders: Sequence[tuple[float, float, Any]], cash: float,
               size_model: SizeModel) -> list[tuple[Any, float]]:
    """One recorded sweep against SEVERAL of our orders on its catch side: ``orders`` =
    (catch-side price, remaining, tag). Nearest order first; every print at a price
    better than or equal to an order is ahead of it, and what a nearer order of ours
    takes is gone for the deeper ones (the sweeper's shares / dollars are fixed). For
    one order this is ``fill_against``."""
    def unit(px: float) -> float:
        return 1.0 if size_model == "shares" else 1.0 - px

    lv = sorted(ev.levels, key=lambda x: -x[0])
    budget = sum(q * unit(p0) for p0, q in lv)
    out: list[tuple[Any, float]] = []
    i = 0
    for price, rem, tag in sorted(orders, key=lambda o: -o[0]):
        while i < len(lv) and lv[i][0] >= price - EPS:
            budget -= lv[i][1] * unit(lv[i][0])
            i += 1
        if budget <= EPS:
            break
        if rem <= 0 or price <= 0:
            continue
        x = max(0.0, min(rem, budget / max(1e-9, unit(price)),
                         math.floor(cash / price + EPS)))
        if x > 0:
            out.append((tag, x))
            cash -= x * price
            budget -= x * unit(price)
    return out


def opportunity(events: Iterable[SweepEvent], min_through: float) -> tuple[float, float]:
    """(gift, shares) printed >= ``min_through`` past fair across all sweeps."""
    gift = shares = 0.0
    for ev in events:
        fs = ev.fair if ev.catch_side is Side.YES else 1 - ev.fair
        for p, q in ev.levels:
            if fs - p >= min_through - EPS:
                gift += q * (fs - p)
                shares += q
    return gift, shares


def foresight_forecast(ev: SweepEvent, horizon_s: float = 30.0) -> SweepForecast:
    ymax = ev.fair + ev.reach if ev.catch_side is Side.NO else ev.fair - ev.reach
    ymax = min(0.995, max(0.005, ymax))
    return SweepForecast(
        exchange_id=ev.exchange_id, side=ev.sweeper_side, window_start=ev.ts,
        window_end=ev.ts + timedelta(seconds=horizon_s), expected_size=ev.shares,
        max_price=ymax, confidence=1.0, source="perfect_foresight",
        forecast_id=f"pf-{ev.exchange_id}-{ev.catch_side.value}-{ev.ts.isoformat()}",
        received_at=ev.ts, origin="backtest")


class Simulator:
    def __init__(self, data: BtData, cfg: BucketConfig, *, full_plan_s: float = 300.0,
                 detect_delay_s: float = 3.5, fv_max_age_s: float = 120.0) -> None:
        self.data = data
        self.cfg = cfg
        self.full_plan_s = full_plan_s
        self.detect_delay = timedelta(seconds=detect_delay_s)
        self.fv_max_age_s = fv_max_age_s
        self.books = BookTimeline(data.books, data.markets)
        self.fvt = FvTimeline(data.fv)
        fair = fair_lookup({ex: [(t, p) for t, p, _ in v] for ex, v in data.fv.items()})
        # Model events (the live definition) and fill events (any burst >= min_through
        # past fair, even a single deep print: a bucket one tick ahead of it gets filled).
        self.model_events = events_from_prints(data.prints, fair, cfg.model)
        fill_cfg = cfg.model.model_copy(update={"min_move": 0.0,
                                                "min_through": cfg.min_through})
        self.fill_events = events_from_prints(data.prints, fair, fill_cfg)
        self.exchanges = sorted(data.fv)
        self._fair = fair
        self._near_events: list[SweepEvent] | None = None
        self.near_plan_s = 60.0
        self.near_cancel_s = 30.0

    def near_events(self) -> list[SweepEvent]:
        """Bursts that printed >= ``near_min_through_fair`` past fair (near fills)."""
        if self._near_events is None:
            c = self.cfg.model.model_copy(update={
                "min_move": 0.0, "min_through": self.cfg.near_min_through_fair})
            self._near_events = events_from_prints(self.data.prints, self._fair, c)
        return self._near_events

    def end_fair_side(self, ex: str, side: Side) -> float | None:
        v = self.fvt.at(ex, self.data.t1, 1e12)
        if v is None:
            return None
        return v[0] if side is Side.YES else 1.0 - v[0]

    def run(self, sc: Scenario) -> Result:
        started = time.monotonic()
        cfg = self.cfg.model_copy(update={"size_model": sc.size_model})
        model = SweepModel(cfg.model)
        fcb = ForecastBook(cfg.forecast_lead_s)
        planner = BucketPlanner(cfg, model, fcb)
        data = self.data
        res = Result(sc, cash_end=sc.cash)
        cash = sc.cash
        n_keys = 2 * len(self.exchanges)
        model.observe_from(data.t0)
        if sc.in_sample:
            for ev in self.model_events:
                model.add(ev)
            model.start = data.t0

        # Event queue: (time, priority, seq, kind, payload)
        q: list[tuple[datetime, int, int, str, Any]] = []
        seq = 0

        def push(t: datetime, prio: int, kind: str, payload: Any = None) -> None:
            nonlocal seq
            seq += 1
            heapq.heappush(q, (t, prio, seq, kind, payload))

        t = data.t0
        while t <= data.t1:
            push(t, 3, "full", None)
            t += timedelta(seconds=self.full_plan_s)
        near_on = sc.near and cfg.near_ladder_enabled
        if near_on:
            t = data.t0
            while t <= data.t1:
                push(t, 4, "near", None)
                t += timedelta(seconds=self.near_plan_s)
        for ev in (self.near_events() if near_on else self.fill_events):
            push(ev.ts, 0, "sweep", ev)  # fills first at equal time
            if ev.reach < cfg.min_through - EPS:
                continue  # a near-only event: the deep planner does not react to it
            push(ev.ts + self.detect_delay + timedelta(seconds=cfg.refill_delay_s), 2,
                 "reeval", ev.exchange_id)
            if sc.foresight:
                f = foresight_forecast(ev)
                arrive = f.window_start - timedelta(seconds=cfg.forecast_lead_s)
                push(arrive, 1, "forecast", f)
        if not sc.in_sample:
            for ev in self.model_events:
                push(ev.ts + self.detect_delay, 1, "learn", ev)

        cands: dict[SideKey, Candidate] = {}
        resting: dict[SideKey, SimBucket] = {}

        # ---- near ladder state: (key, level) -> [price, remaining, ref_side, placed]
        near_rest: dict[tuple[SideKey, int], list[Any]] = {}
        near_spend: list[tuple[datetime, float]] = []
        near_cum = 0.0
        near_hit: datetime | None = None  # when the test budget was reached
        near_last_fill: dict[SideKey, datetime] = {}
        hour_cap = cfg.near_max_filled_cost_per_hour if sc.near_hour is None else sc.near_hour
        open_cap = cfg.near_max_open_position_cost if sc.near_open is None else sc.near_open
        max_ex = cfg.near_max_exchanges if sc.near_caps else 10**9
        rest_cap = cfg.near_max_resting_cost if sc.near_caps else math.inf

        def near_over(now: datetime) -> bool:
            spent = sum(c for ts, c in near_spend if ts > now - timedelta(hours=1))
            return spent >= hour_cap - EPS or near_cum >= open_cap - EPS

        def plan_near(now: datetime) -> None:
            nonlocal near_hit
            if near_over(now):
                res.cancels += len(near_rest)
                near_rest.clear()
                return
            near_hit = None
            if cash < cfg.min_cash:
                return
            found: dict[str, dict[SideKey, list[Any]]] = {}
            rank: dict[str, tuple[int, int, float, float]] = {}
            carriers = {k[0][0] for k in near_rest}
            for ex in self.exchanges:
                fvv = self.fvt.at(ex, now, self.fv_max_age_s)
                book = self.books.get(ex, now)
                if fvv is None or fvv[1] < cfg.min_confidence - EPS or book is None:
                    continue
                mid = sig_mid(book, None, None, cfg.near_max_mid_spread)
                sides: dict[SideKey, list[Any]] = {}
                gift = depth = 0.0
                for side in (Side.YES, Side.NO):
                    lv = near_ladder_levels(cfg, side, fvv[0], mid)
                    if not lv:
                        continue
                    sides[(ex, side)] = lv
                    gift += sum(e.gift for e in model.events((ex, side)))
                    fs = fvv[0] if side is Side.YES else 1.0 - fvv[0]
                    px = round_to_tick(max(MIN_PRICE, fs - cfg.near_thin_window), "down")
                    depth += depth_ahead(book, side, px).shares
                if sides:
                    found[ex] = sides
                    rank[ex] = (0 if gift > 0 else 1, 0 if ex in carriers else 1, -gift,
                                depth)
            chosen = sorted(found, key=lambda e: rank[e])[:max_ex]
            targets = {k: v for ex in chosen for k, v in found[ex].items()}
            old = timedelta(seconds=cfg.near_reprice_min_age_s)
            for (key, idx), o in list(near_rest.items()):
                tlv = targets.get(key)
                tl = next((x for x in tlv if x.idx == idx), None) if tlv else None
                fvv = self.fvt.at(key[0], now, self.fv_max_age_s)
                gone = tlv is None or fvv is None
                if not gone and fvv is not None:
                    fs = fvv[0] if key[1] is Side.YES else 1.0 - fvv[0]
                    gone = fs - o[0] < cfg.near_cancel_edge - EPS
                if not gone and now - o[3] >= old:
                    gone = tl is None or (
                        abs(tl.ref_side - o[2]) >= cfg.near_reprice_ref_move - EPS
                        and abs(tl.price - o[0]) > EPS)
                if gone:
                    del near_rest[(key, idx)]
                    res.cancels += 1
            room = rest_cap - sum(o[0] * o[1] for o in near_rest.values())
            for ex in chosen:
                for key, lv in found[ex].items():
                    lf = near_last_fill.get(key)
                    if lf is not None and (now - lf).total_seconds() < cfg.near_refill_delay_s:
                        continue
                    for x in lv:
                        if (key, x.idx) in near_rest or x.cost > room + EPS:
                            continue
                        near_rest[(key, x.idx)] = [x.price, float(x.qty), x.ref_side, now]
                        room -= x.cost
                        res.placements += 1
            res.peak_resting = max(res.peak_resting, sum(
                o[0] * o[1] for o in near_rest.values()) + sum(
                b.remaining * b.cand.price for b in resting.values()))

        def evaluate(ex: str, now: datetime) -> None:
            for side in (Side.YES, Side.NO):
                cands.pop((ex, side), None)
            fvv = self.fvt.at(ex, now, self.fv_max_age_s)
            if fvv is None or fvv[1] < cfg.min_confidence - EPS:
                return
            book = self.books.get(ex, now)
            for side in (Side.YES, Side.NO):
                key = (ex, side)
                cur = resting.get(key)
                own = {cur.cand.price: cur.remaining} if cur is not None else {}
                si = SideInput(ex, data.markets.get(ex, ""), data.titles.get(ex, ex), side,
                               fvv[0], fvv[1], book, own,
                               cur.cand.price if cur is not None else None)
                best = planner.best(si, cash=cash, now=now, n_keys=n_keys)
                if not isinstance(best, str):
                    cands[key] = best

        def allocate(now: datetime) -> None:
            if cash < cfg.min_cash:
                for k in list(resting):
                    del resting[k]
                    res.cancels += 1
                return
            budget = cfg.max_total_resting_cash_multiple * cash
            funded, _ = planner.allocate(cands.values(), budget=budget, keep=set(resting))
            targets = {c.key: c for c in funded}
            for k in list(resting):
                tgt = targets.get(k)
                if tgt is None or abs(tgt.price - resting[k].cand.price) > EPS:
                    del resting[k]
                    res.cancels += 1
            for k, c in targets.items():
                cur = resting.get(k)
                if cur is None:
                    resting[k] = SimBucket(c, float(c.qty))
                    res.placements += 1
                elif cur.remaining < (1 - cfg.topup_frac) * c.qty:
                    resting[k] = SimBucket(replace(c), float(c.qty))
                    res.placements += 1
                else:
                    cur.cand = replace(c, qty=cur.cand.qty)
            notional = sum(b.remaining * b.cand.price for b in resting.values())
            res.peak_resting = max(res.peak_resting, notional)
            res.resting_samples.append(notional)

        while q:
            now, _, _, kind, payload = heapq.heappop(q)
            fcb.prune(now)
            if kind == "sweep" and near_on:
                sev = payload
                if near_hit is not None and (
                        now - near_hit).total_seconds() >= self.near_cancel_s:
                    res.cancels += len(near_rest)
                    near_rest.clear()  # the budget-stop cancels have landed
                orders: list[tuple[float, float, Any]] = [
                    (o[0], o[1], k) for k, o in near_rest.items() if k[0] == sev.key]
                b = resting.get(sev.key)
                if b is not None:
                    orders.append((b.cand.price, b.remaining, "deep"))
                fs = sev.fair if sev.catch_side is Side.YES else 1 - sev.fair
                for tag, got in walk_fills(sev, orders, cash, sc.size_model):
                    if tag == "deep":
                        assert b is not None
                        res.fills.append(SimFill(now, sev.exchange_id, sev.catch_side,
                                                 b.cand.price, got, fs,
                                                 bool(b.cand.forecast_ids)))
                        cash -= got * b.cand.price
                        b.remaining -= got
                        if b.remaining <= EPS:
                            del resting[sev.key]
                        continue
                    o = near_rest[tag]
                    res.fills.append(SimFill(now, sev.exchange_id, sev.catch_side, o[0],
                                             got, fs, False, "near"))
                    cash -= got * o[0]
                    near_spend.append((now, got * o[0]))
                    near_cum += got * o[0]
                    near_last_fill[sev.key] = now
                    o[1] -= got
                    if o[1] <= EPS:
                        del near_rest[tag]
                if near_hit is None and near_over(now):
                    near_hit = now
            elif kind == "near":
                plan_near(now)
            elif kind == "sweep":
                sev = payload
                b = resting.get(sev.key)
                if b is not None:
                    got = fill_against(sev, b.cand.price, b.remaining, cash, sc.size_model)
                    if got > 0:
                        fs = sev.fair if sev.catch_side is Side.YES else 1 - sev.fair
                        res.fills.append(SimFill(now, sev.exchange_id, sev.catch_side,
                                                 b.cand.price, got, fs,
                                                 bool(b.cand.forecast_ids)))
                        cash -= got * b.cand.price
                        b.remaining -= got
                        if b.remaining <= EPS:
                            del resting[sev.key]
            elif kind == "learn":
                model.add(payload)
            elif kind == "forecast":
                fc: SweepForecast = payload
                fcb.add(fc)
                evaluate(fc.exchange_id, now)
                allocate(now)
            elif kind == "reeval":
                evaluate(payload, now)
                allocate(now)
            elif kind == "full":
                model.prune(now)
                for ex in self.exchanges:
                    evaluate(ex, now)
                allocate(now)
        res.cash_end = cash
        res.hours = (data.t1 - data.t0).total_seconds() / 3600.0
        res.seconds = time.monotonic() - started
        return res


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------


def _money(x: float) -> str:
    return f"{x:,.0f}"


def render_report(sim: Simulator, results: Sequence[Result], *, data_dir: Path) -> str:
    data, cfg = sim.data, sim.cfg
    opp_gift, opp_shares = opportunity(sim.fill_events, cfg.min_through)
    hours = (data.t1 - data.t0).total_seconds() / 3600.0
    lines = [
        "# Sweep Buckets Backtest, 2026-10-01",
        "",
        "*Generated by `python -m sigcup.bots.sweep_buckets backtest --data "
        f"{data_dir}`. Offline replay; nothing here trades.*",
        "",
        "## Plain English",
        "",
        "- **What was tested:** the new sweep-bucket bot's placement rules, replayed over "
        f"today's recorded trades ({len(data.prints):,} prints, "
        f"{data.t0.astimezone(ET):%H:%M}-{data.t1.astimezone(ET):%H:%M} ET, "
        f"{hours:.1f} h). Every time a big buyer swept through the book, we checked "
        "whether our resting bucket would have been hit and how much overpayment "
        "(\"gift\") we would have collected.",
        "- **Honest version (walk-forward):** the bot only knows about sweeps that already "
        "happened, like it would live.",
        "- **Perfect foresight:** we tell the bot exactly when, where and how big each sweep "
        "will be (the ceiling of what Nate's forecast model could add).",
        "- **Conservative fill rule:** anyone resting at our price or better is assumed to "
        "be ahead of us; we only get what the sweep took from deeper levels.",
        "",
        "## The opportunity",
        "",
        f"- Sweeps detected for the model: {len(sim.model_events)}; bursts that printed "
        f">= {cfg.min_through:.0%} past fair (fill events): {len(sim.fill_events)}.",
        f"- Gift printed >= {cfg.min_through * 100:.0f} pts past fair: "
        f"**{_money(opp_gift)}** on {_money(opp_shares)} shares "
        f"({_money(opp_gift / max(hours, 1e-9))}/h). This is the pool every catcher "
        "competes for.",
        "",
        "## Results",
        "",
        "| Scenario | Start cash | Fills | Shares | Gift captured | Capital used | "
        "Gift / capital | Share of pool | Peak resting | Orders placed / h | Cancels / h |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        cap = r.capital
        lines.append(
            f"| {r.scenario.name} | {_money(r.scenario.cash)} | {len(r.fills)} | "
            f"{_money(r.shares)} | **{_money(r.gift)}** | {_money(cap)} | "
            f"{(r.gift / cap if cap > 0 else 0):.1f}x | "
            f"{(r.gift / opp_gift * 100 if opp_gift > 0 else 0):.1f}% | "
            f"{_money(r.peak_resting)} | {r.placements / max(hours, 1e-9):.0f} | "
            f"{r.cancels / max(hours, 1e-9):.0f} |")
    lines += ["", "Gift / capital = gift captured per SUSQie of cash spent on fills. "
              "Orders/cancels per hour are bucket (re)placements in the simulation; live, "
              "a bucket above the 15k per-order cap is several orders, and one batch write "
              "carries up to 50 orders.", ""]
    for r in results:
        if not r.fills:
            continue
        by_ex: dict[str, float] = defaultdict(float)
        n_ex: Counter[str] = Counter()
        cap_ex: dict[str, float] = defaultdict(float)
        for f in r.fills:
            k = f"{f.exchange_id} {f.side.value.upper()}"
            by_ex[k] += f.gift
            n_ex[k] += 1
            cap_ex[k] += f.cost
        lines += [f"### {r.scenario.name}: where the gift came from", "",
                  "| Exchange / our side | Title | Fills | Gift | Capital |",
                  "|---|---|---|---|---|"]
        for k, g in sorted(by_ex.items(), key=lambda kv: -kv[1])[:8]:
            ex = k.split()[0]
            lines.append(f"| {k} | {data.titles.get(ex, '')} | {n_ex[k]} | {_money(g)} | "
                         f"{_money(cap_ex[k])} |")
        lines.append("")
    lines += [
        "## Settings used",
        "",
        f"- min {cfg.min_through:.2f} through fair; {cfg.cash_fraction_per_bucket:.0%} of cash "
        f"per bucket ({cfg.hot_cash_fraction:.0%} for 15 min after a sweep on that side, "
        f"{cfg.forecast_cash_fraction:.0%} in a forecast window); total resting <= "
        f"{cfg.max_total_resting_cash_multiple:g}x cash; max {cfg.max_buckets} buckets; "
        f"EV floor {cfg.min_ev_per_hour:g}/h.",
        f"- Full re-plan every {sim.full_plan_s:.0f} s; refill "
        f"{sim.detect_delay.total_seconds() + cfg.refill_delay_s:.1f} s after a sweep.",
        "",
        "## Caveats",
        "",
        "- One afternoon of data (6.2 h). Gift fell through the day (research: 15-min "
        "repeat rate 43% -> 29%).",
        "- High variance: a handful of fills (mostly the Rhode Island Senate pair, "
        "1076/1077) carry most of the captured gift. Treat the totals as an order of "
        "magnitude, not a forecast.",
        "- Offline books show only the top 5 levels, so the planner cannot see deep "
        "competitor buckets when choosing a price; live it reads the full book. The fill "
        "rule still uses the real prints.",
        "- We assume our bucket does not change the sweeper's behaviour (the \"shares\" "
        "model: same number of shares; \"dollars\": same amount of money).",
        "- Cash only goes down (no recycling of filled positions), write limits and order "
        "latency are ignored, every exchange with a fair value counts as verified.",
        "- Correlated fills: on one big move several buckets can fill in the same "
        "direction; the live bot's spend brake (75% of cash + spend per hour) is not "
        "modelled here.",
        "",
    ]
    return "\n".join(lines)


def near_scenarios(cash: float) -> list[Scenario]:
    inf = math.inf
    return [
        Scenario("Old config (deep buckets only)", cash),
        Scenario("Near ladder, test budget (10k/h, 25k held)", cash, near=True),
        Scenario("Near ladder, hourly budget only (10k/h)", cash, near=True, near_open=inf),
        Scenario("Near ladder, no budget (30 exch, 100k resting)", cash, near=True,
                 near_hour=inf, near_open=inf),
        Scenario("Near ladder, no budget, no caps", cash, near=True, near_hour=inf,
                 near_open=inf, near_caps=False),
    ]


def compare_rows(sim: Simulator, results: Sequence[Result]) -> list[str]:
    """Markdown table: P&L at fair (at fill, and at the last fair value in the data),
    fills, capital used and the worst fill, deep and near apart."""
    lines = [
        "| Scenario | Fills (deep / near) | Capital used (deep / near) | P&L at fill-time "
        "fair (deep / near) | P&L at end-of-data fair (deep / near) | Worst fill at end "
        "fair | Peak resting | Cash left |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        agg = {"deep": [0, 0.0, 0.0, 0.0], "near": [0, 0.0, 0.0, 0.0]}
        worst: tuple[float, str] | None = None
        for f in r.fills:
            end = sim.end_fair_side(f.exchange_id, f.side)
            pnl_end = f.qty * ((end if end is not None else f.fair_side) - f.price)
            a = agg[f.kind]
            a[0] += 1
            a[1] += f.cost
            a[2] += f.gift
            a[3] += pnl_end
            if worst is None or pnl_end < worst[0]:
                worst = (pnl_end, f"{f.kind} {f.exchange_id} {f.side.value.upper()} "
                                  f"{f.qty:,.0f} @ {f.price:.3f}")
        d, n = agg["deep"], agg["near"]
        lines.append(
            f"| {r.scenario.name} | {d[0]} / {n[0]} | {_money(d[1])} / {_money(n[1])} | "
            f"{_money(d[2])} / {_money(n[2])} | {_money(d[3])} / {_money(n[3])} | "
            f"{'none' if worst is None else f'{_money(worst[0])} ({worst[1]})'} | "
            f"{_money(r.peak_resting)} | "
            f"{_money(r.cash_end)} |")
    return lines


def default_scenarios(cash: float) -> list[Scenario]:
    return [
        Scenario("Walk-forward (shares)", cash),
        Scenario("Walk-forward (dollars)", cash, size_model="dollars"),
        Scenario("Walk-forward + perfect forecast", cash, foresight=True),
        Scenario("In-sample model (upper bound)", cash, in_sample=True),
        Scenario("Walk-forward, small cash", 10_000.0),
        Scenario("Walk-forward + forecast, small cash", 10_000.0, foresight=True),
        Scenario("Walk-forward, large cash", 250_000.0),
        Scenario("Walk-forward + forecast, large cash", 250_000.0, foresight=True),
    ]


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m sigcup.bots.sweep_buckets")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backtest", help="replay trades/books against the placement policy")
    b.add_argument("--data", required=True, type=Path,
                   help="dir with (sweeps_)trades/fair_values/books .csv(.gz)")
    b.add_argument("--cash", type=float, default=70_000.0, help="starting cash (headline)")
    b.add_argument("--out", type=Path, default=DEFAULT_OUT)
    b.add_argument("--full-plan-s", type=float, default=300.0)
    b.add_argument("--quick", action="store_true", help="only the three headline scenarios")
    b.add_argument("--near-compare", action="store_true",
                   help="old config vs the near ladder (with / without the test budget); "
                        "prints a table, writes no report")
    b.add_argument("--fv-max-age-s", type=float, default=120.0)
    a = p.parse_args(argv)
    data = load_data(a.data)
    # Offline scenarios pin the deep-bucket logic the earlier report used.
    sim = Simulator(data, BucketConfig(), full_plan_s=a.full_plan_s,
                    fv_max_age_s=a.fv_max_age_s)
    if a.near_compare:
        hours = (data.t1 - data.t0).total_seconds() / 3600.0
        print(f"data {data.t0.astimezone(ET):%m-%d %H:%M} to "
              f"{data.t1.astimezone(ET):%m-%d %H:%M} ET ({hours:.1f} h), "
              f"{len(data.prints):,} prints, {len(sim.fill_events)} deep fill events, "
              f"{len(sim.near_events())} near fill events, start cash {a.cash:,.0f}")
        out = [sim.run(sc) for sc in near_scenarios(a.cash)]
        print("\n".join(compare_rows(sim, out)))
        return
    scen = default_scenarios(a.cash)
    if a.quick:
        scen = scen[:3]
    results = []
    for sc in scen:
        r = sim.run(sc)
        print(f"{sc.name}: fills {len(r.fills)}, gift {r.gift:,.0f}, capital "
              f"{r.capital:,.0f}, peak resting {r.peak_resting:,.0f} ({r.seconds:.0f}s)")
        results.append(r)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(render_report(sim, results, data_dir=a.data))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
