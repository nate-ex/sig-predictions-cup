"""Consistency arbitrage bot (strategy master L5 / plan S8). Approved by Nate ~15:50 ET.

Deterministic code only: no LLM in this path. Trades only through an ``OrderGateway``
(risk manager + executor), using ``submit_multi_leg`` (atomic: all legs accepted or
none persisted).

1. Within-race arbs (D, R and, where SIG lists one, the Independent market)
---------------------------------------------------------------------------
For every race we build the set of possible settlement outcomes from the race type, then
evaluate every combination of >= 2 legs and sides (buy YES at the YES ask, buy NO at
1 - YES bid). A combo is traded only if its MINIMUM payout over all outcomes exceeds its
cost by at least ``buffer + fee_per_share * legs`` per share.

Outcomes ("who wins"; a YES share pays 1 if its party is among the winners, a NO share
pays 1 if it is not):

    normal       {D}, {R}                      exactly one of D / R wins
    third party  {D}, {R}, {O}                 an independent / other wins: D and R both NO
                 (+ {I} split out when an Independent market is a leg; never assumed
                 exhaustive, so "someone else" {O} always stays in)
    fusion       {D}, {R}, {D,R}               one candidate on both lines: both YES
                 (+ {O} if the race also has a third-party / RCV flag)

RCV races are treated like third-party races (an independent can win an RCV count).
Runoff races are normal (one winner eventually; capital locked longer) unless
``exclude_runoff``.

Resulting minimum payouts (per share of each leg):

    combo                  normal  third-party  fusion  fusion+3rd
    YES D + YES R            1         0          1         0
    NO D + NO R              1         1          0         0
    YES D + YES R + YES I    -         0          -         -
    NO D + NO R + NO I       -         2          -         -

So: YES+YES only in normal/fusion races (ask sum < 1 - buffer), NO+NO only in
normal/third-party races (bid sum > 1 + buffer), and NO on all three of D/R/I pays at
least 2 (bid sum of D+R+I > 1 + buffer). Netting does not apply across different
exchanges, so the payout comes at settlement (capital locked until certification).

Size = min(top-of-book visible size of each leg) x ``visible_fraction``, capped so the
whole arb costs <= ``max_arb_notional`` (5,000) and each leg <= ``max_leg_cost`` (risk
``max_order_cost``). Legs are limit orders at the observed prices with a short
expiration (``leg_ttl_s``): atomic placement does NOT mean atomic fills, so a leg can
fill while another expires. Imbalances are tracked and alerted (WARN, Telegram).

Event-driven: a BookUpdate on any leg marks the race dirty; ``step`` evaluates dirty
races (coalesced) and sends at most one multi-leg request per step, paced per key.

Pre-trade gates (the risk manager re-checks all of them per leg): every leg mapping
``verified``, FV present, <= ``fv_max_age_s`` old, confidence >= ``min_confidence``. By
default a combo is also skipped if any leg would pay above that leg's fair value
(``respect_leg_fv``), because the risk manager rejects such a leg (WRONG_SIDE_OF_FV)
and the multi-leg group with it. Counted as ``blocked_leg_fv`` so we can see what the
per-leg rule costs us.

2. Chamber vs races (monitor only, no trading in v1)
----------------------------------------------------
For each chamber-control market with a ``ChamberSpec``: seats a party still needs from
the races = ``needs - held``. Bounds on P(control) from the race prices:
- independence: Poisson-binomial P(seats >= k);
- perfect correlation (one common shock): the k-th largest race probability.
Band = [min, max] of the two. Races missing a price (or missing from SIG, e.g. OH
special) count as lost for the low end and won for the high end. If SIG's chamber price
is outside the band by > ``chamber_alert_gap`` (0.10) -> WARN alert (throttled). This is a
heuristic band, not a hard bound (the true Frechet bounds are wider).
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any

import structlog
from pydantic import BaseModel, ConfigDict

from sigcup.bots.common import KeyWriteWindow, floor_shares
from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import Clock, SystemClock
from sigcup.core.interfaces import BookProvider, FairValueProvider, MappingProvider, OrderGateway
from sigcup.core.models import (
    Action,
    AlertEvent,
    AlertLevel,
    BookUpdate,
    Event,
    KeyName,
    KillEvent,
    MappingRow,
    MultiLegIntent,
    Office,
    OrderBook,
    OrderIntent,
    OrderRecord,
    OrderRecordEvent,
    OrderStatus,
    OrderUpdateEvent,
    Party,
    PauseEvent,
    RaceKey,
    RiskDecision,
    Side,
    Speed,
    is_on_tick,
)
from sigcup.data.race_flags import flags_for

log = structlog.get_logger(__name__)

STRATEGY = "arb"
EPS = 1e-9

DEM, REP, IND, OTHER = "D", "R", "I", "O"  # winner labels: Dem, Rep, listed Independent, other


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------


class ChamberSpec(BaseModel):
    """Seat arithmetic for one chamber. ``held`` = seats NOT up this cycle (per party);
    ``needs`` = seats for control (ties resolved by the VP for the Senate);
    ``expected_races`` = races up this cycle (missing ones widen the band)."""

    model_config = ConfigDict(frozen=True)

    chamber_state: str  # mapping ``state`` of the chamber rows, e.g. "US-SENATE"
    race_office: Office
    held: dict[str, int]  # {"D": 34, "R": 31}
    needs: dict[str, int]  # {"D": 51, "R": 50}
    expected_races: int


# 119th Congress: 53 R / 45 D / 2 I (caucus D). Up in 2026: Class 2 (20 R, 13 D) + OH and
# FL specials (R) = 35 races (22 R, 13 D). Not up: R 31, D+I 34. R holds the VP -> R
# controls at 50, D needs 51. SIG lists 34 Senate races (OH special absent as of 10-01),
# so one race is "missing" and widens the band. Independents winning (NE, MT) count as
# neither party here. House is OFF by default: SIG lists only ~46 districts and the
# assumed-safe seat counts for the other ~389 must come from Nate.
SENATE_2026 = ChamberSpec(
    chamber_state="US-SENATE", race_office=Office.SENATE,
    held={DEM: 34, REP: 31}, needs={DEM: 51, REP: 50}, expected_races=35,
)


class ArbConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: KeyName = KeyName.EXTRA3  # its write bucket is otherwise unused (reads only)
    buffer: float = 0.01  # required guaranteed margin per share (before fees)
    fee_per_share: float = 0.0  # per leg share; SIG charges no fees today
    max_arb_notional: float = 5_000.0  # total cost of one arb (all legs)
    max_leg_cost: float = 2_000.0  # per-leg cost; app should set = RiskLimits.max_order_cost
    visible_fraction: float = 1.0  # share of the top-level visible size we take
    min_shares: int = 10
    min_profit: float = 2.0  # guaranteed SUSQies per arb, else not worth a write
    leg_ttl_s: float = 30.0  # expiration of each leg (our writes take 2-15 s to land)
    imbalance_grace_s: float = 5.0  # after ttl, a still-unfilled leg counts as expired
    race_cooldown_s: float = 15.0  # per race, after any submit
    reject_cooldown_s: float = 120.0  # per race, after a risk rejection
    writes_per_min: int = 6
    min_write_spacing_s: float = 2.0
    # Fair-value gates (the risk manager enforces its own as well)
    fv_max_age_s: float = 60.0
    min_confidence: float = 0.5
    respect_leg_fv: bool = True  # skip combos the per-leg FV rule would reject
    # Intent min_edge per leg. The risk manager applies min_edge PER LEG
    # (edge = fair - price >= min_edge). Setting it to the whole arb margin would
    # reject nearly every arb, so the default is 0 and the margin is in ``reason``.
    min_edge_is_margin: bool = False
    max_book_age_s: float | None = 600.0  # None = no book-age gate
    exclude_runoff: bool = False
    include_independent_legs: bool = True
    # Chamber monitor
    chamber_specs: tuple[ChamberSpec, ...] = (SENATE_2026,)
    chamber_check_s: float = 60.0
    chamber_alert_gap: float = 0.10
    chamber_alert_cooldown_s: float = 1_800.0
    chamber_max_spread: float = 0.10  # race price = book mid if spread <= this, else FV
    tick_s: float = 0.25


# --------------------------------------------------------------------------------------
# Payoff model (pure)
# --------------------------------------------------------------------------------------


class RaceType(StrEnum):
    NORMAL = "normal"
    THIRD_PARTY = "third_party"
    FUSION = "fusion"
    FUSION_THIRD_PARTY = "fusion_third_party"


def outcomes_for(race_type: RaceType, labels: Iterable[str]) -> list[frozenset[str]]:
    """Possible winner sets. ``labels`` = legs present (DEM/REP/IND)."""
    has_i = IND in set(labels)
    out: list[frozenset[str]] = [frozenset({DEM}), frozenset({REP})]
    if race_type in (RaceType.FUSION, RaceType.FUSION_THIRD_PARTY):
        out.append(frozenset({DEM, REP}))
    if race_type in (RaceType.THIRD_PARTY, RaceType.FUSION_THIRD_PARTY) or has_i:
        if has_i:
            out.append(frozenset({IND}))
        out.append(frozenset({OTHER}))  # never assume the listed field is exhaustive
    return out


def leg_payout(label: str, side: Side, winners: frozenset[str]) -> float:
    won = label in winners
    return 1.0 if won == (side is Side.YES) else 0.0


def min_payout(combo: Sequence[tuple[str, Side]], outcomes: Sequence[frozenset[str]]) -> float:
    """Minimum over outcomes of the total payout of one share of every leg."""
    return min(sum(leg_payout(lbl, s, w) for lbl, s in combo) for w in outcomes)


def payoff_table(race_type: RaceType, combo: Sequence[tuple[str, Side]]) -> dict[str, float]:
    """{outcome label: payout} for reports/tests."""
    outs = outcomes_for(race_type, [lbl for lbl, _ in combo])
    return {"+".join(sorted(w)): sum(leg_payout(lbl, s, w) for lbl, s in combo) for w in outs}


# --------------------------------------------------------------------------------------
# Race model
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RaceLegRef:
    label: str  # DEM / REP / IND
    exchange_id: str
    market_id: str


@dataclass(frozen=True)
class Race:
    key: RaceKey
    race_type: RaceType
    legs: tuple[RaceLegRef, ...]
    runoff: bool = False

    @property
    def label(self) -> str:
        return self.key.label


def leg_label(row: MappingRow) -> str | None:
    if row.party is Party.DEM:
        return DEM
    if row.party is Party.REP:
        return REP
    t = row.title.lower()
    if "independent" in t or "nonpartisan" in t:
        return IND
    return None


def classify(rows: Sequence[MappingRow], key: RaceKey) -> tuple[RaceType, bool]:
    """Race type from mapping-row flags OR the curated race_flags (conservative)."""
    f = flags_for(key)
    third = f.third_party or f.rcv or any(r.third_party_flag or r.rcv_flag for r in rows)
    fusion = f.fusion or any(r.fusion_flag for r in rows)
    runoff = f.runoff or any(r.runoff_flag for r in rows)
    if fusion and third:
        return RaceType.FUSION_THIRD_PARTY, runoff
    if fusion:
        return RaceType.FUSION, runoff
    if third:
        return RaceType.THIRD_PARTY, runoff
    return RaceType.NORMAL, runoff


def build_races(rows: Sequence[MappingRow], *, include_independent: bool = True) -> list[Race]:
    groups: dict[RaceKey, list[MappingRow]] = {}
    for r in rows:
        if r.office is None or r.state is None or r.office is Office.CHAMBER:
            continue
        key = RaceKey(office=r.office, state=r.state,
                      district=r.district if r.office is Office.HOUSE else None)
        groups.setdefault(key, []).append(r)
    races: list[Race] = []
    for key, grp in groups.items():
        legs: dict[str, RaceLegRef] = {}
        for r in grp:
            lbl = leg_label(r)
            if lbl is None or (lbl == IND and not include_independent) or lbl in legs:
                continue
            legs[lbl] = RaceLegRef(lbl, r.sig_exchange_id, r.sig_market_id)
        if len(legs) < 2:
            continue
        rt, runoff = classify(grp, key)
        races.append(Race(key=key, race_type=rt,
                          legs=tuple(legs[x] for x in (DEM, REP, IND) if x in legs), runoff=runoff))
    return races


# --------------------------------------------------------------------------------------
# Opportunity evaluation (pure)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LegQuote:
    ref: RaceLegRef
    side: Side
    price: float  # side-relative price we pay
    visible: float  # shares visible at that price
    fair_side: float | None  # side-relative fair value, if known


@dataclass(frozen=True)
class Opportunity:
    race: Race
    legs: tuple[LegQuote, ...]
    cost: float  # per share-set
    min_payout: float
    quantity: int

    @property
    def margin(self) -> float:
        return self.min_payout - self.cost

    @property
    def profit(self) -> float:
        return self.margin * self.quantity

    @property
    def notional(self) -> float:
        return self.cost * self.quantity

    def describe(self) -> str:
        legs = " + ".join(f"{q.side.value.upper()} {q.ref.label}@{q.price:.3f}"
                          for q in self.legs)
        return (f"{self.race.label} [{self.race.race_type.value}] {legs}: cost "
                f"{self.cost:.3f}, min payout {self.min_payout:.0f}, margin "
                f"{self.margin:.3f} x {self.quantity}")


def leg_quote(ref: RaceLegRef, side: Side, book: OrderBook | None,
              fair_yes: float | None) -> LegQuote | None:
    """Buy YES lifts the YES ask; buy NO hits the YES bid (NO price = 1 - bid)."""
    if book is None:
        return None
    if side is Side.YES:
        if not book.asks:
            return None
        lvl = book.asks[0]
        price = round(lvl.price, 3)
    else:
        if not book.bids:
            return None
        lvl = book.bids[0]
        price = round(1.0 - lvl.price, 3)
    if not is_on_tick(price) or lvl.quantity <= 0:
        return None
    fair = None if fair_yes is None else (fair_yes if side is Side.YES else 1.0 - fair_yes)
    return LegQuote(ref, side, price, float(lvl.quantity), fair)


def size_for(legs: Sequence[LegQuote], cost: float, cfg: ArbConfig) -> int:
    qty = math.floor(min(q.visible for q in legs) * cfg.visible_fraction + EPS)
    qty = min(qty, floor_shares(cfg.max_arb_notional, cost))
    for q in legs:
        qty = min(qty, floor_shares(cfg.max_leg_cost, q.price))
    return max(0, qty)


@dataclass
class EvalResult:
    best: Opportunity | None = None
    skips: Counter[str] = field(default_factory=Counter)


def evaluate_race(race: Race, books: Mapping[str, OrderBook | None],
                  fairs: Mapping[str, float | None], cfg: ArbConfig) -> EvalResult:
    """Best riskless combo for one race (or None), plus skip counters."""
    res = EvalResult()
    if cfg.exclude_runoff and race.runoff:
        res.skips["runoff_excluded"] += 1
        return res
    for n in range(2, len(race.legs) + 1):
        for subset in itertools.combinations(race.legs, n):
            outs = outcomes_for(race.race_type, [r.label for r in subset])
            for sides in itertools.product((Side.YES, Side.NO), repeat=n):
                combo = list(zip([r.label for r in subset], sides, strict=True))
                floor = min_payout(combo, outs)
                if floor <= EPS:
                    continue  # some outcome pays nothing: never riskless
                quotes = [leg_quote(r, s, books.get(r.exchange_id), fairs.get(r.exchange_id))
                          for r, s in zip(subset, sides, strict=True)]
                if any(q is None for q in quotes):
                    continue
                qs = [q for q in quotes if q is not None]
                cost = round(sum(q.price for q in qs), 6)
                need = cfg.buffer + cfg.fee_per_share * n
                if floor - cost < need - EPS:
                    continue
                if cfg.respect_leg_fv and any(
                    q.fair_side is None or q.price > q.fair_side + EPS for q in qs
                ):
                    res.skips["blocked_leg_fv"] += 1
                    continue
                qty = size_for(qs, cost, cfg)
                opp = Opportunity(race, tuple(qs), cost, floor, qty)
                if qty < cfg.min_shares or opp.profit < cfg.min_profit - EPS:
                    res.skips["too_small"] += 1
                    continue
                if res.best is None or (opp.margin, opp.profit) > (
                    res.best.margin, res.best.profit
                ):
                    res.best = opp
    return res


# --------------------------------------------------------------------------------------
# Chamber band (pure)
# --------------------------------------------------------------------------------------


def prob_at_least_independent(ps: Sequence[float], k: int) -> float:
    """Poisson-binomial P(sum of Bernoulli(p_i) >= k)."""
    if k <= 0:
        return 1.0
    if k > len(ps):
        return 0.0
    dist = [1.0] + [0.0] * len(ps)
    for p in ps:
        p = min(1.0, max(0.0, p))
        for j in range(len(dist) - 1, 0, -1):
            dist[j] = dist[j] * (1 - p) + dist[j - 1] * p
        dist[0] *= 1 - p
    return min(1.0, max(0.0, sum(dist[k:])))


def prob_at_least_comonotonic(ps: Sequence[float], k: int) -> float:
    """Perfect correlation: race i won iff U < p_i, so P(>= k) = k-th largest p."""
    if k <= 0:
        return 1.0
    if k > len(ps):
        return 0.0
    return min(1.0, max(0.0, sorted(ps, reverse=True)[k - 1]))


@dataclass(frozen=True)
class ChamberBand:
    chamber: str
    party: str
    seats_needed: int
    n_races: int  # races with a price
    n_missing: int  # expected races without a price (incl. absent from SIG)
    p_independent: float
    p_correlated: float
    low: float
    high: float
    sig_price: float | None
    gap: float | None  # distance outside the band (0 = inside)

    def describe(self) -> str:
        px = "n/a" if self.sig_price is None else f"{self.sig_price:.3f}"
        return (f"{self.chamber} {self.party}: needs {self.seats_needed} of "
                f"{self.n_races + self.n_missing} races; indep {self.p_independent:.3f}, "
                f"correlated {self.p_correlated:.3f}; band [{self.low:.3f}, {self.high:.3f}]"
                f"; SIG {px}" + (f"; outside by {self.gap:.3f}" if self.gap else ""))


def chamber_band(chamber: str, party: str, race_ps: Sequence[float], n_missing: int,
                 seats_needed: int, sig_price: float | None) -> ChamberBand:
    lo_ps = list(race_ps) + [0.0] * n_missing
    hi_ps = list(race_ps) + [1.0] * n_missing
    ind_lo = prob_at_least_independent(lo_ps, seats_needed)
    ind_hi = prob_at_least_independent(hi_ps, seats_needed)
    cor_lo = prob_at_least_comonotonic(lo_ps, seats_needed)
    cor_hi = prob_at_least_comonotonic(hi_ps, seats_needed)
    low = min(ind_lo, cor_lo)
    high = max(ind_hi, cor_hi)
    gap = None
    if sig_price is not None:
        gap = max(0.0, low - sig_price, sig_price - high)
    # Point values reported with missing races at 0.5 (for display only).
    mid_ps = list(race_ps) + [0.5] * n_missing
    return ChamberBand(chamber, party, seats_needed, len(race_ps), n_missing,
                       prob_at_least_independent(mid_ps, seats_needed),
                       prob_at_least_comonotonic(mid_ps, seats_needed),
                       low, high, sig_price, gap)


# --------------------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------------------


@dataclass
class ArbGroup:
    opp: Opportunity
    intents: list[OrderIntent]
    decisions: list[RiskDecision]
    records: list[OrderRecord]
    sent_at: datetime
    expires_at: datetime
    traded: dict[str, float] = field(default_factory=dict)  # order_id -> qty traded
    closed: set[str] = field(default_factory=set)
    resolved: bool = False

    def leg_fills(self) -> list[float]:
        out: list[float] = []
        for rec in self.records:
            if rec.order_id is not None and rec.order_id in self.traded:
                out.append(self.traded[rec.order_id])
            else:
                out.append(float(rec.quantity_traded))
        return out


# --------------------------------------------------------------------------------------
# The bot
# --------------------------------------------------------------------------------------


class ArbBot:
    """Run with ``await ArbBot(...).run()`` (or drive ``step()`` in tests)."""

    def __init__(
        self,
        *,
        gateway: OrderGateway,
        fair_values: FairValueProvider,
        mappings: MappingProvider,
        books: BookProvider,
        clock: Clock | None = None,
        bus: EventBus | None = None,
        config: ArbConfig | None = None,
    ) -> None:
        self.cfg = config or ArbConfig()
        bound = getattr(gateway, "bot", None)
        if isinstance(bound, KeyName) and bound is not self.cfg.key:
            raise ValueError(f"arb gateway is bound to {bound.value}, "
                             f"config key is {self.cfg.key.value}")
        self.gateway = gateway
        self.fair_values = fair_values
        self.mappings = mappings
        self.books = books
        self.clock: Clock = clock or SystemClock()
        self._bus = bus
        self._sub: Subscription | None = (
            bus.subscribe(BookUpdate, KillEvent, PauseEvent, OrderRecordEvent,
                          OrderUpdateEvent, name="arb")
            if bus is not None else None
        )
        self.races: list[Race] = []
        self._race_of: dict[str, Race] = {}
        self.reload_races()
        self._pushed: dict[str, OrderBook] = {}
        self.dirty: set[RaceKey] = set()
        self.cooldown: dict[RaceKey, datetime] = {}
        self.window = KeyWriteWindow(capacity=self.cfg.writes_per_min)
        self._last_write: datetime | None = None
        self.groups: list[ArbGroup] = []
        self._group_by_order: dict[str, ArbGroup] = {}
        self.stopped = False
        self.stop_reason = ""
        self.paused = False
        self.skips: Counter[str] = Counter()
        self.rejections: Counter[str] = Counter()
        self.alerts: list[AlertEvent] = []
        self.opportunities_seen = 0
        self.arbs_sent = 0
        self.guaranteed_profit_sent = 0.0
        self.imbalances = 0
        self._last_chamber: datetime | None = None
        self._chamber_alerted: dict[str, datetime] = {}
        self.chamber_bands: list[ChamberBand] = []

    # ---------------------------------------------------------------- setup

    def reload_races(self) -> None:
        self.races = build_races(self.mappings.rows(),
                                 include_independent=self.cfg.include_independent_legs)
        self._race_of = {leg.exchange_id: race for race in self.races for leg in race.legs}

    # ---------------------------------------------------------------- events

    def handle_event(self, event: Event) -> None:
        if isinstance(event, BookUpdate):
            self._on_book(event.book)
        elif isinstance(event, KillEvent):
            if event.active:
                self._stop(f"kill switch engaged ({event.reason})")
        elif isinstance(event, PauseEvent):
            if event.scope.lower() in ("all", STRATEGY, self.cfg.key.value):
                self.paused = event.active
        elif isinstance(event, OrderRecordEvent):
            self._on_record(event.record)
        elif isinstance(event, OrderUpdateEvent):
            g = self._group_by_order.get(event.order_id)
            if g is not None:
                g.traded[event.order_id] = max(g.traded.get(event.order_id, 0.0),
                                               float(event.quantity_traded))
                if not event.open:
                    g.closed.add(event.order_id)

    def _on_book(self, book: OrderBook) -> None:
        race = self._race_of.get(book.exchange_id)
        if race is None:
            return
        held = self._pushed.get(book.exchange_id)
        if held is None or book.supersedes(held):
            self._pushed[book.exchange_id] = book
        self.dirty.add(race.key)

    def _on_record(self, rec: OrderRecord) -> None:
        for g in self.groups:
            for i, r in enumerate(g.records):
                if r.idempotency_key == rec.idempotency_key:
                    g.records[i] = rec
                    if rec.order_id:
                        self._group_by_order[rec.order_id] = g
                        g.traded[rec.order_id] = max(g.traded.get(rec.order_id, 0.0),
                                                     float(rec.quantity_traded))
                    return

    def _drain(self) -> None:
        if self._sub is None:
            return
        while (ev := self._sub.get_nowait()) is not None:
            self.handle_event(ev)

    # ---------------------------------------------------------------- helpers

    def _alert(self, level: AlertLevel, title: str, body: str = "") -> None:
        ev = AlertEvent(level=level, title=title, body=body, ts=self.clock.now())
        self.alerts.append(ev)
        log.info("arb.alert", level=level.value, title=title, body=body)
        if self._bus is not None:
            self._bus.publish_nowait(ev)

    def _stop(self, reason: str) -> None:
        if not self.stopped:
            self.stopped = True
            self.stop_reason = reason
            self._alert(AlertLevel.WARN, "Arb bot stopped", reason)

    def book(self, exchange_id: str) -> OrderBook | None:
        pushed = self._pushed.get(exchange_id)
        cached = self.books.get(exchange_id)
        if pushed is None:
            return cached
        if cached is None:
            return pushed
        return pushed if pushed.supersedes(cached) else cached

    def leg_problem(self, exchange_id: str, now: datetime) -> str | None:
        if not self.mappings.is_verified(exchange_id):
            return "mapping_not_verified"
        fv = self.fair_values.get(exchange_id)
        if fv is None:
            return "fv_missing"
        if not (math.isfinite(fv.p) and 0.0 <= fv.p <= 1.0 and math.isfinite(fv.confidence)):
            return "fv_invalid"
        if fv.age_s(now) > self.cfg.fv_max_age_s:
            return "fv_stale"
        if fv.confidence < self.cfg.min_confidence - EPS:
            return "low_confidence"
        if self.cfg.max_book_age_s is not None:
            b = self.book(exchange_id)
            if b is None:
                return "no_book"
            if (now - b.received_at).total_seconds() > self.cfg.max_book_age_s:
                return "book_stale"
        return None

    def _write_ready(self, now: datetime) -> bool:
        if self.window.available(now) <= 0:
            return False
        if self._last_write is not None and (
            (now - self._last_write).total_seconds() < self.cfg.min_write_spacing_s
        ):
            return False
        return True

    def _race_busy(self, race: Race, now: datetime) -> bool:
        until = self.cooldown.get(race.key)
        if until is not None and now < until:
            return True
        return any(not g.resolved and g.opp.race.key == race.key for g in self.groups)

    # ---------------------------------------------------------------- evaluation

    def evaluate(self, race: Race, now: datetime) -> Opportunity | None:
        usable: list[RaceLegRef] = []
        for leg in race.legs:
            prob = self.leg_problem(leg.exchange_id, now)
            if prob is not None:
                self.skips[prob] += 1
            else:
                usable.append(leg)
        if len(usable) < 2:
            return None
        sub = Race(race.key, race.race_type, tuple(usable), race.runoff)
        books = {leg.exchange_id: self.book(leg.exchange_id) for leg in usable}
        fairs: dict[str, float | None] = {}
        for leg in usable:
            fv = self.fair_values.get(leg.exchange_id)
            fairs[leg.exchange_id] = fv.p if fv is not None else None
        res = evaluate_race(sub, books, fairs, self.cfg)
        self.skips.update(res.skips)
        return res.best

    def intents_for(self, opp: Opportunity, now: datetime) -> list[OrderIntent]:
        exp = now + timedelta(seconds=self.cfg.leg_ttl_s)
        min_edge = max(0.0, opp.margin) if self.cfg.min_edge_is_margin else 0.0
        out: list[OrderIntent] = []
        for q in opp.legs:
            fv = self.fair_values.get(q.ref.exchange_id)
            out.append(OrderIntent(
                bot=self.cfg.key, strategy=STRATEGY, speed=Speed.FAST,
                exchange_id=q.ref.exchange_id, market_id=q.ref.market_id, side=q.side,
                action=Action.BUY, quantity=opp.quantity, price=q.price, expiration=exp,
                fair_value=fv.p if fv is not None else None, min_edge=min_edge,
                risk_reducing=False, created_at=now,
                reason=(f"arb {opp.race.label} [{opp.race.race_type.value}]: cost "
                        f"{opp.cost:.3f}, guaranteed payout >= {opp.min_payout:.0f}, "
                        f"margin {opp.margin:.3f}/share"),
            ))
        return out

    async def submit(self, opp: Opportunity, now: datetime) -> ArbGroup | None:
        intents = self.intents_for(opp, now)
        group = MultiLegIntent(legs=intents)
        self.window.record(now)
        self._last_write = now
        self.cooldown[opp.race.key] = now + timedelta(seconds=self.cfg.race_cooldown_s)
        try:
            decisions, records = await self.gateway.submit_multi_leg(group)
        except Exception as exc:  # executor failures must not kill the bot
            log.exception("arb.submit_failed", race=opp.race.label)
            self.rejections["exception"] += 1
            self._alert(AlertLevel.WARN, "Arb submit failed",
                        f"{opp.describe()}: {type(exc).__name__}")
            return None
        if not all(d.approved for d in decisions):
            for d in decisions:
                for r in d.reasons:
                    self.rejections[r.value] += 1
            self.cooldown[opp.race.key] = now + timedelta(seconds=self.cfg.reject_cooldown_s)
            log.info("arb.rejected", race=opp.race.label,
                     detail=[d.detail for d in decisions if not d.approved])
            return None
        g = ArbGroup(opp=opp, intents=intents, decisions=list(decisions), records=list(records),
                     sent_at=now, expires_at=now + timedelta(seconds=self.cfg.leg_ttl_s))
        for rec in records:
            if rec.order_id:
                self._group_by_order[rec.order_id] = g
                g.traded[rec.order_id] = float(rec.quantity_traded)
        self.groups.append(g)
        self.arbs_sent += 1
        self.guaranteed_profit_sent += opp.profit
        self._alert(AlertLevel.INFO, "Arb sent", opp.describe())
        return g

    def check_groups(self, now: datetime) -> None:
        """Resolve groups whose legs are all closed or expired; alert on imbalance."""
        grace = timedelta(seconds=self.cfg.imbalance_grace_s)
        terminal = {OrderStatus.FILLED, OrderStatus.PARTIAL, OrderStatus.CANCELLED,
                    OrderStatus.EXPIRED, OrderStatus.REJECTED, OrderStatus.PAPER}
        for g in self.groups:
            if g.resolved:
                continue
            all_closed = all(
                r.status in terminal or (r.order_id is not None and r.order_id in g.closed)
                for r in g.records
            )
            if not all_closed and now < g.expires_at + grace:
                continue
            g.resolved = True
            if any(r.status is OrderStatus.PAPER for r in g.records):
                continue
            fills = g.leg_fills()
            if fills and max(fills) - min(fills) > EPS:
                self.imbalances += 1
                legs = ", ".join(f"{q.side.value.upper()} {q.ref.label} {f:g}"
                                 for q, f in zip(g.opp.legs, fills, strict=True))
                self._alert(AlertLevel.WARN, "Arb legged (unbalanced fills)",
                            f"{g.opp.race.label}: {legs}. Unhedged difference "
                            f"{max(fills) - min(fills):g} shares; review manually.")

    # ---------------------------------------------------------------- chamber

    def _price_yes(self, exchange_id: str, now: datetime) -> float | None:
        b = self.book(exchange_id)
        if b is not None and b.mid is not None and b.spread is not None and (
            b.spread <= self.cfg.chamber_max_spread + EPS
        ):
            return b.mid
        fv = self.fair_values.get(exchange_id)
        if fv is not None and math.isfinite(fv.p) and fv.age_s(now) <= 600:
            return fv.p
        return None

    def compute_chamber(self, now: datetime) -> list[ChamberBand]:
        rows = self.mappings.rows()
        bands: list[ChamberBand] = []
        for spec in self.cfg.chamber_specs:
            for party, label in ((Party.DEM, DEM), (Party.REP, REP)):
                chamber_rows = [r for r in rows if r.office is Office.CHAMBER
                                and r.state == spec.chamber_state and r.party is party]
                if not chamber_rows:
                    continue
                race_rows = [r for r in rows if r.office is spec.race_office
                             and r.party is party]
                ps: list[float] = []
                seen: set[str | None] = set()
                for r in race_rows:
                    if r.state in seen:
                        continue
                    seen.add(r.state)
                    p = self._price_yes(r.sig_exchange_id, now)
                    if p is not None:
                        ps.append(p)
                n_missing = max(0, spec.expected_races - len(ps))
                need = spec.needs[label] - spec.held[label]
                sig = self._price_yes(chamber_rows[0].sig_exchange_id, now)
                bands.append(chamber_band(spec.chamber_state, label, ps, n_missing, need, sig))
        self.chamber_bands = bands
        return bands

    def chamber_step(self, now: datetime) -> None:
        if self._last_chamber is not None and (
            (now - self._last_chamber).total_seconds() < self.cfg.chamber_check_s
        ):
            return
        self._last_chamber = now
        for band in self.compute_chamber(now):
            log.info("arb.chamber_band", band=band.describe())
            if band.gap is None or band.gap <= self.cfg.chamber_alert_gap + EPS:
                continue
            key = f"{band.chamber}:{band.party}"
            last = self._chamber_alerted.get(key)
            if last is not None and (
                (now - last).total_seconds() < self.cfg.chamber_alert_cooldown_s
            ):
                continue
            self._chamber_alerted[key] = now
            self._alert(AlertLevel.WARN, "Chamber price outside race-implied band",
                        band.describe() + " (monitor only; no auto-trade)")

    # ---------------------------------------------------------------- loop

    async def step(self) -> None:
        self._drain()
        if self.stopped:
            return
        now = self.clock.now()
        self.check_groups(now)
        self.chamber_step(now)
        if self.paused or not self.dirty:
            return
        best: Opportunity | None = None
        done: set[RaceKey] = set()
        for race in self.races:
            if race.key not in self.dirty:
                continue
            if self._race_busy(race, now):
                continue  # stays dirty, re-evaluated once free
            done.add(race.key)
            opp = self.evaluate(race, now)
            if opp is None:
                continue
            self.opportunities_seen += 1
            if best is None or opp.profit > best.profit:
                best = opp
        self.dirty -= done
        if best is None:
            return
        if not self._write_ready(now):
            self.dirty.add(best.race.key)
            self.skips["write_paced"] += 1
            return
        await self.submit(best, now)
        # Other dirty races with opportunities get re-marked by the next book update;
        # keep them dirty so they are looked at again next step.
        self.dirty |= {k for k in done if k != best.race.key}

    async def run(self) -> dict[str, Any]:
        self._alert(AlertLevel.INFO, "Arb bot started",
                    f"{len(self.races)} races, buffer {self.cfg.buffer:.3f}, cap "
                    f"{self.cfg.max_arb_notional:,.0f}/arb, key {self.cfg.key.value}")
        tick = timedelta(seconds=self.cfg.tick_s)
        while not self.stopped:
            await self.step()
            await self.clock.sleep_until(self.clock.now() + tick)
        return self.summary()

    def summary(self) -> dict[str, Any]:
        return {
            "stopped": self.stopped,
            "stop_reason": self.stop_reason,
            "paused": self.paused,
            "races": len(self.races),
            "race_types": dict(Counter(r.race_type.value for r in self.races)),
            "opportunities_seen": self.opportunities_seen,
            "arbs_sent": self.arbs_sent,
            "guaranteed_profit_sent": round(self.guaranteed_profit_sent, 2),
            "imbalances": self.imbalances,
            "rejections": dict(self.rejections),
            "skips": dict(self.skips),
            "chamber": [b.describe() for b in self.chamber_bands],
        }

    def status(self) -> str:
        if self.stopped:
            return f"stopped ({self.stop_reason})"
        return (f"{'paused' if self.paused else 'running'}, {len(self.races)} races, "
                f"{self.arbs_sent} arbs sent (+{self.guaranteed_profit_sent:,.2f} locked), "
                f"{self.imbalances} imbalances")


def build_arb_bot(
    *,
    gateway: OrderGateway,
    fair_values: FairValueProvider,
    mappings: MappingProvider,
    books: BookProvider,
    clock: Clock | None = None,
    bus: EventBus | None = None,
    config: ArbConfig | None = None,
) -> ArbBot:
    """Factory for app wiring. ``gateway`` must be the RiskGatedExecutor bound to
    ``config.key`` (multi-leg legs must share one key)."""
    return ArbBot(gateway=gateway, fair_values=fair_values, mappings=mappings, books=books,
                  clock=clock, bus=bus, config=config)
