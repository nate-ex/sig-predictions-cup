"""ExposureBook: positions + our open orders -> policy section 3 exposures.

Definitions (policy section 3, made exact):

- Every order is canonicalized to a BUY (``OrderIntent.canonical()``): ``sell yes q@p``
  == ``buy no q@(1-p)``. A buy of the side opposite to what we hold NETS against the
  holding first (FIFO in SIG; average cost here), exactly as the engine does.
- **Position cost**: side-relative cost basis (YES: shares x entry; NO: shares x
  (1 - YES entry)).
- **Covered vs uncovered order notional**: the part of an open buy that would net
  against holdings on the other side is *covered* (risk-reducing, adds no notional: it
  is the same thing as a sell fully backed by holdings). The rest is *uncovered* and
  counts at its canonical notional. Open buys on one side consume the opposite holding
  RISK-REDUCING FIRST, then in insertion order: explicit closing orders (verified
  ``risk_reducing``, e.g. recycler sells) claim the holding before opening orders that
  merely happen to sit on the opposite side (e.g. a catcher bid), and two closing orders
  can never both claim the same shares. An intent evaluated as risk-reducing is inserted
  at the end of the risk-reducing group. (2026-10-01 PM fix: before, an earlier catcher
  opposite bid absorbed the holding and a later recycler close looked uncovered.) The
  opening order thereby counts as UNcovered in capital at risk and in its D-delta
  scenario. In a directional move this is also the engine's real fill sequence for the
  recycler/catcher pair: the closing offer at >= fair fills before a bid >= 6 pts
  through fair on the same side.
- **Capital at risk** (``RiskLimits.car_mode``): ``"expected"`` (Nate 15:35) = position
  cost + per exchange the WORSE side's uncovered open notional (one price move fills at
  most one side; a round trip nets pairs that pay 1, so cash out <= the worse side);
  ``"full"`` (rollback) = both sides. Both are on every view.
- **Worst-case exchange cost** = max over {now, all YES buys fill, all NO buys fill}
  of the resulting position cost on that exchange.
- **D-delta**: sign +1 for YES on a D market / NO on an R market, -1 reversed;
  D-delta = sum sign x cost of positions. Worst case: two scenarios, "every pro-D open
  buy fills" and "every pro-R open buy fills", each evaluated on the position that
  results per exchange (so covered/closing orders move D in their scenario):
  |D| = max(|D_pos + up|, |D_pos + down|). The YES and NO bids of one exchange land in
  opposite scenarios (one move cannot fill both); same-signed legs of one race (YES on
  D + NO on R) are summed (one move fills both). See ``_metrics``. Exchanges whose
  party is unknown add their whole exposure to |D| (conservative).
  **D-delta v1** (``d_delta_mode="swing"``, Nate 15:35): same scenarios, but each
  holding's weight is its fair-value loss in an adverse national swing (risk/swing.py:
  ``max(min(|q| x L_n(v), cost), 5% x cost)``), measured at 1 sigma and at 2.5 sigma, each with its
  own limit. ``"cost"`` (rollback) checks the v0 measure. Every measure in force is on
  every view (``ExposureView.abs_d``; ``computed_d_measures``); planners use
  ``ExposureView.d_room(direction, share)``.
- **Race exposure** (per-race cap, Nate ~21:00 ET 10-01): every exchange whose mapping
  row has a race (``MappingRow.race()``: office/state/district) belongs to that race's
  group. A leg bets "pro-D" (YES on the D market / NO on the R market) or "pro-R" (the
  reverse). Per race and direction: the sum over its exchanges of the position cost on
  that direction's side AFTER every open buy of that side fills (same expected-scenario
  endpoint as the worst-case exchange cost). Same-direction legs add up (one move fills
  them all); opposite-direction legs (hedges) add nothing to it and get NO credit either
  (conservative: no payout offset). Race worst case = the larger direction. An exchange
  of the race with unknown party (independent) adds its worst-case cost to BOTH
  directions. Exchanges without a race are not grouped (the check skips them).
- **Cash** (cash floor): last SIG balance read (``set_cash_balance``) plus the cash flow
  of our fills executed after it (conservative estimate ignores inflows).
- **Strategy spend** (per spend bucket = strategy family, or the D2 P1 bucket):
  traded notional of non-risk-reducing orders (persisted in the Ledger once an order
  closes) + open remaining notional. Never decreases when positions are closed.

Orders whose ``expiration`` has passed stop counting (SIG expires silently).
Orders we have been told traded, but whose fills have not arrived yet ("pending
traded"), are applied as virtual fills so exposure never dips in between.

Fill direction (2026-10-01 14:28 incident, exchange 979): SIG fills carry ``side`` but
no buy/sell action. The direction of one of OUR fills always comes from the order's
canonical BUY (``OrderEntry.side``): a backed ``sell no`` is ``buy yes @ 1-p`` and NETS
against the NO holding (reduces it, realizes P&L at average cost); an oversized sell
that SIG canonicalized to a complement BUY is recorded from the ack. A fill whose order
id is not bound yet while one of our orders on that exchange is still awaiting its ack
is PARKED (not guessed as a buy of ``fill.side``) and applied once the ack binds the id.
Before this fix such a sell fill was applied as a BUY of the held side, and the ack's
``quantityTraded`` then added the (correct) opposite pending trade, so the book stayed
flat while SIG sold: the recycler re-offered the "same" shares.
"""

from __future__ import annotations

import math
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import structlog

from sigcup.core.clock import Clock
from sigcup.core.config import RiskLimits
from sigcup.core.interfaces import FairValueProvider, MappingProvider
from sigcup.core.models import (
    Action,
    ExposureSnapshot,
    Fill,
    KeyName,
    OrderIntent,
    OrderStatus,
    Party,
    Position,
    Side,
)
from sigcup.risk.quarantine import Quarantine
from sigcup.risk.state import Ledger
from sigcup.risk.swing import hedge_credit, leg_charge, office_scale

log = structlog.get_logger(__name__)

EPS = 1e-9
SNIPER = "sniper"
BUCKET = "bucket"
"""Strategy family of the sweep-bucket bot: its share of a position's cost is tracked so
the recycler can price covers for bucket catches (``bucket_cost_share``)."""
EXPIRY_GRACE_S = 3.0
"""SIG expires orders on ITS clock, which may lag ours by up to the 2 s clock-drift kill
threshold: keep counting an order's remaining size this long past its expiration."""
SNAPSHOT_AMBIGUITY_S = 5.0
"""A fill stamped within this many seconds of a REST snapshot's ``as_of`` may or may not
be included in that snapshot (read timing, SIG vs our clock)."""
PARK_MAX_S = 60.0
"""A fill parked while its order's ack is pending is applied with the legacy fallback
(buy of ``fill.side``) if the order id is still unbound after this long."""
_INFLIGHT = (OrderStatus.PENDING, OrderStatus.SENT, OrderStatus.UNKNOWN)
RECENT_CLOSED_KEEP_S = 1800.0
"""An order of ours closed WITH an order id without knowing whether it filled (cancel
answered NOT_FOUND, vanished from REST, expired; never a confirmed cancel) is remembered
this long with its quantity not applied as filled, so reconciliation can explain drift by
it when SIG's fills list does not show the fill (incident 2026-10-02 18:53 ET, 963:
72,631 + 11,087 NO filled, SIG's fills endpoint still listed none 90 min later, false
kill). Evidence only: no exposure."""
UNACKED_KEEP_S = 600.0
"""An order of ours that reached the wire but was dropped from the book without an order
id (executor gave up: UNKNOWN closed by reconciliation's grace period, or a rejection
after sending) is remembered this long so a late fill of it can still be attributed
(incident 2026-10-01 21:09: recycler SELL 140 YES on 1062, ack never arrived, its fill
looked foreign -> false kill)."""

D_COST, D_SWING, D_TAIL = "cost", "swing", "tail"
D_MEASURES: tuple[str, ...] = (D_COST, D_SWING, D_TAIL)
"""D-delta measures: ``cost`` = v0 (sign x cost), ``swing`` = v1 1-sigma adverse-swing
loss, ``tail`` = v1 loss at ``d_swing_tail_sigmas``. A view computes only those in force
(``computed_d_measures``)."""

LEGACY_LIMITS = RiskLimits(d_delta_mode="cost", car_mode="full", cash_floor=0.0,
                           loss_mark_basis="sig")
"""Semantics of a book nobody configured (pre-reform). The RiskManager configures its
book with its own limits, so production always runs the configured rules."""

CASH_FLOW_KEEP = timedelta(hours=6)


def active_d_limits(limits: RiskLimits) -> dict[str, float]:
    """The D-delta measures the risk manager enforces, with their limits."""
    if limits.d_delta_mode == "cost":
        return {D_COST: limits.max_abs_d_delta}
    return {D_SWING: limits.max_d_swing_1s, D_TAIL: limits.max_d_swing_tail}


def primary_d_measure(limits: RiskLimits) -> str:
    return D_COST if limits.d_delta_mode == "cost" else D_SWING


def computed_d_measures(limits: RiskLimits) -> tuple[str, ...]:
    """The D measures a view computes (CPU, 2026-10-02: the swing math was run for every
    exchange on every view whatever the mode). ``cost`` always (cheap; the rollback
    measure), the primary measure always (``d_delta`` on snapshots), and every other
    measure only while the risk manager enforces it: active in the mode with a finite
    limit. ``cost`` mode -> no swing math at all; swing mode with an infinite tail limit
    -> no tail math. Skipped measures are absent from ``abs_d`` / ``d_scenarios``."""
    primary = primary_d_measure(limits)
    want = {D_COST, primary} | {k for k, v in active_d_limits(limits).items()
                                if math.isfinite(v)}
    return tuple(k for k in D_MEASURES if k in want)


def apply_buy(
    qty: float, cost: float, side: Side, q: float, price: float
) -> tuple[float, float, float, float]:
    """Apply a canonical BUY of ``q`` shares of ``side`` at side-relative ``price``.

    ``qty`` is signed (+YES/-NO), ``cost`` the side-relative cost basis of ``|qty|``.
    Returns ``(new_qty, new_cost, realized_pnl, netted_shares)``. Netting pays 1 per
    pair, so realized = netted x (1 - avg_cost - price).
    """
    sign = 1.0 if side is Side.YES else -1.0
    held_opposite = qty * sign < -EPS
    netted = 0.0
    realized = 0.0
    if held_opposite:
        held = abs(qty)
        netted = min(q, held)
        avg = cost / held if held > EPS else 0.0
        realized = netted * (1.0 - avg - price)
        cost -= netted * avg
        qty += sign * netted
        if abs(qty) < EPS:
            qty, cost = 0.0, 0.0
    rest = q - netted
    if rest > EPS:
        qty += sign * rest
        cost += rest * price
    return qty, max(cost, 0.0), realized, netted


@dataclass
class PositionState:
    exchange_id: str
    market_id: str
    qty: float = 0.0  # signed: + YES shares, - NO shares
    cost: float = 0.0  # side-relative cost basis of |qty|
    sniper_qty: float = 0.0  # part of |qty| that came from sniper fills
    sniper_cost: float = 0.0
    # D3: the entry spread of sniper lots, frozen at the first SIG mark seen after the
    # fill (side-relative P&L, usually negative). Only THIS is excluded from the hourly
    # stop; later mark moves on sniper lots count normally.
    sniper_spread: float = 0.0
    sniper_unpriced_qty: float = 0.0  # sniper shares whose entry spread is not frozen yet
    sniper_unpriced_cost: float = 0.0
    # Provenance for the recycler's cover mode (2026-10-02): the part of |qty| / cost
    # opened by bucket-strategy fills. Scaled with the sniper bookkeeping on netting.
    bucket_qty: float = 0.0
    bucket_cost: float = 0.0
    rest_mark: float | None = None  # SIG valuation price (YES) from the last REST snapshot
    rest_qty: float | None = None  # signed quantity in the last adopted REST snapshot

    def scale_sniper(self, keep: float) -> None:
        """Keep fraction ``keep`` of all sniper (and bucket-provenance) bookkeeping
        (after netting/reconcile)."""
        self.bucket_qty *= keep
        self.bucket_cost *= keep
        self.sniper_qty *= keep
        self.sniper_cost *= keep
        self.sniper_spread *= keep
        self.sniper_unpriced_qty *= keep
        self.sniper_unpriced_cost *= keep

    def clear_sniper(self) -> None:
        self.scale_sniper(0.0)

    @property
    def side(self) -> Side | None:
        if self.qty > EPS:
            return Side.YES
        if self.qty < -EPS:
            return Side.NO
        return None


@dataclass
class OrderEntry:
    """One of our orders as the risk layer sees it (canonical BUY terms)."""

    key: uuid.UUID
    intent_id: uuid.UUID
    bot: KeyName | None
    strategy: str
    family: str
    bucket: str  # spend bucket (family, or the D2 P1 bucket)
    exchange_id: str
    market_id: str
    side: Side  # canonical buy side
    price: float  # canonical side-relative price
    quantity: float
    remaining: float
    expiration: datetime | None
    risk_reducing: bool
    paper: bool = False
    open: bool = True
    traded_reported: float = 0.0
    traded_applied: float = 0.0
    order_id: str | None = None
    status: OrderStatus = OrderStatus.PENDING
    created_at: datetime | None = None
    external: bool = False  # adopted from REST at bootstrap, not placed by this process
    # As placed / as SIG canonicalized it: a backed sell stays SELL of ``order_side`` (the
    # held side); an oversized sell SIG converted is BUY (set from the ack).
    action: Action = Action.BUY
    order_side: Side | None = None
    # Closed without knowing whether it filled (cancel answered NOT_FOUND, vanished from
    # REST): reconciliation may explain drift by it (RECENT_CLOSED_KEEP_S).
    uncertain_close: bool = False

    @property
    def closing_sell(self) -> bool:
        """A SELL of ``order_side`` (= canonical buy of the opposite side)."""
        return self.action is Action.SELL

    def expired(self, now: datetime) -> bool:
        return self.expiration is not None and (
            now >= self.expiration + timedelta(seconds=EXPIRY_GRACE_S)
        )

    def live_remaining(self, now: datetime) -> float:
        if not self.open:
            return 0.0
        if self.expired(now):
            return 0.0
        return max(self.remaining, 0.0)

    @property
    def pending_traded(self) -> float:
        return max(self.traded_reported - self.traded_applied, 0.0)


@dataclass
class _ExMetrics:
    pos_cost: float = 0.0
    uncovered: float = 0.0  # both sides
    unc_yes: float = 0.0
    unc_no: float = 0.0
    worst_cost: float = 0.0
    # Per D measure: (now as seen by the pro-D scenario, pro-D scenario move >= 0,
    # now as seen by the pro-R scenario, pro-R scenario move <= 0). The two "now"
    # values differ only with d_swing_hedge_credit="gain".
    d: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    unknown_cost: float = 0.0
    eff_qty: float = 0.0
    intent_uncovered: float = 0.0
    # Race exposure: position cost on the pro-D (pro-R) side after every pro-D (pro-R)
    # open buy of this exchange fills; unknown party -> worst_cost in both.
    race_pro_d: float = 0.0
    race_pro_r: float = 0.0

    @property
    def unc_worst_side(self) -> float:
        return max(self.unc_yes, self.unc_no)


ChargeFn = Callable[[str, Side, float, float], dict[str, float]]
"""(exchange_id, side, side-relative price, shares) -> charge per active D measure."""


@dataclass
class DRoom:
    """Remaining D-delta room in ONE direction (+1 pro-D, -1 pro-R) for every active
    measure. Planners (catcher) ask ``take(...)`` per leg instead of redoing the math: a
    leg fits only if its charge fits EVERY measure (1-sigma and tail in swing mode)."""

    direction: int
    remaining: dict[str, float]
    charge: ChargeFn
    primary: str = D_SWING

    def need(self, exchange_id: str, side: Side, price: float, qty: float) -> dict[str, float]:
        return self.charge(exchange_id, side, price, qty)

    def fits(self, exchange_id: str, side: Side, price: float, qty: float) -> bool:
        need = self.need(exchange_id, side, price, qty)
        return all(need.get(k, 0.0) <= v + EPS for k, v in self.remaining.items())

    def take(self, exchange_id: str, side: Side, price: float, qty: float) -> bool:
        """Deduct the leg if it fits every measure; False (unchanged) otherwise."""
        need = self.need(exchange_id, side, price, qty)
        if any(need.get(k, 0.0) > v + EPS for k, v in self.remaining.items()):
            return False
        for k in self.remaining:
            self.remaining[k] = max(0.0, self.remaining[k] - need.get(k, 0.0))
        return True

    def copy(self) -> DRoom:
        return DRoom(self.direction, dict(self.remaining), self.charge, self.primary)

    @property
    def value(self) -> float:
        """Remaining room in the primary measure (display / logging)."""
        return self.remaining.get(self.primary, min(self.remaining.values(), default=0.0))


RaceOf = Callable[[str], tuple[str, float | None] | None]
"""exchange_id -> (race label, party sign +1 D / -1 R / None unknown), or None (no race)."""


def leg_race_dirs(sign: float | None, side: Side) -> tuple[int, ...]:
    """Race directions (+1 pro-D, -1 pro-R) a BUY of ``side`` adds to; unknown party ->
    both (conservative)."""
    if sign is None:
        return (1, -1)
    d = int(sign) if side is Side.YES else -int(sign)
    return (d,)


@dataclass
class RaceRoom:
    """Remaining per-race room (``cap - race exposure`` per direction, floored at 0) for
    bot pre-filters. ``room``/``max_qty`` read it; ``take`` deducts a planned leg (charged
    at full cost ``price x qty``, conservative), so one planning pass cannot overfill a
    race. Exchanges without a race have unlimited room (the risk check skips them)."""

    cap: float
    exposure: dict[str, tuple[float, float]]
    race_of: RaceOf
    taken: dict[tuple[str, int], float] = field(default_factory=dict)

    def _dirs(self, exchange_id: str, side: Side) -> tuple[str, tuple[int, ...]] | None:
        r = self.race_of(exchange_id)
        if r is None:
            return None
        return r[0], leg_race_dirs(r[1], side)

    def _rem(self, race: str, d: int) -> float:
        hi, lo = self.exposure.get(race, (0.0, 0.0))
        used = (hi if d > 0 else lo) + self.taken.get((race, d), 0.0)
        return max(0.0, self.cap - used)

    def room(self, exchange_id: str, side: Side) -> float:
        rd = self._dirs(exchange_id, side)
        if rd is None:
            return math.inf
        race, dirs = rd
        return min(self._rem(race, d) for d in dirs)

    def max_qty(self, exchange_id: str, side: Side, price: float) -> float:
        """Most shares at side-relative ``price`` that fit (floored; inf if unmapped)."""
        rm = self.room(exchange_id, side)
        if math.isinf(rm):
            return math.inf
        if price <= EPS:
            return math.inf
        return float(math.floor(rm / price + EPS))

    def fits(self, exchange_id: str, side: Side, price: float, qty: float) -> bool:
        return abs(qty) * price <= self.room(exchange_id, side) + EPS

    def take(self, exchange_id: str, side: Side, price: float, qty: float) -> bool:
        """Deduct the leg if it fits; False (unchanged) otherwise."""
        if not self.fits(exchange_id, side, price, qty):
            return False
        rd = self._dirs(exchange_id, side)
        if rd is None:
            return True
        race, dirs = rd
        for d in dirs:
            self.taken[(race, d)] = self.taken.get((race, d), 0.0) + abs(qty) * price
        return True

    def copy(self) -> RaceRoom:
        return RaceRoom(self.cap, self.exposure, self.race_of, dict(self.taken))


@dataclass
class ExposureView:
    """Full exposure picture (richer than ``ExposureSnapshot``)."""

    capital_at_risk: float
    d_delta: float  # worse-signed worst case
    abs_d_delta: float  # value the limit is checked against (incl. unknown parties)
    unknown_party_cost: float
    exchange_worst_cost: dict[str, float]
    bucket_spend: dict[str, float]
    bucket_exchange_spend: dict[tuple[str, str], float]
    ts: datetime
    intent_uncovered: float = 0.0
    # Signed D-delta in each worst-case scenario (excl. unknown parties), PRIMARY measure
    # (swing mode: 1-sigma swing loss; cost mode: sign x cost). Planners should use
    # ``d_room(direction)``, which covers every active measure.
    d_pro_d: float = 0.0  # every pro-D open buy fills
    d_pro_r: float = 0.0  # every pro-R open buy fills
    # Every measure (D_MEASURES): |D| incl. unknown parties, and (pro-D, pro-R) scenarios.
    abs_d: dict[str, float] = field(default_factory=dict)
    d_scenarios: dict[str, tuple[float, float]] = field(default_factory=dict)
    d_limits: dict[str, float] = field(default_factory=dict)  # active measures only
    d_primary: str = D_COST
    charge: ChargeFn | None = None
    # Capital at risk under both rules (``capital_at_risk`` = the configured one).
    capital_at_risk_full: float = 0.0  # positions + uncovered open buys, both sides
    capital_at_risk_expected: float = 0.0  # positions + worse side per exchange
    # Cash floor inputs: worst-case cost of open opening (uncovered) orders.
    opening_cost_worst_side: float = 0.0
    opening_cost_both_sides: float = 0.0
    pending_trade_cost: float = 0.0  # reported-but-unapplied trades (cash already gone)
    cash_estimate: float | None = None  # conservative SIG cash estimate (None = unknown)
    bankroll: float | None = None  # cash estimate + holdings at our FV (None = unknown)
    # Per-race cap: race label -> (pro-D, pro-R) worst-case cost (see module doc), the
    # cap in force, and for an intent view the intent's race and its values BEFORE it.
    race_exposure: dict[str, tuple[float, float]] = field(default_factory=dict)
    race_cap: float = math.inf
    intent_race: str | None = None
    intent_race_pre: tuple[float, float] = (0.0, 0.0)
    race_of: RaceOf | None = None

    def race_worst(self, race: str) -> float:
        hi, lo = self.race_exposure.get(race, (0.0, 0.0))
        return max(hi, lo)

    def race_rooms(self) -> RaceRoom:
        """Mutable per-race room tracker for one planning pass (see ``RaceRoom``)."""
        return RaceRoom(self.race_cap, self.race_exposure,
                        self.race_of or (lambda _ex: None))

    def race_room(self, exchange_id: str, side: Side) -> float:
        """Remaining race-cap room (SUSQies) for a BUY of ``side`` on ``exchange_id``:
        ``race_cap - race exposure`` in that leg's direction (both if party unknown),
        floored at 0; inf for an exchange without a race."""
        return self.race_rooms().room(exchange_id, side)

    def top_races(self, n: int = 10) -> list[dict[str, float | str | bool | None]]:
        """Races by worst case, largest first (status / dashboard)."""
        rows = sorted(self.race_exposure.items(), key=lambda kv: -max(kv[1]))[:n]
        cap = self.race_cap
        return [{"race": k, "worst": round(max(hi, lo), 2), "pro_d": round(hi, 2),
                 "pro_r": round(lo, 2),
                 "cap": round(cap, 2) if math.isfinite(cap) else None,
                 "over_cap": max(hi, lo) > cap + EPS}
                for k, (hi, lo) in rows]

    def d_room(self, direction: int, share: float = 1.0) -> DRoom:
        """Room left in ``direction`` (+1 pro-D, -1 pro-R) for every active D measure:
        ``limit x share - unknown-party cost - |scenario(direction)|``, floored at 0."""
        rem: dict[str, float] = {}
        unknown = self.unknown_party_cost
        for k, lim in self.d_limits.items():
            hi, lo = self.d_scenarios.get(k, (0.0, 0.0))
            scen = hi if direction > 0 else lo
            rem[k] = max(0.0, lim * share - unknown - abs(scen))
        charge = self.charge or (lambda _ex, _s, p, q: {k: p * q for k in self.d_limits})
        return DRoom(direction, rem, charge, self.d_primary)

    def to_snapshot(self) -> ExposureSnapshot:
        return ExposureSnapshot(
            capital_at_risk=round(self.capital_at_risk, 6),
            d_delta=round(self.d_delta, 6),
            exchange_cost={k: round(v, 6) for k, v in self.exchange_worst_cost.items()},
            strategy_spent={k: round(v, 6) for k, v in self.bucket_spend.items()},
            ts=self.ts,
        )


@dataclass
class PnlInputs:
    realized: float
    unrealized: float
    sniper_unrealized: float
    missing_marks: list[str] = field(default_factory=list)
    position_value: float = 0.0  # sum |qty| x side mark (for the SIG-cash cross-check)


@dataclass
class _ClosedOrder:
    bucket: str
    family: str
    exchange_id: str
    side: Side
    risk_reducing: bool


class ExposureBook:
    def __init__(
        self, mapping: MappingProvider, clock: Clock, ledger: Ledger | None = None, *,
        fair_values: FairValueProvider | None = None, limits: RiskLimits | None = None,
    ) -> None:
        self._mapping = mapping
        self._clock = clock
        self.ledger = ledger or Ledger(None)
        # D-delta v1 needs our fair values (swing sensitivity) and the configured rules.
        self.fair_values = fair_values
        self.limits: RiskLimits = limits or LEGACY_LIMITS
        # Cash: last SIG balance read + our fills' cash flows since then.
        self._cash_snapshot: tuple[float, datetime] | None = None
        self._cash_flows: list[tuple[datetime, float]] = []  # (executed_at, +in/-out)
        self.positions: dict[str, PositionState] = {}
        self.orders: dict[uuid.UUID, OrderEntry] = {}
        self._by_order_id: dict[str, uuid.UUID] = {}
        self._closed: dict[str, _ClosedOrder] = {}
        self._fill_keys: set[str] = set()
        # Subset of _fill_keys whose effect was actually APPLIED (not skipped as already
        # included in a REST snapshot): reconciliation uses it to find our fills that a
        # REST snapshot did not include yet.
        self._applied_keys: set[str] = set()
        # Cross-source dedupe per order: the SAME execution can arrive once over realtime
        # (no fill id, YES-normalized price) and once from REST (fill id; reconciliation
        # force-applies it). Their dedupe keys can differ (price convention / timestamp
        # precision), so we also track, per order id, quantity applied from one source
        # and not yet matched by the other; a matching fill from the other source is
        # treated as already applied. (16:47 incident: 240 NO counted twice -> false kill.)
        # Keyed by (order id, quantity): an order can fill in several partial pieces, and a
        # REST copy only matches a realtime copy of the SAME piece (14:17 incident: a 222
        # piece was wrongly treated as already applied because a 528 piece of the same
        # order had been). Values are counts of unmatched pieces.
        self._rt_unmatched: dict[tuple[str, float], int] = {}
        self._rest_unmatched: dict[tuple[str, float], int] = {}
        self.positions_as_of: datetime | None = None
        # Signed-quantity effect (+YES/-NO) of fills stamped within SNAPSHOT_AMBIGUITY_S
        # of the last snapshot: "applied" ones may be double counted (REST already had
        # them), "ignored" ones may be missing (REST did not have them yet). Used only to
        # excuse EXACTLY-matching reconciliation drift; reset on every adoption.
        self.ambiguous_applied: dict[str, float] = {}
        self.ambiguous_ignored: dict[str, float] = {}
        # Fills whose order id is not bound yet while an order of ours on that exchange
        # awaits its ack: order id -> [(fill, parked at)]. Applied on bind (ack /
        # reconciliation match) or, after PARK_MAX_S, with the legacy fallback.
        self._parked: dict[str, list[tuple[Fill, datetime]]] = {}
        # Our orders dropped without an order id (see UNACKED_KEEP_S): key -> (entry,
        # dropped at). Only reconciliation reads it (late-fill attribution).
        self._unacked: dict[uuid.UUID, tuple[OrderEntry, datetime]] = {}
        # Our orders closed with an order id (see RECENT_CLOSED_KEEP_S): order id ->
        # (entry, closed at). Only reconciliation reads it.
        self._recent_closed: dict[str, tuple[OrderEntry, datetime]] = {}
        # Exchanges whose position drift reconciliation has DEFERRED (SIG's fills read
        # failed; our own orders can cover the gap): the position there is unconfirmed,
        # so closing bots must not offer on it. Set by reconciliation every run.
        self.drift_deferred: set[str] = set()
        # Exchanges reconciliation QUARANTINED after a position drift (no new opening
        # orders there for a while; the risk manager checks it). risk/quarantine.py.
        self.quarantine = Quarantine()
        # SIG's last REST positions snapshot, ALL rows (kept exchanges included):
        # exchange -> (signed qty, cost basis, SIG mark), and its time. The loss guard's
        # cash cross-check values positions from it (risk/loss.py: a fill our book
        # missed must not look like losing its whole cost; Montana 64k catch, 10-02).
        self.rest_snapshot: dict[str, tuple[float, float, float | None]] = {}
        self.rest_snapshot_as_of: datetime | None = None
        # Applied fills' signed quantity effect (+YES/-NO): (executed_at, exchange,
        # signed). Fills executed after ``rest_snapshot_as_of`` are added to it.
        self._qty_flows: list[tuple[datetime, str, float]] = []
        # Exchange -> snapshot time its (not re-adopted) position really dates from.
        self._kept_as_of: dict[str, datetime] = {}
        self.parked_total = 0
        self.parked_expired = 0
        # Order id -> shares of it this book has APPLIED (every source, each execution
        # once: the cross-source dedupe above). Kept after the order closes: bots check
        # their own fill counters against it (a fill reconciliation applied from REST
        # is never published as a FillEvent).
        self._order_applied: dict[str, float] = {}
        self._race_cache: dict[str, tuple[object, str | None]] = {}
        # Exchange -> (limits, inputs key, metrics) of its last no-intent ``_metrics``.
        self._metrics_memo: dict[str, tuple[RiskLimits, tuple[object, ...], _ExMetrics]] = {}
        self.metrics_memo_hits = 0

    def configure(self, limits: RiskLimits) -> None:
        """Adopt the risk manager's rules (D-delta mode, capital-at-risk mode, swing
        parameters). Called by the RiskManager on construction and on config swaps."""
        self.limits = limits

    # ----------------------------------------------------------------- cash

    def set_cash_balance(self, balance: float, as_of: datetime) -> None:
        """SIG's cash balance (``myBalance``) as read at ``as_of``. Fills executed after
        ``as_of`` adjust it (``cash_estimate``)."""
        self._cash_snapshot = (float(balance), as_of)
        cutoff = as_of - CASH_FLOW_KEEP
        self._cash_flows = [f for f in self._cash_flows if f[0] >= cutoff]

    @property
    def cash_snapshot(self) -> tuple[float, datetime] | None:
        return self._cash_snapshot

    def cash_estimate(self, now: datetime | None = None, *,
                      conservative: bool = True) -> float | None:
        """Cash now = last SIG balance + cash flows of fills executed after that read.
        ``conservative``: inflows (sales, netted pairs) since the read are ignored, only
        outflows count. None if no read yet or the read is older than
        ``cash_snapshot_max_age_s``."""
        snap = self._cash_snapshot
        if snap is None:
            return None
        bal, as_of = snap
        now = now or self._clock.now()
        if (now - as_of).total_seconds() > self.limits.cash_snapshot_max_age_s:
            return None
        flow = [d for ts, d in self._cash_flows if ts > as_of]
        out = sum(d for d in flow if d < 0) if conservative else sum(flow)
        return bal + out

    def holdings_value(self) -> float:
        """Held shares valued at our fair value (side-relative; else SIG's REST mark,
        else cost)."""
        total = 0.0
        for ex, st in self.positions.items():
            side = st.side
            if side is None:
                continue
            p = self.side_fair_value(ex, side)
            total += abs(st.qty) * p if p is not None else st.cost
        return total

    def bankroll(self, now: datetime | None = None) -> float | None:
        """Account value for the 80% package: conservative cash estimate + holdings at
        our fair value. None while SIG cash is unknown or stale."""
        cash = self.cash_estimate(now)
        if cash is None:
            return None
        return cash + self.holdings_value()

    # ------------------------------------------------------------ positions

    def load_positions(self, positions: Iterable[Position], as_of: datetime, *,
                       keep: Iterable[str] = ()) -> None:
        """Adopt REST positions as truth (startup and every reconciliation). Exchanges
        in ``keep`` (reconciliation deferred their drift) are NOT adopted: our own
        position, pending trades and snapshot-boundary notes stay as they are."""
        kept = set(keep)
        positions = list(positions)
        self.rest_snapshot = {p.exchange_id: (float(p.quantity), abs(float(p.cost_basis)),
                                              p.current_price)
                              for p in positions if abs(p.quantity) >= EPS}
        self.rest_snapshot_as_of = as_of
        self._qty_flows = [f for f in self._qty_flows if f[0] > as_of]
        new: dict[str, PositionState] = {
            ex: st for ex, st in self.positions.items() if ex in kept}
        for p in positions:
            if abs(p.quantity) < EPS or p.exchange_id in kept:
                continue
            old = self.positions.get(p.exchange_id)
            # abs(): the sign convention of REST costBasis for NO rows is unverified; a
            # negative cost must never reduce exposure.
            st = PositionState(p.exchange_id, p.market_id, float(p.quantity),
                               abs(float(p.cost_basis)), rest_mark=p.current_price,
                               rest_qty=float(p.quantity))
            if old is not None and old.side is st.side and old.sniper_qty > EPS:
                frac = min(1.0, abs(st.qty) / old.sniper_qty)
                st.sniper_qty = old.sniper_qty * frac
                st.sniper_cost = old.sniper_cost * frac
                st.sniper_spread = old.sniper_spread * frac
                st.sniper_unpriced_qty = old.sniper_unpriced_qty * frac
                st.sniper_unpriced_cost = old.sniper_unpriced_cost * frac
            if old is not None and old.side is st.side and old.bucket_qty > EPS:
                # Same share of the position stays bucket-originated; shares REST shows
                # beyond what we knew are of unknown origin (not bucket).
                bfrac = min(1.0, abs(st.qty) / abs(old.qty)) if abs(old.qty) > EPS else 0.0
                st.bucket_qty = min(old.bucket_qty * bfrac, abs(st.qty))
                st.bucket_cost = min(old.bucket_cost * bfrac, st.cost)
            elif old is None and self.positions_as_of is None:
                # First adoption after a (re)start: fill provenance is gone. Approximate
                # it from the restart-safe spend ledger (lifetime bucket share of our
                # spend on this exchange).
                share = self._ledger_bucket_share(p.exchange_id)
                st.bucket_qty = abs(st.qty) * share
                st.bucket_cost = st.cost * share
            new[p.exchange_id] = st
        self.positions = new
        if self.positions_as_of is not None:
            self._kept_as_of = {ex: self._kept_as_of.get(ex, self.positions_as_of)
                                for ex in kept}
        for e in list(self.orders.values()):
            if e.exchange_id in kept:
                continue
            e.traded_applied = max(e.traded_applied, e.traded_reported)
            self._maybe_close(e)
        self.positions_as_of = as_of
        self.ambiguous_applied = {k: v for k, v in self.ambiguous_applied.items()
                                  if k in kept}
        self.ambiguous_ignored = {k: v for k, v in self.ambiguous_ignored.items()
                                  if k in kept}

    def position_as_of(self, exchange_id: str) -> datetime | None:
        """Time of the REST positions snapshot this exchange's position dates from: the
        last adopted one, or the older one it was KEPT from while reconciliation
        deferred its drift. None before the first adoption."""
        return self._kept_as_of.get(exchange_id, self.positions_as_of)

    def _ledger_bucket_share(self, exchange_id: str) -> float:
        suffix = f"|{exchange_id}"
        total = bucket = 0.0
        for k, v in self.ledger.data.closed_spend.items():
            if not k.endswith(suffix) or v <= 0:
                continue
            total += v
            if k[: -len(suffix)] == BUCKET:
                bucket += v
        return min(1.0, bucket / total) if total > EPS else 0.0

    def bucket_cost_share(self, exchange_id: str) -> float:
        """Share (0..1) of the held position's cost that came from bucket-strategy
        fills. Exact for fills applied by this process; after a restart seeded from the
        spend ledger (``load_positions``). 0 when flat or unknown."""
        st = self.positions.get(exchange_id)
        if st is None or st.side is None or st.cost <= EPS:
            return 0.0
        return max(0.0, min(1.0, st.bucket_cost / st.cost))

    def ambiguity_candidates(self, exchange_id: str) -> list[float]:
        """Possible (ours - sig) offsets explained purely by snapshot-boundary fills."""
        a = self.ambiguous_applied.get(exchange_id, 0.0)
        i = self.ambiguous_ignored.get(exchange_id, 0.0)
        return [c for c in {a, -i, a - i} if abs(c) > EPS]

    def market_id_for(self, exchange_id: str) -> str:
        st = self.positions.get(exchange_id)
        if st is not None and st.market_id:
            return st.market_id
        row = self._mapping.get(exchange_id)
        return row.sig_market_id if row is not None else ""

    def position_qty(self, exchange_id: str) -> float:
        st = self.positions.get(exchange_id)
        return st.qty if st else 0.0

    def position_side_cost(self, exchange_id: str, side: Side) -> float:
        """Cost basis (shares x average cost) of what we hold of ``side`` on
        ``exchange_id``; 0 when flat or holding the other side."""
        st = self.positions.get(exchange_id)
        return st.cost if st is not None and st.side is side else 0.0

    def order_applied_qty(self, order_id: str) -> float:
        """Shares of order ``order_id`` whose fills this book has applied (realtime,
        REST poll or reconciliation; each execution counted once)."""
        return self._order_applied.get(order_id, 0.0)

    def expected_positions(self) -> dict[str, float]:
        """Our signed quantity per exchange including pending (reported, unapplied)
        trades: what SIG's REST positions should show."""
        out: dict[str, float] = {k: v.qty for k, v in self.positions.items()}
        for e in self.orders.values():
            if e.pending_traded > EPS:
                q, c = out.get(e.exchange_id, 0.0), 0.0
                q, _, _, _ = apply_buy(q, c, e.side, e.pending_traded, e.price)
                out[e.exchange_id] = q
        return {k: v for k, v in out.items() if abs(v) > EPS}

    # ---------------------------------------------------------------- fills

    def _other_source_credit(self, fill: Fill) -> dict[tuple[str, float], int] | None:
        if not fill.order_id:
            return None
        return self._rt_unmatched if fill.fill_id else self._rest_unmatched

    @staticmethod
    def _piece(fill: Fill) -> tuple[str, float]:
        return (str(fill.order_id), round(float(fill.quantity), 4))

    def fill_applied(self, fill: Fill) -> bool:
        if fill.dedupe_key in self._applied_keys:
            return True
        credit = self._other_source_credit(fill)
        return credit is not None and credit.get(self._piece(fill), 0) > 0

    # -- direction of a fill --------------------------------------------------------

    def _awaiting_ack(self, exchange_id: str) -> list[OrderEntry]:
        """Our live orders on ``exchange_id`` whose order id is not known yet."""
        return [e for e in self.orders.values()
                if e.order_id is None and not e.paper and e.exchange_id == exchange_id
                and e.status in _INFLIGHT]

    def order_buy_side(self, order_id: str | None) -> Side | None:
        """Canonical BUY side of one of our orders (open or closed), None if unknown."""
        if not order_id:
            return None
        e = self._entry_for_order_id(order_id)
        if e is not None:
            return e.side
        c = self._closed.get(order_id)
        return c.side if c is not None else None

    def fill_signed_qty(self, fill: Fill) -> float:
        """Signed (+YES/-NO) position effect of a fill: by the order's canonical buy side
        when the order is ours (a SELL of NO is +qty), else by ``fill.side``."""
        side = self.order_buy_side(fill.order_id) or fill.side
        return float(fill.quantity) * (1.0 if side is Side.YES else -1.0)

    # -- parking (fill before ack) ---------------------------------------------------

    def parked_fills(self, exchange_id: str | None = None) -> list[Fill]:
        out = [f for lst in self._parked.values() for f, _ in lst]
        return [f for f in out if exchange_id is None or f.exchange_id == exchange_id]

    def has_parked(self, exchange_id: str) -> bool:
        return any(f.exchange_id == exchange_id for f in self.parked_fills())

    def _flush_parked(self, order_id: str | None) -> int:
        if not order_id or order_id not in self._parked:
            return 0
        if self._entry_for_order_id(order_id) is None and order_id not in self._closed:
            return 0
        items = self._parked.pop(order_id)
        n = 0
        for f, _ in items:
            n += bool(self._apply(f, force=False, allow_park=False))
        log.info("exposure.parked_fills_applied", order_id=order_id, fills=len(items))
        return n

    def expire_parked(self, now: datetime | None = None) -> int:
        """Apply fills parked longer than ``PARK_MAX_S`` (order id never bound): the
        legacy fallback (buy of ``fill.side``); reconciliation corrects from REST."""
        if not self._parked:
            return 0
        now = now or self._clock.now()
        n = 0
        for oid in list(self._parked):
            if self._entry_for_order_id(oid) is not None or oid in self._closed:
                n += self._flush_parked(oid)
                continue
            items = self._parked[oid]
            if all((now - t).total_seconds() < PARK_MAX_S
                   for _, t in items) and self._any_inflight(items):
                continue
            del self._parked[oid]
            for f, _ in items:
                self.parked_expired += 1
                log.warning("exposure.parked_fill_expired", order_id=oid,
                            exchange_id=f.exchange_id, qty=f.quantity)
                n += bool(self._apply(f, force=False, allow_park=False))
        return n

    def _any_inflight(self, items: list[tuple[Fill, datetime]]) -> bool:
        return any(self._awaiting_ack(f.exchange_id) for f, _ in items)

    # -- apply -------------------------------------------------------------------------

    def apply_fill(self, fill: Fill, *, force: bool = False) -> bool:
        """Apply one of our fills. Idempotent (dedupe key); ignores fills already
        included in the last adopted REST snapshot. Returns True if applied.

        Direction: the order's canonical BUY side (a SELL reduces the held side). A fill
        for an order id we have not bound yet while one of our orders on that exchange
        awaits its ack is parked (returns False) until the ack binds it.

        ``force`` (reconciliation only, right before adopting REST positions that are
        known to include this fill): apply even if the key was seen-but-skipped or the
        fill predates ``positions_as_of``, so order/ledger accounting catches up. Never
        applies the same fill twice."""
        if self._parked and not force:
            self.expire_parked()
        return self._apply(fill, force=force, allow_park=not force)

    def _apply(self, fill: Fill, *, force: bool, allow_park: bool) -> bool:
        dk = fill.dedupe_key
        if dk in self._applied_keys or (dk in self._fill_keys and not force):
            return False
        credit = self._other_source_credit(fill)
        oid = str(fill.order_id) if fill.order_id else ""
        piece = self._piece(fill)
        if credit is not None and credit.get(piece, 0) > 0:
            # Same execution (same order, same piece size) already applied via the other
            # source.
            credit[piece] -= 1
            self._fill_keys.add(dk)
            self._applied_keys.add(dk)
            log.info("exposure.fill_cross_source_dup", order_id=oid,
                     exchange_id=fill.exchange_id, qty=fill.quantity)
            return False
        entry = self._entry_for_order_id(fill.order_id)
        closed = self._closed.get(fill.order_id) if fill.order_id else None
        if entry is None and closed is None and allow_park and oid \
                and self._awaiting_ack(fill.exchange_id):
            # Probably one of our in-flight orders (ack slower than the fill): its
            # direction (buy, or a SELL that reduces holdings) is unknown until the ack
            # binds the order id. Never guess "buy of fill.side" here (979 incident).
            lst = self._parked.setdefault(oid, [])
            if all(f.dedupe_key != dk for f, _ in lst):
                lst.append((fill, self._clock.now()))
                self.parked_total += 1
                log.warning("exposure.fill_parked_ack_pending", order_id=oid,
                            exchange_id=fill.exchange_id, qty=fill.quantity)
            return False
        self._fill_keys.add(dk)
        if entry is not None:
            side, family = entry.side, entry.family
        elif closed is not None:
            side, family = closed.side, closed.family
            rc = self._recent_closed.get(oid) if oid else None
            if rc is not None:  # a late fill uses up what the closed order can explain
                rc[0].traded_applied += float(fill.quantity)
                if rc[0].quantity - rc[0].traded_applied <= EPS:
                    self._recent_closed.pop(oid, None)
        else:
            # Unknown order id and none of our orders awaits an ack there: Fill carries
            # no action, so assume a buy of fill.side (reconciliation corrects).
            log.warning("exposure.fill_unknown_order", order_id=fill.order_id,
                        exchange_id=fill.exchange_id)
            side, family = fill.side, ""
        signed = float(fill.quantity) * (1.0 if side is Side.YES else -1.0)
        # (An exchange whose adoption reconciliation deferred keeps its older snapshot
        # time: a fill after THAT snapshot is not in our position yet.)
        as_of = self._kept_as_of.get(fill.exchange_id, self.positions_as_of)
        near = not force and as_of is not None and abs(
            (fill.executed_at - as_of).total_seconds()
        ) <= SNAPSHOT_AMBIGUITY_S
        if not force and as_of is not None \
                and fill.executed_at <= as_of:
            if near:
                ex = fill.exchange_id
                self.ambiguous_ignored[ex] = self.ambiguous_ignored.get(ex, 0.0) + signed
            return False
        if near:
            ex = fill.exchange_id
            self.ambiguous_applied[ex] = self.ambiguous_applied.get(ex, 0.0) + signed
        self._applied_keys.add(dk)
        if oid:
            own = self._rest_unmatched if fill.fill_id else self._rt_unmatched
            own[piece] = own.get(piece, 0) + 1
            self._order_applied[oid] = self._order_applied.get(oid, 0.0) + float(
                fill.quantity)
        price = fill.price if side is Side.YES else 1.0 - fill.price
        q = float(fill.quantity)
        st = self.positions.setdefault(
            fill.exchange_id, PositionState(fill.exchange_id, fill.market_id)
        )
        old_abs = abs(st.qty)
        st.qty, st.cost, realized, netted = apply_buy(st.qty, st.cost, side, q, price)
        # Cash: we pay q x price; every netted YES+NO pair pays 1 immediately.
        self._cash_flows.append((fill.executed_at, netted - q * price))
        self._qty_flows.append((fill.executed_at, fill.exchange_id,
                                q if side is Side.YES else -q))
        if len(self._qty_flows) > 20_000:
            cutoff = self._clock.now() - CASH_FLOW_KEEP
            self._qty_flows = [f for f in self._qty_flows if f[0] >= cutoff]
        if len(self._cash_flows) > 20_000:
            cutoff = self._clock.now() - CASH_FLOW_KEEP
            self._cash_flows = [f for f in self._cash_flows if f[0] >= cutoff]
        if netted > EPS and old_abs > EPS:
            st.scale_sniper(1.0 - min(1.0, netted / old_abs))
        opened = q - netted
        if family == SNIPER and opened > EPS:
            st.sniper_qty += opened
            st.sniper_cost += opened * price
            st.sniper_unpriced_qty += opened
            st.sniper_unpriced_cost += opened * price
        if family == BUCKET and opened > EPS:
            st.bucket_qty += opened
            st.bucket_cost += opened * price
        if st.side is None:
            st.clear_sniper()
        self.ledger.add_realized(realized)
        if entry is not None:
            entry.traded_applied += q
            if entry.traded_applied > entry.traded_reported + EPS:
                delta = entry.traded_applied - entry.traded_reported
                entry.traded_reported = entry.traded_applied
                entry.remaining = max(entry.remaining - delta, 0.0)
            self._maybe_close(entry)
        elif closed is not None and not closed.risk_reducing:
            self.ledger.add_spend(closed.bucket, closed.exchange_id, q * price)
        return True

    # --------------------------------------------------------------- orders

    def _entry_for_order_id(self, order_id: str | None) -> OrderEntry | None:
        if order_id is None:
            return None
        key = self._by_order_id.get(order_id)
        return self.orders.get(key) if key is not None else None

    def entry_by_order_id(self, order_id: str) -> OrderEntry | None:
        return self._entry_for_order_id(order_id)

    def reserve(
        self,
        intent: OrderIntent,
        key: uuid.UUID,
        *,
        family: str,
        bucket: str,
        risk_reducing: bool,
        paper: bool,
    ) -> OrderEntry:
        side, price = intent.canonical()
        e = OrderEntry(
            key=key,
            intent_id=intent.intent_id,
            bot=intent.bot,
            strategy=intent.strategy,
            family=family,
            bucket=bucket,
            exchange_id=intent.exchange_id,
            market_id=intent.market_id,
            side=side,
            price=price,
            quantity=float(intent.quantity),
            remaining=float(intent.quantity),
            expiration=intent.expiration,
            risk_reducing=risk_reducing,
            paper=paper,
            created_at=self._clock.now(),
            action=intent.action,
            order_side=intent.side,
        )
        self.orders[key] = e
        return e

    def release(self, key: uuid.UUID) -> None:
        """Drop a reservation for an order that was definitely NOT placed."""
        e = self.orders.pop(key, None)
        if e is not None and e.order_id is not None:
            self._by_order_id.pop(e.order_id, None)
        elif e is not None and e.status in (OrderStatus.SENT, OrderStatus.UNKNOWN):
            # It reached the wire ("not placed" is SIG's or our transport's claim): keep
            # it as evidence for a late fill anyway (exact matches only).
            self._remember_unacked(e)

    # -- dropped without an order id (late-fill evidence) ----------------------------

    def _remember_unacked(self, e: OrderEntry) -> None:
        if e.paper or e.external or e.order_id is not None:
            return
        self._unacked[e.key] = (e, self._clock.now())
        log.info("exposure.unacked_dropped", key=str(e.key), exchange_id=e.exchange_id,
                 status=e.status.value, qty=e.quantity)

    def recent_unacked(self, exchange_id: str | None = None) -> list[OrderEntry]:
        """Our orders dropped without an order id within ``UNACKED_KEEP_S`` (oldest
        first). Evidence only: they hold no exposure."""
        now = self._clock.now()
        for k, (_, at) in list(self._unacked.items()):
            if (now - at).total_seconds() > UNACKED_KEEP_S:
                del self._unacked[k]
        return [e for e, _ in self._unacked.values()
                if exchange_id is None or e.exchange_id == exchange_id]

    def recent_closed(self, exchange_id: str) -> list[OrderEntry]:
        """Our orders on ``exchange_id`` closed with an order id within
        ``RECENT_CLOSED_KEEP_S`` whose quantity was not all applied as filled (evidence
        only). Fills applied later through the closed-order path are not subtracted
        here; reconciliation consumes an entry once it has explained drift with it."""
        self._prune_recent_closed()
        return [e for e, _ in self._recent_closed.values() if e.exchange_id == exchange_id]

    def _prune_recent_closed(self) -> None:
        now = self._clock.now()
        for oid, (_, at) in list(self._recent_closed.items()):
            if (now - at).total_seconds() > RECENT_CLOSED_KEEP_S:
                del self._recent_closed[oid]

    def consume_recent_closed(self, order_id: str) -> None:
        """Reconciliation used this closed order to explain drift: it explains once."""
        self._recent_closed.pop(order_id, None)

    def revive_unacked(self, key: uuid.UUID, order_id: str, *,
                       resting: float | None = None) -> OrderEntry | None:
        """Put dropped order ``key`` back, bound to ``order_id``. Default: a late fill
        was attributed to it -> a closed order, so the fill applies with its real
        direction (then it closes normally and ``order_id`` is remembered as ours).
        ``resting``: REST lists it open with this remaining size -> RESTING again."""
        item = self._unacked.pop(key, None)
        if item is None or key in self.orders:
            return None
        e = item[0]
        e.order_id = order_id
        if resting is not None:
            e.open = True
            e.remaining = float(resting)
            e.status = OrderStatus.RESTING
        else:
            e.open = False
            e.remaining = 0.0
            if e.status in _INFLIGHT:
                e.status = OrderStatus.CANCELLED
        self.orders[key] = e
        self._by_order_id[order_id] = key
        log.warning("exposure.unacked_revived", key=str(key), order_id=order_id,
                    exchange_id=e.exchange_id)
        return e

    def set_status(self, key: uuid.UUID, status: OrderStatus) -> None:
        e = self.orders.get(key)
        if e is not None:
            e.status = status

    def update_from_response(
        self,
        key: uuid.UUID,
        *,
        order_id: str | None,
        open_: bool,
        traded: float,
        remaining: float | None,
        status: OrderStatus,
        canonical_buy: tuple[Side, float] | None = None,
    ) -> None:
        e = self.orders.get(key)
        if e is None:
            return
        if order_id is not None:
            e.order_id = order_id
            self._by_order_id[order_id] = key
        if canonical_buy is not None:
            if e.action is Action.SELL:
                # SIG did not see the sell as backed by holdings and converted it into
                # the complement BUY (``sell x q@p`` == ``buy x' q@(1-p)``): from now on
                # it is an opening buy of the opposite side, exactly as the ack says.
                log.warning("exposure.sell_canonicalized_to_buy", order_id=order_id,
                            exchange_id=e.exchange_id, side=canonical_buy[0].value,
                            price=canonical_buy[1])
            e.side, e.price = canonical_buy
            e.action, e.order_side = Action.BUY, canonical_buy[0]
        e.traded_reported = max(e.traded_reported, traded)
        e.open = open_
        if not open_:
            e.remaining = 0.0
        elif remaining is not None:
            # A size: SIG signs it by side (NO orders report it negative).
            e.remaining = abs(remaining)
        else:
            e.remaining = max(e.quantity - e.traded_reported, 0.0)
        e.status = status
        self._flush_parked(e.order_id)
        self._maybe_close(e)

    def on_order_update(self, order_id: str, *, open_: bool, quantity_traded: float) -> None:
        e = self._entry_for_order_id(order_id)
        if e is None:
            return
        if quantity_traded > e.traded_reported + EPS:
            delta = quantity_traded - e.traded_reported
            e.traded_reported = quantity_traded
            e.remaining = max(e.remaining - delta, 0.0)
        if not open_:
            e.open = False
            e.remaining = 0.0
        self._maybe_close(e)

    def close_entry(self, key: uuid.UUID, status: OrderStatus, *,
                    uncertain: bool = False) -> None:
        """Mark an order closed (cancelled/expired/not found). ``uncertain``: we do not
        know whether it filled first (NOT_FOUND, vanished from REST)."""
        e = self.orders.get(key)
        if e is None:
            return
        e.uncertain_close = e.uncertain_close or uncertain
        e.open = False
        e.remaining = 0.0
        e.status = status
        self._maybe_close(e)

    def cancel_scope(self, exchange_id: str | None = None, market_id: str | None = None) -> int:
        """After a confirmed cancel-all (HTTP 200): close every placed, open order in
        scope. In-flight orders (PENDING/SENT/UNKNOWN) are left to their responses."""
        n = 0
        for e in list(self.orders.values()):
            if e.paper or e.status not in (OrderStatus.RESTING,):
                continue
            if exchange_id is not None and e.exchange_id != exchange_id:
                continue
            if market_id is not None and e.market_id != market_id:
                continue
            if e.open:
                n += 1
            self.close_entry(e.key, OrderStatus.CANCELLED)
        return n

    def add_external_order(
        self,
        *,
        order_id: str,
        exchange_id: str,
        market_id: str,
        side: Side,
        price: float,
        remaining: float,
        expiration: datetime | None,
    ) -> OrderEntry:
        """Adopt an open order we did not place in this process (bootstrap)."""
        key = uuid.uuid4()
        e = OrderEntry(
            key=key,
            intent_id=key,
            bot=None,
            strategy="external",
            family="external",
            bucket="external",
            exchange_id=exchange_id,
            market_id=market_id,
            side=side,
            price=price,
            quantity=remaining,
            remaining=remaining,
            expiration=expiration,
            risk_reducing=False,
            order_id=order_id,
            status=OrderStatus.RESTING,
            created_at=self._clock.now(),
            external=True,
        )
        self.orders[key] = e
        self._by_order_id[order_id] = key
        self._flush_parked(order_id)
        return e

    def was_ours(self, order_id: str) -> bool:
        """True if this order id belonged to one of our (since closed) orders."""
        return order_id in self._closed

    def bind_order_id(self, key: uuid.UUID, order_id: str) -> None:
        e = self.orders.get(key)
        if e is not None:
            e.order_id = order_id
            self._by_order_id[order_id] = key
            self._flush_parked(order_id)

    def _maybe_close(self, e: OrderEntry) -> None:
        if e.paper:
            return
        expired = e.expired(self._clock.now())
        if (e.open and not expired) or e.pending_traded > EPS:
            return
        if e.status in (OrderStatus.PENDING, OrderStatus.SENT, OrderStatus.UNKNOWN):
            return
        if not e.risk_reducing and not e.external:
            self.ledger.add_spend(e.bucket, e.exchange_id, e.traded_applied * e.price)
        if e.order_id is not None:
            self._closed[e.order_id] = _ClosedOrder(
                e.bucket, e.family, e.exchange_id, e.side, e.risk_reducing or e.external
            )
            # Only closes whose outcome we do not know (reviewer 10-02: a confirmed
            # cancel cannot have filled its remainder, so it must not inflate coverage).
            if (not e.external and (e.uncertain_close or expired)
                    and e.quantity - e.traded_applied > EPS):
                self._recent_closed[e.order_id] = (e, self._clock.now())
            self._by_order_id.pop(e.order_id, None)
        else:
            self._remember_unacked(e)
        self.orders.pop(e.key, None)

    def sweep(self) -> None:
        self.expire_parked()
        self._prune_recent_closed()
        for e in list(self.orders.values()):
            self._maybe_close(e)

    # -------------------------------------------------------------- metrics

    def _party_sign(self, exchange_id: str) -> float | None:
        party = self._mapping.party(exchange_id)
        if party is Party.DEM:
            return 1.0
        if party is Party.REP:
            return -1.0
        return None

    def party_known(self, exchange_id: str) -> bool:
        return self._party_sign(exchange_id) is not None

    def side_fair_value(self, exchange_id: str, side: Side) -> float | None:
        """Side-relative fair value for the swing charge: our FV (any age: it is still our
        best estimate of what a swing does), else SIG's REST valuation of a held
        position, else None (-> the leg is charged at full cost)."""
        p: float | None = None
        if self.fair_values is not None:
            fv = self.fair_values.get(exchange_id)
            if fv is not None and math.isfinite(fv.p) and 0.0 <= fv.p <= 1.0:
                p = fv.p
        if p is None:
            st = self.positions.get(exchange_id)
            if st is not None and st.rest_mark is not None and math.isfinite(st.rest_mark):
                p = min(max(float(st.rest_mark), 0.0), 1.0)
        if p is None:
            return None
        return p if side is Side.YES else 1.0 - p

    def race_of(self, exchange_id: str) -> tuple[str, float | None] | None:
        """(race label, party sign) of an exchange, or None if its mapping has no race."""
        row = self._mapping.get(exchange_id)
        if row is None:
            return None
        hit = self._race_cache.get(exchange_id)
        if hit is None or hit[0] is not row:  # rows are immutable; upsert replaces them
            race = row.race()
            hit = (row, race.label if race is not None else None)
            self._race_cache[exchange_id] = hit
        if hit[1] is None:
            return None
        return hit[1], self._party_sign(exchange_id)

    def swing_scale(self, exchange_id: str) -> float:
        row = self._mapping.get(exchange_id)
        return office_scale(row.office if row is not None else None, self.limits)

    def leg_charges(self, exchange_id: str, side: Side, price: float,
                    qty: float) -> dict[str, float]:
        """Charge of a NEW leg (``qty`` shares of ``side`` at side-relative ``price``) in
        every D measure. Unknown party -> full cost in every measure."""
        cost = abs(qty) * price
        if self._party_sign(exchange_id) is None:
            return {k: cost for k in D_MEASURES}
        lim = self.limits
        v = self.side_fair_value(exchange_id, side)
        scale = self.swing_scale(exchange_id)
        return {
            D_COST: cost,
            D_SWING: leg_charge(qty, cost, v, 1.0, scale, lim),
            D_TAIL: leg_charge(qty, cost, v, lim.d_swing_tail_sigmas, scale, lim),
        }

    def _metrics(
        self,
        exchange_id: str,
        entries: list[OrderEntry],
        extra: tuple[Side, float, float] | None,
        now: datetime,
        extra_rr: bool = False,
        measures: tuple[str, ...] = D_MEASURES,
    ) -> _ExMetrics:
        """Per-exchange metrics. Without an ``extra`` intent the result is memoized on
        EVERY input it reads (position qty/cost, each entry's side/price/pending traded/
        live remaining/closing flag, party, swing scale, both sides' fair values, the
        limits object, the measures): an unchanged exchange is not recomputed on the
        next view, and any change -- reserve, fill, close, expiry, position load, a new
        fair value, a config swap -- is a different key (CPU, 2026-10-02)."""
        st = self.positions.get(exchange_id)
        pos = (st.qty, st.cost) if st else (0.0, 0.0)
        pend = [(e.side, e.pending_traded, e.price) for e in entries
                if e.pending_traded > EPS]
        live = [(e.side, e.price, r, e.risk_reducing and not e.external)
                for e in entries if (r := e.live_remaining(now)) > EPS]
        s = self._party_sign(exchange_id)
        swing = s is not None and any(k != D_COST for k in measures)
        scale = self.swing_scale(exchange_id) if swing else 0.0
        v_yes = self.side_fair_value(exchange_id, Side.YES) if swing else None
        v_no = self.side_fair_value(exchange_id, Side.NO) if swing else None
        key: tuple[object, ...] | None = None
        if extra is None:
            key = (pos, tuple(pend), tuple(live), s, scale, v_yes, v_no, measures)
            hit = self._metrics_memo.get(exchange_id)
            if hit is not None and hit[0] is self.limits and hit[1] == key:
                self.metrics_memo_hits += 1
                return hit[2]
        m = self._compute_metrics(pos, pend, live, extra, extra_rr, s, scale,
                                  {Side.YES: v_yes, Side.NO: v_no}, measures)
        if key is not None:
            self._metrics_memo[exchange_id] = (self.limits, key, m)
        return m

    def _compute_metrics(
        self,
        pos: tuple[float, float],
        pend: list[tuple[Side, float, float]],
        live: list[tuple[Side, float, float, bool]],
        extra: tuple[Side, float, float] | None,
        extra_rr: bool,
        s: float | None,
        scale: float,
        v_side: dict[Side, float | None],
        measures: tuple[str, ...],
    ) -> _ExMetrics:
        qty, cost = pos
        for side_, traded, price_ in pend:
            qty, cost, _, _ = apply_buy(qty, cost, side_, traded, price_)
        # (price, remaining, is_extra, risk_reducing). Netting order: risk-reducing
        # entries first, then the rest, each group in insertion order (stable sort); the
        # evaluated intent goes last in its group.
        buys: dict[Side, list[tuple[float, float, bool, bool]]] = {Side.YES: [], Side.NO: []}
        for side_, price_, r, rr_ in live:
            buys[side_].append((price_, r, False, rr_))
        if extra is not None:
            buys[extra[0]].append((extra[1], extra[2], True, extra_rr))
        for lst in buys.values():
            lst.sort(key=lambda b: not b[3])
        m = _ExMetrics(pos_cost=cost, eff_qty=qty)
        m.unc_yes, m.unc_no = 0.0, 0.0
        uncovered: dict[Side, float] = {}
        final: dict[Side, tuple[float, float]] = {}  # position after ALL buys of a side fill
        worst = cost
        for side in (Side.YES, Side.NO):
            q, c = qty, cost
            unc = 0.0
            for price, r, is_extra, _rr in buys[side]:
                q, c, _, netted = apply_buy(q, c, side, r, price)
                u = (r - netted) * price
                unc += u
                if is_extra:
                    m.intent_uncovered = u
            uncovered[side] = unc
            final[side] = (q, c)
            worst = max(worst, c)
        m.unc_yes, m.unc_no = uncovered[Side.YES], uncovered[Side.NO]
        m.uncovered = m.unc_yes + m.unc_no
        m.worst_cost = worst
        if s is None:
            m.unknown_cost = cost + m.uncovered
            m.race_pro_d = m.race_pro_r = worst
            return m
        # Race exposure: the side's cost after all of ITS buys fill, if that side is held
        # then (a scenario that only nets an opposite holding leaves 0 on this side).
        q_d, c_d = final[Side.YES if s > 0 else Side.NO]
        m.race_pro_d = c_d if q_d * s > EPS else 0.0
        q_r, c_r = final[Side.NO if s > 0 else Side.YES]
        m.race_pro_r = c_r if q_r * s < -EPS else 0.0
        lim = self.limits
        sigmas = {D_SWING: 1.0, D_TAIL: lim.d_swing_tail_sigmas}

        gain_credit = lim.d_swing_hedge_credit == "gain"

        def d_of(q: float, c: float, measure: str, scenario: int = 0) -> float:
            # Direction: +1 for YES on D / NO on R (pro-D), -1 for the reverse.
            # Weight: v0 = cost (policy section 3); v1 = the held side's fair-value loss
            # in an adverse national swing, capped at cost and floored at 5% of cost
            # (risk/swing.py). ``scenario`` (+1 pro-D adverse = swing toward R, -1 the
            # mirror) only matters for d_swing_hedge_credit="gain": a leg that GAINS in
            # that swing (a hedge) is credited with its gain, not its loss in the
            # opposite swing (risk/swing.py: hedge_credit).
            if abs(q) <= EPS:
                return 0.0
            held = Side.YES if q > 0 else Side.NO
            direction = s if held is Side.YES else -s
            if measure == D_COST:
                w = c
            elif gain_credit and scenario != 0 and direction != scenario:
                w = hedge_credit(q, c, v_side[held], sigmas[measure], scale, lim)
            else:
                w = leg_charge(q, c, v_side[held], sigmas[measure], scale, lim)
            return direction * w

        # D-delta scenarios (per exchange, then summed across the account in _view):
        #
        # * "pro-D fills" = every buy of this exchange's pro-D side (YES on a D market,
        #   NO on an R market) fills in full; "pro-R fills" = the mirror. On ONE exchange
        #   the YES bids fill only if the price trades down to them and the NO bids (=
        #   offers to sell YES) only if it trades up to them, so a single directional
        #   move fills at most one side: each side goes into its own scenario and the two
        #   are never added together (they could only both fill on a round trip, and
        #   then they NET in SIG -- pairs pay 1 -- so |D| ends at or below one side).
        # * Across exchanges a national swing can fill the same-signed side of EVERY
        #   exchange at once, including both legs of one race: a YES bid on the D market
        #   and a NO bid on the R market are both pro-D and BOTH fill when the race moves
        #   toward R (D falls, R rises). They are therefore summed, never netted: there
        #   is no sound same-race offset.
        # * The scenario value is the D-delta of the position that RESULTS from the
        #   fills (apply_buy, same netting as the engine). An order that closes holdings
        #   (covered) therefore moves D in its scenario: e.g. a NO bid covering a YES
        #   holding on a D market removes that +cost in the pro-R scenario. (Before the
        #   2026-10-01 afternoon fix the covered part was dropped from the scenario while the
        #   holding kept counting, which UNDER-stated |D| when the closed holding was on
        #   the other side of the scenario.) Taking the per-exchange endpoint is exact:
        #   pro-D fills only ever raise signed D (netting a pro-R holding or adding
        #   pro-D), so sum-of-endpoints = the maximum over all per-exchange outcomes,
        #   and partial fills lie between "now" and the endpoint.
        #
        # d_up >= 0 and d_down <= 0 are the scenario moves relative to the position now.
        #
        # D-delta v1 (swing) keeps exactly this structure; only the weight of a holding
        # changes (cost -> swing loss, a function of |qty| and cost that is
        # non-decreasing in both; the cap-at-cost ``min(|q| x L, cost)`` keeps that, as
        # min/max of non-decreasing functions are non-decreasing). Pro-D fills either
        # net a pro-R holding (its |qty| and cost fall -> its weight falls) or add pro-D
        # shares (weight rises), so signed D is still monotone along the fills and the
        # endpoint is still the extreme. The "gain" hedge credit is also non-decreasing
        # in |qty| and cost, so the same argument holds per scenario.
        pro_d_side, pro_r_side = (Side.YES, Side.NO) if s > 0 else (Side.NO, Side.YES)
        for meas in measures:
            pos_hi = d_of(qty, cost, meas, +1)
            pos_lo = d_of(qty, cost, meas, -1)
            up = max(d_of(*final[pro_d_side], meas, +1) - pos_hi, 0.0)
            down = min(d_of(*final[pro_r_side], meas, -1) - pos_lo, 0.0)
            m.d[meas] = (pos_hi, up, pos_lo, down)
        return m

    def _view(self, intent: OrderIntent | None = None, *, bucket: str | None = None,
              risk_reducing: bool = False) -> ExposureView:
        if self._parked:
            self.expire_parked()
        now = self._clock.now()
        by_ex: dict[str, list[OrderEntry]] = defaultdict(list)
        for e in self.orders.values():
            by_ex[e.exchange_id].append(e)
        exchanges = set(self.positions) | set(by_ex)
        extra: tuple[Side, float, float] | None = None
        if intent is not None:
            side, price = intent.canonical()
            extra = (side, price, float(intent.quantity))
            exchanges.add(intent.exchange_id)
        car_full = car_exp = unknown = 0.0
        open_worst = open_both = 0.0
        w_rest = min(max(float(self.limits.car_resting_weight), 0.0), 1.0)
        intent_rests = intent is not None and (
            intent.strategy.split(":", 1)[0] in self.limits.car_resting_families)
        ex_worst: dict[str, float] = {}
        intent_unc = 0.0
        races: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        intent_race: str | None = None
        intent_race_delta = (0.0, 0.0)
        bankroll = self.bankroll(now)
        lim = self.limits.scaled(bankroll)
        measures = computed_d_measures(lim)
        dsum: dict[str, list[float]] = {k: [0.0, 0.0, 0.0, 0.0] for k in measures}
        for ex in exchanges:
            m = self._metrics(
                ex, by_ex.get(ex, []),
                extra if intent is not None and ex == intent.exchange_id else None, now,
                extra_rr=risk_reducing, measures=measures,
            )
            rk = self.race_of(ex)
            if rk is not None:
                acc_r = races[rk[0]]
                acc_r[0] += m.race_pro_d
                acc_r[1] += m.race_pro_r
                if intent is not None and ex == intent.exchange_id:
                    m0 = self._metrics(ex, by_ex.get(ex, []), None, now, measures=measures)
                    intent_race = rk[0]
                    intent_race_delta = (m.race_pro_d - m0.race_pro_d,
                                         m.race_pro_r - m0.race_pro_r)
            car_full += m.pos_cost + m.uncovered
            # Expected exposure: one price move fills at most one side of an exchange
            # (YES bids fill on a move down, NO bids on a move up); if both fill on a
            # round trip, the pairs net and pay 1, so cash out <= the worse side.
            # Resting buys count at car_resting_weight (SIG reserves no cash for them);
            # a taker intent under check counts in full (it fills now, not later).
            unc = m.unc_worst_side
            taker = (min(m.intent_uncovered, unc)
                     if intent is not None and ex == intent.exchange_id and not intent_rests
                     else 0.0)
            car_exp += m.pos_cost + taker + w_rest * (unc - taker)
            open_worst += m.unc_worst_side
            open_both += m.uncovered
            for k, (pos_hi, up, pos_lo, down) in m.d.items():
                acc = dsum[k]
                acc[0] += pos_hi
                acc[1] += up
                acc[2] += pos_lo
                acc[3] += down
            unknown += m.unknown_cost
            if m.worst_cost > EPS:
                ex_worst[ex] = m.worst_cost
            if intent is not None and ex == intent.exchange_id:
                intent_unc = m.intent_uncovered
        scen: dict[str, tuple[float, float]] = {
            k: (v[0] + v[1], v[2] + v[3]) for k, v in dsum.items()
        }
        if self.limits.d_swing_hedge_credit == "gain":
            # Each scenario is a LOSS in its own swing direction; a net gain is no loss.
            scen = {k: (max(hi_, 0.0), min(lo_, 0.0)) if k != D_COST else (hi_, lo_)
                    for k, (hi_, lo_) in scen.items()}
        abs_d = {k: max(abs(hi_), abs(lo_)) + unknown for k, (hi_, lo_) in scen.items()}
        primary = primary_d_measure(lim)
        hi, lo = scen[primary]
        d_signed = hi if abs(hi) >= abs(lo) else lo
        pending_cost = sum(e.pending_traded * e.price for e in self.orders.values())
        active = active_d_limits(lim)

        def charge(ex_id: str, side: Side, price: float, qty: float) -> dict[str, float]:
            c = self.leg_charges(ex_id, side, price, qty)
            return {k: c[k] for k in active}
        # Spend
        bucket_spend: dict[str, float] = defaultdict(float)
        bucket_ex: dict[tuple[str, str], float] = defaultdict(float)
        for k, v in self.ledger.data.closed_spend.items():
            b, _, ex = k.partition("|")
            bucket_spend[b] += v
            bucket_ex[(b, ex)] += v
        for e in self.orders.values():
            if e.risk_reducing or e.external:
                continue
            amt = (max(e.traded_reported, e.traded_applied) + e.live_remaining(now)) * e.price
            bucket_spend[e.bucket] += amt
            bucket_ex[(e.bucket, e.exchange_id)] += amt
        if intent is not None and bucket is not None and not risk_reducing:
            bucket_spend[bucket] += intent.max_cost
            bucket_ex[(bucket, intent.exchange_id)] += intent.max_cost
        return ExposureView(
            capital_at_risk=car_full if lim.car_mode == "full" else car_exp,
            d_delta=d_signed,
            abs_d_delta=abs_d[primary],
            unknown_party_cost=unknown,
            exchange_worst_cost=ex_worst,
            bucket_spend=dict(bucket_spend),
            bucket_exchange_spend=dict(bucket_ex),
            ts=now,
            intent_uncovered=intent_unc,
            d_pro_d=hi,
            d_pro_r=lo,
            abs_d=abs_d,
            d_scenarios=scen,
            d_limits=active,
            d_primary=primary,
            charge=charge,
            capital_at_risk_full=car_full,
            capital_at_risk_expected=car_exp,
            opening_cost_worst_side=open_worst,
            opening_cost_both_sides=open_both,
            pending_trade_cost=pending_cost,
            cash_estimate=self.cash_estimate(now),
            bankroll=bankroll,
            race_exposure={k: (v[0], v[1]) for k, v in races.items()
                           if v[0] > EPS or v[1] > EPS or k == intent_race},
            race_cap=float(lim.max_race_cost),
            intent_race=intent_race,
            intent_race_pre=((races[intent_race][0] - intent_race_delta[0],
                              races[intent_race][1] - intent_race_delta[1])
                             if intent_race is not None else (0.0, 0.0)),
            race_of=self.race_of,
        )

    def view(self) -> ExposureView:
        return self._view()

    def snapshot(self) -> ExposureSnapshot:
        return self._view().to_snapshot()

    def with_intent(
        self, intent: OrderIntent, *, bucket: str | None = None, risk_reducing: bool = False
    ) -> ExposureView:
        """Worst-case post-trade exposures assuming the intent fully fills."""
        return self._view(intent, bucket=bucket, risk_reducing=risk_reducing)

    def is_risk_reducing(self, intent: OrderIntent) -> bool:
        """True iff the whole intent nets against current holdings after the open
        risk-reducing (closing) orders on the same side have claimed their share. Opening
        orders that sit on the same side do not get ahead of it: the intent is evaluated
        as a closing order (``risk_reducing=True`` -> netted in the closing group), so a
        false claim is still rejected when holdings minus other closes cannot cover it."""
        return self.with_intent(intent, risk_reducing=True).intent_uncovered <= EPS

    # ------------------------------------------------------------------ P&L

    def pnl_inputs(self, mark: Callable[[str], float | None]) -> PnlInputs:
        """Realized (ledger) + unrealized at SIG marks (YES prices). A missing mark falls
        back to the REST snapshot's valuation price; if that is missing too the position
        is valued at cost (unrealized 0) and reported.

        ``sniper_unrealized`` is the sniper ENTRY SPREAD only (D3): each sniper lot's
        mark-vs-entry gap is frozen at the first mark observed after its fill (this
        call runs every ~10 s and after fills); subsequent moves are not included."""
        unreal = sniper = value = 0.0
        missing: list[str] = []
        for ex, st in self.positions.items():
            if st.side is None:
                continue
            m = mark(ex)
            if m is None:
                # Fall back to SIG's own valuation from the last REST snapshot rather
                # than valuing at cost (which would hide a loss on that position).
                m = st.rest_mark
            if m is None:
                missing.append(ex)
                continue
            mside = m if st.side is Side.YES else 1.0 - m
            value += abs(st.qty) * mside
            unreal += abs(st.qty) * mside - st.cost
            if st.sniper_unpriced_qty > EPS:
                st.sniper_spread += st.sniper_unpriced_qty * mside - st.sniper_unpriced_cost
                st.sniper_unpriced_qty = st.sniper_unpriced_cost = 0.0
            if st.sniper_qty > EPS:
                sniper += st.sniper_spread
        return PnlInputs(self.ledger.data.realized_pnl, unreal, sniper, missing, value)

    def rest_position_value(self, mark: Callable[[str], float | None], *,
                            poll: tuple[datetime, Mapping[str, float]] | None = None
                            ) -> float | None:
        """Value (side-relative, at ``mark`` YES prices, else SIG's snapshot mark, else
        SIG's average cost) of SIG's last REST positions snapshot plus the signed
        quantity of fills this book applied that executed AFTER the snapshot. None
        before any snapshot.

        Paired with SIG's cash balance (read right after the positions) it is a coherent
        account value even when the book MISSED one of our fills: that fill is in SIG's
        cash and in SIG's positions alike (loss.py cash cross-check; Montana, 10-02: a
        64k catch missing from the book looked like a 64k loss -> false daily kill).

        ``poll`` (as_of, signed quantities): the fast position poll's latest snapshot
        (ops/position_poll.py). When it is NEWER than the adopted snapshot its
        quantities replace the adopted ones (plus fills applied after the poll); prices
        still come from ``mark``, else the adopted snapshot's mark / average cost
        (10-03 review: the cash cross-check ignored the newer poll)."""
        as_of = self.rest_snapshot_as_of
        if poll is not None and (as_of is None or poll[0] > as_of):
            as_of = poll[0]
            qty = {ex: float(q) for ex, q in poll[1].items()}
        elif as_of is None:
            return None
        else:
            qty = {ex: q for ex, (q, _, _) in self.rest_snapshot.items()}
        for ts, ex, d in self._qty_flows:
            if ts > as_of:
                qty[ex] = qty.get(ex, 0.0) + d
        total = 0.0
        for ex, q in qty.items():
            if abs(q) <= EPS:
                continue
            snap = self.rest_snapshot.get(ex)
            m = mark(ex)
            if m is None and snap is not None:
                m = snap[2]
            if m is not None:
                total += abs(q) * (m if q > 0 else 1.0 - m)
                continue
            st = self.positions.get(ex)
            if snap is not None and abs(snap[0]) > EPS and (snap[0] > 0) == (q > 0):
                total += snap[1] * abs(q) / abs(snap[0])  # at SIG's average cost
            elif st is not None and abs(st.qty) > EPS and (st.qty > 0) == (q > 0):
                total += st.cost * abs(q) / abs(st.qty)
        return total

    def open_entries(self) -> list[OrderEntry]:
        return list(self.orders.values())
