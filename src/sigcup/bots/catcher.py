"""Catcher quotes (approved by Nate 2026-10-01 12:20 ET).

Rest deep bids BEHIND SIG's market maker on every tradable exchange, so that careless
market orders / oversize orders that walk through the MM's ~1000 shares fill us at a
large discount to fair value. Deterministic code only: no LLM in this path.

Per exchange (mapping verified, FV confidence >= 0.7, FV <= 60 s old):

- LADDER (Nate ~14:00 ET): per side, one order per level ``(offset, weight)`` in
  ``CatcherConfig.levels``. Level k bids YES at ``round_to_tick(fair - offset_k, "down")``
  and NO at ``round_to_tick((1 - fair) - offset_k, "down")`` (= an offer to sell YES at
  fair + offset_k). A careless seller walks through the MM, then L1, then L2, ...
- Never the best bid: with ONE level (legacy), a level at/above the MM's best bid for
  that side (our own resting size excluded) goes one tick below the best bid (still >=
  ``offset`` through fair); with SEVERAL levels such a level is skipped (the deeper levels
  already sit behind the MM). No bid to hide behind, or price < 0.005 -> skipped.
- Size ``min(max_shares, floor(notional * confidence_factor / price))`` with
  ``notional = weight * side_budget``; ``side_budget = per_order_notional`` for one level
  (legacy) and ``min(per_order_notional * n_levels, exchange_cap / 2)`` for n > 1. The
  confidence factor (0 at 0.5 -> 1 at 1.0) is the binding policy rule "size scales
  linearly from 0.5 to 1.0" (policy section 2). Each order's ``min_edge`` = its offset;
  levels whose offset is below ``edge_floor`` (mirror of the risk manager's catcher
  min-edge floor) are skipped instead of being sent to certain rejection.
- Budget: resting notional <= ``resting_budget``; also never more than the strategy's
  risk budget (fills + open), the per-exchange cap, or the account capital-at-risk limit
  minus ``capital_reserve`` (head-room kept for the sniper). Cheapest prices first (most
  shares per SUSQie), ties by exchange id.
- Orders expire after ``order_ttl_s``. A slot (exchange, side, level) is re-placed as soon as
  its previous order has expired (+ the ExposureBook's grace) or was cancelled, so
  re-placement is rolling and never double-counts the budget.
- Writes go only through the ``OrderGateway`` bound to ``config.key`` (PROBES) plus any
  ``extra_gateways`` (e.g. EXTRA1; Nate ~14:40 ET), in batches of <= 50. Every key is a
  "lane" with its OWN ``WritePacer`` (``writes_per_min`` / ``min_write_spacing_s`` each),
  and each tick does at most one write per ready lane, round-robin, so placements and
  cancels spread across the keys. Cancels use ``gateway.cancel_order`` per order (SIG
  cancels by order id at the account level, so any of our keys may cancel it; the
  placing key is preferred when it is ready), NEVER ``cancel_all`` (that would cancel the
  sniper's orders too).
- FV guard: FV moved >= 0.02 from the FV an order was priced at, confidence < 0.7, FV
  stale or missing -> cancel that order (adverse first) and re-place next pass.
- Fills: no re-placement on that exchange+side+level for ``fill_cooldown_s``; INFO alert.
- Markout guard: >= 5 fills measured at 5 minutes with mean FV markout < -0.03 -> stop,
  cancel, CRITICAL alert.
- Kill / pause (all, catcher or any of the catcher's keys) -> stop and cancel our orders.
- D-delta budget (policy section 3: D-delta = sign x cost, +1 = YES on a D market / NO on
  an R market): before each cycle the room per direction is ``max_abs_d_delta *
  d_delta_share - unknown_party_cost - |d_pro_d|`` for pro-D legs (``|d_pro_r|`` for
  pro-R legs) from the account ExposureView; legs that do not fit are skipped (left
  unfunded) instead of collecting MAX_D_DELTA rejections. Same cheapest-first order.
  ``d_delta_share`` (0.70, 2026-10-01 PM) keeps the rest of the account limit free for
  the sniper's instant trades. When the account already sits at/over the share in a
  direction (limit lowered, positions moved), the room is 0: no new legs that way;
  resting orders are NOT cancelled, they expire on their own.
- Holding guard (``skip_opposite_when_holding``): no bid on the side opposite to a
  position we hold on that exchange. That bid is an offer at fair + offset on the held
  side, overlapping the recycler's at-fair offer, and it is not a hedge we want to rest.
- Risk-limit rejections are logged and that slot is not re-sent for
  ``reject_cooldown_s`` (and never with parameters altered to fit a limit).

DEEP ladder (Nate ~15:35 ET, "stand in the middle of the staircase"; ``deep_enabled``):
the ladder above is the "shallow" ladder and is unchanged. On the deep target set
(``deep_exchanges``: the 12 newest exchanges 1066-1077 + 840/979/1049/1058, plus every
verified exchange whose FV is decided, <= ``decided_lo`` or >= ``decided_hi``) each side
also gets:

- one order per ``deep_offsets`` (0.40/0.60/0.80/0.95 through fair; price < 0.005 ->
  skipped). Deep levels need no bid to hide behind (they are 40+ pts through fair).
- a "bucket-front" level: if competitor resting size >= ``deep_bucket_min_qty`` (our own
  size excluded) sits at a side-relative price still >= ``deep_bucket_min_through`` through
  fair, one order ONE TICK BETTER than the best such bucket, so a sweep fills us first
  (price priority). Re-priced (cancel + re-place) only if a bucket later sits strictly
  ahead of it and the order is >= ``deep_bucket_reprice_min_s`` old.
- size by worst-case cost, no share cap: ``floor(min(deep_level_cost, order cap) x
  confidence_factor / price)``; the order cap is ``RiskCaps.deep_order_cost`` (offset >=
  0.40) or ``RiskCaps.max_order_cost``.
- strategy ``"catcher:deep"`` (risk family/bucket ``"catcher"``), min_edge = the offset.
- TTL ``deep_ttl_s`` (4 h, rolling re-placement on expiry); FV-move cancel only at
  ``deep_fv_move_cancel`` (0.05); after a full fill the slot re-arms after
  ``deep_rearm_s`` (seconds, not the shallow 60 s cooldown).
- budgets: deep resting notional <= ``deep_resting_budget`` inside the shared
  ``resting_budget``; per exchange deep spend (fills + open) <= min(``deep_exchange_cap``,
  risk catcher cap) and the whole catcher bucket <= the risk catcher cap; shallow spend
  per exchange stays <= ``exchange_cap`` (deep spend is not charged to it). Deep legs on
  explicit targets are funded first, then deep legs on auto-included decided markets,
  then shallow legs (cheapest first within each tier).
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Protocol

import structlog
from pydantic import BaseModel, ConfigDict, model_validator

from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import Clock, SystemClock
from sigcup.core.interfaces import BookProvider, FairValueProvider, MappingProvider, OrderGateway
from sigcup.core.models import (
    MIN_PRICE,
    TICK,
    Action,
    AlertEvent,
    AlertLevel,
    BookLevel,
    BookUpdate,
    Event,
    FairValue,
    FairValueEvent,
    Fill,
    FillEvent,
    KeyName,
    KillEvent,
    MappingRow,
    OrderBook,
    OrderIntent,
    OrderRecord,
    OrderRecordEvent,
    OrderStatus,
    OrderUpdateEvent,
    Party,
    PauseEvent,
    QuarantineEvent,
    RejectReason,
    RiskDecision,
    Side,
    Speed,
    round_to_tick,
)

log = structlog.get_logger(__name__)

STRATEGY = "catcher"
DEEP_STRATEGY = "catcher:deep"  # risk family / spend bucket stays "catcher"
EPS = 1e-9

# Slot level numbers: shallow levels are 0..n-1; deep level k is DEEP_LEVEL_BASE + k;
# the bucket-front level is BUCKET_FRONT_LEVEL.
DEEP_LEVEL_BASE = 100
REFILL_LEVEL = 198  # temporary after-sweep level
BUCKET_FRONT_LEVEL = 199

# Deep target set (plan S1): the 12 newest exchanges took 73% of the sweep gift on Oct 1,
# plus House-control D (840), SC-Sen R (979), 1049, 1058.
DEFAULT_DEEP_EXCHANGES: tuple[str, ...] = (
    *(str(i) for i in range(1066, 1078)), "840", "979", "1049", "1058",
)
DEFAULT_DEEP_OFFSETS: tuple[float, ...] = (0.40, 0.60, 0.80, 0.95)


def is_deep_level(level: int) -> bool:
    return level >= DEEP_LEVEL_BASE


@dataclass(frozen=True)
class RiskCaps:
    """Live caps read from the risk config (``app`` builds this from ``RiskManager.config``
    on every plan, so a risk-config swap flows through). None = no cap known."""

    catcher_exchange_cap: float | None = None  # risk cap on the "catcher" bucket per exchange
    account_exchange_cap: float | None = None  # account per-exchange worst-case cost limit
    max_order_cost: float | None = None
    deep_order_cost: float | None = None  # cap for orders >= deep_order_min_edge through fair
    deep_order_min_edge: float | None = None  # None = CatcherConfig.deep_order_cost_min_offset


# Default ladder (Nate ~14:00 ET): (offset, weight). Nate also approved lowering the
# risk manager's catcher min-edge floor (risk/limits.py "catcher" StrategyConfig.min_edge,
# effective min = max(floor, intent.min_edge)) from 0.10 to 0.06 so L1 is not rejected.
DEFAULT_LEVELS: tuple[tuple[float, float], ...] = ((0.06, 0.20), (0.10, 0.35), (0.16, 0.45))
# Floor-0.10-compatible fallback if the risk floor stays at 0.10.
FLOOR_010_LEVELS: tuple[tuple[float, float], ...] = ((0.10, 0.25), (0.14, 0.35), (0.20, 0.40))


class CatcherConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    # Legacy single-level offset: used only when ``levels`` is None/empty.
    offset: float = 0.10
    # Ladder per side: (offset through fair, share of the per-exchange-side budget),
    # shallowest first. One level = exactly the pre-ladder behaviour.
    levels: tuple[tuple[float, float], ...] | None = DEFAULT_LEVELS
    # Mirror of the risk manager's catcher min-edge floor (StrategyConfig.min_edge, 0.06
    # per Nate ~14:00): levels with a smaller offset are skipped (they would be rejected).
    edge_floor: float = 0.06
    min_confidence: float = 0.7
    fv_max_age_s: float = 60.0
    min_price: float = MIN_PRICE
    max_shares: int = 20_000  # option C (Nate 12:55)
    per_order_notional: float = 2_000.0  # option C (was 150)
    resting_budget: float = 90_000.0  # option C (was 30,000)
    # Pre-filters mirroring the risk manager (it enforces them anyway):
    strategy_budget: float | None = 90_000.0  # catcher spend: fills + open
    exchange_cap: float | None = 5_000.0  # catcher spend per exchange
    capital_limit: float = 60_000.0  # account capital at risk (policy section 2)
    capital_reserve: float = 10_000.0  # capital-at-risk head-room left for the sniper
    # Share of the LIVE capital limit kept free for takers (sniper, mm): the reserve is
    # max(capital_reserve, capital_reserve_frac * limit). 2026-10-01 evening: the catcher
    # filled the whole cap and the sniper was rejected on every buy.
    capital_reserve_frac: float = 0.25
    # Weight the risk layer gives our resting bids in capital at risk (RiskLimits
    # car_resting_weight); capital room in risk units / weight = notional we may rest.
    capital_resting_weight: float = 1.0
    # D-delta pre-filter: fallback limit if no ``d_limit`` callable is given (the app
    # should pass the live risk-config value). The catcher plans only within this share
    # of the account limit per direction (2026-10-01 PM: 0.95 -> 0.70, so the sniper's
    # instant, high-hit-rate trades find D-delta room). The risk manager's limit itself
    # is unchanged.
    d_delta_limit: float = 25_000.0
    d_delta_share: float = 0.70
    # Never bid the side opposite to a position we hold on that exchange (the recycler
    # offers the holding at fair; this bid would be a deeper duplicate offer).
    skip_opposite_when_holding: bool = True
    order_ttl_s: float = 210.0
    # The ExposureBook keeps counting an order 3 s past its expiration: re-place after that
    # so the old and new order never both count against the budget.
    expiry_grace_s: float = 3.5
    batch_size: int = 50
    key: KeyName = KeyName.PROBES
    writes_per_min: int = 20  # < the 24/min token bucket on the key
    min_write_spacing_s: float = 2.6  # token bucket refills one write per 2.5 s
    rate_limit_backoff_s: float = 60.0
    fv_move_cancel: float = 0.02
    fill_cooldown_s: float = 60.0
    reject_cooldown_s: float = 600.0  # risk-limit / SIG rejection
    transient_cooldown_s: float = 30.0  # FV / edge rejection (FV moved meanwhile)
    markout_horizon_s: float = 300.0
    markout_give_up_s: float = 120.0
    markout_min_fills: int = 5
    markout_stop_below: float = -0.03
    tick_s: float = 0.5
    full_check_s: float = 5.0
    until: datetime | None = None  # stop placing at this time (None: run until stopped)

    # ---- DEEP ladder (Nate ~15:35 ET; staged rollout, stage 1) ----
    deep_enabled: bool = False  # app: --catcher-deep
    deep_exchanges: tuple[str, ...] = DEFAULT_DEEP_EXCHANGES
    deep_include_decided: bool = True  # + any verified exchange with a decided FV
    decided_lo: float = 0.05
    decided_hi: float = 0.95
    deep_offsets: tuple[float, ...] = DEFAULT_DEEP_OFFSETS
    deep_level_cost: float = 1_500.0  # worst-case cost per deep order (1,000-2,000)
    deep_order_cost_cap: float = 2_000.0  # fallback if RiskCaps has no deep_order_cost
    deep_order_cost_min_offset: float = 0.40  # deep_order_cost applies from this depth
    deep_bucket_front: bool = True
    deep_bucket_min_qty: float = 20_000.0
    deep_bucket_min_through: float = 0.20
    deep_bucket_reprice_min_s: float = 60.0
    # Per-exchange deep cap: None = follow the risk config's catcher cap (15% of bankroll,
    # >= 15k per Nate); a number = min(number, risk cap). Without any risk cap: default.
    deep_exchange_cap: float | None = None
    deep_exchange_cap_default: float = 15_000.0
    deep_resting_budget: float = 60_000.0  # inside resting_budget (shallow keeps >= 30k)
    deep_ttl_s: float = 4 * 3600.0
    deep_fv_move_cancel: float = 0.05
    deep_rearm_s: float = 2.0
    # Hot-hours sizing: ``size_multiplier(exchange_id, now)`` scales deep level costs
    # (always bounded by the risk config's per-order cap); clamped to [0, this].
    deep_size_multiplier_max: float = 5.0
    # After-sweep refill (Nate, ~16:00 ET): a sweep = our deep level filled, or >=
    # ``sweep_min_qty`` shares removed from >= ``sweep_min_levels`` bid levels at/above the
    # new best bid within ``sweep_window_s`` (pushed books). Then deep slots on that side
    # re-arm at once and ONE temporary level goes one tick better than the new best
    # competitor bid still >= ``refill_min_through`` through fair, TTL ``refill_ttl_s``.
    deep_refill: bool = True
    sweep_min_qty: float = 5_000.0
    sweep_min_levels: int = 2
    sweep_window_s: float = 2.0
    refill_min_through: float = 0.20
    refill_ttl_s: float = 600.0
    refill_arm_s: float = 30.0  # an armed refill not placed within this is dropped
    @model_validator(mode="after")
    def _check_levels(self) -> CatcherConfig:
        doffs = list(self.deep_offsets)
        if any(not (math.isfinite(o) and 0 < o < 1) for o in doffs):
            raise ValueError(f"deep offsets must be in (0, 1): {doffs}")
        if any(b <= a + EPS for a, b in itertools.pairwise(doffs)):
            raise ValueError(f"deep offsets must be strictly increasing: {doffs}")
        if not (math.isfinite(self.deep_level_cost) and self.deep_level_cost > 0):
            raise ValueError(f"deep_level_cost must be > 0: {self.deep_level_cost}")
        lv = self.ladder()
        offs = [o for o, _ in lv]
        if any(not (math.isfinite(o) and 0 < o < 1) for o in offs):
            raise ValueError(f"catcher level offsets must be in (0, 1): {offs}")
        if any(b <= a + EPS for a, b in itertools.pairwise(offs)):
            raise ValueError(f"catcher level offsets must be strictly increasing: {offs}")
        ws = [w for _, w in lv]
        if any(not (math.isfinite(w) and w > 0) for w in ws) or sum(ws) > 1 + 1e-6:
            raise ValueError(f"catcher level weights must be > 0 and sum to <= 1: {ws}")
        if not (math.isfinite(self.d_delta_share) and 0.0 <= self.d_delta_share <= 1.0):
            raise ValueError(f"d_delta_share must be in [0, 1]: {self.d_delta_share}")
        return self

    def ladder(self) -> tuple[tuple[float, float], ...]:
        """(offset, weight) per level, shallowest first."""
        if not self.levels:
            return ((self.offset, 1.0),)
        return tuple((float(o), float(w)) for o, w in self.levels)

    @property
    def n_levels(self) -> int:
        return len(self.ladder())

    @property
    def side_budget(self) -> float:
        """Notional for one exchange-side across all its levels."""
        n = self.n_levels
        if n == 1:
            return self.per_order_notional  # legacy: exactly as before the ladder
        cap_half = self.exchange_cap / 2 if self.exchange_cap is not None else math.inf
        return min(self.per_order_notional * n, cap_half)

    def level_notional(self, level: int) -> float:
        return self.ladder()[level][1] * self.side_budget

    def deep_slot_levels(self) -> tuple[int, ...]:
        lv = tuple(DEEP_LEVEL_BASE + k for k in range(len(self.deep_offsets)))
        if self.deep_bucket_front:
            lv = (*lv, BUCKET_FRONT_LEVEL)
        return (*lv, REFILL_LEVEL) if self.deep_refill else lv

    def is_decided(self, p: float) -> bool:
        return p <= self.decided_lo + EPS or p >= self.decided_hi - EPS


# --------------------------------------------------------------------------------------
# Pure pricing / planning
# --------------------------------------------------------------------------------------


class SpendView(Protocol):
    """What the planner needs from the account exposure (``risk.exposure.ExposureView``)."""

    @property
    def capital_at_risk(self) -> float: ...

    @property
    def bucket_spend(self) -> Mapping[str, float]: ...

    @property
    def bucket_exchange_spend(self) -> Mapping[tuple[str, str], float]: ...


class DRoomLike(Protocol):
    """``risk.exposure.DRoom``: remaining D room in one direction for every active D
    measure (cost / 1-sigma swing / tail); ``take`` deducts a leg only if it fits all."""

    def take(self, exchange_id: str, side: Side, price: float, qty: float) -> bool: ...

    def copy(self) -> DRoomLike: ...


SideKey = tuple[str, Side]  # (exchange_id, side we buy)
Slot = tuple[str, Side, int]  # (exchange_id, side we buy, ladder level 0 = shallowest)
OwnLevels = Mapping[SideKey, Mapping[float, float]]  # side-relative price -> our resting qty


def d_sign_for(party: Party | None, side: Side) -> int | None:
    """+1 = YES on a D market or NO on an R market, -1 the reverse, None = unknown."""
    if party is Party.DEM:
        s = 1
    elif party is Party.REP:
        s = -1
    else:
        return None
    return s if side is Side.YES else -s


def _side_bids(book: OrderBook, side: Side) -> list[tuple[float, float]]:
    """Bids for ``side`` in side-relative prices, best first. NO bids are YES asks."""
    if side is Side.YES:
        lv: Iterable[BookLevel] = sorted(book.bids, key=lambda b: -b.price)
        return [(round(b.price, 3), float(b.quantity)) for b in lv]
    lv = sorted(book.asks, key=lambda a: a.price)
    return [(round(1 - a.price, 3), float(a.quantity)) for a in lv]


def best_other_bid(book: OrderBook | None, side: Side,
                   own: Mapping[float, float] | None = None) -> float | None:
    """Best bid on ``side`` (side-relative) excluding our own resting size."""
    if book is None:
        return None
    for price, qty in _side_bids(book, side):
        mine = (own or {}).get(price, 0.0)
        if qty - mine > EPS:
            return price
    return None


def catcher_price(fair_side: float, best_bid: float | None, offset: float,
                  min_price: float = MIN_PRICE, *,
                  step_behind: bool = True) -> tuple[float | None, str]:
    """Side-relative price for one catcher bid, or (None, skip reason).

    ``step_behind`` (single-level legacy): a level at/above the best bid moves one tick
    below it. Without it (ladder) such a level is skipped."""
    raw = fair_side - offset
    if raw < min_price - EPS:
        return None, "price_below_min"
    if best_bid is None:
        return None, "no_bid_to_hide_behind"
    price = round_to_tick(raw, "down")
    if price < min_price - EPS:
        return None, "price_below_min"
    if price >= best_bid - EPS:
        if not step_behind:
            return None, "at_or_above_best_bid"
        # Sit one tick behind the best bid; still >= offset through fair since
        # best_bid - tick < price <= fair - offset.
        price = round(best_bid - TICK, 3)
        if price < min_price - EPS:
            return None, "price_below_min"
    return price, "ok"


def size_for(price: float, confidence: float, cfg: CatcherConfig,
             notional: float | None = None) -> int:
    """Shares for one order; ``notional`` defaults to ``per_order_notional`` (legacy)."""
    cf = min(1.0, max(0.0, (confidence - 0.5) / 0.5))
    if price <= 0 or cf <= 0:
        return 0
    n = cfg.per_order_notional if notional is None else notional
    by_notional = math.floor(n * cf / price + EPS)
    return max(0, min(cfg.max_shares, by_notional))


def deep_size(price: float, confidence: float, cost_cap: float) -> int:
    """Deep levels: shares = floor(cost cap x confidence factor / price). NO share cap:
    the worst case of a bid is the price paid, so cost is what we limit."""
    cf = min(1.0, max(0.0, (confidence - 0.5) / 0.5))
    if price <= 0 or cf <= 0 or not math.isfinite(cost_cap) or cost_cap <= 0:
        return 0
    qty = math.floor(cost_cap * cf / price + EPS)
    # Rounding guard: never exceed the cost cap.
    while qty > 0 and qty * price > cost_cap + 1e-6:
        qty -= 1
    return max(0, qty)


def deep_price(fair_side: float, offset: float,
               min_price: float = MIN_PRICE) -> float | None:
    """Side-relative price ``offset`` through fair, rounded down to the tick; None below
    the minimum price."""
    raw = fair_side - offset
    if raw < min_price - EPS:
        return None
    price = round_to_tick(raw, "down")
    return price if price >= min_price - EPS else None


def competitor_buckets(book: OrderBook | None, side: Side,
                       own: Mapping[float, float] | None, min_qty: float,
                       max_price: float) -> list[tuple[float, float]]:
    """(price, competitor qty) of bid levels on ``side`` (side-relative) with at least
    ``min_qty`` shares that are not ours, priced <= ``max_price``; best price first."""
    if book is None:
        return []
    out: list[tuple[float, float]] = []
    for price, qty in _side_bids(book, side):
        other = qty - (own or {}).get(price, 0.0)
        if other >= min_qty - EPS and price <= max_price + EPS:
            out.append((price, other))
    return out


def bucket_front_price(fair_side: float, book: OrderBook | None, side: Side,
                       own: Mapping[float, float] | None, *, min_qty: float,
                       min_through: float, edge_floor: float,
                       min_price: float = MIN_PRICE) -> tuple[float | None, float | None, str]:
    """One tick better than the best competitor bucket that is still >= ``min_through``
    through fair: (our price, bucket price, reason)."""
    buckets = competitor_buckets(book, side, own, min_qty, fair_side - min_through)
    if not buckets:
        return None, None, "no_bucket"
    bucket = buckets[0][0]
    price = round(bucket + TICK, 3)
    if price < min_price - EPS:
        return None, bucket, "price_below_min"
    if fair_side - price < edge_floor - EPS:
        return None, bucket, "offset_below_floor"
    return price, bucket, "ok"


def swept_through(prev: OrderBook, new: OrderBook, side: Side
                  ) -> tuple[float, frozenset[float]]:
    """Bid size on ``side`` (side-relative) that disappeared at prices at/above the new
    best bid between two books: (shares removed, price levels touched). Deeper levels
    shrinking (cancels below the best) are not counted."""
    old = dict(_side_bids(prev, side))
    cur = dict(_side_bids(new, side))
    new_best = max(cur) if cur else -math.inf
    removed = 0.0
    levels: set[float] = set()
    for price, qty in old.items():
        if price < new_best - EPS:
            continue
        dq = qty - cur.get(price, 0.0)
        if dq > EPS:
            removed += dq
            levels.add(price)
    return removed, frozenset(levels)


@dataclass(frozen=True)
class Leg:
    """One planned catcher order."""

    exchange_id: str
    market_id: str
    title: str
    side: Side
    price: float  # side-relative
    qty: int
    fair: float  # YES terms
    confidence: float
    best_bid: float  # side-relative best bid we sit behind
    level: int = 0  # ladder level (0 = shallowest)
    offset: float = 0.10  # this level's offset through fair (= min_edge sent)
    d_sign: int = 0  # +1 pro-D, -1 pro-R, 0 = not D-constrained (unknown: never planned)
    deep: bool = False  # deep ladder / bucket-front level
    auto: bool = False  # deep leg on an auto-included decided market (not an explicit target)
    bucket: float | None = None  # bucket-front: competitor bucket price we sit ahead of

    @property
    def strategy(self) -> str:
        return DEEP_STRATEGY if self.deep else STRATEGY

    @property
    def tier(self) -> int:
        """Funding priority: explicit deep targets, then decided auto-includes, then
        shallow."""
        if self.level == REFILL_LEVEL:
            return 0
        if self.deep:
            return 1 if self.auto else 0
        return 2

    @property
    def label(self) -> str:
        if self.level == BUCKET_FRONT_LEVEL:
            return "BF"
        if self.level == REFILL_LEVEL:
            return "RF"
        if self.deep:
            return f"D{self.level - DEEP_LEVEL_BASE + 1}"
        return f"L{self.level + 1}"

    @property
    def slot(self) -> Slot:
        return (self.exchange_id, self.side, self.level)

    @property
    def side_key(self) -> SideKey:
        return (self.exchange_id, self.side)

    @property
    def cost(self) -> float:
        return self.price * self.qty

    @property
    def edge(self) -> float:
        fs = self.fair if self.side is Side.YES else 1 - self.fair
        return fs - self.price

    @property
    def d_delta(self) -> float:
        """Signed D-delta if fully filled (policy section 3: sign x cost)."""
        return self.d_sign * self.cost


@dataclass(frozen=True)
class Skip:
    exchange_id: str
    side: Side | None
    reason: str
    level: int | None = None


@dataclass
class Budget:
    resting: float
    strategy: float
    capital: float
    exchange_room: dict[str, float] = field(default_factory=dict)  # remaining per exchange
    exchange_cap: float | None = None
    # Remaining D-delta room per direction (+1 pro-D, -1 pro-R); missing = unconstrained.
    d_room: dict[int, float] = field(default_factory=dict)
    # Risk-layer D rooms (ExposureView.d_room, every active measure). When present for a
    # direction they replace ``d_room`` for it.
    d_rooms: dict[int, DRoomLike] = field(default_factory=dict)
    # Deep ladder: remaining deep resting notional, deep spend room per exchange (missing =
    # ``deep_exchange_cap``), whole-catcher-bucket room per exchange (risk cap; missing =
    # ``bucket_cap``) and account per-exchange worst-cost room (missing = ``account_cap``).
    deep_resting: float = math.inf
    deep_room: dict[str, float] = field(default_factory=dict)
    deep_exchange_cap: float | None = None
    bucket_room: dict[str, float] = field(default_factory=dict)
    bucket_cap: float | None = None
    # Keyed (exchange, side): a side's buys can only raise that side's final cost; the
    # start value (cap - current worst case of the exchange) is conservative.
    account_room: dict[tuple[str, Side], float] = field(default_factory=dict)
    account_cap: float | None = None
    # Per-race cap room (risk.exposure.RaceRoom, Nate ~21:00 ET 10-01): a leg on a race
    # at/over its cap in the leg's direction stays unfunded. None = not pre-checked.
    race_room: DRoomLike | None = None

    @property
    def total(self) -> float:
        return max(0.0, min(self.resting, self.strategy, self.capital))


class CatcherPlanner:
    """Pure evaluation + cheapest-first allocation."""

    def __init__(self, *, fair_values: FairValueProvider, mappings: MappingProvider,
                 books: BookProvider, config: CatcherConfig) -> None:
        self.fair_values = fair_values
        self.mappings = mappings
        self.books = books
        self.cfg = config

    def universe(self) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for row in self.mappings.rows():
            ex = row.sig_exchange_id
            if ex not in seen:
                seen.add(ex)
                out.append(ex)
        return out

    def fv_problem(self, fv: FairValue | None, now: datetime) -> str | None:
        """Why this FV cannot be traded by the catcher (None = usable)."""
        if fv is None:
            return "fv_missing"
        if not (math.isfinite(fv.p) and 0.0 <= fv.p <= 1.0 and math.isfinite(fv.confidence)):
            return "fv_invalid"
        if fv.confidence < self.cfg.min_confidence - EPS:
            return "low_confidence"
        if fv.age_s(now) > self.cfg.fv_max_age_s:
            return "fv_stale"
        return None

    def _prep(self, exchange_id: str, now: datetime
              ) -> tuple[MappingRow, Party, FairValue, OrderBook | None] | Skip:
        row = self.mappings.get(exchange_id)
        if row is None or not self.mappings.is_verified(exchange_id):
            return Skip(exchange_id, None, "mapping_not_verified")
        party = self.mappings.party(exchange_id)
        if party is None or d_sign_for(party, Side.YES) is None:
            return Skip(exchange_id, None, "party_unknown")
        fv = self.fair_values.get(exchange_id)
        problem = self.fv_problem(fv, now)
        if problem is not None or fv is None:
            return Skip(exchange_id, None, problem or "fv_missing")
        return row, party, fv, self.books.get(exchange_id)

    def _skip_side(self, held: float) -> Side | None:
        if self.cfg.skip_opposite_when_holding:
            if held > EPS:
                return Side.NO
            if held < -EPS:
                return Side.YES
        return None

    # ---- deep ladder

    def deep_target(self, exchange_id: str, now: datetime) -> bool | None:
        """None = not a deep target; False = explicit target; True = auto-included
        (verified exchange with a usable, decided FV)."""
        cfg = self.cfg
        if not cfg.deep_enabled:
            return None
        if exchange_id in cfg.deep_exchanges:
            return False
        if not cfg.deep_include_decided or not self.mappings.is_verified(exchange_id):
            return None
        fv = self.fair_values.get(exchange_id)
        if self.fv_problem(fv, now) is not None or fv is None:
            return None
        return True if cfg.is_decided(fv.p) else None

    def deep_legs_for(self, exchange_id: str, now: datetime, own: OwnLevels | None = None,
                      held: float = 0.0, caps: RiskCaps | None = None,
                      auto: bool = False, multiplier: float = 1.0,
                      refill_sides: Iterable[Side] = ()) -> tuple[list[Leg], list[Skip]]:
        """Deep levels + bucket-front (+ after-sweep refill on ``refill_sides``) for one
        exchange, both sides. ``multiplier`` scales the level cost (hot-hours sizing),
        always bounded by the per-order cost cap."""
        prep = self._prep(exchange_id, now)
        if isinstance(prep, Skip):
            return [], [prep]
        row, party, fv, book = prep
        cfg = self.cfg
        caps = caps or RiskCaps()
        legs: list[Leg] = []
        skips: list[Skip] = []
        skip_side = self._skip_side(held)
        base_cap = (caps.max_order_cost if caps.max_order_cost is not None
                    else cfg.deep_order_cost_cap)
        deep_cap = caps.deep_order_cost if caps.deep_order_cost is not None else base_cap
        mult = multiplier if math.isfinite(multiplier) else 1.0
        level_cost = cfg.deep_level_cost * min(max(0.0, mult), cfg.deep_size_multiplier_max)
        refill = set(refill_sides) if cfg.deep_refill else set()

        min_deep = (caps.deep_order_min_edge if caps.deep_order_min_edge is not None
                    else cfg.deep_order_cost_min_offset)

        def cost_cap(offset: float) -> float:
            cap = deep_cap if offset >= min_deep - EPS else base_cap
            return min(level_cost, cap)

        for side in (Side.YES, Side.NO):
            if side is skip_side:
                skips.append(Skip(exchange_id, side, "opposite_of_holding"))
                continue
            fair_side = fv.p if side is Side.YES else 1 - fv.p
            own_side = (own or {}).get((exchange_id, side))
            best = best_other_bid(book, side, own_side)
            prices: set[float] = set()
            d_sign = d_sign_for(party, side) or 0
            for k, offset in enumerate(cfg.deep_offsets):
                level = DEEP_LEVEL_BASE + k
                if offset < cfg.edge_floor - EPS:
                    skips.append(Skip(exchange_id, side, "offset_below_floor", level))
                    continue
                price = deep_price(fair_side, offset, cfg.min_price)
                if price is None:
                    skips.append(Skip(exchange_id, side, "price_below_min", level))
                    continue
                qty = deep_size(price, fv.confidence, cost_cap(offset))
                if qty < 1:
                    skips.append(Skip(exchange_id, side, "size_zero", level))
                    continue
                prices.add(price)
                legs.append(Leg(exchange_id, row.sig_market_id, row.title, side, price, qty,
                                fv.p, fv.confidence, best if best is not None else 0.0,
                                level, offset, d_sign, deep=True, auto=auto))
            if side in refill:
                leg = self._refill_leg(row, party, fv, book, side, own_side, prices,
                                       cost_cap, auto)
                if isinstance(leg, Skip):
                    skips.append(leg)
                else:
                    prices.add(leg.price)
                    legs.append(leg)
            if not cfg.deep_bucket_front:
                continue
            price, bucket, why = bucket_front_price(
                fair_side, book, side, own_side, min_qty=cfg.deep_bucket_min_qty,
                min_through=cfg.deep_bucket_min_through, edge_floor=cfg.edge_floor,
                min_price=cfg.min_price)
            if price is None:
                skips.append(Skip(exchange_id, side, why, BUCKET_FRONT_LEVEL))
                continue
            if price in prices or price in (own_side or {}):  # we already sit exactly there
                skips.append(Skip(exchange_id, side, "bucket_front_duplicate",
                                  BUCKET_FRONT_LEVEL))
                continue
            # min_edge sent = the edge at placement, floored to 0.001 (>= the floor).
            through = max(cfg.edge_floor, math.floor((fair_side - price) * 1000 + EPS) / 1000)
            qty = deep_size(price, fv.confidence, cost_cap(through))
            if qty < 1:
                skips.append(Skip(exchange_id, side, "size_zero", BUCKET_FRONT_LEVEL))
                continue
            legs.append(Leg(exchange_id, row.sig_market_id, row.title, side, price, qty,
                            fv.p, fv.confidence, best if best is not None else 0.0,
                            BUCKET_FRONT_LEVEL, through, d_sign, deep=True, auto=auto,
                            bucket=bucket))
        return legs, skips

    def _refill_leg(self, row: MappingRow, party: Party, fv: FairValue,
                    book: OrderBook | None, side: Side, own_side: Mapping[float, float] | None,
                    taken: set[float], cost_cap: Callable[[float], float],
                    auto: bool) -> Leg | Skip:
        """After-sweep level: one tick better than the best competitor bid (any size)
        still >= ``refill_min_through`` through fair."""
        cfg = self.cfg
        ex = row.sig_exchange_id
        fair_side = fv.p if side is Side.YES else 1 - fv.p
        bids = competitor_buckets(book, side, own_side, EPS,
                                  fair_side - cfg.refill_min_through)
        if not bids:
            return Skip(ex, side, "refill_no_competitor", REFILL_LEVEL)
        price = round(bids[0][0] + TICK, 3)
        if price < cfg.min_price - EPS or fair_side - price < cfg.edge_floor - EPS:
            return Skip(ex, side, "refill_price", REFILL_LEVEL)
        if price in taken or price in (own_side or {}):
            return Skip(ex, side, "refill_duplicate", REFILL_LEVEL)
        through = max(cfg.edge_floor, math.floor((fair_side - price) * 1000 + EPS) / 1000)
        qty = deep_size(price, fv.confidence, cost_cap(through))
        if qty < 1:
            return Skip(ex, side, "size_zero", REFILL_LEVEL)
        best = best_other_bid(book, side, own_side)
        return Leg(ex, row.sig_market_id, row.title, side, price, qty, fv.p, fv.confidence,
                   best if best is not None else 0.0, REFILL_LEVEL, through,
                   d_sign_for(party, side) or 0, deep=True, auto=auto, bucket=bids[0][0])

    def legs_for(self, exchange_id: str, now: datetime, own: OwnLevels | None = None,
                 held: float = 0.0) -> tuple[list[Leg], list[Skip]]:
        """``held``: our signed position on the exchange (+YES / -NO shares)."""
        legs: list[Leg] = []
        skips: list[Skip] = []
        prep = self._prep(exchange_id, now)
        if isinstance(prep, Skip):
            return legs, [prep]
        row, party, fv, book = prep
        cfg = self.cfg
        ladder = cfg.ladder()
        single = len(ladder) == 1
        skip_side = self._skip_side(held)
        for side in (Side.YES, Side.NO):
            if side is skip_side:
                skips.append(Skip(exchange_id, side, "opposite_of_holding"))
                continue
            fair_side = fv.p if side is Side.YES else 1 - fv.p
            best = best_other_bid(book, side, (own or {}).get((exchange_id, side)))
            for level, (offset, _w) in enumerate(ladder):
                if offset < cfg.edge_floor - EPS:
                    skips.append(Skip(exchange_id, side, "offset_below_floor", level))
                    continue
                price, why = catcher_price(fair_side, best, offset, cfg.min_price,
                                           step_behind=single)
                if price is None or best is None:
                    skips.append(Skip(exchange_id, side, why, level))
                    continue
                qty = size_for(price, fv.confidence, cfg, cfg.level_notional(level))
                if qty < 1:
                    skips.append(Skip(exchange_id, side, "size_zero", level))
                    continue
                legs.append(Leg(exchange_id, row.sig_market_id, row.title, side, price, qty,
                                fv.p, fv.confidence, best, level, offset,
                                d_sign_for(party, side) or 0))
        return legs, skips

    @staticmethod
    def allocate(legs: Iterable[Leg], budget: Budget,
                 d_need: Callable[[Leg], float] | None = None) -> tuple[list[Leg], list[Leg]]:
        """Tier first (explicit deep targets, decided auto-includes, shallow), then
        cheapest price (most shares per SUSQie; on one side the deepest level is the
        cheapest, i.e. the best edge per SUSQie of cost and of D-delta), ties by exchange
        id, side, level. Each leg must fit the total budget, its exchange's room(s) and its
        D-direction's room; deep legs also the deep budget. ``d_need``: D-delta charge of
        a leg (default |sign x cost|). Returns (funded, unfunded). Never shrinks an order."""
        remaining = budget.total
        deep_left = budget.deep_resting
        room = dict(budget.exchange_room)
        deep_room = dict(budget.deep_room)
        bucket_room = dict(budget.bucket_room)
        acct_room = dict(budget.account_room)
        d_room = dict(budget.d_room)
        d_rooms = {k: v.copy() for k, v in budget.d_rooms.items()}
        races = budget.race_room.copy() if budget.race_room is not None else None

        def cap(v: float | None) -> float:
            return v if v is not None else math.inf

        funded: list[Leg] = []
        unfunded: list[Leg] = []
        for leg in sorted(legs, key=lambda x: (x.tier, x.price, x.exchange_id,
                                               x.side.value, x.level)):
            ex = leg.exchange_id
            if leg.deep:
                ex_room = deep_room.get(ex, cap(budget.deep_exchange_cap))
            else:
                ex_room = room.get(ex, cap(budget.exchange_cap))
            b_room = bucket_room.get(ex, cap(budget.bucket_cap))
            a_room = acct_room.get((ex, leg.side), cap(budget.account_cap))
            dr = d_room.get(leg.d_sign, math.inf) if leg.d_sign else math.inf
            need = abs(d_need(leg)) if d_need is not None else abs(leg.d_delta)
            droom = d_rooms.get(leg.d_sign) if leg.d_sign else None
            c = leg.cost
            if (c > remaining + EPS or c > ex_room + EPS or c > b_room + EPS
                    or c > a_room + EPS or (droom is None and need > dr + EPS)
                    or (leg.deep and c > deep_left + EPS)):
                unfunded.append(leg)
                continue
            if races is not None and not races.copy().take(ex, leg.side, leg.price,
                                                           float(leg.qty)):
                unfunded.append(leg)  # race at/over its cap in this leg's direction
                continue
            if droom is not None and not droom.take(ex, leg.side, leg.price, float(leg.qty)):
                unfunded.append(leg)
                continue
            if races is not None:
                races.take(ex, leg.side, leg.price, float(leg.qty))
            remaining -= c
            if leg.deep:
                deep_left -= c
                deep_room[ex] = ex_room - c
            else:
                room[ex] = ex_room - c
            bucket_room[ex] = b_room - c
            acct_room[(ex, leg.side)] = a_room - c
            if leg.d_sign and droom is None:
                d_room[leg.d_sign] = dr - need
            funded.append(leg)
        return funded, unfunded


# --------------------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------------------

_LIVE_STATUSES = frozenset({OrderStatus.PENDING, OrderStatus.SENT, OrderStatus.RESTING,
                            OrderStatus.UNKNOWN, OrderStatus.PAPER})
_CLOSED_STATUSES = frozenset({OrderStatus.FILLED, OrderStatus.PARTIAL, OrderStatus.CANCELLED,
                              OrderStatus.EXPIRED, OrderStatus.REJECTED})

# Risk rejections for a hard limit (policy section 5: never retried with changed
# parameters to get around the limit; the slot waits ``reject_cooldown_s``).
LIMIT_REJECTIONS = frozenset({
    RejectReason.MAX_ORDER_COST, RejectReason.MAX_EXCHANGE_POSITION,
    RejectReason.MAX_CAPITAL_AT_RISK, RejectReason.MAX_D_DELTA,
    RejectReason.STRATEGY_BUDGET, RejectReason.STRATEGY_EXCHANGE_CAP,
    RejectReason.MAPPING_NOT_VERIFIED, RejectReason.PARTY_UNKNOWN, RejectReason.OFF_TICK,
    RejectReason.MAX_RACE_EXPOSURE,
})
HALT_REJECTIONS = frozenset({
    RejectReason.KILL_SWITCH, RejectReason.LOSS_STOP_PAUSED, RejectReason.BOT_DISABLED,
    RejectReason.STRATEGY_DISABLED,
})


@dataclass
class CatcherOrder:
    intent: OrderIntent
    leg: Leg
    placed_at: datetime
    record: OrderRecord | None = None
    filled_qty: float = 0.0
    filled_cost: float = 0.0
    closed: bool = False
    cancel_requested: bool = False
    cancel_reason: str = ""
    cancel_sent: bool = False

    @property
    def slot(self) -> Slot:
        return self.leg.slot

    @property
    def expiration(self) -> datetime:
        assert self.intent.expiration is not None
        return self.intent.expiration

    @property
    def fv_at_place(self) -> float:
        return self.leg.fair

    def traded(self) -> float:
        rec_traded = self.record.quantity_traded if self.record is not None else 0.0
        return max(self.filled_qty, rec_traded)

    def remaining(self) -> float:
        return max(0.0, self.intent.quantity - self.traded())

    def live(self, now: datetime, grace: timedelta) -> bool:
        """Still possibly resting on SIG (or still counted by the ExposureBook)."""
        if self.closed or self.remaining() <= EPS:
            return False
        return now < self.expiration + grace

    def open_notional(self, now: datetime, grace: timedelta) -> float:
        return self.remaining() * self.intent.price if self.live(now, grace) else 0.0


@dataclass
class TrackedCatch:
    fill: Fill
    side: Side
    ref_fv: float  # YES-terms FV at fill time
    due: datetime
    markout: float | None = None
    unmeasurable: bool = False


class FvMarkouts:
    """5-minute markout of catcher fills measured on OUR fair value (not SIG's mid: the
    MM quotes Kalshi's mid, and the discount we caught is not adverse selection)."""

    def __init__(self, horizon_s: float, give_up_s: float) -> None:
        self.horizon = timedelta(seconds=horizon_s)
        self.give_up = timedelta(seconds=give_up_s)
        self.fills: list[TrackedCatch] = []

    def add(self, fill: Fill, side: Side, ref_fv: float) -> None:
        self.fills.append(TrackedCatch(fill, side, ref_fv, fill.executed_at + self.horizon))

    def update(self, now: datetime, fair_values: FairValueProvider) -> int:
        n = 0
        for t in self.fills:
            if t.markout is not None or t.unmeasurable or now < t.due:
                continue
            fv = fair_values.get(t.fill.exchange_id)
            if fv is None or not math.isfinite(fv.p):
                if now >= t.due + self.give_up:
                    t.unmeasurable = True
                continue
            move = fv.p - t.ref_fv
            t.markout = move if t.side is Side.YES else -move
            n += 1
        return n

    def measured(self) -> list[TrackedCatch]:
        return [t for t in self.fills if t.markout is not None]

    def mean(self) -> float | None:
        m = [t.markout for t in self.fills if t.markout is not None]
        return sum(m) / len(m) if m else None


class WritePacer:
    """Our own pacing on the bot's key: <= ``per_min`` writes in any 60 s window and at
    least ``spacing_s`` between writes, so the risk manager's "write token available"
    check (not consumed at decision time) always passes."""

    def __init__(self, per_min: int, spacing_s: float) -> None:
        self.per_min = per_min
        self.spacing = timedelta(seconds=spacing_s)
        self.events: list[datetime] = []
        self.blocked_until: datetime | None = None

    def _trim(self, now: datetime) -> None:
        cutoff = now - timedelta(seconds=60)
        self.events = [t for t in self.events if t > cutoff]

    def ready(self, now: datetime) -> bool:
        if self.blocked_until is not None and now < self.blocked_until:
            return False
        self._trim(now)
        if self.events and now - self.events[-1] < self.spacing:
            return False
        return len(self.events) < self.per_min

    def record(self, now: datetime) -> None:
        self._trim(now)
        self.events.append(now)

    def block(self, now: datetime, seconds: float) -> None:
        self.blocked_until = now + timedelta(seconds=seconds)

    def used(self, now: datetime) -> int:
        self._trim(now)
        return len(self.events)


@dataclass
class Lane:
    """One SIG key the catcher writes on: its risk-gated gateway and its own pacer."""

    key: KeyName
    gateway: OrderGateway
    pacer: WritePacer
    writes: int = 0


# --------------------------------------------------------------------------------------
# The bot
# --------------------------------------------------------------------------------------


class Catcher:
    """Run with ``await Catcher(...).run()``.

    Dependencies:
      gateway         OrderGateway bound to ``config.key`` (PROBES): the only way to trade.
      extra_gateways  optional {KeyName: OrderGateway} for more write lanes (each bound to
                      its key, each with its own pacer), e.g. {EXTRA1: gw}.
      fair_values / mappings / books   providers (FV engine, mapping table, BookCache)
      exposure_view   callable -> account ExposureView (risk.exposure) for pre-filters;
                      None = only the bot's own resting budget is pre-checked.
      bus             consumes FairValue/Fill/OrderRecord/OrderUpdate/Kill/Pause events,
                      publishes AlertEvents.
      d_limit         callable -> current account |D-delta| limit (risk config
                      ``limits.max_abs_d_delta``); None = ``config.d_delta_limit``.
      positions       callable -> our signed position per exchange (+YES / -NO), e.g.
                      ``ExposureBook.expected_positions``; used by the holding guard.
                      None = no holding guard.
      risk_caps       callable -> ``RiskCaps`` read live from the risk config (catcher
                      bucket cap per exchange, account per-exchange cap, order cost caps);
                      None = only ``CatcherConfig`` numbers.
      size_multiplier callable (exchange_id, now) -> deep level cost multiplier (hot-hours
                      sizing; default 1.0), bounded by the per-order cost cap.
      d_charge        callable (exchange_id, side, price, qty) -> D-delta charge of a buy
                      (e.g. a sensitivity-weighted measure from the risk layer); None =
                      cost (policy section 3). Must match what ``d_pro_d``/``d_pro_r`` measure.
    """

    def __init__(
        self,
        *,
        gateway: OrderGateway,
        fair_values: FairValueProvider,
        mappings: MappingProvider,
        books: BookProvider,
        clock: Clock | None = None,
        config: CatcherConfig | None = None,
        exposure_view: Callable[[], SpendView] | None = None,
        bus: EventBus | None = None,
        d_limit: Callable[[], float] | None = None,
        positions: Callable[[], Mapping[str, float]] | None = None,
        extra_gateways: Mapping[KeyName, OrderGateway] | None = None,
        risk_caps: Callable[[], RiskCaps] | None = None,
        d_charge: Callable[[str, Side, float, float], float] | None = None,
        size_multiplier: Callable[[str, datetime], float] | None = None,
        capital_limit: Callable[[], float | None] | None = None,
    ) -> None:
        self.cfg = config or CatcherConfig()
        # Live account capital-at-risk limit (bankroll-scaled); None -> cfg.capital_limit.
        self._capital_limit = capital_limit
        self._risk_caps = risk_caps
        self._d_charge = d_charge
        self._size_multiplier = size_multiplier
        # After-sweep refill state
        self._prev_books: dict[str, OrderBook] = {}
        self._sweep_window: dict[SideKey, list[tuple[datetime, float, frozenset[float]]]] = {}
        self.refill_armed: dict[SideKey, datetime] = {}  # side -> armed at
        self.sweeps: list[tuple[datetime, str, Side, str]] = []  # (ts, ex, side, cause)
        bound = getattr(gateway, "bot", None)
        if isinstance(bound, KeyName) and bound is not self.cfg.key:
            raise ValueError(f"catcher gateway is bound to {bound.value}, "
                             f"config key is {self.cfg.key.value}")
        self.gateway = gateway
        self.fair_values = fair_values
        self.mappings = mappings
        self.books = books
        self.clock: Clock = clock or SystemClock()
        self.planner = CatcherPlanner(fair_values=fair_values, mappings=mappings,
                                      books=books, config=self.cfg)
        self._exposure_view = exposure_view
        self._d_limit = d_limit
        self._positions = positions
        self._bus = bus
        self._sub: Subscription | None = (
            bus.subscribe(FairValueEvent, FillEvent, OrderRecordEvent, OrderUpdateEvent,
                          KillEvent, PauseEvent, BookUpdate, QuarantineEvent,
                          name="catcher")
            if bus is not None else None
        )
        self._grace = timedelta(seconds=self.cfg.expiry_grace_s)
        self.pacer = WritePacer(self.cfg.writes_per_min, self.cfg.min_write_spacing_s)
        self.lanes: list[Lane] = [Lane(self.cfg.key, gateway, self.pacer)]
        for k, gw in (extra_gateways or {}).items():
            if k is self.cfg.key or any(ln.key is k for ln in self.lanes):
                continue  # one lane per key (a key's write budget is shared, not doubled)
            b = getattr(gw, "bot", None)
            if isinstance(b, KeyName) and b is not k:
                raise ValueError(f"catcher extra gateway for {k.value} is bound to {b.value}")
            self.lanes.append(Lane(k, gw, WritePacer(self.cfg.writes_per_min,
                                                     self.cfg.min_write_spacing_s)))
        self._rr = 0  # round-robin start lane
        self.markouts = FvMarkouts(self.cfg.markout_horizon_s, self.cfg.markout_give_up_s)

        self.orders: list[CatcherOrder] = []
        self.current: dict[Slot, CatcherOrder] = {}
        self._by_key: dict[str, CatcherOrder] = {}
        self._by_order_id: dict[str, CatcherOrder] = {}
        self._pending_fills: list[Fill] = []
        self._seen_fills: set[str] = set()
        self.cooldown: dict[Slot, tuple[datetime, str]] = {}
        self._dirty: set[str] = set()
        self._last_full_check: datetime | None = None
        self.stopped = False
        self.stop_reason = ""
        self.killed = False
        self.rejections: Counter[str] = Counter()
        self._alerted_codes: set[str] = set()
        self.alerts: list[AlertEvent] = []
        self.batches_sent = 0
        self.cancels_sent = 0
        self.cancel_all_calls = 0  # must stay 0 (never used)
        self.last_skips: list[Skip] = []
        self.last_unfunded: list[Leg] = []

    def set_config(self, config: CatcherConfig) -> None:
        """Live size change (risk/autoscale.py). Takes effect from the next plan: resting
        orders are not touched. The key may not change (the gateway is bound to it)."""
        if config.key is not self.cfg.key:
            raise ValueError("catcher config key cannot change at runtime")
        self.cfg = config
        self.planner.cfg = config

    # ---------------------------------------------------------------- lanes

    @property
    def key_values(self) -> tuple[str, ...]:
        return tuple(ln.key.value for ln in self.lanes)

    def lane_for(self, key: KeyName) -> Lane | None:
        return next((ln for ln in self.lanes if ln.key is key), None)

    def ready_lanes(self, now: datetime) -> list[Lane]:
        """Lanes whose pacer allows a write now, starting at the round-robin pointer."""
        n = len(self.lanes)
        order = [self.lanes[(self._rr + i) % n] for i in range(n)]
        return [ln for ln in order if ln.pacer.ready(now)]

    def _used(self, lane: Lane, now: datetime) -> None:
        lane.pacer.record(now)
        lane.writes += 1
        self._rr = (self.lanes.index(lane) + 1) % len(self.lanes)

    def _pick_cancel(self, queue: Sequence[CatcherOrder], lane: Lane,
                     ready: Sequence[Lane]) -> CatcherOrder:
        """Most urgent cancel, but if a LATER queued order was placed on this lane and the
        head's own lane is also ready this tick, let each lane cancel its own orders."""
        head = queue[0]
        if head.intent.bot is lane.key or len(ready) < 2:
            return head
        if any(ln.key is head.intent.bot for ln in ready):
            own = next((o for o in queue if o.intent.bot is lane.key), None)
            if own is not None:
                return own
        return head

    # ---------------------------------------------------------------- state

    def live_orders(self, now: datetime | None = None) -> list[CatcherOrder]:
        now = now or self.clock.now()
        return [o for o in self.orders if o.live(now, self._grace)]

    def open_notional(self, now: datetime | None = None) -> float:
        now = now or self.clock.now()
        return sum(o.open_notional(now, self._grace) for o in self.orders)

    def own_levels(self, now: datetime) -> dict[SideKey, dict[float, float]]:
        out: dict[SideKey, dict[float, float]] = {}
        for o in self.live_orders(now):
            lv = out.setdefault(o.leg.side_key, {})
            lv[o.intent.price] = lv.get(o.intent.price, 0.0) + o.remaining()
        return out

    def slot_due(self, slot: Slot, now: datetime) -> bool:
        cur = self.current.get(slot)
        if cur is not None and cur.live(now, self._grace):
            return False
        cd = self.cooldown.get(slot)
        return cd is None or now >= cd[0]

    def caps(self) -> RiskCaps:
        if self._risk_caps is None:
            return RiskCaps()
        try:
            return self._risk_caps()
        except Exception:  # never crash planning on a config read; risk still checks
            log.exception("catcher.risk_caps_failed")
            return RiskCaps()

    def capital_limit(self) -> float:
        """The account capital-at-risk limit the risk manager enforces right now (the
        app passes the bankroll-scaled value); ``cfg.capital_limit`` if unknown."""
        if self._capital_limit is not None:
            try:
                v = self._capital_limit()
            except Exception:
                log.exception("catcher.capital_limit_failed")
                v = None
            if v is not None and math.isfinite(v) and v > 0:
                return float(v)
        return self.cfg.capital_limit

    def deep_exchange_cap(self, caps: RiskCaps) -> float:
        """Deep spend cap per exchange: the risk config's catcher cap (optionally lowered
        by ``deep_exchange_cap``); ``deep_exchange_cap_default`` if the risk cap is unknown."""
        cfg = self.cfg
        risk = caps.catcher_exchange_cap
        if risk is None:
            return (cfg.deep_exchange_cap if cfg.deep_exchange_cap is not None
                    else cfg.deep_exchange_cap_default)
        return min(risk, cfg.deep_exchange_cap) if cfg.deep_exchange_cap is not None else risk

    def deep_spend(self, now: datetime) -> dict[str, float]:
        """Our deep spend per exchange: filled cost + still-open notional."""
        out: dict[str, float] = {}
        for o in self.orders:
            if not o.leg.deep:
                continue
            v = o.filled_cost + o.open_notional(now, self._grace)
            if v > 0:
                ex = o.intent.exchange_id
                out[ex] = out.get(ex, 0.0) + v
        return out

    def budget(self, now: datetime, caps: RiskCaps | None = None) -> Budget:
        cfg = self.cfg
        caps = caps or RiskCaps()
        mine = self.open_notional(now)
        resting = cfg.resting_budget - mine
        deep_open = sum(o.open_notional(now, self._grace) for o in self.orders if o.leg.deep)
        strategy = math.inf
        capital = math.inf
        room: dict[str, float] = {}
        deep_room: dict[str, float] = {}
        bucket_room: dict[str, float] = {}
        acct_room: dict[tuple[str, Side], float] = {}
        bucket_cap = caps.catcher_exchange_cap
        deep_cap = self.deep_exchange_cap(caps)
        deep_own = self.deep_spend(now) if cfg.deep_enabled else {}
        view = self._exposure_view() if self._exposure_view is not None else None
        if view is None:
            # No account view: at least count our own live orders per exchange (with a
            # view, the ExposureBook already includes them).
            for o in self.orders:
                n = o.open_notional(now, self._grace)
                if n <= 0:
                    continue
                ex = o.intent.exchange_id
                if o.leg.deep:
                    pass  # deep_own already has it
                elif cfg.exchange_cap is not None:
                    room[ex] = room.get(ex, cfg.exchange_cap) - n
                if bucket_cap is not None:
                    bucket_room[ex] = bucket_room.get(ex, bucket_cap) - n
        if view is not None:
            limit = self.capital_limit()
            reserve = max(cfg.capital_reserve, cfg.capital_reserve_frac * limit)
            w = min(max(cfg.capital_resting_weight, 0.05), 1.0)
            capital = (limit - reserve - view.capital_at_risk) / w
            if cfg.strategy_budget is not None:
                strategy = cfg.strategy_budget - view.bucket_spend.get(STRATEGY, 0.0)
            for (bucket, ex), v in view.bucket_exchange_spend.items():
                if bucket != STRATEGY:
                    continue
                if cfg.exchange_cap is not None:
                    # Shallow cap: deep spend on this exchange is not charged to it.
                    room[ex] = cfg.exchange_cap - max(0.0, v - deep_own.get(ex, 0.0))
                if bucket_cap is not None:
                    bucket_room[ex] = bucket_cap - v
            acap = caps.account_exchange_cap
            worst = getattr(view, "exchange_worst_cost", None)
            if acap is not None and isinstance(worst, Mapping):
                for ex, w in worst.items():
                    for side in (Side.YES, Side.NO):
                        acct_room[(ex, side)] = acap - float(w)
        for ex, v in deep_own.items():
            deep_room[ex] = deep_cap - v
        return Budget(resting=resting, strategy=strategy, capital=capital,
                      exchange_room=room, exchange_cap=cfg.exchange_cap,
                      d_room=self.d_room(view), d_rooms=self.d_rooms(view),
                      deep_resting=cfg.deep_resting_budget - deep_open,
                      deep_room=deep_room, deep_exchange_cap=deep_cap,
                      bucket_room=bucket_room, bucket_cap=bucket_cap,
                      account_room=acct_room,
                      account_cap=caps.account_exchange_cap if view is not None else None,
                      race_room=self.race_room(view))

    @staticmethod
    def race_room(view: SpendView | None) -> DRoomLike | None:
        """Per-race cap room from the view (``race_rooms()``), or None (not pre-checked;
        the risk manager still enforces MAX_RACE_EXPOSURE)."""
        fn = getattr(view, "race_rooms", None) if view is not None else None
        if not callable(fn):
            return None
        try:
            room: DRoomLike = fn()
            return room
        except Exception:
            log.exception("catcher.race_room_failed")
            return None

    def d_delta_limit(self) -> float:
        if self._d_limit is not None:
            try:
                v = float(self._d_limit())
                if math.isfinite(v):
                    return v
            except Exception:  # never crash planning on a config read
                log.exception("catcher.d_limit_failed")
        return self.cfg.d_delta_limit

    def d_rooms(self, view: SpendView | None) -> dict[int, DRoomLike]:
        """Risk-layer rooms (every active D measure, its own limits) at ``d_delta_share``
        when the view offers ``d_room(direction, share)``; {} otherwise (legacy rooms)."""
        fn = getattr(view, "d_room", None) if view is not None else None
        if not callable(fn):
            return {}
        try:
            return {1: fn(1, self.cfg.d_delta_share), -1: fn(-1, self.cfg.d_delta_share)}
        except Exception:  # fall back to the legacy cost rooms
            log.exception("catcher.d_room_failed")
            return {}

    def d_room(self, view: SpendView | None) -> dict[int, float]:
        """Remaining D-delta per direction from the ExposureView's worst cases
        (``d_pro_d``: every pro-D open buy fills; ``d_pro_r``: every pro-R one). Without a
        view (or a view without them) the risk manager is the only D-delta check."""
        if view is None:
            return {}
        pro_d = getattr(view, "d_pro_d", None)
        pro_r = getattr(view, "d_pro_r", None)
        if pro_d is None or pro_r is None:
            return {}
        unknown = float(getattr(view, "unknown_party_cost", 0.0) or 0.0)
        cap = self.d_delta_limit() * self.cfg.d_delta_share - unknown
        return {1: max(0.0, cap - abs(float(pro_d))), -1: max(0.0, cap - abs(float(pro_r)))}

    def held_positions(self) -> Mapping[str, float]:
        if self._positions is None or not self.cfg.skip_opposite_when_holding:
            return {}
        try:
            return self._positions()
        except Exception:  # never crash planning on a read; risk manager still checks
            log.exception("catcher.positions_failed")
            return {}

    def leg_d_need(self, leg: Leg) -> float:
        if self._d_charge is None:
            return abs(leg.d_delta)
        try:
            return abs(float(self._d_charge(leg.exchange_id, leg.side, leg.price,
                                            float(leg.qty))))
        except Exception:  # conservative fallback: full cost
            log.exception("catcher.d_charge_failed")
            return abs(leg.d_delta)

    def multiplier(self, exchange_id: str, now: datetime) -> float:
        if self._size_multiplier is None:
            return 1.0
        try:
            m = float(self._size_multiplier(exchange_id, now))
        except Exception:  # never crash planning; 1.0 = configured size
            log.exception("catcher.size_multiplier_failed")
            return 1.0
        return m if math.isfinite(m) else 1.0

    def plan(self, now: datetime | None = None) -> list[Leg]:
        """Funded legs for every due slot (shallow + deep), by tier then cheapest first."""
        now = now or self.clock.now()
        own = self.own_levels(now)
        legs: list[Leg] = []
        skips: list[Skip] = []
        n = self.cfg.n_levels
        deep_levels = self.cfg.deep_slot_levels()
        self._expire_refills(now)
        held = self.held_positions()
        caps = self.caps()
        # A deep slot waiting to re-arm after a fill keeps its budget: nothing else is
        # placed meanwhile (at most ``deep_rearm_s``; cancels still go out), so the freed
        # notional goes back to that deep level instead of to other legs.
        if any(why == "fill_rearm" and now < until for until, why in self.cooldown.values()):
            self.last_skips, self.last_unfunded = [], []
            return []
        for ex in self.planner.universe():
            if any(self.slot_due((ex, side, k), now)
                   for side in (Side.YES, Side.NO) for k in range(n)):
                ls, sk = self.planner.legs_for(ex, now, own, held.get(ex, 0.0))
                legs.extend(leg for leg in ls if self.slot_due(leg.slot, now))
                skips.extend(sk)
            auto = self.planner.deep_target(ex, now)
            if auto is None or not any(self.slot_due((ex, side, k), now)
                                       for side in (Side.YES, Side.NO)
                                       for k in deep_levels):
                continue
            ls, sk = self.planner.deep_legs_for(
                ex, now, own, held.get(ex, 0.0), caps, auto, self.multiplier(ex, now),
                [sd for sd in (Side.YES, Side.NO) if (ex, sd) in self.refill_armed])
            legs.extend(leg for leg in ls if self.slot_due(leg.slot, now))
            skips.extend(sk)
        funded, unfunded = self.planner.allocate(legs, self.budget(now, caps),
                                                 d_need=self.leg_d_need)
        self.last_skips, self.last_unfunded = skips, unfunded
        return funded

    # ---------------------------------------------------------------- events

    def handle_event(self, event: Event) -> None:
        if isinstance(event, FairValueEvent):
            self._dirty.add(event.fair_value.exchange_id)
        elif isinstance(event, KillEvent):
            if event.active:
                self.killed = True
                self._stop(f"kill switch engaged ({event.reason})", AlertLevel.WARN)
        elif isinstance(event, PauseEvent):
            scope = event.scope.lower()
            if event.active and scope in ("all", STRATEGY, *self.key_values):
                self._stop(f"paused ({event.scope}: {event.reason})", AlertLevel.WARN)
        elif isinstance(event, OrderRecordEvent):
            o = self._by_key.get(str(event.record.idempotency_key))
            if o is not None:
                self._set_record(o, event.record)
        elif isinstance(event, OrderUpdateEvent):
            o = self._by_order_id.get(event.order_id)
            if o is not None:
                o.filled_qty = max(o.filled_qty, float(event.quantity_traded))
                if not event.open:
                    o.closed = True
        elif isinstance(event, FillEvent):
            self._on_fill(event.fill)
        elif isinstance(event, QuarantineEvent):
            # Reconciliation quarantined the exchange (10-03 review): cancel our RESTING
            # opening orders there (they could keep filling); new ones are rejected.
            for o in self.live_orders():
                if (o.intent.exchange_id == event.exchange_id
                        and not o.intent.risk_reducing and not o.cancel_requested):
                    o.cancel_requested = True
                    o.cancel_reason = "quarantined"
        elif isinstance(event, BookUpdate):
            self._on_book(event.book)

    # ---------------------------------------------------------------- sweeps / refill

    def _on_book(self, book: OrderBook) -> None:
        """Sweep detection on pushed books for deep targets: bid size removed at/above
        the new best bid (a market order eats the top of the book down)."""
        cfg = self.cfg
        if not (cfg.deep_enabled and cfg.deep_refill) or self.stopped:
            return
        ex = book.exchange_id
        now = self.clock.now()
        if self.planner.deep_target(ex, now) is None:
            self._prev_books.pop(ex, None)
            return
        prev = self._prev_books.get(ex)
        self._prev_books[ex] = book
        if prev is None:
            return
        window = timedelta(seconds=cfg.sweep_window_s)
        for side in (Side.YES, Side.NO):
            removed, levels = swept_through(prev, book, side)
            key = (ex, side)
            hist = [h for h in self._sweep_window.get(key, []) if now - h[0] <= window]
            if removed > EPS:
                hist.append((now, removed, levels))
            self._sweep_window[key] = hist
            qty = sum(h[1] for h in hist)
            lv: set[float] = set()
            for h in hist:
                lv |= h[2]
            if qty >= cfg.sweep_min_qty - EPS and len(lv) >= cfg.sweep_min_levels:
                self._sweep_window[key] = []
                self.on_sweep(ex, side, now, f"book: {qty:,.0f} through {len(lv)} levels")

    def on_sweep(self, ex: str, side: Side, now: datetime, cause: str) -> None:
        """Re-arm the deep slots of that side now and arm one temporary refill level."""
        cfg = self.cfg
        if not cfg.deep_enabled or not cfg.deep_refill:
            return
        self.sweeps.append((now, ex, side, cause))
        for k in cfg.deep_slot_levels():
            cd = self.cooldown.get((ex, side, k))
            if cd is not None and cd[1] == "fill":
                del self.cooldown[(ex, side, k)]
        self.refill_armed[(ex, side)] = now
        log.info("catcher.sweep", exchange_id=ex, side=side.value, cause=cause)

    def _expire_refills(self, now: datetime) -> None:
        arm = timedelta(seconds=self.cfg.refill_arm_s)
        for key, at in list(self.refill_armed.items()):
            if now - at > arm:
                del self.refill_armed[key]

    def _set_record(self, o: CatcherOrder, rec: OrderRecord) -> None:
        o.record = rec
        if rec.status in _CLOSED_STATUSES:
            o.closed = True
        if rec.order_id:
            self._by_order_id[rec.order_id] = o
            pending, self._pending_fills = self._pending_fills, []
            for f in pending:
                self._on_fill(f)

    def _match_fill(self, fill: Fill) -> CatcherOrder | None:
        if fill.order_id:
            return self._by_order_id.get(fill.order_id)
        # Realtime fills may lack an order id: match a live order of ours at that price.
        now = self.clock.now()
        side_price = fill.price if fill.side is Side.YES else round(1 - fill.price, 3)
        for o in self.orders:
            if (o.intent.exchange_id == fill.exchange_id and o.intent.side is fill.side
                    and abs(o.intent.price - side_price) < 1e-6
                    and o.live(now, self._grace)):
                return o
        return None

    def _on_fill(self, fill: Fill) -> None:
        key = fill.dedupe_key
        o = self._match_fill(fill)
        if o is None:
            if fill.order_id and fill.order_id not in self._by_order_id and len(
                    self._pending_fills) < 10_000:
                # Might be ours before the OrderRecord arrives; others' fills are dropped
                # on the next record match (never alerted).
                self._pending_fills.append(fill)
            return
        if key in self._seen_fills:
            return
        self._seen_fills.add(key)
        now = self.clock.now()
        o.filled_qty += float(fill.quantity)
        cost_ps = fill.price if fill.side is Side.YES else 1 - fill.price
        o.filled_cost += float(fill.quantity) * cost_ps
        if o.remaining() <= EPS:
            o.closed = True
        # Deep levels re-arm within seconds (aftershocks: SIG's MM takes ~67 s to refill);
        # shallow levels keep the fill cooldown.
        cool = self.cfg.deep_rearm_s if o.leg.deep else self.cfg.fill_cooldown_s
        until = max(now, fill.executed_at) + timedelta(seconds=cool)
        self.cooldown[o.slot] = (until, "fill")
        if o.leg.deep:
            self.on_sweep(o.intent.exchange_id, o.intent.side, now, f"deep fill {o.leg.label}")
            # the filled slot itself still waits deep_rearm_s (fill settles first)
            self.cooldown[o.slot] = (until, "fill_rearm")
        fv_now = self.fair_values.get(fill.exchange_id)
        ref = fv_now.p if fv_now is not None and math.isfinite(fv_now.p) else o.fv_at_place
        self.markouts.add(fill, o.intent.side, ref)
        fair_side = ref if o.intent.side is Side.YES else 1 - ref
        edge = fair_side - cost_ps
        log.info("catcher.fill", exchange_id=fill.exchange_id, side=o.intent.side.value,
                 strategy=o.intent.strategy, level=o.leg.label,
                 qty=fill.quantity, price=round(cost_ps, 3), fair=round(ref, 4),
                 edge=round(edge, 4), order_id=fill.order_id)
        self._alert(
            AlertLevel.INFO,
            (f"Catcher deep filled: {o.leg.title} {o.leg.label} " if o.leg.deep
             else f"Catcher filled: {o.leg.title} ")
            + f"{o.intent.side.value.upper()} "
            f"{fill.quantity:g} @ {cost_ps:.3f}, fair {fair_side:.3f}, edge {edge:+.3f}",
        )

    def _drain(self) -> None:
        if self._sub is None:
            return
        while (ev := self._sub.get_nowait()) is not None:
            self.handle_event(ev)

    # ---------------------------------------------------------------- alerts / stop

    def _alert(self, level: AlertLevel, title: str, body: str = "") -> None:
        ev = AlertEvent(level=level, title=title, body=body, ts=self.clock.now())
        self.alerts.append(ev)
        log.info("catcher.alert", level=level.value, title=title, body=body)
        if self._bus is not None:
            self._bus.publish_nowait(ev)

    def _stop(self, reason: str, level: AlertLevel | None = None) -> None:
        if self.stopped:
            return
        self.stopped = True
        self.stop_reason = reason
        log.warning("catcher.stop", reason=reason)
        if level is not None:
            self._alert(level, "Catcher stopped", reason)

    def _check_markouts(self, now: datetime) -> None:
        self.markouts.update(now, self.fair_values)
        measured = self.markouts.measured()
        mean = self.markouts.mean()
        if (not self.stopped and len(measured) >= self.cfg.markout_min_fills
                and mean is not None and mean < self.cfg.markout_stop_below):
            self._stop(f"markout guard: mean 5-min markout {mean:+.3f} over "
                       f"{len(measured)} fills")
            self._alert(
                AlertLevel.CRITICAL, "Catcher markout guard tripped",
                f"Mean 5-minute fair-value markout {mean:+.3f} across {len(measured)} "
                f"fills (limit {self.cfg.markout_stop_below:+.2f}). Catcher stopped and is "
                "cancelling its orders: whoever hits our deep bids seems to know better.",
            )

    # ---------------------------------------------------------------- FV guard / cancels

    def _cancel_reason(self, o: CatcherOrder, now: datetime) -> str | None:
        fv = self.fair_values.get(o.intent.exchange_id)
        problem = self.planner.fv_problem(fv, now)
        if problem is not None or fv is None:
            return problem or "fv_missing"
        move = self.cfg.deep_fv_move_cancel if o.leg.deep else self.cfg.fv_move_cancel
        if abs(fv.p - o.fv_at_place) >= move - EPS:
            return "fv_moved"
        if o.leg.level == BUCKET_FRONT_LEVEL and self._bucket_ahead(o, fv, now):
            return "bucket_ahead"
        return None

    def _bucket_ahead(self, o: CatcherOrder, fv: FairValue, now: datetime) -> bool:
        """A competitor bucket now sits strictly ahead of our bucket-front order (and the
        order is old enough to re-price): cancel, the next plan re-places one tick ahead."""
        cfg = self.cfg
        if now - o.placed_at < timedelta(seconds=cfg.deep_bucket_reprice_min_s):
            return False
        side = o.intent.side
        fair_side = fv.p if side is Side.YES else 1 - fv.p
        own = self.own_levels(now).get((o.intent.exchange_id, side))
        buckets = competitor_buckets(self.books.get(o.intent.exchange_id), side, own,
                                     cfg.deep_bucket_min_qty,
                                     fair_side - cfg.deep_bucket_min_through)
        return bool(buckets) and buckets[0][0] > o.intent.price + EPS

    def _current_edge(self, o: CatcherOrder) -> float:
        """Side-relative edge vs the latest FV (FV at placement if none): low = urgent."""
        fv = self.fair_values.get(o.intent.exchange_id)
        p = fv.p if fv is not None and math.isfinite(fv.p) else o.fv_at_place
        fs = p if o.intent.side is Side.YES else 1 - p
        return fs - o.intent.price

    def _scan_guards(self, now: datetime) -> None:
        full = (self._last_full_check is None
                or now - self._last_full_check >= timedelta(seconds=self.cfg.full_check_s))
        if full:
            self._last_full_check = now
        dirty, self._dirty = self._dirty, set()
        for o in self.live_orders(now):
            if o.cancel_requested or not (full or o.intent.exchange_id in dirty):
                continue
            reason = self._cancel_reason(o, now)
            if reason is not None:
                o.cancel_requested = True
                o.cancel_reason = reason

    def cancel_queue(self, now: datetime) -> list[CatcherOrder]:
        """Orders to cancel, most urgent (lowest current edge) first. Orders whose FV moved
        in our favour (edge grew) come last: they are safe, only mispriced."""
        q = [o for o in self.live_orders(now) if o.cancel_requested and not o.cancel_sent
             and o.record is not None and o.record.order_id]

        def prio(o: CatcherOrder) -> tuple[int, float]:
            edge = self._current_edge(o)
            favourable = o.cancel_reason == "fv_moved" and edge >= o.leg.offset - EPS
            return (1 if favourable else 0, edge)

        return sorted(q, key=prio)

    async def _cancel_one(self, o: CatcherOrder, now: datetime,
                          lane: Lane | None = None) -> None:
        assert o.record is not None and o.record.order_id is not None
        lane = lane or self.lane_for(o.intent.bot) or self.lanes[0]
        o.cancel_sent = True
        self._used(lane, now)
        self.cancels_sent += 1
        reason = f"catcher: {o.cancel_reason or 'stop'}"
        try:
            ok = await lane.gateway.cancel_order(o.record.order_id, reason=reason)
        except Exception as exc:  # never crash the loop on a cancel
            log.error("catcher.cancel_failed", order_id=o.record.order_id, error=repr(exc))
            ok = False
        log.info("catcher.cancel", order_id=o.record.order_id, exchange_id=o.intent.exchange_id,
                 side=o.intent.side.value, reason=reason, cancelled=ok, key=lane.key.value)
        if ok:
            o.closed = True
        # Not cancelled: it already filled/expired (fills arrive via the feed) OR the
        # cancel failed. Either way we keep counting it until its expiration (+grace),
        # so its slot is not re-placed while it might still rest.

    # ---------------------------------------------------------------- placement

    def _intent(self, leg: Leg, now: datetime, key: KeyName | None = None) -> OrderIntent:
        if leg.deep:
            ttl = self.cfg.refill_ttl_s if leg.level == REFILL_LEVEL else self.cfg.deep_ttl_s
            where = (f"one tick ahead of {leg.bucket:.3f} bucket" if leg.bucket is not None
                     else f"best bid {leg.best_bid:.3f}")
            reason = (f"catcher deep {leg.label}: rest {leg.offset:.3f} through fair "
                      f"{leg.fair:.3f}, {where}")
        else:
            ttl = self.cfg.order_ttl_s
            reason = (f"catcher L{leg.level + 1}: rest {leg.offset:.2f} through fair "
                      f"{leg.fair:.3f} behind best bid {leg.best_bid:.3f}")
        return OrderIntent(
            bot=key or self.cfg.key, strategy=leg.strategy, speed=Speed.FAST,
            exchange_id=leg.exchange_id, market_id=leg.market_id, side=leg.side,
            action=Action.BUY, quantity=leg.qty, price=leg.price,
            expiration=now + timedelta(seconds=ttl),
            fair_value=leg.fair, min_edge=leg.offset, reason=reason, created_at=now,
        )

    def _cool(self, slot: Slot, now: datetime, seconds: float, why: str) -> None:
        self.cooldown[slot] = (now + timedelta(seconds=seconds), why)

    async def place_batch(self, legs: Sequence[Leg], now: datetime,
                          lane: Lane | None = None) -> None:
        if not legs:
            return
        lane = lane or self.lanes[0]
        for leg in legs:
            if leg.level == REFILL_LEVEL:  # one-shot: disarm once sent (any outcome)
                self.refill_armed.pop(leg.side_key, None)
        intents = [self._intent(leg, now, lane.key) for leg in legs]
        self._used(lane, now)
        self.batches_sent += 1
        try:
            results = await lane.gateway.submit_batch(intents)
        except Exception as exc:
            # Outcome unknown: count every order as live until it expires (conservative).
            log.exception("catcher.submit_failed")
            self._alert(AlertLevel.WARN, "Catcher batch outcome unknown",
                        f"{len(intents)} orders; counted as resting until they expire: "
                        f"{exc!r}")
            for leg, intent in zip(legs, intents, strict=True):
                self._track(CatcherOrder(intent=intent, leg=leg, placed_at=now))
            return
        for leg, intent, (decision, record) in zip(legs, intents, results, strict=True):
            self._handle_result(leg, intent, decision, record, now, lane.pacer)

    def _track(self, o: CatcherOrder) -> None:
        self.orders.append(o)
        self.current[o.slot] = o
        if o.record is not None:
            self._by_key[str(o.record.idempotency_key)] = o
            self._set_record(o, o.record)

    def _handle_result(self, leg: Leg, intent: OrderIntent, decision: RiskDecision,
                       record: OrderRecord | None, now: datetime,
                       pacer: WritePacer | None = None) -> None:
        cfg = self.cfg
        pacer = pacer or self.pacer  # the sending key's pacer (rate limits are per key)
        if not decision.approved:
            reasons = set(decision.reasons)
            label = "risk:" + ",".join(sorted(r.value for r in reasons))
            self.rejections[label] += 1
            if reasons & HALT_REJECTIONS:
                self._stop(f"risk manager halted trading ({decision.detail})", AlertLevel.WARN)
            elif reasons & LIMIT_REJECTIONS:
                self._cool(leg.slot, now, cfg.reject_cooldown_s, label)
            elif RejectReason.RATE_LIMIT in reasons:
                pacer.block(now, 5.0)
            else:  # FV moved / went stale between planning and the risk check
                self._cool(leg.slot, now, cfg.transient_cooldown_s, label)
            log.info("catcher.rejected", exchange_id=leg.exchange_id, side=leg.side.value,
                     price=leg.price, qty=leg.qty, reasons=label, detail=decision.detail)
            return
        if record is None:  # approved but no record: treat as unknown/live
            self._track(CatcherOrder(intent=intent, leg=leg, placed_at=now))
            return
        o = CatcherOrder(intent=intent, leg=leg, placed_at=now, record=record)
        self._track(o)
        if record.status is OrderStatus.REJECTED:
            code = f"sig:{record.http_status}:{record.error_code}"
            self.rejections[code] += 1
            if record.http_status == 429 or record.error_code in ("RATE_LIMITED",
                                                                  "LOCAL_RATE_LIMITED"):
                pacer.block(now, cfg.rate_limit_backoff_s)
                self._cool(leg.slot, now, cfg.transient_cooldown_s, code)
            else:
                self._cool(leg.slot, now, cfg.reject_cooldown_s, code)
                if code not in self._alerted_codes:
                    self._alerted_codes.add(code)
                    self._alert(AlertLevel.WARN, "Catcher order rejected by SIG",
                                f"{code} {record.error_message or ''} on {leg.title}; that "
                                f"slot pauses {cfg.reject_cooldown_s:.0f}s")

    # ---------------------------------------------------------------- loop

    async def step(self) -> None:
        """One tick: events, guards, then at most one write PER READY LANE (key), cancels
        first. Each write re-plans, so a slot placed on one lane is never re-placed on
        another in the same tick."""
        self._drain()
        now = self.clock.now()
        self._check_markouts(now)
        if self.stopped:
            return
        self._scan_guards(now)
        ready = self.ready_lanes(now)
        for lane in ready:
            if self.stopped:
                return
            queue = self.cancel_queue(now)
            if queue:
                await self._cancel_one(self._pick_cancel(queue, lane, ready), now, lane)
                continue
            if self.cfg.until is not None and now >= self.cfg.until:
                self._stop("window ended")
                return
            funded = self.plan(now)
            if not funded:
                return
            await self.place_batch(funded[: self.cfg.batch_size], now, lane)

    async def run(self) -> dict[str, Any]:
        cfg = self.cfg
        deep = (f"; deep {list(cfg.deep_offsets)} + bucket-front, {cfg.deep_level_cost:,.0f}"
                f"/order, budget {cfg.deep_resting_budget:,.0f}, ttl {cfg.deep_ttl_s:.0f}s"
                if cfg.deep_enabled else "; deep off")
        self._alert(AlertLevel.INFO, "Catcher started",
                    f"levels {list(cfg.ladder())}, budget {cfg.resting_budget:,.0f}, "
                    f"ttl {cfg.order_ttl_s:.0f}s, keys {','.join(self.key_values)}{deep}")
        tick = timedelta(seconds=cfg.tick_s)
        try:
            while not self.stopped:
                await self.step()
                if self.stopped:
                    break
                await self.clock.sleep_until(self.clock.now() + tick)
        finally:
            await self.wind_down()
        return self.summary()

    async def wind_down(self) -> None:
        """Cancel every live catcher order (most urgent first), paced, until none is left
        (they all expire within ``order_ttl_s`` anyway)."""
        tick = timedelta(seconds=self.cfg.tick_s)
        for o in self.live_orders():
            if not o.cancel_requested:
                o.cancel_requested = True
                o.cancel_reason = f"stop: {self.stop_reason or 'shutdown'}"
        while True:
            self._drain()
            now = self.clock.now()
            queue = self.cancel_queue(now)
            if not queue:
                break
            ready = self.ready_lanes(now)
            if not ready:
                await self.clock.sleep_until(now + tick)
                continue
            for lane in ready:
                queue = self.cancel_queue(now)
                if not queue:
                    break
                await self._cancel_one(self._pick_cancel(queue, lane, ready), now, lane)
        log.info("catcher.wound_down", reason=self.stop_reason, cancels=self.cancels_sent)

    def summary(self) -> dict[str, Any]:
        now = self.clock.now()
        live = self.live_orders(now)
        fills = sum(1 for _ in self.markouts.fills)
        return {
            "stopped": self.stopped,
            "stop_reason": self.stop_reason,
            "orders_placed": len(self.orders),
            "live_orders": len(live),
            "open_notional": round(self.open_notional(now), 2),
            "fills": fills,
            "filled_cost": round(sum(o.filled_cost for o in self.orders), 2),
            "mean_markout": self.markouts.mean(),
            "batches": self.batches_sent,
            "cancels": self.cancels_sent,
            "rejections": dict(self.rejections),
            "writes_by_key": {ln.key.value: ln.writes for ln in self.lanes},
            "deep_live_orders": sum(1 for o in live if o.leg.deep),
            "deep_open_notional": round(sum(o.open_notional(now, self._grace)
                                            for o in live if o.leg.deep), 2),
            "deep_filled_cost": round(sum(o.filled_cost for o in self.orders
                                          if o.leg.deep), 2),
        }

    def status(self) -> str:
        s = self.summary()
        if self.stopped:
            return f"stopped ({self.stop_reason})"
        return (f"running, {s['live_orders']} live orders, {s['open_notional']:,.0f} resting, "
                f"{s['fills']} fills")
