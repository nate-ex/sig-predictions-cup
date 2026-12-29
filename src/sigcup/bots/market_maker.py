"""Market maker (plan S4; approved by Nate 2026-10-01 ~15:50 ET).

Rest a YES bid below fair and a NO bid below (1 - fair) (= an offer to sell YES above
fair) on verified, confident, undecided markets, preferring books where SIG's own market
maker is absent or one-sided. Deterministic code only: no LLM in this path. Every order
goes through the risk-gated ``OrderGateway``; cancels are per order (never cancel-all).

Universe (per exchange): mapping verified, party known, FV confidence >= 0.7, FV <= 60 s
old, FV in [0.06, 0.94] (not decided). Ranked: SIG MM absent on both sides first, then
one-sided, then two-sided (``quote_two_sided_mm`` False skips those). At most
``max_markets`` exchanges are quoted.

Pricing, side-relative (YES bid = buy YES; "ask" = buy NO at (1 - fair) - h_ask):

    h_bid = base + tilt_dir * tilt + skew        h_ask = base - tilt_dir * tilt - skew
    tilt  = tilt_max * min(1, |fair - 0.5| / tilt_full_at)
    tilt_dir = +1 if fair < 0.5 (YES is the long shot: widen bid, tighten ask = we prefer
               SELLING long shots), -1 if fair > 0.5 (YES is the favourite: tighten bid)
    skew  = skew_max * clamp(inventory_cost_signed / exchange_inventory_limit, -1, 1)
            (long YES -> bid wider, ask tighter: quotes push inventory back to 0)

each multiplied by the markout widen factor (1 or 2) and clamped to
[min_edge, max_half_width]. Target price = round_down(fair_side - h).

Competitor handling (our own MM orders are excluded from the book; the "competitor" is
usually SIG's MM): a competitor bid within ``mm_band`` of fair on that side is "present".
- competitor at/above our target: one tick inside it if that keeps >= the side's required
  edge (min_edge, + the tilt/skew widening on the side we want to trade less); otherwise
  join at its price if that keeps the required edge; otherwise skip the side.
- competitor below our target: one tick above it (``penny_improve``: same queue priority,
  more edge), never above the target.
- absent: the target.
Never crosses the book (a bid at/above the best offer for that side, ours included, is
moved one tick below it: no taking, no self-trade). Never at/through fair: every quote
keeps edge >= ``min_edge`` (>= the live risk floor), and each order's ``min_edge`` is its
own edge vs FV, so the risk manager rejects it if FV moved against it before the check.

Self-competition: if any of our OTHER strategies (catcher, recycler, ...) rests an order
on the same exchange+side within ``self_compete_band`` of the planned price, that side is
skipped (``resting_orders`` callable; e.g. the ExposureBook's open entries).

Size: ``notional_per_quote x confidence factor / price`` shares (worst-case cost; policy:
size scales linearly from confidence 0.5 to 1.0), capped by ``max_shares`` and the live
max order cost. Inventory (MM's own fills, netted YES/NO via the risk layer's
``apply_buy``): the side that INCREASES |inventory| is capped so the exchange's inventory
cost stays <= ``exchange_inventory_limit`` (skipped at the limit), and all increasing
quotes together fit the global ``inventory_budget`` (sum of |inventory cost| + open
increasing notional). Live risk numbers (``limits_provider`` -> RiskConfig: "mm"
StrategyConfig budget / exchange_cap / min_edge, account max order cost and per-exchange
cap) are re-read on every plan, so changes flow through.

Lifecycle: orders expire after ``order_ttl_s`` (300 s); a slot (exchange, side) is
re-placed once its order expired (+ grace), filled, or was cancelled (rolling). A live
quote is re-evaluated when FV moved >= ``requote_fv_move`` since it was priced, when MM
inventory on that exchange changed, or when the widen factor changed; it is cancelled
(``cancel_order``) only if the freshly planned price differs (or the side is now
skipped). FV missing/stale/low-confidence/decided or edge vs the live FV < min_edge ->
cancel. Cancels go most-adverse first. Writes run as background tasks, at most one in
flight per key, so a slow SIG ack (2-6 s) never stalls cancels on other keys; quotes
without an order id yet are cancelled as soon as their ack arrives.

Markout guard (5 min, measured on OUR fair value drift after the fill, side-relative):
>= 20 measured fills with mean < -0.01 -> widen x2 (WARN); mean < -0.02 -> stop, cancel,
CRITICAL alert. Kill / pause (all, "mm" or any of our keys) / halt rejections -> stop and
cancel our quotes per order.

Keys: ``config.keys`` (default [EXTRA4]); each key is a lane with its own WritePacer
(<= 20 writes/min, >= 2.6 s apart), round-robin; placements batched (<= 50 per write).
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol

import structlog
from pydantic import BaseModel, ConfigDict, model_validator

from sigcup.bots.catcher import (
    HALT_REJECTIONS,
    LIMIT_REJECTIONS,
    FvMarkouts,
    SpendView,
    WritePacer,
    best_other_bid,
    d_sign_for,
)
from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import Clock, SystemClock
from sigcup.core.interfaces import BookProvider, FairValueProvider, MappingProvider, OrderGateway
from sigcup.core.models import (
    MIN_PRICE,
    TICK,
    Action,
    AlertEvent,
    AlertLevel,
    BookUpdate,
    Event,
    FairValue,
    FairValueEvent,
    Fill,
    FillEvent,
    KeyName,
    KillEvent,
    OrderBook,
    OrderIntent,
    OrderRecord,
    OrderRecordEvent,
    OrderStatus,
    OrderUpdateEvent,
    PauseEvent,
    QuarantineEvent,
    RejectReason,
    RiskDecision,
    Side,
    Speed,
    round_to_tick,
)
from sigcup.risk.exposure import apply_buy

log = structlog.get_logger(__name__)

STRATEGY = "mm"
EPS = 1e-9
MAX_BATCH = 50

Slot = tuple[str, Side]  # (exchange_id, side we buy)
MMClass = Literal["absent", "one_sided", "two_sided"]
CLASS_RANK: dict[str, int] = {"absent": 0, "one_sided": 1, "two_sided": 2}


class MMConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    keys: tuple[KeyName, ...] = (KeyName.EXTRA4,)
    # Universe
    min_confidence: float = 0.7
    fv_max_age_s: float = 60.0  # FAST staleness class
    fv_lo: float = 0.06  # FV outside [fv_lo, fv_hi] = decided: not quoted
    fv_hi: float = 0.94
    max_markets: int = 40
    quote_two_sided_mm: bool = True  # False: skip books where SIG's MM quotes both sides
    # Pricing
    base_half_width: float = 0.02
    min_edge: float = 0.01  # per side, never less (>= the live risk floor too)
    max_half_width: float = 0.08  # cap after tilt/skew/widen
    tilt_max: float = 0.01
    tilt_full_at: float = 0.30  # full tilt at |fair - 0.5| >= 0.30 (FV <= 0.20 / >= 0.80)
    skew_max: float = 0.02  # half-width shift at the per-exchange inventory limit
    mm_band: float = 0.05  # a competitor bid within this of fair (side-relative) is "present"
    competitor_min_qty: float = 1.0
    quote_inside: bool = True
    join_mm: bool = True
    penny_improve: bool = True
    self_compete_band: float = 0.02
    # Size / inventory
    notional_per_quote: float = 500.0  # worst-case cost per quote at confidence 1
    max_shares: int = 10_000
    max_order_cost: float = 2_000.0  # fallback if the risk config gives none
    exchange_inventory_limit: float = 3_000.0  # |net MM inventory cost| per exchange
    inventory_budget: float = 30_000.0  # sum |inventory cost| + open increasing notional
    strategy_budget: float | None = None  # fallback "mm" spend cap if no risk config
    strategy_exchange_cap: float | None = None
    account_exchange_cap: float | None = None  # fallback account per-exchange cap
    # Lifecycle
    order_ttl_s: float = 300.0
    expiry_grace_s: float = 3.5  # ExposureBook counts an order 3 s past expiration
    requote_fv_move: float = 0.01
    requote_on_inventory: bool = True
    fill_cooldown_s: float = 5.0  # slot re-arm after a fill (sweep aftershocks)
    reject_cooldown_s: float = 600.0
    transient_cooldown_s: float = 5.0  # FV moved between plan and risk check
    cancel_retry_s: float = 15.0
    max_cancel_attempts: int = 3
    # Keys / pacing
    writes_per_min: int = 20
    min_write_spacing_s: float = 2.6
    batch_size: int = MAX_BATCH
    rate_limit_backoff_s: float = 60.0
    # Markout guard
    markout_horizon_s: float = 300.0
    markout_give_up_s: float = 120.0
    markout_min_fills: int = 20
    markout_widen_below: float = -0.01
    markout_stop_below: float = -0.02
    widen_factor: float = 2.0
    # Loop
    tick_s: float = 0.5
    full_check_s: float = 5.0
    until: datetime | None = None

    @model_validator(mode="after")
    def _check(self) -> MMConfig:
        if not self.keys:
            raise ValueError("mm needs at least one key")
        if len(set(self.keys)) != len(self.keys):
            raise ValueError(f"duplicate mm keys: {self.keys}")
        if not (math.isfinite(self.min_edge) and self.min_edge >= TICK - EPS):
            raise ValueError(f"min_edge must be >= one tick ({TICK}): {self.min_edge}")
        if not (self.min_edge - EPS <= self.base_half_width <= self.max_half_width + EPS):
            raise ValueError("need min_edge <= base_half_width <= max_half_width")
        if not (0 < self.fv_lo < self.fv_hi < 1):
            raise ValueError("need 0 < fv_lo < fv_hi < 1")
        if not (1 <= self.batch_size <= MAX_BATCH):
            raise ValueError(f"batch_size must be in [1, {MAX_BATCH}]")
        if not (1 <= self.writes_per_min <= 20):
            raise ValueError("writes_per_min must be in [1, 20] per key")
        if self.markout_stop_below > self.markout_widen_below:
            raise ValueError("markout_stop_below must be <= markout_widen_below")
        for name in ("notional_per_quote", "exchange_inventory_limit", "inventory_budget",
                     "tilt_full_at", "widen_factor", "order_ttl_s"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be > 0: {v}")
        return self


# --------------------------------------------------------------------------------------
# Live limits
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MMLimits:
    """Effective numbers for one plan (config combined with the live risk config)."""

    min_edge: float
    strategy_budget: float | None
    strategy_exchange_cap: float | None
    max_order_cost: float
    account_exchange_cap: float | None


class _StrategyLike(Protocol):
    min_edge: float
    budget: float | None
    exchange_cap: float | None


def read_limits(cfg: MMConfig, risk_config: Any | None) -> MMLimits:
    """``risk_config``: a ``risk.limits.RiskConfig`` (duck-typed; None = config only)."""
    floor = 0.0
    budget, ex_cap = cfg.strategy_budget, cfg.strategy_exchange_cap
    max_order, acct_cap = cfg.max_order_cost, cfg.account_exchange_cap
    if risk_config is not None:
        try:
            strat: _StrategyLike | None = risk_config.strategy(STRATEGY)
            if strat is not None:
                floor = float(strat.min_edge)
                budget = strat.budget
                ex_cap = strat.exchange_cap
            lim = risk_config.limits
            max_order = min(max_order, float(lim.max_order_cost))
            acct_cap = float(lim.max_exchange_position_cost)
        except Exception:  # never crash planning on a config read; risk still checks
            log.exception("mm.read_limits_failed")
    return MMLimits(min_edge=max(cfg.min_edge, floor), strategy_budget=budget,
                    strategy_exchange_cap=ex_cap, max_order_cost=max_order,
                    account_exchange_cap=acct_cap)


# --------------------------------------------------------------------------------------
# Pure pricing
# --------------------------------------------------------------------------------------


def tilt_amount(fair: float, cfg: MMConfig) -> float:
    """Signed tilt added to the YES-bid half-width (subtracted from the ask's): > 0 when
    YES is the long shot (fair < 0.5), < 0 when YES is the favourite."""
    mag = cfg.tilt_max * min(1.0, abs(fair - 0.5) / cfg.tilt_full_at)
    if fair < 0.5 - EPS:
        return mag
    if fair > 0.5 + EPS:
        return -mag
    return 0.0


def half_widths(fair: float, inv_frac: float, cfg: MMConfig, *, widen: float = 1.0,
                min_edge: float | None = None) -> tuple[float, float]:
    """(h_bid for the YES bid, h_ask for the NO bid). ``inv_frac`` = signed inventory cost
    / per-exchange limit (+ = long YES)."""
    me = cfg.min_edge if min_edge is None else min_edge
    t = tilt_amount(fair, cfg)
    s = cfg.skew_max * max(-1.0, min(1.0, inv_frac))
    hb = (cfg.base_half_width + t + s) * widen
    ha = (cfg.base_half_width - t - s) * widen
    hi = max(cfg.max_half_width, me)
    return min(hi, max(me, hb)), min(hi, max(me, ha))


def required_edge(h: float, cfg: MMConfig, *, widen: float = 1.0,
                  min_edge: float | None = None) -> float:
    """Minimum edge to quote inside/join a competitor on a side with half-width ``h``:
    min_edge plus whatever tilt/skew widened that side beyond the base (so on the side we
    want to trade LESS of we do not chase the competitor to the floor)."""
    me = cfg.min_edge if min_edge is None else min_edge
    extra = max(0.0, h - cfg.base_half_width * widen)
    return max(me, min(h, me + extra))


def side_offer(book: OrderBook | None, side: Side) -> float | None:
    """Lowest side-relative price at which ``side`` is offered (ours included)."""
    if book is None:
        return None
    if side is Side.YES:
        asks = [a.price for a in book.asks if a.quantity > EPS]
        return round(min(asks), 3) if asks else None
    bids = [b.price for b in book.bids if b.quantity > EPS]
    return round(1 - max(bids), 3) if bids else None


def competitor_bid(book: OrderBook | None, side: Side, own: Mapping[float, float] | None,
                   min_qty: float = 1.0) -> float | None:
    """Best bid on ``side`` (side-relative) that is not ours, with >= ``min_qty`` shares."""
    if book is None:
        return None
    if min_qty <= 1.0 + EPS:
        return best_other_bid(book, side, own)
    levels = ([(round(b.price, 3), b.quantity) for b in book.bids] if side is Side.YES
              else [(round(1 - a.price, 3), a.quantity) for a in book.asks])
    for price, qty in sorted(levels, key=lambda x: -x[0]):
        if qty - (own or {}).get(price, 0.0) >= min_qty - EPS:
            return price
    return None


@dataclass(frozen=True)
class PricedSide:
    price: float | None
    mode: str  # open / penny / inside / join / skip reason
    edge: float = 0.0
    present: bool = False  # a competitor quotes this side within mm_band


def price_side(fair_side: float, h: float, req: float, comp: float | None,
               offer: float | None, cfg: MMConfig, min_edge: float) -> PricedSide:
    """Side-relative price for one quote, or a skip reason in ``mode``."""
    target = round_to_tick(fair_side - h, "down")
    present = comp is not None and comp >= fair_side - cfg.mm_band - EPS
    if fair_side - h < MIN_PRICE - EPS:
        return PricedSide(None, "price_below_min", present=present)
    price: float
    if present and comp is not None and comp >= target - EPS:
        inside = round(comp + TICK, 3)
        if cfg.quote_inside and fair_side - inside >= req - EPS:
            price, mode = inside, "inside"
        elif cfg.join_mm and fair_side - comp >= req - EPS:
            price, mode = round(comp, 3), "join"
        else:
            return PricedSide(None, "mm_too_tight", present=True)
    elif present and comp is not None and cfg.penny_improve:
        price, mode = min(target, round(comp + TICK, 3)), "penny"
    else:
        price, mode = target, "open"
    if offer is not None and price >= offer - EPS:  # never cross (no take, no self-trade)
        price = round(offer - TICK, 3)
        mode = f"{mode}_uncrossed"
    if price < MIN_PRICE - EPS:
        return PricedSide(None, "price_below_min", present=present)
    edge = fair_side - price
    if edge < max(min_edge, req) - EPS:  # never at / through fair
        return PricedSide(None, "edge_below_min", present=present)
    return PricedSide(price, mode, edge, present)


def size_for(price: float, confidence: float, notional: float, max_shares: int,
             max_cost: float) -> int:
    cf = min(1.0, max(0.0, (confidence - 0.5) / 0.5))
    if price <= 0 or cf <= 0:
        return 0
    cost = min(notional * cf, max_cost)
    qty = min(max_shares, math.floor(cost / price + EPS))
    while qty > 0 and qty * price > max_cost + 1e-6:
        qty -= 1
    return max(0, qty)


def classify(present_yes: bool, present_no: bool) -> MMClass:
    if present_yes and present_no:
        return "two_sided"
    if present_yes or present_no:
        return "one_sided"
    return "absent"


# --------------------------------------------------------------------------------------
# Inventory
# --------------------------------------------------------------------------------------


@dataclass
class Inventory:
    """MM's own net position on one exchange (+YES / -NO shares), netted like the risk
    layer (a YES + NO pair pays 1)."""

    qty: float = 0.0
    cost: float = 0.0  # side-relative cost basis of |qty|
    realized: float = 0.0
    bought_cost: float = 0.0  # gross fill cost (turnover)

    def apply(self, side: Side, q: float, price: float) -> None:
        self.qty, self.cost, r, _ = apply_buy(self.qty, self.cost, side, q, price)
        self.realized += r
        self.bought_cost += q * price

    @property
    def signed_cost(self) -> float:
        return self.cost if self.qty > EPS else (-self.cost if self.qty < -EPS else 0.0)

    def increases(self, side: Side) -> bool:
        """True if buying ``side`` grows |inventory| (flat: both sides do)."""
        if side is Side.YES:
            return self.qty >= -EPS
        return self.qty <= EPS


# --------------------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MMLeg:
    exchange_id: str
    market_id: str
    title: str
    side: Side
    price: float  # side-relative
    qty: int
    fair: float  # YES terms
    confidence: float
    edge: float
    mode: str
    increasing: bool
    rank: int
    h: float

    @property
    def slot(self) -> Slot:
        return (self.exchange_id, self.side)

    @property
    def cost(self) -> float:
        return self.price * self.qty


@dataclass(frozen=True)
class MMSkip:
    exchange_id: str
    side: Side | None
    reason: str


@dataclass
class MMOrder:
    intent: OrderIntent
    leg: MMLeg
    placed_at: datetime
    fv_ref: float  # FV (YES) the quote was last validated against
    inv_ref: float  # MM inventory (shares) at last validation
    widen_ref: float
    record: OrderRecord | None = None
    acked: bool = False  # gateway returned (record attached or approved without one)
    filled_qty: float = 0.0
    closed: bool = False
    cancel_requested: bool = False
    cancel_reason: str = ""
    cancel_inflight: bool = False
    cancel_attempts: int = 0
    cancel_next_at: datetime | None = None

    @property
    def slot(self) -> Slot:
        return self.leg.slot

    @property
    def expiration(self) -> datetime:
        assert self.intent.expiration is not None
        return self.intent.expiration

    @property
    def order_id(self) -> str | None:
        return self.record.order_id if self.record is not None else None

    def traded(self) -> float:
        rec = self.record.quantity_traded if self.record is not None else 0.0
        return max(self.filled_qty, rec)

    def remaining(self) -> float:
        return max(0.0, self.intent.quantity - self.traded())

    def live(self, now: datetime, grace: timedelta) -> bool:
        if self.closed or self.remaining() <= EPS:
            return False
        return now < self.expiration + grace

    def open_notional(self, now: datetime, grace: timedelta) -> float:
        return self.remaining() * self.intent.price if self.live(now, grace) else 0.0


_CLOSED = frozenset({OrderStatus.FILLED, OrderStatus.PARTIAL, OrderStatus.CANCELLED,
                     OrderStatus.EXPIRED, OrderStatus.REJECTED})

RestingOrders = Callable[[], Iterable[tuple[str, Side, float]]]
"""Our OTHER strategies' live resting bids: (exchange_id, canonical buy side,
side-relative price). MM's own orders must be excluded (or are ignored if strategy-tagged
by the adapter below)."""


def resting_from_exposure(open_entries: Callable[[], Iterable[Any]],
                          clock: Clock) -> RestingOrders:
    """Adapter for ``ExposureBook.open_entries``: live non-MM entries (canonical buy side
    and price, so a recycler ``sell yes`` shows up as a NO bid)."""

    def read() -> list[tuple[str, Side, float]]:
        now = clock.now()
        out: list[tuple[str, Side, float]] = []
        for e in open_entries():
            if getattr(e, "family", "") == STRATEGY:
                continue
            live = e.live_remaining(now) if hasattr(e, "live_remaining") else (
                1.0 if getattr(e, "open", False) else 0.0)
            if live > EPS:
                out.append((str(e.exchange_id), e.side, float(e.price)))
        return out

    return read


@dataclass
class Lane:
    key: KeyName
    gateway: OrderGateway
    pacer: WritePacer
    task: asyncio.Task[None] | None = None
    writes: int = 0

    def busy(self) -> bool:
        return self.task is not None and not self.task.done()


@dataclass
class _Budgets:
    inventory_room: float
    spend_room: float
    spend_ex_room: dict[str, float] = field(default_factory=dict)
    spend_ex_cap: float | None = None
    acct_room: dict[str, float] = field(default_factory=dict)
    acct_cap: float | None = None
    # Per-race cap room (risk.exposure.RaceRoom via ExposureView.race_rooms(), Nate
    # ~21:00 ET 10-01). None = not pre-checked (the risk manager still enforces it).
    race_room: Any = None


class MarketMaker:
    """Run with ``await MarketMaker(...).run()``; or drive ``step()`` + ``settle()`` in
    tests. See the module docstring for the rules."""

    def __init__(
        self,
        *,
        gateways: Mapping[KeyName, OrderGateway],
        fair_values: FairValueProvider,
        mappings: MappingProvider,
        books: BookProvider,
        clock: Clock | None = None,
        config: MMConfig | None = None,
        exposure_view: Callable[[], SpendView] | None = None,
        positions: Callable[[], Mapping[str, float]] | None = None,
        bus: EventBus | None = None,
        limits_provider: Callable[[], Any] | None = None,
        resting_orders: RestingOrders | None = None,
        capital_room: Callable[[], float | None] | None = None,
    ) -> None:
        self.cfg = config or MMConfig()
        # Account capital-at-risk room this bot may add into (the app keeps a share of
        # the live limit free for the sniper); None / failing -> no extra limit.
        self._capital_room = capital_room
        self.fair_values = fair_values
        self.mappings = mappings
        self.books = books
        self.clock: Clock = clock or SystemClock()
        self._exposure_view = exposure_view
        self._positions = positions
        self._limits_provider = limits_provider
        self._resting_orders = resting_orders
        self._bus = bus
        self.lanes: list[Lane] = []
        for k in self.cfg.keys:
            gw = gateways.get(k)
            if gw is None:
                continue
            bound = getattr(gw, "bot", None)
            if isinstance(bound, KeyName) and bound is not k:
                raise ValueError(f"mm gateway for {k.value} is bound to {bound.value}")
            self.lanes.append(Lane(k, gw, WritePacer(self.cfg.writes_per_min,
                                                     self.cfg.min_write_spacing_s)))
        if not self.lanes:
            raise ValueError("mm: no gateway for any configured key "
                             f"{[k.value for k in self.cfg.keys]}")
        self._rr = 0
        self._sub: Subscription | None = (
            bus.subscribe(FairValueEvent, BookUpdate, FillEvent, OrderRecordEvent,
                          OrderUpdateEvent, KillEvent, PauseEvent, QuarantineEvent,
                          name="mm")
            if bus is not None else None)
        self._grace = timedelta(seconds=self.cfg.expiry_grace_s)
        self.markouts = FvMarkouts(self.cfg.markout_horizon_s, self.cfg.markout_give_up_s)
        self.widen = 1.0
        self.orders: list[MMOrder] = []
        self.current: dict[Slot, MMOrder] = {}
        self.inventory: dict[str, Inventory] = {}
        self._by_key: dict[str, MMOrder] = {}
        self._by_order_id: dict[str, MMOrder] = {}
        self._pending_fills: list[Fill] = []
        self._seen_fills: set[str] = set()
        self.cooldown: dict[Slot, tuple[datetime, str]] = {}
        self._dirty: set[str] = set()
        self._last_full_check: datetime | None = None
        self.stopped = False
        self.stop_reason = ""
        self.killed = False
        self.rejections: Counter[str] = Counter()
        self.skip_counts: Counter[str] = Counter()
        self.alerts: list[AlertEvent] = []
        self._alerted: set[str] = set()
        self.batches_sent = 0
        self.cancels_sent = 0
        self.cancel_all_calls = 0  # never used; kept for status
        self.fills = 0
        self.last_skips: list[MMSkip] = []
        self.last_classes: dict[str, MMClass] = {}
        self._winding = False  # wind-down: one cancel attempt per order (they expire anyway)

    # ------------------------------------------------------------------ config / limits

    def set_config(self, config: MMConfig) -> None:
        """Live change from the next plan on; keys cannot change (lanes are bound)."""
        if tuple(config.keys) != tuple(self.cfg.keys):
            raise ValueError("mm keys cannot change at runtime")
        self.cfg = config

    def limits(self) -> MMLimits:
        rc = None
        if self._limits_provider is not None:
            try:
                rc = self._limits_provider()
            except Exception:
                log.exception("mm.limits_provider_failed")
        return read_limits(self.cfg, rc)

    @property
    def key_values(self) -> tuple[str, ...]:
        return tuple(ln.key.value for ln in self.lanes)

    # ------------------------------------------------------------------ state

    def inv(self, exchange_id: str) -> Inventory:
        return self.inventory.setdefault(exchange_id, Inventory())

    def live_orders(self, now: datetime | None = None) -> list[MMOrder]:
        now = now or self.clock.now()
        return [o for o in self.orders if o.live(now, self._grace)]

    def open_notional(self, now: datetime | None = None) -> float:
        now = now or self.clock.now()
        return sum(o.open_notional(now, self._grace) for o in self.orders)

    def own_levels(self, now: datetime) -> dict[Slot, dict[float, float]]:
        out: dict[Slot, dict[float, float]] = {}
        for o in self.live_orders(now):
            lv = out.setdefault(o.slot, {})
            lv[o.intent.price] = lv.get(o.intent.price, 0.0) + o.remaining()
        return out

    def slot_due(self, slot: Slot, now: datetime) -> bool:
        cur = self.current.get(slot)
        if cur is not None and cur.live(now, self._grace):
            return False
        cd = self.cooldown.get(slot)
        return cd is None or now >= cd[0]

    def fv_problem(self, fv: FairValue | None, now: datetime) -> str | None:
        cfg = self.cfg
        if fv is None:
            return "fv_missing"
        if not (math.isfinite(fv.p) and 0.0 <= fv.p <= 1.0 and math.isfinite(fv.confidence)):
            return "fv_invalid"
        if fv.confidence < cfg.min_confidence - EPS:
            return "low_confidence"
        if fv.age_s(now) > cfg.fv_max_age_s:
            return "fv_stale"
        if fv.p < cfg.fv_lo - EPS or fv.p > cfg.fv_hi + EPS:
            return "fv_decided"
        return None

    def universe(self) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for row in self.mappings.rows():
            if row.sig_exchange_id not in seen:
                seen.add(row.sig_exchange_id)
                out.append(row.sig_exchange_id)
        return out

    def _other_resting(self) -> dict[Slot, list[float]]:
        if self._resting_orders is None:
            return {}
        try:
            rows = list(self._resting_orders())
        except Exception:
            log.exception("mm.resting_orders_failed")
            return {}
        out: dict[Slot, list[float]] = {}
        for ex, side, price in rows:
            out.setdefault((ex, side), []).append(price)
        return out

    # ------------------------------------------------------------------ quoting

    def quote_exchange(self, exchange_id: str, now: datetime, lim: MMLimits,
                       own: Mapping[Slot, Mapping[float, float]] | None = None,
                       others: Mapping[Slot, Sequence[float]] | None = None,
                       ) -> tuple[list[MMLeg], list[MMSkip], MMClass | None]:
        """Desired quotes (both sides) for one exchange, before budget allocation."""
        cfg = self.cfg
        row = self.mappings.get(exchange_id)
        if row is None or not self.mappings.is_verified(exchange_id):
            return [], [MMSkip(exchange_id, None, "mapping_not_verified")], None
        party = self.mappings.party(exchange_id)
        if party is None or d_sign_for(party, Side.YES) is None:
            return [], [MMSkip(exchange_id, None, "party_unknown")], None
        fv = self.fair_values.get(exchange_id)
        problem = self.fv_problem(fv, now)
        if problem is not None or fv is None:
            return [], [MMSkip(exchange_id, None, problem or "fv_missing")], None
        book = self.books.get(exchange_id)
        own = own or {}
        inv = self.inv(exchange_id)
        inv_frac = inv.signed_cost / cfg.exchange_inventory_limit
        hb, ha = half_widths(fv.p, inv_frac, cfg, widen=self.widen, min_edge=lim.min_edge)
        priced: dict[Side, tuple[PricedSide, float, float]] = {}
        for side, h in ((Side.YES, hb), (Side.NO, ha)):
            fair_side = fv.p if side is Side.YES else 1 - fv.p
            req = required_edge(h, cfg, widen=self.widen, min_edge=lim.min_edge)
            comp = competitor_bid(book, side, own.get((exchange_id, side)),
                                  cfg.competitor_min_qty)
            ps = price_side(fair_side, h, req, comp, side_offer(book, side), cfg, lim.min_edge)
            priced[side] = (ps, fair_side, h)
        mm_class = classify(priced[Side.YES][0].present, priced[Side.NO][0].present)
        rank = CLASS_RANK[mm_class]
        legs: list[MMLeg] = []
        skips: list[MMSkip] = []
        if mm_class == "two_sided" and not cfg.quote_two_sided_mm:
            return [], [MMSkip(exchange_id, None, "mm_two_sided")], mm_class
        for side in (Side.YES, Side.NO):
            ps, _fair_side, h = priced[side]
            if ps.price is None:
                skips.append(MMSkip(exchange_id, side, ps.mode))
                continue
            near = [p for p in (others or {}).get((exchange_id, side), ())
                    if abs(p - ps.price) <= cfg.self_compete_band + EPS]
            if near:
                skips.append(MMSkip(exchange_id, side, "own_order_nearby"))
                continue
            increasing = inv.increases(side)
            max_cost = lim.max_order_cost
            if increasing:
                room = cfg.exchange_inventory_limit - abs(inv.signed_cost)
                if room < ps.price - EPS:
                    skips.append(MMSkip(exchange_id, side, "inventory_limit"))
                    continue
                max_cost = min(max_cost, room)
            qty = size_for(ps.price, fv.confidence, cfg.notional_per_quote, cfg.max_shares,
                           max_cost)
            if not increasing:
                # A reducing quote may flip inventory, but never past the limit.
                flip = abs(inv.qty) + math.floor(cfg.exchange_inventory_limit / ps.price + EPS)
                qty = min(qty, int(flip))
            if qty < 1:
                skips.append(MMSkip(exchange_id, side, "size_zero"))
                continue
            legs.append(MMLeg(exchange_id, row.sig_market_id, row.title, side, ps.price, qty,
                              fv.p, fv.confidence, ps.edge, ps.mode, increasing, rank, h))
        return legs, skips, mm_class

    def _budgets(self, now: datetime, lim: MMLimits) -> _Budgets:
        cfg = self.cfg
        inv_used = sum(abs(i.signed_cost) for i in self.inventory.values())
        inc_open = sum(o.open_notional(now, self._grace) for o in self.orders
                       if o.leg.increasing)
        b = _Budgets(inventory_room=cfg.inventory_budget - inv_used - inc_open,
                     spend_room=math.inf, spend_ex_cap=lim.strategy_exchange_cap,
                     acct_cap=lim.account_exchange_cap)
        view = self._exposure_view() if self._exposure_view is not None else None
        if view is not None:
            if lim.strategy_budget is not None:
                b.spend_room = lim.strategy_budget - view.bucket_spend.get(STRATEGY, 0.0)
            if lim.strategy_exchange_cap is not None:
                for (bucket, ex), v in view.bucket_exchange_spend.items():
                    if bucket == STRATEGY:
                        b.spend_ex_room[ex] = lim.strategy_exchange_cap - v
            worst = getattr(view, "exchange_worst_cost", None)
            if lim.account_exchange_cap is not None and isinstance(worst, Mapping):
                for ex, v in worst.items():
                    b.acct_room[str(ex)] = lim.account_exchange_cap - float(v)
            races = getattr(view, "race_rooms", None)
            if callable(races):
                try:
                    b.race_room = races()
                except Exception:
                    log.exception("mm.race_rooms_failed")
        else:
            mine_spend = (sum(i.bought_cost for i in self.inventory.values())
                          + self.open_notional(now))
            if lim.strategy_budget is not None:
                b.spend_room = lim.strategy_budget - mine_spend
            if lim.strategy_exchange_cap is not None:
                for ex, i in self.inventory.items():
                    b.spend_ex_room[ex] = lim.strategy_exchange_cap - i.bought_cost
                for o in self.orders:
                    n = o.open_notional(now, self._grace)
                    if n > 0:
                        ex = o.intent.exchange_id
                        b.spend_ex_room[ex] = b.spend_ex_room.get(
                            ex, lim.strategy_exchange_cap) - n
        room = self._capital_room_now()
        if room is not None:
            b.spend_room = min(b.spend_room, room)
        return b

    def _capital_room_now(self) -> float | None:
        if self._capital_room is None:
            return None
        try:
            v = self._capital_room()
        except Exception:
            log.exception("mm.capital_room_failed")
            return None
        return float(v) if v is not None and math.isfinite(v) else None

    def _account_positions(self) -> Mapping[str, float]:
        if self._positions is None:
            return {}
        try:
            return self._positions()
        except Exception:
            log.exception("mm.positions_failed")
            return {}

    def plan(self, now: datetime | None = None) -> list[MMLeg]:
        """Funded legs for every due slot, best-ranked markets first."""
        now = now or self.clock.now()
        lim = self.limits()
        own = self.own_levels(now)
        others = self._other_resting()
        candidates: list[tuple[int, str, list[MMLeg]]] = []
        skips: list[MMSkip] = []
        classes: dict[str, MMClass] = {}
        quoted = {o.intent.exchange_id for o in self.live_orders(now)}
        for ex in self.universe():
            legs, sk, cls = self.quote_exchange(ex, now, lim, own, others)
            skips.extend(sk)
            if cls is not None:
                classes[ex] = cls
            if legs:
                candidates.append((min(lg.rank for lg in legs), ex, legs))
        self.last_classes = classes
        # Keep markets we already quote, then fill up to max_markets by rank.
        candidates.sort(key=lambda c: (0 if c[1] in quoted else 1, c[0], c[1]))
        chosen: list[MMLeg] = []
        markets = set(quoted)
        for _rank, ex, legs in candidates:
            if ex not in markets:
                if len(markets) >= self.cfg.max_markets:
                    skips.append(MMSkip(ex, None, "max_markets"))
                    continue
                markets.add(ex)
            chosen.extend(lg for lg in legs if self.slot_due(lg.slot, now))
        funded = self._allocate(chosen, self._budgets(now, lim), self._account_positions())
        self.last_skips = skips
        for s in skips:
            self.skip_counts[s.reason] += 1
        return funded

    def _allocate(self, legs: Iterable[MMLeg], b: _Budgets,
                  acct_pos: Mapping[str, float]) -> list[MMLeg]:
        """Reducing legs first (they shrink inventory), then by rank, exchange, side.
        Never shrinks an order to fit: a leg either fits every room or is left out."""
        funded: list[MMLeg] = []
        inv_room, spend = b.inventory_room, b.spend_room
        ex_room = dict(b.spend_ex_room)
        acct = dict(b.acct_room)

        def cap(v: float | None) -> float:
            return v if v is not None else math.inf

        for leg in sorted(legs, key=lambda x: (x.increasing, x.rank, x.exchange_id,
                                               x.side.value)):
            c, ex = leg.cost, leg.exchange_id
            er = ex_room.get(ex, cap(b.spend_ex_cap))
            pos = acct_pos.get(ex, 0.0)
            acct_inc = (pos >= -EPS) if leg.side is Side.YES else (pos <= EPS)
            ar = acct.get(ex, cap(b.acct_cap)) if acct_inc else math.inf
            if (c > spend + EPS or c > er + EPS or c > ar + EPS
                    or (leg.increasing and c > inv_room + EPS)):
                self.skip_counts["unfunded"] += 1
                continue
            # Per-race cap: a leg adding to the account's position must fit its race's
            # room in its direction (legs that net a holding do not add to the race).
            if acct_inc and b.race_room is not None and not b.race_room.take(
                    ex, leg.side, leg.price, float(leg.qty)):
                self.skip_counts["race_cap"] += 1
                continue
            spend -= c
            ex_room[ex] = er - c
            if acct_inc:
                acct[ex] = ar - c
            if leg.increasing:
                inv_room -= c
            funded.append(leg)
        return funded

    # ------------------------------------------------------------------ events

    def handle_event(self, event: Event) -> None:
        if isinstance(event, FairValueEvent):
            self._dirty.add(event.fair_value.exchange_id)
        elif isinstance(event, BookUpdate):
            self._dirty.add(event.book.exchange_id)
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

    def _set_record(self, o: MMOrder, rec: OrderRecord) -> None:
        o.record = rec
        if rec.status in _CLOSED:
            o.closed = True
        if rec.order_id:
            self._by_order_id[rec.order_id] = o
            pending, self._pending_fills = self._pending_fills, []
            for f in pending:
                self._on_fill(f)

    def _on_fill(self, fill: Fill) -> None:
        o = self._by_order_id.get(fill.order_id) if fill.order_id else None
        if o is None:
            if fill.order_id and len(self._pending_fills) < 10_000:
                self._pending_fills.append(fill)  # maybe ours before the ack/record
            return
        key = fill.dedupe_key
        if key in self._seen_fills:
            return
        self._seen_fills.add(key)
        now = self.clock.now()
        q = float(fill.quantity)
        cost_ps = fill.price if fill.side is Side.YES else 1 - fill.price
        o.filled_qty += q
        if o.remaining() <= EPS:
            o.closed = True
        self.inv(fill.exchange_id).apply(o.intent.side, q, round(cost_ps, 6))
        self.fills += 1
        self._dirty.add(fill.exchange_id)
        until = max(now, fill.executed_at) + timedelta(seconds=self.cfg.fill_cooldown_s)
        self.cooldown[o.slot] = (until, "fill")
        fv_now = self.fair_values.get(fill.exchange_id)
        ref = fv_now.p if fv_now is not None and math.isfinite(fv_now.p) else o.leg.fair
        self.markouts.add(fill, o.intent.side, ref)
        fair_side = ref if o.intent.side is Side.YES else 1 - ref
        inv = self.inv(fill.exchange_id)
        log.info("mm.fill", exchange_id=fill.exchange_id, side=o.intent.side.value, qty=q,
                 price=round(cost_ps, 3), fair=round(fair_side, 4),
                 edge=round(fair_side - cost_ps, 4), inventory=round(inv.qty, 2),
                 inventory_cost=round(inv.signed_cost, 2), order_id=fill.order_id)

    def _drain(self) -> None:
        if self._sub is None:
            return
        while (ev := self._sub.get_nowait()) is not None:
            self.handle_event(ev)

    # ------------------------------------------------------------------ alerts / stop

    def _alert(self, level: AlertLevel, title: str, body: str = "") -> None:
        ev = AlertEvent(level=level, title=title, body=body, ts=self.clock.now())
        self.alerts.append(ev)
        log.info("mm.alert", level=level.value, title=title, body=body)
        if self._bus is not None:
            self._bus.publish_nowait(ev)

    def _stop(self, reason: str, level: AlertLevel | None = None) -> None:
        if self.stopped:
            return
        self.stopped = True
        self.stop_reason = reason
        log.warning("mm.stop", reason=reason)
        if level is not None:
            self._alert(level, "Market maker stopped", reason)

    def _check_markouts(self, now: datetime) -> None:
        cfg = self.cfg
        self.markouts.update(now, self.fair_values)
        measured = self.markouts.measured()
        mean = self.markouts.mean()
        if self.stopped or len(measured) < cfg.markout_min_fills or mean is None:
            return
        if mean < cfg.markout_stop_below - EPS:
            self._stop(f"markout guard: mean 5-min markout {mean:+.4f} over "
                       f"{len(measured)} fills")
            self._alert(
                AlertLevel.CRITICAL, "Market maker markout guard tripped",
                f"Mean 5-minute fair-value markout {mean:+.4f} across {len(measured)} fills "
                f"(stop below {cfg.markout_stop_below:+.2f}). The market maker stopped and "
                "is cancelling its quotes: whoever trades with us seems to know better.")
        elif mean < cfg.markout_widen_below - EPS and self.widen < cfg.widen_factor - EPS:
            self.widen = cfg.widen_factor
            self._alert(
                AlertLevel.WARN, "Market maker widened",
                f"Mean 5-minute markout {mean:+.4f} over {len(measured)} fills (< "
                f"{cfg.markout_widen_below:+.2f}): quotes widened x{cfg.widen_factor:g}.")

    # ------------------------------------------------------------------ guards / cancels

    def _request_cancel(self, o: MMOrder, reason: str) -> None:
        if not o.cancel_requested:
            o.cancel_requested = True
            o.cancel_reason = reason

    def _guard_reason(self, o: MMOrder, now: datetime, lim: MMLimits,
                      others: Mapping[Slot, Sequence[float]]) -> str | None:
        ex = o.intent.exchange_id
        fv = self.fair_values.get(ex)
        problem = self.fv_problem(fv, now)
        if problem is not None or fv is None:
            return problem or "fv_missing"
        fair_side = fv.p if o.intent.side is Side.YES else 1 - fv.p
        if fair_side - o.intent.price < lim.min_edge - EPS:
            return "edge_below_min"
        moved = abs(fv.p - o.fv_ref) >= self.cfg.requote_fv_move - EPS
        inv_q = self.inv(ex).qty
        inv_changed = self.cfg.requote_on_inventory and abs(inv_q - o.inv_ref) > EPS
        widened = abs(o.widen_ref - self.widen) > EPS
        if not (moved or inv_changed or widened):
            return None
        legs, _sk, _cls = self.quote_exchange(ex, now, lim, self.own_levels(now), others)
        want = next((lg for lg in legs if lg.side is o.intent.side), None)
        why = "fv_moved" if moved else ("inventory" if inv_changed else "widened")
        if want is None or abs(want.price - o.intent.price) > EPS:
            return f"requote:{why}"
        o.fv_ref, o.inv_ref, o.widen_ref = fv.p, inv_q, self.widen  # still right: keep
        return None

    def _scan_guards(self, now: datetime) -> None:
        full = (self._last_full_check is None
                or now - self._last_full_check >= timedelta(seconds=self.cfg.full_check_s))
        if full:
            self._last_full_check = now
        dirty, self._dirty = self._dirty, set()
        live = [o for o in self.live_orders(now) if not o.cancel_requested]
        if not live:
            return
        lim = self.limits()
        others = self._other_resting()
        for o in live:
            if not (full or o.intent.exchange_id in dirty
                    or abs(o.widen_ref - self.widen) > EPS):
                continue
            reason = self._guard_reason(o, now, lim, others)
            if reason is not None:
                self._request_cancel(o, reason)

    def _current_edge(self, o: MMOrder) -> float:
        fv = self.fair_values.get(o.intent.exchange_id)
        p = fv.p if fv is not None and math.isfinite(fv.p) else o.leg.fair
        return (p if o.intent.side is Side.YES else 1 - p) - o.intent.price

    def cancel_queue(self, now: datetime) -> list[MMOrder]:
        """Cancellable now (order id known, no cancel in flight, retry time reached),
        lowest current edge (most adverse) first."""
        attempts = 1 if self._winding else self.cfg.max_cancel_attempts
        q = [o for o in self.live_orders(now)
             if o.cancel_requested and not o.cancel_inflight and o.order_id
             and o.cancel_attempts < attempts
             and (o.cancel_next_at is None or now >= o.cancel_next_at)]
        return sorted(q, key=self._current_edge)

    async def _cancel_one(self, o: MMOrder, lane: Lane) -> None:
        oid = o.order_id
        assert oid is not None
        reason = f"mm: {o.cancel_reason or 'stop'}"
        try:
            ok = await lane.gateway.cancel_order(oid, reason=reason)
        except Exception as exc:  # never crash on a cancel
            log.error("mm.cancel_failed", order_id=oid, error=repr(exc))
            ok = False
        finally:
            o.cancel_inflight = False
        paper = o.record is not None and o.record.status is OrderStatus.PAPER
        log.info("mm.cancel", order_id=oid, exchange_id=o.intent.exchange_id,
                 side=o.intent.side.value, reason=reason, cancelled=ok, key=lane.key.value)
        if ok or paper:
            o.closed = True
            return
        # False = already closed OR the request failed: keep counting it until it expires
        # (+grace) so the slot is never double-quoted; retry a couple of times.
        o.cancel_next_at = self.clock.now() + timedelta(seconds=self.cfg.cancel_retry_s)

    # ------------------------------------------------------------------ placement

    def _intent(self, leg: MMLeg, now: datetime, key: KeyName) -> OrderIntent:
        edge_floor = math.floor(leg.edge * 1000 + 1e-6) / 1000
        return OrderIntent(
            bot=key, strategy=STRATEGY, speed=Speed.FAST, exchange_id=leg.exchange_id,
            market_id=leg.market_id, side=leg.side, action=Action.BUY, quantity=leg.qty,
            price=leg.price, expiration=now + timedelta(seconds=self.cfg.order_ttl_s),
            fair_value=leg.fair, min_edge=max(self.limits().min_edge, edge_floor),
            reason=(f"mm {leg.mode}: {'bid' if leg.side is Side.YES else 'ask'} "
                    f"{leg.edge:.3f} from fair {leg.fair:.3f} (h {leg.h:.3f}, "
                    f"{'increase' if leg.increasing else 'reduce'})"),
            created_at=now,
        )

    def _cool(self, slot: Slot, now: datetime, seconds: float, why: str) -> None:
        self.cooldown[slot] = (now + timedelta(seconds=seconds), why)

    def _track(self, o: MMOrder) -> None:
        self.orders.append(o)
        self.current[o.slot] = o

    async def _place(self, legs: Sequence[MMLeg], intents: Sequence[OrderIntent],
                     tracked: Sequence[MMOrder], lane: Lane) -> None:
        now = self.clock.now()
        try:
            results = await lane.gateway.submit_batch(list(intents))
        except Exception as exc:
            # Outcome unknown: every order counts as live until it expires (conservative).
            log.exception("mm.submit_failed")
            for o in tracked:
                o.acked = True
            self._alert(AlertLevel.WARN, "Market maker batch outcome unknown",
                        f"{len(intents)} quotes counted as resting until expiry: {exc!r}")
            return
        for leg, o, (decision, record) in zip(legs, tracked, results, strict=True):
            self._handle_result(leg, o, decision, record, now, lane)

    def _handle_result(self, leg: MMLeg, o: MMOrder, decision: RiskDecision,
                       record: OrderRecord | None, now: datetime, lane: Lane) -> None:
        cfg = self.cfg
        o.acked = True
        if not decision.approved:
            o.closed = True
            reasons = set(decision.reasons)
            label = "risk:" + ",".join(sorted(r.value for r in reasons))
            self.rejections[label] += 1
            if reasons & HALT_REJECTIONS:
                self._stop(f"risk manager halted trading ({decision.detail})", AlertLevel.WARN)
            elif reasons & LIMIT_REJECTIONS:
                self._cool(leg.slot, now, cfg.reject_cooldown_s, label)
            elif RejectReason.RATE_LIMIT in reasons:
                lane.pacer.block(now, 5.0)
            else:
                self._cool(leg.slot, now, cfg.transient_cooldown_s, label)
            log.info("mm.rejected", exchange_id=leg.exchange_id, side=leg.side.value,
                     price=leg.price, qty=leg.qty, reasons=label, detail=decision.detail)
            return
        if record is None:
            return  # approved, no record: counted live until expiry
        self._by_key[str(record.idempotency_key)] = o
        self._set_record(o, record)
        if record.status is OrderStatus.REJECTED:
            o.closed = True
            code = f"sig:{record.http_status}:{record.error_code}"
            self.rejections[code] += 1
            if record.http_status == 429 or record.error_code in ("RATE_LIMITED",
                                                                  "LOCAL_RATE_LIMITED"):
                lane.pacer.block(now, cfg.rate_limit_backoff_s)
                self._cool(leg.slot, now, cfg.transient_cooldown_s, code)
            else:
                self._cool(leg.slot, now, cfg.reject_cooldown_s, code)
                if code not in self._alerted:
                    self._alerted.add(code)
                    self._alert(AlertLevel.WARN, "Market maker order rejected by SIG",
                                f"{code} {record.error_message or ''} on {leg.title}")

    # ------------------------------------------------------------------ lanes / loop

    def ready_lanes(self, now: datetime) -> list[Lane]:
        n = len(self.lanes)
        order = [self.lanes[(self._rr + i) % n] for i in range(n)]
        return [ln for ln in order if not ln.busy() and ln.pacer.ready(now)]

    def _use(self, lane: Lane, now: datetime) -> None:
        lane.pacer.record(now)
        lane.writes += 1
        self._rr = (self.lanes.index(lane) + 1) % len(self.lanes)

    def _start_cancel(self, o: MMOrder, lane: Lane, now: datetime) -> None:
        o.cancel_inflight = True
        o.cancel_attempts += 1
        self.cancels_sent += 1
        self._use(lane, now)
        lane.task = asyncio.ensure_future(self._cancel_one(o, lane))

    def _start_place(self, legs: Sequence[MMLeg], lane: Lane, now: datetime) -> None:
        intents = [self._intent(lg, now, lane.key) for lg in legs]
        tracked: list[MMOrder] = []
        for lg, it in zip(legs, intents, strict=True):
            o = MMOrder(intent=it, leg=lg, placed_at=now, fv_ref=lg.fair,
                        inv_ref=self.inv(lg.exchange_id).qty, widen_ref=self.widen)
            self._track(o)  # slot busy from now on (no double quote while the ack is slow)
            tracked.append(o)
        self.batches_sent += 1
        self._use(lane, now)
        lane.task = asyncio.ensure_future(self._place(legs, intents, tracked, lane))

    async def settle(self) -> None:
        """Wait for every in-flight write (tests; wind-down)."""
        tasks = [ln.task for ln in self.lanes if ln.task is not None and not ln.task.done()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def step(self) -> None:
        """One tick: events, markouts, guards, then at most one write per ready lane
        (cancels first, then one placement batch). Writes run in the background."""
        self._drain()
        now = self.clock.now()
        self._check_markouts(now)
        if self.stopped:
            return
        self._scan_guards(now)
        for lane in self.ready_lanes(now):
            if self.stopped:
                return
            queue = self.cancel_queue(now)
            if queue:
                head = next((o for o in queue if o.intent.bot is lane.key), queue[0])
                self._start_cancel(head, lane, now)
                continue
            if self.cfg.until is not None and now >= self.cfg.until:
                self._stop("window ended")
                return
            funded = self.plan(now)
            if not funded:
                return
            self._start_place(funded[: self.cfg.batch_size], lane, now)
        await asyncio.sleep(0)

    async def run(self) -> dict[str, Any]:
        cfg = self.cfg
        self._alert(AlertLevel.INFO, "Market maker started",
                    f"base ±{cfg.base_half_width:.3f}, min edge {cfg.min_edge:.3f}, "
                    f"{cfg.notional_per_quote:,.0f}/quote, inventory "
                    f"{cfg.exchange_inventory_limit:,.0f}/exchange "
                    f"{cfg.inventory_budget:,.0f} total, keys {','.join(self.key_values)}")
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

    async def wind_down(self, max_rounds: int = 2_000) -> None:
        """Cancel every live MM quote per order (never cancel-all), paced per key."""
        tick = timedelta(seconds=self.cfg.tick_s)
        reason = f"stop: {self.stop_reason or 'shutdown'}"
        self._winding = True
        for _ in range(max_rounds):
            self._drain()
            now = self.clock.now()
            for o in self.live_orders(now):
                self._request_cancel(o, reason)
            pending_ack = [o for o in self.live_orders(now) if not o.acked]
            queue = self.cancel_queue(now)
            busy = any(ln.busy() for ln in self.lanes)
            if not queue and not pending_ack and not busy:
                break
            for lane in self.ready_lanes(now):
                queue = self.cancel_queue(now)
                if not queue:
                    break
                head = next((o for o in queue if o.intent.bot is lane.key), queue[0])
                self._start_cancel(head, lane, now)
            if busy:
                await self.settle()
            await self.clock.sleep_until(self.clock.now() + tick)
        await self.settle()
        log.info("mm.wound_down", reason=self.stop_reason, cancels=self.cancels_sent)

    # ------------------------------------------------------------------ reporting

    def summary(self) -> dict[str, Any]:
        now = self.clock.now()
        live = self.live_orders(now)
        return {
            "stopped": self.stopped,
            "stop_reason": self.stop_reason,
            "widen": self.widen,
            "orders_placed": len(self.orders),
            "live_orders": len(live),
            "open_notional": round(self.open_notional(now), 2),
            "fills": self.fills,
            "inventory": {ex: round(i.qty, 2) for ex, i in self.inventory.items()
                          if abs(i.qty) > EPS},
            "inventory_cost": round(sum(abs(i.signed_cost) for i in self.inventory.values()), 2),
            "realized_pair_pnl": round(sum(i.realized for i in self.inventory.values()), 2),
            "mean_markout": self.markouts.mean(),
            "measured_fills": len(self.markouts.measured()),
            "batches": self.batches_sent,
            "cancels": self.cancels_sent,
            "cancel_all_calls": self.cancel_all_calls,
            "rejections": dict(self.rejections),
            "classes": dict(Counter(self.last_classes.values())),
            "keys": list(self.key_values),
        }

    def status(self) -> str:
        s = self.summary()
        if self.stopped:
            return f"stopped ({self.stop_reason})"
        return (f"running, {s['live_orders']} quotes, {s['open_notional']:,.0f} resting, "
                f"{s['fills']} fills, inventory {s['inventory_cost']:,.0f}, "
                f"widen x{self.widen:g}")


def build_market_maker(
    *,
    gateways: Mapping[KeyName, OrderGateway],
    fair_values: FairValueProvider,
    mappings: MappingProvider,
    books: BookProvider,
    exposure_view: Callable[[], SpendView] | None = None,
    positions: Callable[[], Mapping[str, float]] | None = None,
    clock: Clock | None = None,
    bus: EventBus | None = None,
    limits_provider: Callable[[], Any] | None = None,
    config: MMConfig | None = None,
    resting_orders: RestingOrders | None = None,
    capital_room: Callable[[], float | None] | None = None,
) -> MarketMaker:
    """Wire a MarketMaker. ``gateways``: {KeyName: risk-gated gateway}; only the keys in
    ``config.keys`` that have a gateway become lanes (ValueError if none).
    ``limits_provider``: e.g. ``lambda: manager.config`` (RiskConfig). ``resting_orders``:
    e.g. ``resting_from_exposure(exposure.open_entries, clock)``."""
    return MarketMaker(gateways=gateways, fair_values=fair_values, mappings=mappings,
                       books=books, clock=clock, config=config, exposure_view=exposure_view,
                       positions=positions, bus=bus, limits_provider=limits_provider,
                       resting_orders=resting_orders, capital_room=capital_room)
