"""Recycler (approved by Nate 2026-10-01 ~14:00 ET).

The catcher / sniper buy below fair value; that edge only becomes cash at settlement and
the positions eat risk room (capital at risk, D-delta, per-exchange caps) meanwhile. The
recycler offers held positions back AT OR ABOVE fair value: when a taker lifts the offer
we bank most of the edge now and free limit room for the next catcher / sniper fill.
Deterministic code only: no LLM in this path.

Per exchange with a held (net) position, mapping verified, FV confidence >= 0.7, FV
<= 60 s old, and ``fair_side - avg_cost >= min_locked_edge`` (default 0.03):

- Hold YES -> ``sell yes`` at ``round_to_tick(fair + premium, "up")``; hold NO ->
  ``sell no`` at ``round_to_tick((1 - fair) + premium, "up")``. Never below fair (side
  relative): if the tick grid cannot place it at/above fair (fair > 0.995) we skip.
- Quantity ``floor(|position| x recycle_fraction)``, then capped so the WHOLE order nets
  against holdings according to the risk layer's own ``ExposureBook.is_risk_reducing``
  (holdings minus every open closing / opposite-side order already claiming them,
  including our own). A sell larger than holdings would be converted by SIG into an
  opening complement buy: the cap makes that impossible from our side, and the risk
  manager rejects any ``risk_reducing`` claim that does not net (double guard).
- Split into child orders each <= ``max_order_cost`` (the risk manager checks the
  canonical notional even for closing orders). ``risk_reducing=True``, strategy
  ``recycler``. Risk-reducing orders skip strategy budgets in the risk layer.
- Orders expire after ``order_ttl_s`` (300 s) and are re-placed (after the ExposureBook's
  expiry grace, so old and new never both claim the holding).
- Guards (each -> ``cancel_order`` per order, NEVER ``cancel_all``): FV moved
  >= ``reprice_move`` (0.01) from the FV the order was priced at (re-placed at the new FV
  next pass); FV stale/missing/low confidence/mapping unverified; locked edge fell below
  ``min_locked_edge`` (FV moved against us: stop recycling, KEEP the position); holdings
  dropped below our resting size or flipped side (never oversell).
- Netting: positions are the ExposureBook's NET signed quantity, so if YES and NO were
  both bought the pairs have already been paid out and only the net is recycled.
- Writes: only through the ``OrderGateway`` bound to ``config.key`` (default SNIPER),
  <= ``writes_per_min`` (6) and >= ``min_write_spacing_s`` apart. The SNIPER key's real
  token bucket is shared with the sniper; with ``key_tokens`` wired the recycler also
  never takes the bucket below ``min_key_tokens_left`` (keeps the sniper's burst room).
- Kill or pause (all / recycler) -> stop and cancel our orders (risk-reducing, allowed).
  Pause of the key's scope only suspends new placements until it is lifted.
- Oversell guard (2026-10-01 14:28 incident on 979, belt and braces on top of
  ``is_risk_reducing``): each new offer is also capped by the SIG-CONFIRMED holding
  (``rest_qty`` of the last adopted REST snapshot minus every recycler sale stamped after
  that snapshot, as counted by THIS bot from fills / order updates / acks, independent
  of the ExposureBook's fill accounting) minus all our open recycler sells on the
  exchange. After any sale on an exchange it pauses ``fill_pause_s`` (60 s) so the book
  and REST settle; exchanges with fills parked in the ExposureBook (ack pending) wait.
- Pricing floor: offer = max(fair-based price, SIG valuation-based price (the REST
  position's ``current_price``, side-relative, when ``use_sig_valuation_floor``), best
  bid of our side + 1 tick (if a ``best_bid`` source is wired)), never below fair. We
  never sell below what SIG's own leaderboard values the shares at (979: sold NO at
  0.13 while SIG valued it at ~0.43 -> leaderboard -4,400).
- Take-profit mode (``mode="take_profit"``, DEFAULT since Nate ~evening 2026-10-01:
  "Maximum cash while taking high profits. I do not want to sell out of something at a
  loss or something that will eventually profit us."). Per held exchange with side fair
  ``F`` and side-relative average cost ``C``:
    * ``F < C`` (expected loss): never sell.
    * A price qualifies iff it is >= ``C`` (hard floor) AND either >= max(``F``,
      ``C + at_fair_min_profit``) (at/above our own fair: always sell, Nate ~19:50) or
      ``price - C >= take_frac x (F - C)`` and ``price >= C + min_profit``. The floor is
      the lowest qualifying price, rounded UP to the 0.005 tick. Example: C 0.924,
      F 0.991 -> 0.97425 -> 0.975.
    * Book bids of our side at >= floor are TAKEN (a "take" leg: sell limit at the lowest
      qualifying bid level needed, so it can never print below the floor); the rest of the
      position RESTS at max(floor, best foreign ask of our side - 1 tick) (top of the book,
      never undercutting our own previous offer).
    * Priority: first exchanges where SIG's own mark of our side is ABOVE our fair (its
      bids are often at/above fair, Nate ~19:50), then lowest return per dollar of
      capital, ``(F - price) / price``.
    * The SIG-valuation floor and ``min_locked_edge`` apply only in ``mode="premium"``
      (SIG's valuation is a ~5 h VWAP: on 0.99 contracts it sits near 0.99 and would block
      every take-profit sale). The risk manager independently re-checks the floor (the
      recycler StrategyConfig's ``close_below_fair_*`` fields).
  ``mode="premium"`` keeps the old rule (offer at fair + ``premium``, SIG valuation floor).
- Cover mode (``cover_mode_enabled``, lead 2026-10-02, research report S5: after a bucket
  catch, cash returns fastest when a cover offer rests a little past the reference
  price). Applies ONLY to positions whose cost is >= ``cover_min_bucket_share`` (50%)
  from bucket-strategy fills (``ExposureBook.bucket_cost_share``; a mixed position at or
  above the threshold is covered as a whole, below it nothing changes). All prices are
  of the side we HOLD and sell (a higher price = better for us, worse for the buyer):
    * free cash >= ``cover_cash_comfort_frac`` x account value (cash plentiful, or cash
      unknown): offer at the HIGHER of our fair and SIG's mid (the patient price: no
      edge is given away while cash is not the constraint).
    * free cash below that (cash scarce): reference = the LOWER of our fair and SIG's
      mid; offer ``cover_past_ref_pts`` (2 points) BELOW it (cheaper for the buyer).
    * Always price = max(cost rounded UP to the tick, that price rounded UP to the
      tick): never below cost. Fair below cost: never sell (as before).
    * SIG's mid excludes our own recycler offers (else our offer would drag the mid and
      the next offer down) and is ignored when the book is one-sided, crossed or wider
      than ``cover_max_mid_spread`` (then our fair alone is the reference).
    * ``cover_fair_blend`` set (Nate 10-02: "in between the market price and fair
      value"): ONE rule for both cash regimes. Reference = SIG's mid of our side (when
      usable, else our fair); offer = reference + blend x (fair - reference) when our
      fair is above the reference, else the reference (0 = at the market, 1 = at our
      fair, 0.5 = halfway), rounded UP to the tick, never below cost. None = the two
      rules above.
    * One resting offer at that price (it also sells into any bid at/above it). A fill
      on a covered exchange wakes it: the new shares are offered on the next tick the
      pacer allows even while an earlier cover still rests (never more than confirmed
      holdings minus open sells; all guards unchanged).
  Flag off, or any other position: exactly the rules above.
- Re-confirmation after an order ends (2026-10-02 incident: a cover offer expired, had
  in fact filled on SIG, the fill was late, the same shares were re-posted -> oversold
  507). After one of our sells that HAD an order id ends by expiry or by our own cancel
  with shares still unaccounted for, no new sell goes out on that exchange until the
  ExposureBook's position there comes from a REST positions snapshot taken after the
  order ended (+ grace), or SIG's own order update reported the order closed with its
  traded quantity. Capped at ``reconfirm_max_wait_s`` (2 x the reconcile interval), then
  it proceeds and logs. ROLLBACK: ``reconfirm_max_wait_s`` = 0 (live).
- Fast position poll (2026-10-03, ``ops/position_poll.py``, ``use_position_poll``): a
  poll snapshot taken after the order ended (+ grace) whose quantity there equals what
  the ExposureBook expects also re-confirms the position (a disagreeing one makes the
  poller trigger reconciliation, whose adoption then re-confirms). When the order has
  ended and no poll after it exists yet, the recycler asks the poller for an early read,
  so an expired cover is re-posted within ~one poll (<= ~15-30 s) instead of up to one
  reconciliation interval. The oversell cap uses the NEWER of the two SIG snapshots
  (adopted REST positions / poll), minus our sales stamped after it.
- Each recycle fill -> INFO alert "Recycled: <market> sold <qty> <side> @ <price> (cost
  <avg>, locked <x> pts, +<profit>)".
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol

import structlog
from pydantic import BaseModel, ConfigDict, Field, field_validator

from sigcup.bots.common import KeyWriteWindow, split_order_quantities
from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import Clock, SystemClock
from sigcup.core.interfaces import FairValueProvider, MappingProvider, OrderGateway
from sigcup.core.models import (
    TICK,
    Action,
    AlertEvent,
    AlertLevel,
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
    RejectReason,
    RiskDecision,
    Side,
    Speed,
    round_to_tick,
)

log = structlog.get_logger(__name__)

STRATEGY = "recycler"
EPS = 1e-9
# Average cost is compared at this many decimals in cover mode (SIG's cost basis is
# rounded to cents: per-share noise of 0.005 / qty).
COST_DP = 6


# RecyclerConfig fields a live ``Recycler.set_config`` cannot change (POST /tune rejects
# them): the key is bound to the gateway, the tick is read once when ``run`` starts.
RECYCLER_RESTART_ONLY = frozenset({"key", "tick_s"})


class RecyclerConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    # "take_profit" (default): sell when price - cost >= take_frac x (fair - cost) and
    # price >= cost + min_profit, or price >= max(fair, cost + at_fair_min_profit); never
    # below cost; takes qualifying bids. "premium": the old rule, offer at fair + premium.
    mode: Literal["take_profit", "premium"] = "take_profit"
    take_frac: float = 0.0  # Nate ~21:15 ET 10-01: cost + 1c (was 0.75)
    min_profit: float = 0.0  # Nate 10-02 ~01:30 ET: break-even allowed, never below cost
    at_fair_min_profit: float = 0.0  # (was 0.01)
    # Take-profit resting offers sit at max(floor, best foreign ask - 1 tick).
    undercut_ask: bool = True
    min_locked_edge: float = 0.03  # fair_side - avg_cost needed to recycle
    premium: float = 0.0  # offer at fair + premium (side-relative), rounded UP
    recycle_fraction: float = 1.0  # share of the net position offered
    min_shares: int = 1
    min_confidence: float = 0.7
    fv_max_age_s: float = 60.0
    order_ttl_s: float = 300.0
    # The ExposureBook keeps counting an order 3 s past its expiration: re-place after that.
    expiry_grace_s: float = 3.5
    reprice_move: float = 0.01
    max_order_cost: float = 2_000.0  # overwritten from RiskLimits by the app
    batch_size: int = 50
    key: KeyName = KeyName.SNIPER
    writes_per_min: int = 6  # shared key: sniper (<= 24/min window) + recycler
    min_write_spacing_s: float = 10.0
    # Only with ``key_tokens`` wired: the key's write bucket holds a burst of 5 (app
    # make_limiter); write only if >= 3 are left so the sniper keeps >= 2 for bursts.
    min_key_tokens_left: float = 3.0
    rate_limit_backoff_s: float = 60.0
    reject_cooldown_s: float = 300.0  # risk-limit / SIG rejection
    transient_cooldown_s: float = 30.0  # FV moved / false-RR / rate limit
    tick_s: float = 0.5
    full_check_s: float = 5.0
    # Never offer below SIG's own valuation (REST position currentPrice) of our side.
    use_sig_valuation_floor: bool = True
    # Pause new offers on an exchange this long after any of its sells fills.
    fill_pause_s: float = 60.0
    # Cover mode (lead, 2026-10-02 ~05:00 ET; research S5 in
    # reports/oracle-strategy-research-2026-10-02.md): positions bought by the bucket
    # strategy are offered at the higher of fair / SIG mid while cash is plentiful, and
    # ``cover_past_ref_pts`` below the lower of the two when free cash is under
    # ``cover_cash_comfort_frac`` x account value. Never below cost.
    # ROLLBACK: cover_mode_enabled=False (or --no-recycler-cover) restores the previous
    # behaviour for every position; live cover offers then expire within order_ttl_s.
    cover_mode_enabled: bool = True
    cover_cash_comfort_frac: float = 0.50
    cover_past_ref_pts: float = 0.02
    # A mixed position is a "bucket position" when >= this share of its cost is bucket.
    cover_min_bucket_share: float = 0.50
    # SIG's mid is used as a reference only when the (own-offer-free) spread of our side
    # is at most this wide; a wider / one-sided book falls back to our fair alone.
    cover_max_mid_spread: float = 0.10
    # A fill keeps its exchange "woken" (top-up offers allowed beside a live cover) this
    # long at most.
    cover_wake_max_s: float = 600.0
    # Sell-back limit "in between the market price and fair value" (Nate 10-02): None =
    # the two cash-regime rules above. 0.0 = at the market reference (SIG's mid of our
    # side, else our fair), 1.0 = at our fair, 0.5 = halfway. Used in BOTH cash regimes;
    # never below cost. ROLLBACK: null (live).
    cover_fair_blend: float | None = None
    # Per-exchange override of ``cover_fair_blend`` (Nate 10-02 18:55: hold Montana 963
    # for fair while every other catch flips quickly). exchange_id -> blend in [0, 1].
    # ROLLBACK: {} (live).
    cover_fair_blend_by_exchange: dict[str, float] = Field(default_factory=dict)
    # After a sell with an order id ends by expiry / our cancel, wait for a REST
    # positions snapshot newer than that before selling there again, at most this long
    # (the app sets 2 x the reconcile interval). 0 = guard off.
    reconfirm_max_wait_s: float = 600.0
    # Use the fast position poll (when wired) to re-confirm after an order ended and as
    # the SIG-confirmed holding when it is newer than the adopted snapshot. ROLLBACK:
    # False (only adopted reconciliation snapshots count, as before).
    use_position_poll: bool = True
    # Clock-skew margin of ``confirmed_holding``: the snapshot time is OUR clock, the
    # sales are stamped with SIG's ``executed_at``. A sale stamped up to this many
    # seconds BEFORE the snapshot may still be missing from it, so it is subtracted too
    # (conservative: an oversell must never come from skew; 10-03 review). ROLLBACK: 0.
    sale_skew_s: float = 5.0

    @field_validator("cover_past_ref_pts")
    @classmethod
    def _past_ref_not_negative(cls, v: float) -> float:
        if not math.isfinite(v) or v < 0:
            raise ValueError(
                "cover_past_ref_pts must be >= 0 (points BELOW the reference; a negative "
                "value was silently priced as 0). To offer above the market use "
                "cover_fair_blend (0 = market, 1 = our fair)")
        return v

    @field_validator("cover_fair_blend")
    @classmethod
    def _blend_in_range(cls, v: float | None) -> float | None:
        if v is not None and not (math.isfinite(v) and 0.0 <= v <= 1.0):
            raise ValueError("cover_fair_blend must be between 0 (at the market) and 1 "
                             "(at our fair value), or null (off)")
        return v

    @field_validator("cover_fair_blend_by_exchange")
    @classmethod
    def _blend_map_in_range(cls, v: dict[str, float]) -> dict[str, float]:
        for ex, b in v.items():
            if not (math.isfinite(b) and 0.0 <= b <= 1.0):
                raise ValueError(f"cover_fair_blend_by_exchange[{ex}] must be between 0 "
                                 "(at the market) and 1 (at our fair value)")
        return {str(k): float(b) for k, b in v.items()}

    @field_validator("reconfirm_max_wait_s")
    @classmethod
    def _reconfirm_wait_ok(cls, v: float) -> float:
        if not math.isfinite(v) or v < 0:
            raise ValueError("reconfirm_max_wait_s must be >= 0 (0 = guard off)")
        return v


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------


class HoldingsBook(Protocol):
    """What the recycler needs from ``risk.exposure.ExposureBook``."""

    @property
    def positions(self) -> Mapping[str, Any]: ...

    def expected_positions(self) -> dict[str, float]: ...

    def is_risk_reducing(self, intent: OrderIntent) -> bool: ...

    def entry_by_order_id(self, order_id: str) -> Any: ...


class PositionPollView(Protocol):
    """What the recycler needs from ``ops.position_poll.PositionPoller``."""

    def holding(self, exchange_id: str) -> tuple[datetime, float] | None: ...

    def request_poll(self) -> None: ...


BestBid = Callable[[str, Side], float | None]
"""(exchange id, side) -> best bid for that side, side-relative, or None."""


class BookSource(Protocol):
    def get(self, exchange_id: str) -> OrderBook | None: ...


Levels = list[tuple[float, float]]


def side_levels(book: OrderBook | None, side: Side) -> tuple[Levels, Levels]:
    """(bids, asks) of ``side`` in side-relative prices, best first. A NO bid is a YES
    ask at 1 - price (and vice versa)."""
    if book is None:
        return [], []
    yb = [(float(lv.price), float(lv.quantity)) for lv in book.bids]
    ya = [(float(lv.price), float(lv.quantity)) for lv in book.asks]
    if side is Side.YES:
        return yb, ya
    return ([(round(1.0 - p, 3), q) for p, q in ya],
            [(round(1.0 - p, 3), q) for p, q in yb])


def take_profit_ok(price: float, fair_side: float, avg_cost: float, take_frac: float,
                   min_profit: float, at_fair_min_profit: float = 0.01) -> bool:
    """The take-profit rule for one side-relative sale price.

    Qualifies iff price >= cost AND fair >= cost AND (price >= max(fair, cost +
    at_fair_min_profit) OR (price - cost >= take_frac x (fair - cost) AND price >= cost +
    min_profit))."""
    vals = (price, fair_side, avg_cost, take_frac, min_profit, at_fair_min_profit)
    if not all(math.isfinite(v) for v in vals):
        return False
    if fair_side < avg_cost - EPS or price < avg_cost - EPS:
        return False
    if price >= max(fair_side, avg_cost + at_fair_min_profit) - EPS:
        return True
    gain = price - avg_cost
    return (gain >= take_frac * (fair_side - avg_cost) - EPS
            and gain >= min_profit - EPS)


def take_profit_floor(fair_side: float, avg_cost: float, take_frac: float,
                      min_profit: float, at_fair_min_profit: float = 0.01) -> float | None:
    """Lowest side-relative tick price ``take_profit_ok`` accepts. None if fair < cost
    (expected loss: never sell) or the grid cannot hold the floor (> 0.995)."""
    if not (math.isfinite(fair_side) and math.isfinite(avg_cost)):
        return None
    if fair_side < avg_cost - EPS:
        return None
    rule = avg_cost + max(take_frac * (fair_side - avg_cost), min_profit)
    at_fair = max(fair_side, avg_cost + at_fair_min_profit)
    target = max(min(rule, at_fair), avg_cost)
    price = round_to_tick(target, "up")
    if price < target - EPS:
        return None  # clamped at 0.995: cannot sell at/above the floor
    return round(price, 3)


def recycle_price(fair_side: float, premium: float, *, valuation_side: float | None = None,
                  best_bid_side: float | None = None) -> float | None:
    """Side-relative offer price = max(``fair_side + premium``, SIG valuation of our side,
    best bid + 1 tick), each rounded UP to the tick. None if the grid cannot hold it
    at/above fair and at/above the valuation (> 0.995)."""
    price = round_to_tick(fair_side + premium, "up")
    if price < fair_side - EPS:
        return None
    if valuation_side is not None and math.isfinite(valuation_side):
        v = round_to_tick(min(max(valuation_side, 0.0), 1.0), "up")
        if v < valuation_side - EPS:
            return None  # SIG values our side above 0.995: nothing sells at/above it
        price = max(price, v)
    if best_bid_side is not None and math.isfinite(best_bid_side) and best_bid_side > 0:
        b = round_to_tick(min(best_bid_side + TICK, 0.995), "up")
        price = max(price, b)
    return round(price, 3)


def cover_price(fair_side: float, mid_side: float | None, avg_cost: float, *,
                cash_scarce: bool, past_ref: float,
                blend: float | None = None) -> float | None:
    """Side-relative cover offer for a bucket position (prices of the side we SELL).

    Cash plentiful: max(fair, mid) (the least aggressive of the two). Cash scarce:
    min(fair, mid) - ``past_ref`` (the reference, then ``past_ref`` cheaper for the
    buyer). ``mid_side`` None -> fair alone. Always >= cost: the result is
    max(cost rounded UP to the tick, target rounded UP to the tick). None when fair <
    cost (expected loss: never sell) or the grid cannot hold cost (> 0.995).

    ``blend`` set (both cash regimes): reference = ``mid_side`` (None -> fair); target =
    reference + blend x (fair - reference) when fair is above the reference (we would
    sell above the market), else the reference. Same rounding and cost floor."""
    vals = [fair_side, avg_cost, past_ref] + ([mid_side] if mid_side is not None else [])
    if blend is not None:
        vals.append(blend)
    if not all(math.isfinite(v) for v in vals):
        return None
    if fair_side < avg_cost - EPS:
        return None
    # SIG reports the cost basis rounded to cents, so cost / qty can sit a hair above
    # the tick we paid (10-02 17:07 UTC: 45,758.84 / 54,801 = 0.83500009 for a 0.835
    # catch). Compare against the same 6-dp cost the floor is built from, or that hair
    # reads as "no tick at/above cost" and the position is never offered.
    cost = round(avg_cost, COST_DP)
    floor = round_to_tick(cost, "up")
    if floor < cost - EPS:
        return None  # cost above 0.995: no tick at/above cost
    m = fair_side if mid_side is None else mid_side
    if blend is not None:
        b = min(max(blend, 0.0), 1.0)
        target = m + b * (fair_side - m) if fair_side > m else m
    elif cash_scarce:
        target = min(fair_side, m) - max(past_ref, 0.0)
    else:
        target = max(fair_side, m)
    price = round_to_tick(round(min(max(target, 0.0), 1.0), 6), "up")
    return round(max(floor, price), 3)


@dataclass(frozen=True)
class Leg:
    """One planned recycle (possibly split into several child orders)."""

    exchange_id: str
    market_id: str
    title: str
    side: Side  # the side we HOLD and sell
    price: float  # side-relative sale price
    qty: int
    fair: float  # YES terms
    avg_cost: float  # side-relative average cost of the holding
    held: float  # |net position| when planned
    # "take" (sells into qualifying bids) / "rest" (resting offer) / "cover" (cover mode)
    kind: str = "rest"
    floor: float | None = None  # take-profit floor (side-relative) when planned
    mark_side: float | None = None  # SIG's mark of our side (REST currentPrice)
    mid_side: float | None = None  # cover: SIG mid of our side used as reference
    cash_scarce: bool = False  # cover: priced in the cash-scarce regime

    @property
    def fair_side(self) -> float:
        return self.fair if self.side is Side.YES else 1.0 - self.fair

    @property
    def locked(self) -> float:
        return self.price - self.avg_cost

    @property
    def return_per_dollar(self) -> float:
        """What a dollar of this holding still earns if held to settlement at fair."""
        return (self.fair_side - self.price) / self.price if self.price > 0 else 0.0

    @property
    def mark_above_fair(self) -> bool:
        return self.mark_side is not None and self.mark_side > self.fair_side + EPS


@dataclass(frozen=True)
class Skip:
    exchange_id: str
    reason: str


@dataclass
class RecycleOrder:
    intent: OrderIntent
    leg: Leg
    placed_at: datetime
    record: OrderRecord | None = None
    filled_qty: float = 0.0
    proceeds: float = 0.0  # side-relative sale proceeds received
    # Fill quantity per source ("rest" / "realtime" / "mock"): the same execution can
    # arrive from both feeds with different dedupe keys, so alerts count max(), not sum.
    fill_src: dict[str, float] = field(default_factory=dict)
    closed: bool = False
    cancel_requested: bool = False
    cancel_reason: str = ""
    cancel_sent: bool = False
    sold_logged: float = 0.0  # traded quantity already entered into the sales log
    # When the order ended (our cancel / a closing status), if before its expiration.
    ended_at: datetime | None = None
    # SIG's own order update reported it closed (with its traded quantity).
    sig_closed: bool = False
    # The position has been re-confirmed since it ended (or it needs no confirmation).
    reconfirmed: bool = False

    @property
    def exchange_id(self) -> str:
        return self.intent.exchange_id

    @property
    def expiration(self) -> datetime:
        assert self.intent.expiration is not None
        return self.intent.expiration

    def traded(self) -> float:
        rec_traded = self.record.quantity_traded if self.record is not None else 0.0
        return max(self.filled_qty, rec_traded)

    def remaining(self) -> float:
        return max(0.0, self.intent.quantity - self.traded())

    @property
    def end_time(self) -> datetime:
        """When it stopped being able to trade: our cancel / close, else expiration."""
        return self.expiration if self.ended_at is None else min(self.ended_at,
                                                                 self.expiration)

    def live(self, now: datetime, grace: timedelta) -> bool:
        if self.closed or self.remaining() <= EPS:
            return False
        return now < self.expiration + grace


_CLOSED_STATUSES = frozenset({OrderStatus.FILLED, OrderStatus.PARTIAL, OrderStatus.CANCELLED,
                              OrderStatus.EXPIRED, OrderStatus.REJECTED})
_UNRESOLVED_STATUSES = frozenset({OrderStatus.PENDING, OrderStatus.SENT,
                                  OrderStatus.UNKNOWN})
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
# Pause (resume on release) on these whatever else the decision carries; only the hard
# reasons stop the recycler (10-03 review; same rule as the bucket bot).
PAUSE_REJECTIONS = frozenset({RejectReason.KILL_SWITCH, RejectReason.LOSS_STOP_PAUSED})
HARD_HALT_REJECTIONS = HALT_REJECTIONS - PAUSE_REJECTIONS
KILL_CANCEL = "kill switch"


class Pacer:
    """<= ``per_min`` writes in any 60 s and >= ``spacing_s`` between writes."""

    def __init__(self, per_min: int, spacing_s: float) -> None:
        self.window = KeyWriteWindow(per_min)
        self.spacing = timedelta(seconds=spacing_s)
        self.last: datetime | None = None

    def ready(self, now: datetime) -> bool:
        if self.last is not None and now - self.last < self.spacing:
            return False
        return self.window.available(now) >= 1

    def record(self, now: datetime) -> None:
        self.window.record(now)
        self.last = now

    def block(self, now: datetime, seconds: float) -> None:
        self.window.block_for(now, seconds)

    def used(self, now: datetime) -> int:
        return self.window.used(now)


# --------------------------------------------------------------------------------------
# The bot
# --------------------------------------------------------------------------------------


class Recycler:
    """Run with ``await Recycler(...).run()``.

    Dependencies:
      gateway      OrderGateway bound to ``config.key``: the only way to trade.
      fair_values / mappings   providers (FV engine, mapping table)
      holdings     the ExposureBook (net positions, avg cost, risk-reducing verdicts)
      bus          consumes FairValue/Fill/OrderRecord/OrderUpdate/Kill/Pause events,
                   publishes AlertEvents
      key_tokens   optional callable -> write tokens currently left on the key's real
                   token bucket (shared with the sniper)
    """

    def __init__(
        self,
        *,
        gateway: OrderGateway,
        fair_values: FairValueProvider,
        mappings: MappingProvider,
        holdings: HoldingsBook,
        clock: Clock | None = None,
        config: RecyclerConfig | None = None,
        bus: EventBus | None = None,
        key_tokens: Callable[[], float] | None = None,
        best_bid: BestBid | None = None,
        books: BookSource | None = None,
        position_poll: PositionPollView | None = None,
    ) -> None:
        self.cfg = config or RecyclerConfig()
        bound = getattr(gateway, "bot", None)
        if isinstance(bound, KeyName) and bound is not self.cfg.key:
            raise ValueError(f"recycler gateway is bound to {bound.value}, "
                             f"config key is {self.cfg.key.value}")
        self.gateway = gateway
        self.fair_values = fair_values
        self.mappings = mappings
        self.holdings = holdings
        self.clock: Clock = clock or SystemClock()
        self._bus = bus
        self._key_tokens = key_tokens
        self._best_bid = best_bid
        self._books = books
        self._poll = position_poll
        self.poll_reconfirms = 0
        # Sales log (exchange, stamp, qty) from fills / order updates / acks, deduped per
        # order: the oversell guard's own view of what we sold (independent of the
        # ExposureBook's fill accounting).
        self.sales: list[tuple[str, datetime, float]] = []
        self._sub: Subscription | None = (
            bus.subscribe(FairValueEvent, FillEvent, OrderRecordEvent, OrderUpdateEvent,
                          KillEvent, PauseEvent, name="recycler")
            if bus is not None else None
        )
        self._grace = timedelta(seconds=self.cfg.expiry_grace_s)
        self.pacer = Pacer(self.cfg.writes_per_min, self.cfg.min_write_spacing_s)
        self._pending_cfg: RecyclerConfig | None = None
        self._in_step = False

        self.orders: list[RecycleOrder] = []
        self._by_key: dict[str, RecycleOrder] = {}
        self._by_order_id: dict[str, RecycleOrder] = {}
        self._pending_fills: list[Fill] = []
        self._seen_fills: set[str] = set()
        self.cooldown: dict[str, tuple[datetime, str]] = {}
        self._dirty: set[str] = set()
        self._last_full_check: datetime | None = None
        self.stopped = False
        self.stop_reason = ""
        self.key_paused = False
        # Kill switch active: paused (not stopped, 10-02: every kill used to need
        # `sigcup enable` + a 9-min restart); resumes on KillEvent(active=False) or when
        # ``kill_active`` (optional poll, wired by the app) says so.
        self.kill_paused = False
        self.kill_pause_reason = ""
        self.kill_active: Callable[[], bool] | None = None
        # "kill" or "pause" (loss stop / risk-crash pause, RiskState.paused, polled by
        # ``pause_active`` when wired); see the bucket bot.
        self.pause_cause = ""
        self.pause_active: Callable[[], bool] | None = None
        self.closed_by_cancel_all = 0
        self.rejections: Counter[str] = Counter()
        self._alerted: set[str] = set()
        self.alerts: list[AlertEvent] = []
        self.batches_sent = 0
        self.cancels_sent = 0
        self.cancel_all_calls = 0  # must stay 0 (never used)
        self.recycled_qty = 0.0
        self.recycled_profit = 0.0
        self.last_skips: list[Skip] = []
        self._skip_logged: dict[str, str] = {}
        self._unresolved_logged: set[str] = set()
        self._deferred_logged: set[str] = set()
        # Cover mode: exchange -> time of the last fill there that was not one of our
        # own sells (a possible bucket catch), and counters for the lead.
        self._cover_wake: dict[str, datetime] = {}
        self.cover_orders = 0
        self.cover_orders_scarce = 0
        self.cover_offered_qty = 0.0
        self.cover_filled_qty = 0.0
        self.cover_cash_returned = 0.0
        self.cover_profit = 0.0
        self.cover_haircut = 0.0  # sum of (our fair - sale price) x qty, side-relative

    # ---------------------------------------------------------------- state

    def live_orders(self, now: datetime | None = None) -> list[RecycleOrder]:
        now = now or self.clock.now()
        return [o for o in self.orders if o.live(now, self._grace)]

    def live_on(self, exchange_id: str, now: datetime) -> list[RecycleOrder]:
        return [o for o in self.live_orders(now) if o.exchange_id == exchange_id]

    def exchange_due(self, exchange_id: str, now: datetime) -> bool:
        if self.live_on(exchange_id, now) and not self._cover_woken(exchange_id, now):
            return False
        cd = self.cooldown.get(exchange_id)
        return cd is None or now >= cd[0]

    def fv_problem(self, exchange_id: str, fv: FairValue | None, now: datetime) -> str | None:
        if not self.mappings.is_verified(exchange_id):
            return "mapping_not_verified"
        if fv is None:
            return "fv_missing"
        if not (math.isfinite(fv.p) and 0.0 <= fv.p <= 1.0 and math.isfinite(fv.confidence)):
            return "fv_invalid"
        if fv.confidence < self.cfg.min_confidence - EPS:
            return "low_confidence"
        if fv.age_s(now) > self.cfg.fv_max_age_s:
            return "fv_stale"
        return None

    def _holding(self, exchange_id: str) -> tuple[Side, float, float] | None:
        """(held side, |net qty| incl. reported-but-unapplied trades, avg side cost)."""
        st = self.holdings.positions.get(exchange_id)
        if st is None:
            return None
        qty, cost = float(st.qty), float(st.cost)
        if abs(qty) <= EPS:
            return None
        side = Side.YES if qty > 0 else Side.NO
        avg = cost / abs(qty)
        eff = self.holdings.expected_positions().get(exchange_id, 0.0)
        if (eff > EPS) != (side is Side.YES) or abs(eff) <= EPS:
            return None  # pending trades flipped / flattened it
        return side, min(abs(qty), abs(eff)), avg

    @property
    def take_mode(self) -> bool:
        return self.cfg.mode == "take_profit"

    def _tp_ok(self, price: float, fair_side: float, avg_cost: float) -> bool:
        c = self.cfg
        return take_profit_ok(price, fair_side, avg_cost, c.take_frac, c.min_profit,
                              c.at_fair_min_profit)

    def _reason(self, leg: Leg) -> str:
        if leg.kind == "cover":
            mid = "n/a" if leg.mid_side is None else f"{leg.mid_side:.3f}"
            return (f"recycler cover ({'cash scarce' if leg.cash_scarce else 'cash ok'}): "
                    f"sell {leg.side.value} at {leg.price:.3f}, cost {leg.avg_cost:.3f}, "
                    f"fair {leg.fair_side:.3f}, sig mid {mid}")
        if self.take_mode:
            fl = leg.floor if leg.floor is not None else leg.price
            return (f"recycler take-profit ({leg.kind}): sell {leg.side.value} at "
                    f"{leg.price:.3f}, cost {leg.avg_cost:.3f}, fair {leg.fair_side:.3f}, "
                    f"floor {fl:.3f}")
        return (f"recycler: sell {leg.side.value} at {leg.price:.3f} >= fair "
                f"{leg.fair_side:.3f}, cost {leg.avg_cost:.3f}")

    def _intent(self, leg: Leg, qty: int, now: datetime) -> OrderIntent:
        return OrderIntent(
            bot=self.cfg.key, strategy=STRATEGY, speed=Speed.FAST,
            exchange_id=leg.exchange_id, market_id=leg.market_id, side=leg.side,
            action=Action.SELL, quantity=qty, price=leg.price,
            expiration=now + timedelta(seconds=self.cfg.order_ttl_s),
            fair_value=leg.fair, min_edge=0.0, risk_reducing=True,
            reason=self._reason(leg),
            created_at=now,
        )

    def closable(self, leg: Leg, want: int, now: datetime) -> int:
        """Largest q <= want such that ``sell q`` nets entirely against holdings in the
        risk layer's own accounting (open closing orders already claim their share)."""
        if want < 1:
            return 0

        def ok(q: int) -> bool:
            return q < 1 or self.holdings.is_risk_reducing(self._intent(leg, q, now))

        if ok(want):
            return want
        lo, hi = 0, want  # ok(lo) True, ok(hi) False
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if ok(mid):
                lo = mid
            else:
                hi = mid
        return lo

    # ---------------------------------------------------------------- floors / caps

    def valuation_side(self, exchange_id: str, side: Side) -> float | None:
        """SIG's valuation FLOOR of our side. Premium mode only: SIG's valuation is a slow
        VWAP that sits near 0.99 on decided contracts and would block every take-profit
        sale, including sales at/above our own fair (cost is the floor there)."""
        if not self.cfg.use_sig_valuation_floor or self.take_mode:
            return None
        return self.sig_mark_side(exchange_id, side)

    def sig_mark_side(self, exchange_id: str, side: Side) -> float | None:
        """SIG's own mark of our side (REST position currentPrice, YES terms)."""
        st = self.holdings.positions.get(exchange_id)
        mark = getattr(st, "rest_mark", None) if st is not None else None
        if mark is None:
            return None
        try:
            m = float(mark)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(m) and 0.0 <= m <= 1.0):
            return None
        return m if side is Side.YES else 1.0 - m

    def _bid_side(self, exchange_id: str, side: Side) -> float | None:
        if self._best_bid is None:
            return None
        try:
            return self._best_bid(exchange_id, side)
        except Exception:  # a broken book source must not stop pricing at fair
            return None

    def offer_price(self, exchange_id: str, side: Side, fair_side: float) -> float | None:
        return recycle_price(fair_side, self.cfg.premium,
                             valuation_side=self.valuation_side(exchange_id, side),
                             best_bid_side=self._bid_side(exchange_id, side))

    def sold_since(self, exchange_id: str, as_of: datetime | None,
                   skew_s: float = 0.0) -> float:
        """Our sales there stamped after ``as_of - skew_s`` (all of them if None)."""
        cut = None if as_of is None else as_of - timedelta(seconds=max(0.0, skew_s))
        return sum(q for ex, ts, q in self.sales
                   if ex == exchange_id and (cut is None or ts > cut))

    def open_sells(self, exchange_id: str, now: datetime) -> float:
        """Remaining size of all our live recycler sells on the exchange (max of our
        own tracking and the ExposureBook's view)."""
        return sum(max(o.remaining(), self._book_remaining(o, now))
                   for o in self.live_on(exchange_id, now))

    def _poll_holding(self, exchange_id: str) -> tuple[datetime, float] | None:
        if self._poll is None or not self.cfg.use_position_poll:
            return None
        try:
            return self._poll.holding(exchange_id)
        except Exception:  # a broken poll view must not stop the guard
            log.exception("recycler.poll_view_failed")
            return None

    def confirmed_holding(self, exchange_id: str, side: Side, held: float) -> float:
        """SIG-confirmed holding: quantity in the NEWER of the last adopted REST
        snapshot and the last fast position poll, minus every sale of ours stamped
        after that snapshot (or within ``sale_skew_s`` before it: the snapshot time is
        our clock, the sale stamps SIG's); capped by the book's holding ``held``. A position not in
        any adopted snapshot yet (fills only) keeps the book's view, as before."""
        st = self.holdings.positions.get(exchange_id)
        rest_qty = getattr(st, "rest_qty", None) if st is not None else None
        if rest_qty is None:
            return held  # not in any REST snapshot yet (fills only): the book's view
        rq = float(rest_qty)
        as_of = getattr(self.holdings, "positions_as_of", None)
        poll = self._poll_holding(exchange_id)
        if poll is not None and (as_of is None or poll[0] > as_of):
            as_of, rq = poll  # newer SIG snapshot: includes later buys AND sells
        if (rq > EPS) != (side is Side.YES) or abs(rq) <= EPS:
            return 0.0
        sold = self.sold_since(exchange_id, as_of, self.cfg.sale_skew_s)
        return max(0.0, min(held, abs(rq) - sold))

    def _poll_confirms(self, exchange_id: str, end: datetime) -> bool:
        """A fast-poll snapshot taken after ``end`` (+ grace) shows exactly the
        position the ExposureBook expects there (any late fill of the ended order would
        show as a difference)."""
        poll = self._poll_holding(exchange_id)
        if poll is None or poll[0] <= end + self._grace:
            return False
        try:
            expected = float(self.holdings.expected_positions().get(exchange_id, 0.0))
        except Exception:
            return False
        return abs(poll[1] - expected) <= 1e-6

    def _poke_poll(self, exchange_id: str, end: datetime, now: datetime) -> None:
        """The order has ended: ask for an early poll if none was taken after it."""
        if self._poll is None or not self.cfg.use_position_poll:
            return
        if now <= end + self._grace:
            return  # a read now could not prove anything yet
        poll = self._poll_holding(exchange_id)
        if poll is not None and poll[0] > end + self._grace:
            return  # one exists (it disagreed: reconciliation was triggered by it)
        try:
            self._poll.request_poll()
        except Exception:
            log.exception("recycler.poll_request_failed")

    # ---------------------------------------------------------------- cover mode

    def bucket_share(self, exchange_id: str) -> float:
        """Share of the held position's cost that came from bucket fills (0 if the
        holdings book cannot tell)."""
        fn = getattr(self.holdings, "bucket_cost_share", None)
        if fn is None:
            return 0.0
        try:
            v = float(fn(exchange_id))
        except Exception:  # unknown origin = not a bucket position
            return 0.0
        return v if math.isfinite(v) else 0.0

    def is_cover(self, exchange_id: str) -> bool:
        cfg = self.cfg
        return (cfg.cover_mode_enabled
                and self.bucket_share(exchange_id) >= cfg.cover_min_bucket_share - EPS)

    def _cover_woken(self, exchange_id: str, now: datetime) -> bool:
        ts = self._cover_wake.get(exchange_id)
        if ts is None:
            return False
        if now - ts > timedelta(seconds=self.cfg.cover_wake_max_s):
            del self._cover_wake[exchange_id]
            return False
        return self.is_cover(exchange_id)

    def cash_scarce(self, now: datetime) -> bool:
        """True iff free cash < ``cover_cash_comfort_frac`` x account value. Cash or
        account value unknown / stale -> False (give no edge away on a guess)."""
        cash_fn = getattr(self.holdings, "cash_estimate", None)
        value_fn = getattr(self.holdings, "bankroll", None)
        if cash_fn is None or value_fn is None:
            return False
        try:
            cash, value = cash_fn(now), value_fn(now)
        except Exception:
            return False
        if cash is None or value is None:
            return False
        cash, value = float(cash), float(value)
        if not (math.isfinite(cash) and math.isfinite(value)) or value <= EPS:
            return False
        return cash < self.cfg.cover_cash_comfort_frac * value - EPS

    def sig_mid_side(self, exchange_id: str, side: Side, now: datetime) -> float | None:
        """SIG's mid of our side without our own recent recycler offers. None when the
        book is missing, one-sided, crossed, or wider than ``cover_max_mid_spread``."""
        bids, asks = side_levels(self._book(exchange_id), side)
        # Our offers of the last order_ttl_s + 60 s (a book snapshot may still show one
        # that just expired): at most their full size sits at their price.
        horizon = timedelta(seconds=self.cfg.order_ttl_s + 60.0)
        own: dict[float, float] = {}
        for o in self.orders:
            if o.exchange_id == exchange_id and now - o.placed_at <= horizon:
                k = round(o.intent.price, 3)
                own[k] = own.get(k, 0.0) + float(o.intent.quantity)
        asks = [(p, q) for p, q in asks if q - own.get(round(p, 3), 0.0) > EPS]
        if not bids or not asks:
            return None
        bid, ask = bids[0][0], asks[0][0]
        spread = ask - bid
        if spread < -EPS or spread > self.cfg.cover_max_mid_spread + EPS:
            return None
        return (bid + ask) / 2.0

    def _cover_target(self, ex: str, side: Side, fair_side: float, avg: float,
                      now: datetime) -> float | None:
        """Where a cover offer should sit now; None without a usable SIG mid (then the
        live offer is left alone rather than chased to fair)."""
        mid = self.sig_mid_side(ex, side, now)
        if mid is None:
            return None
        cfg = self.cfg
        return cover_price(fair_side, mid, avg, cash_scarce=self.cash_scarce(now),
                           past_ref=cfg.cover_past_ref_pts,
                           blend=cfg.cover_fair_blend_by_exchange.get(ex, cfg.cover_fair_blend))

    def _cover_legs(self, ex: str, market_id: str, title: str, side: Side, held: float,
                    avg: float, fair: float, now: datetime) -> list[Leg] | Skip:
        cfg = self.cfg
        fair_side = fair if side is Side.YES else 1.0 - fair
        if fair_side < avg - EPS:
            return Skip(ex, "fair_below_cost")  # expected loss: never sell
        if self._books is not None and self._book(ex) is None:
            # No book yet (just after a restart): wait for it instead of offering at
            # fair (10-05: 1077 and Montana sat at 0.995 for hours).
            return Skip(ex, "no_book")
        mid = self.sig_mid_side(ex, side, now)
        scarce = self.cash_scarce(now)
        price = cover_price(fair_side, mid, avg, cash_scarce=scarce,
                            past_ref=cfg.cover_past_ref_pts,
                            blend=cfg.cover_fair_blend_by_exchange.get(ex, cfg.cover_fair_blend))
        if price is None:
            return Skip(ex, "no_tick_at_or_above_floor")
        if price < round(avg, COST_DP) - EPS:  # belt and braces: never below cost
            return Skip(ex, "below_cost")
        mark = self.sig_mark_side(ex, side)
        avail = self.confirmed_holding(ex, side, held) - self.open_sells(ex, now)
        want = math.floor(max(avail, 0.0) * cfg.recycle_fraction + EPS)
        floor = round(round_to_tick(round(avg, COST_DP), "up"), 3)
        probe = Leg(ex, market_id, title, side, price, 0, fair, avg, held, "cover", floor,
                    mark, mid, scarce)
        qty = self.closable(probe, want, now)
        if qty < max(1, cfg.min_shares):
            return Skip(ex, "nothing_closable" if want >= 1 else "size_zero")
        return [Leg(ex, market_id, title, side, price, qty, fair, avg, held, "cover", floor,
                    mark, mid, scarce)]

    def unresolved_sell(self, exchange_id: str) -> str | None:
        """Idempotency key of one of OUR earlier orders on the exchange whose outcome is
        still unknown, else None: SIG never gave it an order id (PENDING/SENT/UNKNOWN in
        the ExposureBook), or the book dropped it without one in its unacked keep window.
        Its expiration proves nothing: it may have FILLED before expiring with the fill
        not yet in our holdings, and a second sell of the same shares would be unbacked
        (SIG turns it into an opening buy of the other side). Incident 2026-10-02 06:59,
        exchange 1021. Resolved when reconciliation binds it to an order id (resting or
        filled) or the keep window ends."""
        entries: list[Any] = []
        open_entries = getattr(self.holdings, "open_entries", None)
        if open_entries is not None:
            entries.extend(e for e in open_entries() if e.status in _UNRESOLVED_STATUSES)
        recent_unacked = getattr(self.holdings, "recent_unacked", None)
        if recent_unacked is not None:
            entries.extend(recent_unacked(exchange_id))
        for e in entries:
            if (e.exchange_id == exchange_id and e.order_id is None and not e.paper
                    and e.strategy == STRATEGY):
                return str(e.key)
        return None

    def position_as_of(self, exchange_id: str) -> datetime | None:
        """Time of the REST positions snapshot the book's position there dates from."""
        fn = getattr(self.holdings, "position_as_of", None)
        if fn is not None:
            v = fn(exchange_id)
            return v if isinstance(v, datetime) else None
        v = getattr(self.holdings, "positions_as_of", None)
        return v if isinstance(v, datetime) else None

    def awaiting_reconfirm(self, exchange_id: str, now: datetime) -> RecycleOrder | None:
        """One of OUR earlier sells there that had an order id, ended by expiry or by
        our own cancel with shares not accounted for, and whose final traded quantity
        SIG has not confirmed yet, else None. It may have FILLED just before it ended
        with the fill still on its way (late feed): re-posting the same shares would
        oversell (incident 2026-10-02, 507 shares). Confirmed by: a REST positions
        snapshot for that exchange taken after the order ended (+ grace), or SIG's own
        order update reporting it closed. Gives up after ``reconfirm_max_wait_s``."""
        max_wait = self.cfg.reconfirm_max_wait_s
        if max_wait <= 0:
            return None
        as_of = self.position_as_of(exchange_id)
        for o in self.orders:
            if o.reconfirmed or o.exchange_id != exchange_id or o.live(now, self._grace):
                continue
            rec = o.record
            if (rec is None or not rec.order_id or rec.status is OrderStatus.REJECTED
                    or o.sig_closed or o.remaining() <= EPS):
                # No order id: ``unresolved_sell`` owns that case. Fully traded or
                # closed by SIG's own update: the traded quantity is known.
                o.reconfirmed = True
                continue
            end = o.end_time
            if as_of is not None and as_of > end + self._grace:
                o.reconfirmed = True
                continue
            if self._poll_confirms(exchange_id, end):
                o.reconfirmed = True
                self.poll_reconfirms += 1
                log.info("recycler.reconfirmed_by_poll", exchange_id=exchange_id,
                         order_id=rec.order_id,
                         gap_s=round((now - end).total_seconds(), 1))
                continue
            waited = (now - end).total_seconds()
            if waited >= max_wait:
                o.reconfirmed = True
                log.warning("recycler.reconfirm_wait_capped", exchange_id=exchange_id,
                            order_id=rec.order_id, waited_s=round(waited, 1),
                            positions_as_of=None if as_of is None else as_of.isoformat())
                continue
            self._poke_poll(exchange_id, end, now)
            return o
        return None

    def leg_for(self, exchange_id: str, now: datetime) -> list[Leg] | Skip:
        row = self.mappings.get(exchange_id)
        if row is None:
            return Skip(exchange_id, "no_mapping")
        fv = self.fair_values.get(exchange_id)
        problem = self.fv_problem(exchange_id, fv, now)
        if problem is not None or fv is None:
            return Skip(exchange_id, problem or "fv_missing")
        h = self._holding(exchange_id)
        if h is None:
            return Skip(exchange_id, "no_position")
        side, held, avg = h
        has_parked = getattr(self.holdings, "has_parked", None)
        if has_parked is not None and has_parked(exchange_id):
            return Skip(exchange_id, "fills_unsettled")
        if exchange_id in getattr(self.holdings, "drift_deferred", ()):
            # Reconciliation could not confirm our position here (SIG's fills read
            # failed; one of our sells may have filled): do not offer on top of it.
            if exchange_id not in self._deferred_logged:
                self._deferred_logged.add(exchange_id)
                log.info("recycler.skip_drift_deferred", exchange_id=exchange_id,
                         side=side.value)
            return Skip(exchange_id, "drift_deferred")
        self._deferred_logged.discard(exchange_id)
        prior = self.unresolved_sell(exchange_id)
        if prior is not None:
            if prior not in self._unresolved_logged:
                self._unresolved_logged.add(prior)
                log.info("recycler.skip_prior_sell_unresolved", exchange_id=exchange_id,
                         side=side.value, key=prior)
            return Skip(exchange_id, "prior_sell_unresolved")
        if self.awaiting_reconfirm(exchange_id, now) is not None:
            # Logged once per exchange by ``plan`` (``recycler.skip``).
            return Skip(exchange_id, "awaiting_position_reconfirm")
        fair_side = fv.p if side is Side.YES else 1.0 - fv.p
        if self.is_cover(exchange_id):
            return self._cover_legs(exchange_id, row.sig_market_id, row.title, side, held,
                                    avg, fv.p, now)
        if self.take_mode:
            return self._take_profit_legs(exchange_id, row.sig_market_id, row.title, side,
                                          held, avg, fv.p, now)
        if fair_side - avg < self.cfg.min_locked_edge - EPS:
            return Skip(exchange_id, "edge_below_min")
        price = self.offer_price(exchange_id, side, fair_side)
        if price is None:
            return Skip(exchange_id, "no_tick_at_or_above_floor")
        val = self.valuation_side(exchange_id, side)
        if val is not None and val - fair_side > 0.05:
            log.info("recycler.valuation_above_fair", exchange_id=exchange_id,
                     side=side.value, fair=round(fair_side, 4), sig_valuation=round(val, 4),
                     price=price)
        avail = self.confirmed_holding(exchange_id, side, held) \
            - self.open_sells(exchange_id, now)
        want = math.floor(max(avail, 0.0) * self.cfg.recycle_fraction + EPS)
        leg = Leg(exchange_id, row.sig_market_id, row.title, side, price, 0, fv.p, avg, held)
        qty = self.closable(leg, want, now)
        if qty < max(1, self.cfg.min_shares):
            return Skip(exchange_id, "nothing_closable" if want >= 1 else "size_zero")
        if price < avg - EPS:  # hard floor: never sell below cost (any mode)
            return Skip(exchange_id, "below_cost")
        return [Leg(exchange_id, row.sig_market_id, row.title, side, price, qty, fv.p, avg,
                    held)]

    def _own_recent_prices(self, exchange_id: str, now: datetime) -> list[float]:
        horizon = timedelta(seconds=self.cfg.order_ttl_s + 60.0)
        return [o.intent.price for o in self.orders
                if o.exchange_id == exchange_id and now - o.placed_at <= horizon]

    def _book(self, exchange_id: str) -> OrderBook | None:
        if self._books is None:
            return None
        try:
            return self._books.get(exchange_id)
        except Exception:  # a broken book source must not stop resting at the floor
            return None

    def _take_profit_legs(self, ex: str, market_id: str, title: str, side: Side,
                          held: float, avg: float, fair: float,
                          now: datetime) -> list[Leg] | Skip:
        cfg = self.cfg
        fair_side = fair if side is Side.YES else 1.0 - fair
        if fair_side < avg - EPS:
            return Skip(ex, "fair_below_cost")  # expected loss: never sell
        floor = take_profit_floor(fair_side, avg, cfg.take_frac, cfg.min_profit,
                                  cfg.at_fair_min_profit)
        if floor is None:
            return Skip(ex, "no_tick_at_or_above_floor")
        mark = self.sig_mark_side(ex, side)
        avail = self.confirmed_holding(ex, side, held) - self.open_sells(ex, now)
        want = math.floor(max(avail, 0.0) * cfg.recycle_fraction + EPS)
        probe = Leg(ex, market_id, title, side, floor, 0, fair, avg, held, "rest", floor,
                    mark)
        total = self.closable(probe, want, now)
        if total < max(1, cfg.min_shares):
            return Skip(ex, "nothing_closable" if want >= 1 else "size_zero")
        bids, asks = side_levels(self._book(ex), side)
        legs: list[Leg] = []
        # 1) Take every bid of our side at/above the floor (best first).
        take_qty, take_px = 0, None
        for px, q in bids:
            if take_qty >= total or not self._tp_ok(px, fair_side, avg):
                break
            take_qty = min(total, take_qty + math.floor(q + EPS))
            take_px = px  # lowest level we need: every print is >= this >= floor
        if take_px is not None and take_qty >= max(1, cfg.min_shares):
            legs.append(Leg(ex, market_id, title, side, round(take_px, 3), take_qty, fair,
                            avg, held, "take", floor, mark))
        else:
            take_qty = 0
        # 2) Rest the remainder at the top of the book, never below the floor.
        rest_qty = total - take_qty
        if rest_qty >= max(1, cfg.min_shares):
            rest = floor
            if cfg.undercut_ask and asks:
                a = asks[0][0]
                own = any(abs(a - p) < 1e-6 for p in self._own_recent_prices(ex, now))
                cand = round_to_tick(min(a if own else a - TICK, 0.995), "up")
                if cand > rest:
                    rest = cand  # never undercut our own last offer
            legs.append(Leg(ex, market_id, title, side, round(rest, 3), rest_qty, fair, avg,
                            held, "rest", floor, mark))
        if not all(g.price >= avg - EPS and self._tp_ok(g.price, fair_side, avg)
                   for g in legs):  # belt and braces: never below cost / the floor
            return Skip(ex, "below_floor")
        return legs

    def universe(self) -> list[str]:
        return sorted(ex for ex, st in self.holdings.positions.items() if abs(st.qty) > EPS)

    def plan(self, now: datetime | None = None) -> list[Leg]:
        now = now or self.clock.now()
        legs: list[Leg] = []
        skips: list[Skip] = []
        for ex in self.universe():
            if not self.exchange_due(ex, now):
                continue
            r = self.leg_for(ex, now)
            if isinstance(r, Skip):
                skips.append(r)
            else:
                legs.extend(r)
        self.last_skips = skips
        # One line per exchange each time its skip reason changes: a held position
        # that is not offered must never be silent (10-02 17:07 UTC, exchange 991).
        seen = {k.exchange_id: k.reason for k in skips}
        for ex, reason in seen.items():
            if self._skip_logged.get(ex) != reason:
                log.info("recycler.skip", exchange_id=ex, reason=reason)
        self._skip_logged = seen
        if self.take_mode:
            # 0) cover offers for bucket catches (cover mode only),
            # 1) SIG's mark of our side above our fair (its bids are often >= fair),
            # 2) lowest return per dollar of capital (small edges free cash first),
            # takes before rests on the same exchange.
            legs.sort(key=lambda g: (g.kind != "cover", not g.mark_above_fair,
                                     g.return_per_dollar, g.exchange_id, g.kind != "take"))
        else:
            # Most locked SUSQies first.
            legs.sort(key=lambda g: (g.kind != "cover", -(g.locked * g.qty), g.exchange_id))
        return legs

    # ---------------------------------------------------------------- events

    def handle_event(self, event: Event) -> None:
        if isinstance(event, FairValueEvent):
            self._dirty.add(event.fair_value.exchange_id)
        elif isinstance(event, KillEvent):
            if event.active:
                self._kill_pause(f"kill switch engaged ({event.reason})",
                                 cancelled_all=event.cancel_all_confirmed)
            else:
                self._kill_resume(f"kill switch released ({event.reason})")
        elif isinstance(event, PauseEvent):
            scope = event.scope.lower()
            if scope == "all":
                if event.active:  # loss stop / risk-crash pause: pause, resume on release
                    self._trading_pause(f"paused ({event.scope}: {event.reason})")
            elif scope == STRATEGY:
                if event.active:
                    self._stop(f"paused ({event.scope}: {event.reason})", AlertLevel.WARN)
            elif scope == self.cfg.key.value:
                self.key_paused = event.active
        elif isinstance(event, OrderRecordEvent):
            o = self._by_key.get(str(event.record.idempotency_key))
            if o is not None:
                self._set_record(o, event.record)
        elif isinstance(event, OrderUpdateEvent):
            o = self._by_order_id.get(event.order_id)
            if o is not None:
                o.filled_qty = max(o.filled_qty, float(event.quantity_traded))
                self._log_sale(o, event.at or self.clock.now())
                if not event.open:
                    o.closed = True
                    o.sig_closed = True  # SIG stated the final traded quantity
        elif isinstance(event, FillEvent):
            if self.cfg.cover_mode_enabled and self._match_fill(event.fill) is None:
                # Not one of our sells: maybe a bucket catch. Let its cover post on the
                # next tick (only used if the position is a bucket position).
                self._cover_wake[event.fill.exchange_id] = self.clock.now()
            self._on_fill(event.fill)

    def _log_sale(self, o: RecycleOrder, ts: datetime) -> None:
        """Enter newly traded quantity of ``o`` (any source) into the sales log and
        pause the exchange so the book and REST settle before the next offer."""
        traded = o.traded()
        if traded <= o.sold_logged + EPS:
            return
        cutoff = self.clock.now() - timedelta(hours=6)
        self.sales = [x for x in self.sales if x[1] > cutoff]
        self.sales.append((o.exchange_id, ts, traded - o.sold_logged))
        o.sold_logged = traded
        now = self.clock.now()
        until = now + timedelta(seconds=self.cfg.fill_pause_s)
        cd = self.cooldown.get(o.exchange_id)
        if cd is None or cd[0] < until:
            self.cooldown[o.exchange_id] = (until, "fill_settle")

    def _set_record(self, o: RecycleOrder, rec: OrderRecord) -> None:
        o.record = rec
        self._log_sale(o, self.clock.now())
        if rec.status in _CLOSED_STATUSES:
            o.closed = True
            if o.ended_at is None:
                o.ended_at = self.clock.now()
        if rec.action is Action.BUY and rec.status is not OrderStatus.REJECTED \
                and "converted" not in self._alerted:
            # SIG reported the canonical complement BUY: it did not see the sell as
            # backed by holdings. Our cap should make this impossible; surface it.
            self._alerted.add("converted")
            self._alert(AlertLevel.WARN, "Recycler sell reported as a BUY by SIG",
                        f"order {rec.order_id} on {o.leg.title}: SIG converted our closing "
                        "sell (holdings mismatch?). Check reconciliation.")
        if rec.order_id:
            self._by_order_id[rec.order_id] = o
            pending, self._pending_fills = self._pending_fills, []
            for f in pending:
                self._on_fill(f)

    def _match_fill(self, fill: Fill) -> RecycleOrder | None:
        if fill.order_id:
            return self._by_order_id.get(fill.order_id)
        # Realtime fills may lack an order id: a live order of ours at that YES price.
        now = self.clock.now()
        for o in self.orders:
            if (o.exchange_id == fill.exchange_id
                    and abs(o.intent.yes_price - fill.price) < 1e-6
                    and o.live(now, self._grace)):
                return o
        return None

    def _on_fill(self, fill: Fill) -> None:
        o = self._match_fill(fill)
        if o is None:
            if fill.order_id and len(self._pending_fills) < 10_000:
                self._pending_fills.append(fill)
            return
        key = fill.dedupe_key
        if key in self._seen_fills:
            return
        self._seen_fills.add(key)
        before = max(o.fill_src.values(), default=0.0)
        o.fill_src[fill.origin] = o.fill_src.get(fill.origin, 0.0) + float(fill.quantity)
        q = max(o.fill_src.values()) - before
        if q <= EPS:
            return  # the same execution already counted from the other feed
        # fill.price is YES-normalized: we sold YES at it, or NO at 1 - it.
        px = fill.price if o.leg.side is Side.YES else 1.0 - fill.price
        px = round(px, 4)
        o.filled_qty = max(o.filled_qty, max(o.fill_src.values()))
        self._log_sale(o, fill.executed_at)
        o.proceeds += q * px
        if o.remaining() <= EPS:
            o.closed = True
        locked = px - o.leg.avg_cost
        profit = q * locked
        self.recycled_qty += q
        self.recycled_profit += profit
        if o.leg.kind == "cover":
            self.cover_filled_qty += q
            self.cover_cash_returned += q * px
            self.cover_profit += profit
            self.cover_haircut += q * (o.leg.fair_side - px)
        log.info("recycler.fill", exchange_id=fill.exchange_id, side=o.leg.side.value,
                 qty=q, price=px, avg_cost=round(o.leg.avg_cost, 4),
                 locked=round(locked, 4), profit=round(profit, 2), order_id=fill.order_id)
        self._alert(
            AlertLevel.INFO,
            f"Recycled: {o.leg.title} sold {q:g} {o.leg.side.value.upper()} @ {px:.3f} "
            f"(cost {o.leg.avg_cost:.3f}, locked {locked * 100:.1f} pts, "
            f"{'+' if profit >= 0 else '-'}{abs(profit):,.2f})",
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
        log.info("recycler.alert", level=level.value, title=title, body=body)
        if self._bus is not None:
            self._bus.publish_nowait(ev)

    def _stop(self, reason: str, level: AlertLevel | None = None) -> None:
        if self.stopped:
            return
        self.stopped = True
        self.stop_reason = reason
        log.warning("recycler.stop", reason=reason)
        if level is not None:
            self._alert(level, "Recycler stopped", reason)

    def _kill_pause(self, reason: str, *, cancelled_all: bool = False) -> None:
        """Kill switch engaged: place nothing, keep running, resume on release
        (``_kill_resume``). ``cancelled_all`` (the kill switch's cancel-all confirmed):
        our live offers are closed LOCALLY, no cancel write each (10-03 review: cancel
        storm of NOT_FOUNDs); reconciliation re-adopts anything still open. Not
        confirmed (yet): per-order cancels are queued, as the old exit path's
        ``wind_down`` did."""
        if self.stopped:
            return
        if cancelled_all:
            self._close_by_cancel_all()
        if self.kill_paused and self.pause_cause == "kill":
            return
        self.kill_paused = True
        self.pause_cause = "kill"
        self.kill_pause_reason = reason
        if not cancelled_all:
            for o in self.live_orders():
                self._request_cancel(o, KILL_CANCEL)
        log.warning("recycler.kill_paused", reason=reason, cancelled_all=cancelled_all)
        self._alert(AlertLevel.WARN, "Recycler paused (kill switch)",
                    f"{reason}. No new offers; resumes on its own when the kill switch is "
                    "released (no restart needed).")

    def _trading_pause(self, reason: str) -> None:
        """Trading paused (loss stop / risk-crash pause): no NEW offers; live offers
        stay (they are risk-reducing sells the risk manager still allows, and the
        guards keep re-judging them). Resumes on release."""
        if self.stopped or self.kill_paused:
            return
        self.kill_paused = True
        self.pause_cause = "pause"
        self.kill_pause_reason = reason
        log.warning("recycler.trading_paused", reason=reason)
        self._alert(AlertLevel.WARN, "Recycler paused (trading paused)",
                    f"{reason}. No new offers; resumes on its own when trading is "
                    "re-enabled (no restart needed).")

    def _close_by_cancel_all(self) -> int:
        now = self.clock.now()
        n = 0
        for o in self.live_orders(now):
            o.closed = True
            o.ended_at = now
            o.cancel_requested = True
            o.cancel_reason = "cancel_all"
            n += 1
        if n:
            self.closed_by_cancel_all += n
            log.warning("recycler.closed_by_cancel_all", orders=n)
        return n

    def _kill_resume(self, reason: str) -> None:
        if not self.kill_paused:
            return
        self.kill_paused = False
        self.pause_cause = ""
        self.kill_pause_reason = ""
        dropped = 0
        for o in self.live_orders():  # unsent kill cancels: not drained after release
            if o.cancel_requested and not o.cancel_sent and o.cancel_reason == KILL_CANCEL:
                o.cancel_requested = False
                o.cancel_reason = ""
                dropped += 1
        self._last_full_check = None  # re-check every position at once
        log.warning("recycler.kill_resumed", reason=reason, dropped_cancels=dropped)
        self._alert(AlertLevel.INFO, "Recycler resumed", reason)

    def _check_kill_state(self) -> None:
        """Poll ``kill_active`` / ``pause_active`` (if wired): a backup for the
        KillEvents / PauseEvents on the bus."""
        fn = self.kill_active
        if fn is None:
            return
        try:
            active = bool(fn())
            paused = None if self.pause_active is None else bool(self.pause_active())
        except Exception:  # unknown: keep the current state
            log.exception("recycler.kill_poll_failed")
            return
        if active and self.pause_cause != "kill":
            self._kill_pause("kill switch engaged (state polled)")
        elif paused and not active and not self.kill_paused:
            self._trading_pause("trading paused (state polled)")
        elif self.kill_paused and not active and (
                paused is False or (paused is None and self.pause_cause == "kill")):
            self._kill_resume("kill switch released (state polled)")

    # ---------------------------------------------------------------- guards / cancels

    def _book_remaining(self, o: RecycleOrder, now: datetime) -> float:
        """Remaining size as the ExposureBook sees it (same source as the holdings)."""
        oid = o.record.order_id if o.record is not None else None
        if oid:
            e = self.holdings.entry_by_order_id(oid)
            if e is not None:
                return float(e.live_remaining(now))
        return o.remaining()

    def _cancel_reason(self, o: RecycleOrder, now: datetime) -> str | None:
        ex = o.exchange_id
        fv = self.fair_values.get(ex)
        problem = self.fv_problem(ex, fv, now)
        if problem is not None or fv is None:
            return problem or "fv_missing"
        fair_side = fv.p if o.leg.side is Side.YES else 1.0 - fv.p
        if o.leg.kind == "cover":
            if fair_side < o.leg.avg_cost - EPS:
                return "fair_below_cost"
            if abs(fv.p - o.leg.fair) >= self.cfg.reprice_move - EPS:
                return "fv_moved"
            # Cost as held NOW: a later, dearer catch raises the average cost above an
            # offer priced off the earlier one.
            h = self._holding(ex)
            cost_now = max(o.leg.avg_cost, h[2]) if h is not None else o.leg.avg_cost
            if o.intent.price < cost_now - 1e-6:
                return "below_cost"
            # Re-price on the TARGET too, not only on fair (10-05: a 4 h offer posted at
            # fair before the book loaded, or before a blend change, never moved).
            want = self._cover_target(ex, o.leg.side, fair_side, cost_now, now)
            if want is not None and abs(want - o.intent.price) >= self.cfg.reprice_move - EPS:
                return "target_moved"
            return None
        if self.take_mode:
            if fair_side < o.leg.avg_cost - EPS:
                return "fair_below_cost"
            if abs(fv.p - o.leg.fair) >= self.cfg.reprice_move - EPS:
                return "fv_moved"
            if not self._tp_ok(o.intent.price, fair_side, o.leg.avg_cost):
                return "below_floor"
            return None
        if fair_side - o.leg.avg_cost < self.cfg.min_locked_edge - EPS:
            return "edge_below_min"
        if abs(fv.p - o.leg.fair) >= self.cfg.reprice_move - EPS:
            return "fv_moved"
        val = self.valuation_side(ex, o.leg.side)
        if val is not None and round_to_tick(min(val, 1.0), "up") > o.intent.price + EPS:
            return "below_sig_valuation"  # SIG's valuation of our side rose above our offer
        return None

    def _scan_guards(self, now: datetime) -> None:
        full = (self._last_full_check is None
                or now - self._last_full_check >= timedelta(seconds=self.cfg.full_check_s))
        if full:
            self._last_full_check = now
        dirty, self._dirty = self._dirty, set()
        live = self.live_orders(now)
        by_ex: dict[str, list[RecycleOrder]] = {}
        for o in live:
            by_ex.setdefault(o.exchange_id, []).append(o)
        for ex, orders in by_ex.items():
            if not (full or ex in dirty):
                continue
            # Never oversell: holdings fell below what we offer, or flipped side.
            h = self._holding(ex)
            resting = sum(self._book_remaining(o, now) for o in orders)
            side_ok = h is not None and all(o.leg.side is h[0] for o in orders)
            if not side_ok or h is None or resting > h[1] + EPS:
                for o in orders:
                    self._request_cancel(o, "holdings_reduced")
                continue
            for o in orders:
                reason = self._cancel_reason(o, now)
                if reason is not None:
                    self._request_cancel(o, reason)

    @staticmethod
    def _request_cancel(o: RecycleOrder, reason: str) -> None:
        if not o.cancel_requested:
            o.cancel_requested = True
            o.cancel_reason = reason

    def cancel_queue(self, now: datetime) -> list[RecycleOrder]:
        """Most urgent first: oversell risk, then orders now below fair, then the rest."""
        q = [o for o in self.live_orders(now) if o.cancel_requested and not o.cancel_sent
             and o.record is not None and o.record.order_id]

        def prio(o: RecycleOrder) -> tuple[int, str]:
            if o.cancel_reason == "holdings_reduced":
                return (0, o.exchange_id)
            fv = self.fair_values.get(o.exchange_id)
            if fv is not None and math.isfinite(fv.p):
                fs = fv.p if o.leg.side is Side.YES else 1.0 - fv.p
                if o.leg.kind == "cover":
                    bad = fs < o.leg.avg_cost - EPS or o.intent.price < o.leg.avg_cost - EPS
                elif self.take_mode:
                    bad = not self._tp_ok(o.intent.price, fs, o.leg.avg_cost)
                else:
                    bad = fs > o.intent.price + EPS
                if bad:  # offer now below the floor (take-profit) / below fair (premium)
                    return (1, o.exchange_id)
            return (2, o.exchange_id)

        return sorted(q, key=prio)

    async def _cancel_one(self, o: RecycleOrder, now: datetime) -> None:
        assert o.record is not None and o.record.order_id is not None
        o.cancel_sent = True
        self.pacer.record(now)
        self.cancels_sent += 1
        reason = f"recycler: {o.cancel_reason or 'stop'}"
        try:
            ok = await self.gateway.cancel_order(o.record.order_id, reason=reason)
        except Exception as exc:  # never crash the loop on a cancel
            log.error("recycler.cancel_failed", order_id=o.record.order_id, error=repr(exc))
            ok = False
        log.info("recycler.cancel", order_id=o.record.order_id, exchange_id=o.exchange_id,
                 reason=reason, cancelled=ok)
        if ok:
            o.closed = True
            o.ended_at = self.clock.now()
        # Not cancelled: already filled/expired, or the cancel failed. Keep counting it
        # until expiration (+grace) so the exchange is not re-offered on top of it.

    # ---------------------------------------------------------------- placement

    def _cool(self, ex: str, now: datetime, seconds: float, why: str) -> None:
        self.cooldown[ex] = (now + timedelta(seconds=seconds), why)

    def _child_orders(self, leg: Leg, now: datetime) -> list[OrderIntent]:
        # The risk manager checks the canonical notional ((1 - sale price) x qty).
        per_share = round(1.0 - leg.price, 3)
        qtys = split_order_quantities(leg.qty, per_share, self.cfg.max_order_cost)
        return [self._intent(leg, q, now) for q in qtys]

    async def place_batch(self, legs: Sequence[Leg], now: datetime) -> None:
        pairs: list[tuple[Leg, OrderIntent]] = []
        for leg in legs:
            children = self._child_orders(leg, now)
            if len(pairs) + len(children) > self.cfg.batch_size:
                continue  # next pass
            pairs.extend((leg, i) for i in children)
            self._cover_wake.pop(leg.exchange_id, None)
        if not pairs:
            return
        self.pacer.record(now)
        self.batches_sent += 1
        intents = [i for _, i in pairs]
        try:
            results = await self.gateway.submit_batch(intents)
        except Exception as exc:
            log.exception("recycler.submit_failed")
            self._alert(AlertLevel.WARN, "Recycler batch outcome unknown",
                        f"{len(intents)} orders; counted as resting until they expire: "
                        f"{exc!r}")
            for leg, intent in pairs:
                self._track(RecycleOrder(intent=intent, leg=leg, placed_at=now))
            return
        for (leg, intent), (decision, record) in zip(pairs, results, strict=True):
            self._handle_result(leg, intent, decision, record, now)

    def _track(self, o: RecycleOrder) -> None:
        self.orders.append(o)
        if o.record is not None:
            self._by_key[str(o.record.idempotency_key)] = o
            self._set_record(o, o.record)

    def _handle_result(self, leg: Leg, intent: OrderIntent, decision: RiskDecision,
                       record: OrderRecord | None, now: datetime) -> None:
        cfg = self.cfg
        ex = leg.exchange_id
        if not decision.approved:
            reasons = set(decision.reasons)
            label = "risk:" + ",".join(sorted(r.value for r in reasons))
            self.rejections[label] += 1
            halts = reasons & HALT_REJECTIONS
            if halts & HARD_HALT_REJECTIONS:
                self._stop(f"risk manager halted trading ({decision.detail})", AlertLevel.WARN)
            elif RejectReason.KILL_SWITCH in halts:
                self._kill_pause(f"risk manager: kill switch active ({decision.detail})")
            elif halts:
                self._trading_pause(f"risk manager: trading paused ({decision.detail})")
            elif reasons & LIMIT_REJECTIONS:
                self._cool(ex, now, cfg.reject_cooldown_s, label)
            elif RejectReason.RATE_LIMIT in reasons:
                self.pacer.block(now, 5.0)
                self._cool(ex, now, 5.0, label)
            else:  # FV moved / false risk-reducing claim (holdings changed meanwhile)
                self._cool(ex, now, cfg.transient_cooldown_s, label)
            log.info("recycler.rejected", exchange_id=ex, side=leg.side.value,
                     price=leg.price, qty=intent.quantity, reasons=label,
                     detail=decision.detail)
            return
        o = RecycleOrder(intent=intent, leg=leg, placed_at=now, record=record)
        self._track(o)
        if record is None or record.status is not OrderStatus.REJECTED:
            if leg.kind == "cover":
                self.cover_orders += 1
                self.cover_orders_scarce += int(leg.cash_scarce)
                self.cover_offered_qty += float(intent.quantity)
                log.info("recycler.cover_placed", exchange_id=ex, side=leg.side.value,
                         price=leg.price, qty=intent.quantity, cash_scarce=leg.cash_scarce,
                         fair_side=round(leg.fair_side, 4), avg_cost=round(leg.avg_cost, 4),
                         sig_mid_side=None if leg.mid_side is None
                         else round(leg.mid_side, 4),
                         bucket_share=round(self.bucket_share(ex), 3))
            log.info("recycler.placed", exchange_id=ex, side=leg.side.value, price=leg.price,
                     qty=intent.quantity, fair=round(leg.fair, 4), kind=leg.kind,
                     avg_cost=round(leg.avg_cost, 4), mode=decision.mode.value)
            return
        code = f"sig:{record.http_status}:{record.error_code}"
        self.rejections[code] += 1
        if record.http_status == 429 or record.error_code in ("RATE_LIMITED",
                                                              "LOCAL_RATE_LIMITED"):
            self.pacer.block(now, cfg.rate_limit_backoff_s)
            self._cool(ex, now, cfg.transient_cooldown_s, code)
        else:
            self._cool(ex, now, cfg.reject_cooldown_s, code)
            if code not in self._alerted:
                self._alerted.add(code)
                self._alert(AlertLevel.WARN, "Recycler order rejected by SIG",
                            f"{code} {record.error_message or ''} on {leg.title}; that "
                            f"exchange pauses {cfg.reject_cooldown_s:.0f}s")

    def _key_has_room(self) -> bool:
        if self._key_tokens is None:
            return True
        try:
            return self._key_tokens() >= self.cfg.min_key_tokens_left
        except Exception:  # a broken probe must not stop closing orders
            return True

    # ---------------------------------------------------------------- loop

    @property
    def config(self) -> RecyclerConfig:
        """The config in force (or about to be, at the next tick)."""
        return self._pending_cfg or self.cfg

    def set_config(self, cfg: RecyclerConfig) -> None:
        """Swap the whole config on the running bot (POST /tune; Nate 10-02 ~10:45 ET).
        Applied between ticks: at once when no tick is in progress, else at the start
        of the next one. ``RECYCLER_RESTART_ONLY`` fields must be unchanged."""
        if self._in_step:
            self._pending_cfg = cfg
        else:
            self._apply_config(cfg)

    def _apply_config(self, cfg: RecyclerConfig) -> None:
        self._pending_cfg = None
        self.cfg = cfg
        self._grace = timedelta(seconds=cfg.expiry_grace_s)
        self.pacer.window.capacity = cfg.writes_per_min
        self.pacer.spacing = timedelta(seconds=cfg.min_write_spacing_s)
        self._last_full_check = None  # re-check every position with the new values
        log.warning("recycler.config_swapped")

    async def step(self) -> None:
        """One tick: events, guards, then at most one write (cancels first)."""
        if self._pending_cfg is not None:
            self._apply_config(self._pending_cfg)
        self._in_step = True
        try:
            await self._step()
        finally:
            self._in_step = False

    async def _step(self) -> None:
        self._drain()
        if self.stopped:
            return
        self._check_kill_state()
        now = self.clock.now()
        self._scan_guards(now)
        if not self.pacer.ready(now) or not self._key_has_room():
            return
        queue = self.cancel_queue(now)
        if queue:
            await self._cancel_one(queue[0], now)
            return
        if self.key_paused or self.kill_paused:
            return
        legs = self.plan(now)
        if legs:
            await self.place_batch(legs, now)

    async def run(self) -> dict[str, Any]:
        cfg = self.cfg
        rule = (f"take-profit: >= cost + max({cfg.take_frac:.2f} x (fair - cost), "
                f"{cfg.min_profit:.2f}) or >= fair, never below cost"
                if self.take_mode else
                f"premium: min locked edge {cfg.min_locked_edge:.2f}, premium "
                f"{cfg.premium:.3f}")
        self._alert(AlertLevel.INFO, "Recycler started",
                    f"{rule}, "
                    f"ttl {cfg.order_ttl_s:.0f}s, key {cfg.key.value}, "
                    f"<= {cfg.writes_per_min} writes/min")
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
        """Cancel every live recycler order (paced) until none is left."""
        tick = timedelta(seconds=self.cfg.tick_s)
        for o in self.live_orders():
            self._request_cancel(o, f"stop: {self.stop_reason or 'shutdown'}")
        while True:
            self._drain()
            now = self.clock.now()
            queue = self.cancel_queue(now)
            if not queue:
                break
            if self.pacer.ready(now):
                await self._cancel_one(queue[0], now)
            else:
                await self.clock.sleep_until(now + tick)
        log.info("recycler.wound_down", reason=self.stop_reason, cancels=self.cancels_sent)

    def summary(self) -> dict[str, Any]:
        now = self.clock.now()
        live = self.live_orders(now)
        return {
            "stopped": self.stopped,
            "stop_reason": self.stop_reason,
            "kill_paused": self.kill_paused,
            "pause_cause": self.pause_cause,
            "closed_by_cancel_all": self.closed_by_cancel_all,
            "orders_placed": len(self.orders),
            "live_orders": len(live),
            "offered_qty": round(sum(o.remaining() for o in live), 2),
            "recycled_qty": round(self.recycled_qty, 2),
            "recycled_profit": round(self.recycled_profit, 2),
            "batches": self.batches_sent,
            "cancels": self.cancels_sent,
            "rejections": dict(self.rejections),
            "skips": dict(Counter(s.reason for s in self.last_skips)),
            "poll_reconfirms": self.poll_reconfirms,
            "cover": {
                "enabled": self.cfg.cover_mode_enabled,
                "cash_scarce": self.cash_scarce(now) if self.cfg.cover_mode_enabled
                else None,
                "orders_placed": self.cover_orders,
                "orders_placed_cash_scarce": self.cover_orders_scarce,
                "offered_qty": round(self.cover_offered_qty, 2),
                "filled_qty": round(self.cover_filled_qty, 2),
                "cash_returned": round(self.cover_cash_returned, 2),
                "profit": round(self.cover_profit, 2),
                # What the sold shares were worth at our fair minus what we sold them for.
                "haircut_vs_fair": round(self.cover_haircut, 2),
            },
        }

    def status(self) -> str:
        s = self.summary()
        if self.stopped:
            return f"stopped ({self.stop_reason})"
        if self.kill_paused:
            what = "the kill switch" if self.pause_cause == "kill" else "a trading pause"
            return f"paused by {what} ({self.kill_pause_reason}); resumes on release"
        out = (f"running, {s['live_orders']} live offers ({s['offered_qty']:,.0f} sh), "
               f"recycled {s['recycled_qty']:,.0f} sh for +{s['recycled_profit']:,.2f}")
        c = s["cover"]
        if c["orders_placed"]:
            out += (f"; covers: {c['orders_placed']} placed, {c['filled_qty']:,.0f} sh "
                    f"filled, cash back {c['cash_returned']:,.2f}, haircut vs fair "
                    f"{c['haircut_vs_fair']:,.2f}"
                    f"{' (cash scarce)' if c['cash_scarce'] else ''}")
        return out
