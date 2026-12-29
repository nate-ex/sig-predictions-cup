"""Sweep buckets (Nate approved ~19:40 ET 2026-10-01): mimic the leaders, steal their flow.

The leaders' P&L comes from big resting "buckets" that catch SWEEPS: a player market-buys a
huge chunk through the book at prices 20-90 pts from fair, and whoever rests deep on the
other side collects the overpayment ("gift"). This bot (risk family ``"bucket"``, own key
EXTRA4, OFF unless ``--bots bucket``; paper unless ``bucket`` is in --live-strategies)
places such buckets where the expected value per hour is highest. Deterministic code
only: no LLM in this path; forecasts are DATA, never orders.

Pieces (pure logic first, so tests need no event loop):

- ``SweepModel``: sweep events per (exchange, catch side) from trade bursts (the
  flow-intel ``SweepDetector``: a burst <= 3 s that goes >= ``min_through`` past fair and
  moves price >= ``min_move``). Estimates frequency per hour (shrunk toward the global
  mean), an ET hour-of-day factor, a self-exciting "hot" boost for ``cluster_window_s``
  after a sweep on the same key (research 2026-10-01: 38% repeat within 15 min, 87% same
  side), and the joint (reach through fair, size in shares AND dollars) distribution.
  Seeded from Postgres trades on startup (the last ``seed_hours`` = 30 h, so yesterday's
  same hours count), updated live from realtime trades and, while SIG's feed is silent,
  from the trades the REST poller reads late (``on_polled_trades``: execution time
  decides the hot boost).
- Competition map: ``depth_ahead`` = competitor depth a sweep must eat before reaching a
  price on our side (shares and the sweeper's dollar cost); ``catcher_density``.
- ``BucketPlanner``: per side, candidate prices (a 5-pt grid from ``min_through`` down,
  one tick in front of every competitor bucket >= ``front_run_min_qty``, and the deepest
  price a forecast says the sweep reaches); EV/hour = rate x E[fill] x edge with
  E[fill] = E[ min(qty, what the sweep has left after eating the depth ahead) ] (dollar
  model: sweepers type round dollar amounts); best price per side, then a global
  allocation by EV/hour under the cash rules below. Hysteresis keeps resting buckets.
- Forecasts (``SweepForecast``): JSON lines in ``data/forecasts/sweeps.jsonl`` (gitignored)
  and ``POST /sweep_forecast`` on the control API. Strictly validated (unknown/unverified
  exchange, past windows, windows > 2 h, unknown fields: rejected). During a window
  (from ``forecast_lead_s`` before it) the side opposite the sweeper gets a bigger bucket
  (``forecast_cash_fraction``) at the price the forecast says the sweep reaches with thin
  competition ahead; outside windows placement reverts to base. Every forecast received
  and the action taken is logged and alerted (Telegram).
- ``SweepBuckets``: the bot. Every order goes through the risk-gated gateway (never SIG
  directly, never cancel-all). Refill right after a fill or sweep, reprice when FV moves
  >= 3 pts, cancel when FV is stale/low-confidence or the mapping is not verified.

Cash rules (docs/api-1.json, ``Order.quantity``: "Orders whose remainder was discarded
before they closed — legacy market orders, which never rest, and orders shrunk to fit a
decreased balance — therefore report the reduced size rather than the quantity originally
submitted."): SIG reserves no cash for resting orders and shrinks them to fit a decreased
balance. So each bucket costs up to ``cash_fraction_per_bucket`` x live cash (0.5;
``hot_cash_fraction`` right after a sweep, ``forecast_cash_fraction`` in a forecast
window), many at once; total resting notional <= ``max_total_resting_cash_multiple`` x
cash (whatever fills first uses the cash), each order <= the risk config's
``max_order_cost`` (a bucket is split into several orders). Cash unknown or below
``min_cash``: nothing new is placed. A spend brake stops new buckets once fills in the
last hour exceed ``max_spend_per_hour_frac`` of (cash + that spend): correlated sweeps on
one big move must not turn all our cash into one bet.

High-confidence forecast exemption (Nate 10-02 ~03:45 ET: "remove any cap when we have
high-confidence"; ``RiskLimits.high_conf_forecast_*`` is the switch and the threshold,
read live through ``high_conf_threshold``): while a forecast with confidence >= the
threshold (0.8) is active on a side, the bucket it backs may cost up to
``high_conf_cash_fraction`` x live cash (1.0), the fair-value confidence factor does not
shrink it, it is not trimmed to the per-race room, it is sent as one order (per-order
cost <= ``high_conf_max_order_cost``, default unlimited), it is funded first and outside
``max_buckets``, and the spend brake does not hold it back. Still bounded by: the
forecast's ``expected_size``, ``max_bucket_shares``, live cash, the capital-at-risk
budget, and >= ``min_through`` through fair. The risk manager re-checks the forecast
itself (``SweepBuckets.forecast_confidence``). Forecasts below the threshold, and every
bucket when the switch is off or unwired, behave exactly as before.

Near ladder (Nate 10-02 ~04:00 ET overnight authorization, TEST budget; research
reports/oracle-strategy-research-2026-10-02.md; switch ``near_ladder_enabled``): since
~20:00 ET almost no sweep reaches 20+ pts; 73% of the gift is paid 5-20 pts from fair,
where competing size is tiny. On verified exchanges with a fresh, confident fair value
<= ``near_fair_extreme`` or >= 1 - it (longshots: the best gift per taker dollar), the
bot ALSO rests a small ladder 6-18 pts through the REFERENCE = the worse (for us) of our
fair and SIG's mid (our own orders excluded; a one-sided or wide book has no mid ->
fair). Each level is >= ``near_min_through_fair`` through our own fair and earns >=
``near_min_gift_per_cash`` per unit of cash. Bounds (all in the bot, on top of the risk
manager): near-ladder fills <= ``near_max_filled_cost_per_hour`` and held near-ladder
cost <= ``near_max_open_position_cost`` (either hit: the ladder cancels its orders,
alerts and waits), total near resting cost <= ``near_max_resting_cost`` (what could fill
before the cancels land), <= ``near_max_exchanges`` exchanges, a per-exchange markout
stop (mean 5-min fair-value markout < 0 after ``near_markout_min_fills`` fills: that
exchange is off for the session) and a near-wide markout stop (the deep buckets' guard
thresholds). Near fills are tracked apart from the deep buckets (summary
``near_ladder``); the deep-bucket logic is not changed by it.

Forecast ladder (same authorization; switch ``forecast_ladder_enabled``): an active
forecast with a ``max_price`` gets a LADDER instead of one bucket: one tick in front of
every competitor level from the reference out to the forecast's reach, plus the edge
level one tick in front of the reach, <= ``forecast_ladder_size_mult`` x expected_size
in total, funded deepest-first under the forecast cash rule (high-confidence: the
exemption and the 100% cash rule cover the ladder as a whole), re-planned at most every
``forecast_ladder_replan_s``. A forecast without ``max_price``, or with the switch off,
is handled exactly as before (one bucket).
"""

from __future__ import annotations

import asyncio
import bisect
import json
import math
import os
import time
import uuid
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import structlog
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sigcup.bots.catcher import FvMarkouts, Lane, WritePacer, d_sign_for
from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import ET, Clock, SystemClock
from sigcup.core.config import PROJECT_ROOT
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
    Trade,
    TradeEvent,
    round_to_tick,
)
from sigcup.ops.flow_intel import (
    FlowIntelConfig,
    Print,
    SweepDetector,
    SweepRecord,
    pre_state_from,
    replay,
)

log = structlog.get_logger(__name__)

STRATEGY = "bucket"
EPS = 1e-9
DEFAULT_FORECAST_PATH = PROJECT_ROOT / "data" / "forecasts" / "sweeps.jsonl"

SideKey = tuple[str, Side]  # (exchange_id, side WE buy = the catch side)
SizeModel = Literal["shares", "dollars"]


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------


class SweepModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    # A burst is a sweep if it goes >= min_through past fair AND moves price >= min_move
    # (research definition: 10 pts past FV, burst moved >= 5 pts, prints <= 3 s apart).
    min_through: float = 0.10
    min_move: float = 0.05
    min_shares: float = 500.0
    burst_gap_s: float = 3.0
    # Events older than this are dropped. 30 h since 2026-10-02 (was 12.0): 85% of the
    # sweep money on 10-01 came 13:00-18:00 ET, and a 12 h window had dropped all of it
    # by the next noon (57 overnight sweeps left, hour factor 0.6, every bucket under
    # min_ev_per_hour: "0 buckets targeted" at 08:40 ET 10-02). 30 h keeps yesterday's
    # same hours in the per-key rates, the (reach, size) samples and the hour-of-day
    # factor. Keep BucketConfig.seed_hours equal to it. ROLLBACK: 12.0 (both).
    history_h: float = 30.0
    min_observed_h: float = 0.5
    # Rate per key = (n + rate_prior_h * global mean per key) / (hours + rate_prior_h).
    rate_prior_h: float = 2.0
    # Shape (reach, size) samples: the key's own sweeps (weight 1 each) + the latest
    # ``pool_size`` sweeps anywhere, sharing ``shape_prior_weight`` in total.
    pool_size: int = 60
    shape_prior_weight: float = 2.0
    hod_prior: float = 5.0  # pseudo-sweeps shrinking the hour-of-day factor to 1
    hod_min: float = 0.5
    hod_max: float = 2.0
    # Self-excitation: after a sweep on a key, add cluster_p / window to its rate.
    cluster_window_s: float = 900.0
    cluster_prior_p: float = 0.35  # research: 35% same exchange+side within 15 min
    cluster_prior_weight: float = 10.0
    max_events: int = 20_000

    def detector_config(self) -> FlowIntelConfig:
        return FlowIntelConfig(
            sweep_window_s=self.burst_gap_s, sweep_max_span_s=max(15.0, self.burst_gap_s),
            sweep_min_shares=self.min_shares, sweep_min_levels=2,
            sweep_far_distance=self.min_through, fill_grace_s=0.5,
            persist=False, alerts=False)


class BucketConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: KeyName = KeyName.EXTRA4
    # ---- placement
    # Deep buckets: min edge (pts through fair), sent as the intent's min_edge. The risk
    # family floor is 0.05 since 10-02 (app_wiring.WIRED_STRATEGIES; ladders below).
    min_through: float = 0.20
    grid_step: float = 0.05
    front_run_min_qty: float = 5_000.0  # competitor level size worth front-running
    size_model: SizeModel = "dollars"  # research: sweepers spend round dollar amounts
    beyond_reach_weight: float = 0.5  # credit for samples that stopped short of a level
    # Nate 10-02 ~10:45 ET: all caps and risk limits removed: every bucket may cost
    # up to 100% of live cash (SIG shrinks an order to the balance when it fills).
    # ROLLBACK: 0.5 / 0.8 / 0.8.
    cash_fraction_per_bucket: float = 1.0
    hot_cash_fraction: float = 1.0  # within cluster_window_s after a sweep on that key
    forecast_cash_fraction: float = 1.0
    # Nate 10-02 ~03:45 ET ("remove any cap when we have high-confidence"): a bucket
    # backed by an active forecast with confidence >= the risk config's threshold
    # (RiskLimits.high_conf_forecast_min_confidence, 0.8) may cost up to this share of
    # live cash, unscaled by the FV confidence factor, in orders of worst-case cost <=
    # high_conf_max_order_cost (inf = one order; SIG's only per-order limit is quantity
    # <= 2,147,483,647 shares, docs/api-1.json OrderInput.quantity, and
    # max_bucket_shares is far below it). ROLLBACK: RiskLimits.high_conf_forecast_exempt
    # = False.
    high_conf_cash_fraction: float = 1.0
    high_conf_max_order_cost: float = math.inf
    max_total_resting_cash_multiple: float = math.inf  # Nate 10-02: cap removed (was 3.0)
    # 150, was 40 (Nate 10-02 ~10:20 ET: "far buckets in every market"; resting orders
    # tie up no cash on SIG). ROLLBACK: 40.
    max_buckets: int = 150
    min_bucket_cost: float = 100.0
    # Nate 10-02 ~10:45 ET: all caps and risk limits removed (cash floor for new
    # buckets; 1 keeps the sizing maths away from zero cash). ROLLBACK: 250.0.
    min_cash: float = 1.0
    # 10, was 50 (lead 10-02 09:05 ET, under Nate's overnight test authorization): at 50
    # the deep bot funded 0-2 buckets going into the afternoon. Resting orders tie up no
    # cash on SIG; a fill is >= 20 pts through fair and bounded by the per-race cap.
    # ROLLBACK: 50.0.
    min_ev_per_hour: float = 1.0  # Nate 10-02 ~10:20 ET: blanket every market (was 10, 50)
    # Shadow price of cash: price levels and buckets are ranked by
    # EV/h - capital_charge x expected cash spent per hour (cash is what runs out first:
    # filled positions are held), which favours deep, cheap buckets.
    capital_charge: float = 0.25
    max_bucket_shares: float = 2_000_000.0
    min_confidence: float = 0.7
    fv_max_age_s: float = 60.0
    min_price: float = MIN_PRICE
    # ---- maintenance
    reprice_fv_move: float = 0.03
    reprice_gain: float = 0.25  # move a resting bucket only if EV/h improves by > 25%
    reprice_min_age_s: float = 20.0
    topup_frac: float = 0.2  # re-fill a bucket once it is down this share of its target
    refill_delay_s: float = 0.5
    replan_s: float = 30.0
    side_evals_per_tick: int = 60
    order_ttl_s: float = 4 * 3600.0
    expiry_grace_s: float = 3.5
    batch_size: int = 50
    writes_per_min: int = 20  # < the 24/min token bucket on the key
    min_write_spacing_s: float = 2.6
    rate_limit_backoff_s: float = 60.0
    reject_cooldown_s: float = 600.0
    transient_cooldown_s: float = 30.0
    # SIG answered 200 but the order came back cancelled with nothing traded (10-02
    # afternoon: 3,447 such answers, each re-sent ~3 s later for minutes). Treated as a
    # rejection: that side / near ladder / manual bucket pauses this long. Tunable.
    admission_cancel_cooldown_s: float = 600.0
    tick_s: float = 0.5
    # ---- guards
    # Nate 10-02 ~10:45 ET: all caps and risk limits removed (1.0 = the spend brake can
    # never switch on). ROLLBACK: 0.75.
    max_spend_per_hour_frac: float = 1.0
    markout_horizon_s: float = 300.0
    markout_give_up_s: float = 120.0
    markout_min_fills: int = 5
    markout_stop_below: float = -0.05
    # ---- model / seeding
    model: SweepModelConfig = Field(default_factory=SweepModelConfig)
    # 30 h since 2026-10-02 (was 12.0), = SweepModelConfig.history_h (see there).
    # Measured against the server DB 10-02 08:45 ET (cold cache, bot running): 92
    # non-empty 15-minute fair-value chunks, 342 s in total, median 1.5 s, 7 chunks over
    # the pool's 10 s timeout (11-19 s) -> seed_fv_chunk_floor_min. ROLLBACK: 12.0.
    seed_hours: float = 30.0
    # Fast restart (2026-10-03): the step loop starts AT ONCE and the history seed runs
    # in the background. Until the first seed attempt has finished the model-driven
    # deep buckets and forecast ladders stay off (an empty model would misprice them);
    # manual buckets and the near ladder are placed right away. ROLLBACK: False (the
    # loop waits for the seed, which took ~2-6 min on a busy server).
    seed_in_background: bool = True
    # Startup only: a manual bucket held because its fair value has not arrived yet is
    # normal for the first seconds after a start (external feeds still connecting), so
    # its "Manual bucket held" WARN waits this long after the start (logged meanwhile).
    manual_hold_alert_grace_s: float = 120.0
    # A failed seed (DB timeout at a busy startup: 07:30 and 10:14 UTC on 10-02 left the
    # model empty, so the deep buckets targeted nothing) is retried in the background.
    seed_retry_s: float = 60.0
    seed_retry_attempts: int = 10
    # Fair values are read in chunks this long. An hourly chunk took 1.5-7 s on a QUIET
    # server (measured 10-02) against the pool's 10 s command timeout; the trades query
    # for the whole window takes ~30 ms and is not the slow one.
    seed_fv_chunk_min: float = 15.0
    # 2026-10-02: a chunk that fails (the 10 s timeout) is retried AT ONCE at half the
    # length, down to this floor, before the attempt counts as failed (the rows the
    # failed read touched are cached by then, so the half normally returns fast). A 30 h
    # seed with ~7 slow chunks would otherwise burn 7 of the 10 background retries, 60 s
    # apart. ROLLBACK: 15.0 (= seed_fv_chunk_min: never split).
    seed_fv_chunk_floor_min: float = 3.0
    # A late seed skips a sweep the live detector already added for the same
    # (exchange, side) within this many seconds.
    seed_dup_tolerance_s: float = 5.0
    # ---- trades read late over REST (2026-10-02: SIG's live feed is silent; the REST
    # trade poller hands every trade it stores for the first time to
    # ``SweepBuckets.on_polled_trades``). They reach the same sweep detector as feed
    # trades, stamped with their EXECUTION time, so a sweep found minutes late is "hot"
    # only for what is left of cluster_window_s and one older than that only updates the
    # model. Older than polled_trade_max_age_s: ignored (the fair value used is the
    # CURRENT one; the next seed reads them from Postgres with the fair of the time).
    # ROLLBACK: polled_trades_enabled = False (the bot sees feed trades only).
    polled_trades_enabled: bool = True
    polled_trade_max_age_s: float = 7_200.0
    trade_dedupe_keep: int = 50_000  # (exchange, trade id) remembered: feed + REST copies
    # ---- forecasts
    forecast_path: Path | None = None
    forecast_poll_s: float = 1.0
    # Nate 10-02 overnight (research: SIG writes take 5-45 s, a forecast must be acted
    # on >= 2 min ahead). Was 60. ROLLBACK: 60.0.
    forecast_lead_s: float = 120.0
    forecast_max_window_s: float = 7_200.0
    forecast_max_ahead_s: float = 12 * 3600.0
    forecast_max_size: float = 10_000_000.0
    forecast_min_hours_left: float = 1 / 12
    # ---- forecast ladder (Nate 10-02 ~04:00 ET overnight authorization; research
    # reports/oracle-strategy-research-2026-10-02.md: with an imperfect forecast a
    # ladder keeps ~90% of the value, a single edge order 20-35%). An active forecast
    # WITH a max_price gets one level one tick in front of every competitor level from
    # the reference (worse of our fair and SIG's mid) out to its reach, plus the edge
    # level, <= forecast_ladder_size_mult x expected_size in total, funded deepest
    # first, re-planned at most every forecast_ladder_replan_s. Levels are >=
    # forecast_ladder_min_through past the reference AND our fair (was: min_through =
    # 20 pts through fair) and earn >= near_min_gift_per_cash. ROLLBACK:
    # forecast_ladder_enabled = False (one bucket in front of max_price, as before).
    forecast_ladder_enabled: bool = True
    forecast_ladder_size_mult: float = 1.5
    # 0.10, not the research's 0.05: a high-confidence forecast may use 100% of cash, and
    # Nate has not approved that size closer than this to fair (lead, 10-02 04:50 ET).
    forecast_ladder_min_through: float = 0.10
    forecast_ladder_replan_s: float = 30.0
    forecast_ladder_max_levels: int = 12  # the edge + the largest competitor levels
    forecast_ladder_min_level_cost: float = 25.0
    # ---- near ladder (Nate 10-02 ~04:00 ET overnight authorization: "test and deploy
    # strategies overnight as long as they are continuously monitored and stopped when
    # they fail"; a SMALL test). Longshot exchanges only (fair <= near_fair_extreme or
    # >= 1 - it); levels near_levels (points) through the REFERENCE = worse of our fair
    # and SIG's mid, each costing near_level_costs (SUSQies, nearest first). ROLLBACK:
    # near_ladder_enabled = False (exactly the old bot).
    near_ladder_enabled: bool = True
    near_fair_extreme: float = 0.10
    near_levels: tuple[float, ...] = (0.06, 0.08, 0.10, 0.125, 0.15, 0.18)
    near_level_costs: tuple[float, ...] = (500.0, 750.0, 1_000.0, 1_500.0, 2_000.0, 3_000.0)
    near_min_through_fair: float = 0.05  # never closer than this to OUR fair (risk floor)
    near_min_gift_per_cash: float = 0.10  # (fair - price) / price, side terms
    near_max_mid_spread: float = 0.25  # wider / one-sided book: no mid, reference = fair
    # TEST BUDGET (in the bot): cost of near-ladder fills in the last hour, and cost of
    # near-ladder fills still held. Either reached: cancel the ladder, alert, wait.
    # Nate 10-02 ~10:45 ET: all caps and risk limits removed. ROLLBACK: 25_000.0 and 50_000.0
    # (Nate 10-02 ~10:20 ET; before that 10k / 25k).
    near_max_filled_cost_per_hour: float = 10_000_000.0
    near_max_open_position_cost: float = 10_000_000.0
    # Hard cap on what rests at once (the overshoot bound: resting orders can still
    # fill while the budget-stop cancels go out one write at a time).
    # 25k for the first live test (lead, 10-02): worst case ~25k held + 25k resting.
    # Nate 10-02 ~10:20 ET: "raise the near ladder cap so it covers the hot markets"
    # (was 25k, about 3 exchanges). The held and hourly budgets bound the cash.
    # Nate 10-02 ~10:45 ET: all caps and risk limits removed. ROLLBACK: 1_000_000.0.
    near_max_resting_cost: float = 10_000_000.0
    near_max_exchanges: int = 150  # Nate 10-02 ~10:20 ET: every longshot market (was 30)
    # Re-price a level only when the reference moved >= this AND the order is >= this
    # old (the account has 24 writes/min for ALL bots); cancel at once when the order is
    # < near_cancel_edge through our CURRENT fair.
    near_reprice_ref_move: float = 0.02
    near_reprice_min_age_s: float = 120.0
    near_cancel_edge: float = 0.03
    near_replan_s: float = 30.0
    near_refill_delay_s: float = 30.0  # after a fill on that side
    near_writes_per_min: int = 8  # near batches + re-price cancels (stops are not paced)
    near_markout_min_fills: int = 3  # per exchange: mean markout < 0 after this many
    near_markout_long_s: float = 1_800.0  # second horizon, reporting only
    near_thin_window: float = 0.20  # "thin near fair" = competitor depth within this
    # ---- manual deep buckets (Nate 10-02 ~10:45 ET: "quickly add deep buckets ... the
    # deepest buckets in the thinnest books"; POST /bucket/manual). A manual bucket is
    # held (not placed / cancelled, one WARN) while its price is less than this far
    # through OUR fair value on the side we buy.
    manual_min_through: float = 0.10
    manual_default_ttl_h: float = 12.0
    # Tests / paper only: use this cash instead of the live estimate.
    fixed_cash: float | None = None
    until: datetime | None = None

    @model_validator(mode="after")
    def _check(self) -> BucketConfig:
        for name in ("cash_fraction_per_bucket", "hot_cash_fraction", "forecast_cash_fraction",
                     "high_conf_cash_fraction", "beyond_reach_weight", "topup_frac",
                     "max_spend_per_hour_frac"):
            v = getattr(self, name)
            if not (math.isfinite(v) and 0.0 <= v <= 1.0):
                raise ValueError(f"{name} must be in [0, 1]: {v}")
        if not (0.0 < self.min_through < 1.0):
            raise ValueError(f"min_through must be in (0, 1): {self.min_through}")
        if not (0.0 < self.grid_step < 1.0):
            raise ValueError(f"grid_step must be in (0, 1): {self.grid_step}")
        if self.max_total_resting_cash_multiple < 0:
            raise ValueError("max_total_resting_cash_multiple must be >= 0")
        if math.isnan(self.high_conf_max_order_cost) or self.high_conf_max_order_cost <= 0:
            raise ValueError("high_conf_max_order_cost must be > 0")
        if len(self.near_levels) != len(self.near_level_costs):
            raise ValueError("near_levels and near_level_costs must have the same length")
        if any(not (0.0 < d < 1.0) for d in self.near_levels) or any(
                not (math.isfinite(c) and c > 0) for c in self.near_level_costs):
            raise ValueError("near_levels must be in (0, 1) and near_level_costs > 0")
        for name in ("near_min_through_fair", "forecast_ladder_min_through",
                     "manual_min_through"):
            v = getattr(self, name)
            if not (0.0 < v < 1.0):
                raise ValueError(f"{name} must be in (0, 1): {v}")
        for name in ("near_max_filled_cost_per_hour", "near_max_open_position_cost",
                     "near_max_resting_cost", "near_min_gift_per_cash"):
            v = getattr(self, name)
            if math.isnan(v) or v < 0:
                raise ValueError(f"{name} must be >= 0: {v}")
        if self.forecast_ladder_size_mult <= 0 or self.forecast_ladder_max_levels < 1:
            raise ValueError("forecast_ladder_size_mult > 0 and max_levels >= 1 required")
        return self


# BucketConfig fields a live ``SweepBuckets.set_config`` cannot change (POST /tune rejects
# them): read once at construction / at the start of ``run``.
BUCKET_RESTART_ONLY = frozenset({
    "key", "model", "forecast_path", "markout_horizon_s", "markout_give_up_s",
    "near_markout_long_s", "seed_hours", "seed_retry_s", "seed_retry_attempts",
    "seed_fv_chunk_min", "seed_fv_chunk_floor_min", "tick_s", "fixed_cash", "until",
    "seed_in_background",
})

SIG_MAX_ORDER_SHARES = 2_147_483_647  # docs/api-1.json OrderInput.quantity (int32)
MANUAL_FILE = "manual_buckets.json"  # beside the kill-switch state file (data/)


class ManualBucket(BaseModel):
    """One operator-placed deep bucket (POST /bucket/manual). ``price`` is the price of
    the side WE BUY (``catch_side``), exactly like ``BucketOrder.price`` /
    ``Candidate.price``: someone market-buys YES on a longshot (fair 0.01) up to 0.60 ->
    we buy NO at 0.40."""

    id: str
    exchange_id: str
    catch_side: Side
    price: float
    cost: float
    qty: int
    refill: bool = True
    note: str = ""
    created_at: datetime
    expires_at: datetime
    # Cumulative (persisted, so a restart keeps them).
    fills: int = 0
    filled_qty: float = 0.0
    filled_cost: float = 0.0
    gift: float = 0.0  # at fill, on OUR fair value
    done: bool = False  # refill=false and it has filled: never placed again


# --------------------------------------------------------------------------------------
# Sweep events and the model
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SweepEvent:
    """One sweep as seen from the side that catches it (the side opposite the sweeper)."""

    exchange_id: str
    catch_side: Side  # the side WE buy to catch it (sweeper buys catch_side.opposite)
    ts: datetime
    reach: float  # catch-side points past fair of the deepest print
    shares: float
    dollars: float  # what the sweeper paid
    fair: float  # YES terms
    gift: float
    levels: tuple[tuple[float, float], ...] = ()  # (catch-side price, qty), nearest fair first

    @property
    def key(self) -> SideKey:
        return (self.exchange_id, self.catch_side)

    @property
    def sweeper_side(self) -> Side:
        return self.catch_side.opposite


def event_from_record(r: SweepRecord, *, min_move: float = 0.0) -> SweepEvent | None:
    """A buy sweep (taker buys YES, walks the asks) is caught by NO bids; a sell sweep
    (taker buys NO, walks the bids down) by YES bids. None without a fair value."""
    fair = r.fair_value
    if fair is None or not math.isfinite(fair):
        return None
    if r.price_hi - r.price_lo < min_move - EPS:
        return None
    if r.direction == "buy":
        side = Side.NO
        reach = r.price_hi - fair
        levels = sorted(((round(1 - lv.price, 3), lv.qty) for lv in r.levels),
                        key=lambda x: -x[0])
    else:
        side = Side.YES
        reach = fair - r.price_lo
        levels = sorted(((round(lv.price, 3), lv.qty) for lv in r.levels), key=lambda x: -x[0])
    dollars = sum((1 - p) * q for p, q in levels)
    return SweepEvent(r.exchange_id, side, r.started_at, round(reach, 4), r.total_shares,
                      round(dollars, 2), fair, r.gift, tuple(levels))


@dataclass(frozen=True)
class Sample:
    reach: float
    shares: float
    dollars: float
    weight: float


class SweepModel:
    """Sweep frequency, hour-of-day profile, clustering and (reach, size) samples per
    (exchange, catch side)."""

    def __init__(self, config: SweepModelConfig | None = None) -> None:
        self.cfg = config or SweepModelConfig()
        self._by_key: dict[SideKey, list[SweepEvent]] = {}
        self._all: list[SweepEvent] = []
        self._seen: set[tuple[str, str, datetime]] = set()
        self.start: datetime | None = None
        self._cluster: tuple[int, int] | None = None  # (followed, eligible) cache
        self._hod_cache: tuple[datetime, float] | None = None

    # ---- data

    def observe_from(self, t: datetime) -> None:
        self.start = t if self.start is None else min(self.start, t)

    def add(self, ev: SweepEvent) -> bool:
        c = self.cfg
        if ev.reach < c.min_through - EPS or ev.shares < c.min_shares - EPS:
            return False
        k = (ev.exchange_id, ev.catch_side.value, ev.ts)
        if k in self._seen:
            return False
        self._seen.add(k)
        lst = self._by_key.setdefault(ev.key, [])
        bisect.insort(lst, ev, key=lambda e: e.ts)
        bisect.insort(self._all, ev, key=lambda e: e.ts)
        if len(self._all) > c.max_events:
            self._drop(self._all[0])
        self.observe_from(ev.ts)
        self._cluster = None
        self._hod_cache = None
        return True

    def near(self, key: SideKey, ts: datetime, tol_s: float) -> bool:
        """True if a sweep of ``key`` within ``tol_s`` of ``ts`` is already held."""
        lst = self._by_key.get(key)
        if not lst:
            return False
        tol = timedelta(seconds=tol_s)
        i = bisect.bisect_left(lst, ts - tol, key=lambda e: e.ts)
        return i < len(lst) and lst[i].ts <= ts + tol

    def _drop(self, ev: SweepEvent) -> None:
        self._all.remove(ev)
        lst = self._by_key.get(ev.key)
        if lst is not None and ev in lst:
            lst.remove(ev)
            if not lst:
                del self._by_key[ev.key]
        self._seen.discard((ev.exchange_id, ev.catch_side.value, ev.ts))

    def prune(self, now: datetime) -> int:
        cutoff = now - timedelta(hours=self.cfg.history_h)
        n = 0
        while self._all and self._all[0].ts < cutoff:
            self._drop(self._all[0])
            n += 1
        if n:
            self._cluster = None
            self._hod_cache = None
        return n

    def events(self, key: SideKey | None = None) -> list[SweepEvent]:
        return list(self._all if key is None else self._by_key.get(key, []))

    def keys(self) -> list[SideKey]:
        return list(self._by_key)

    def __len__(self) -> int:
        return len(self._all)

    # ---- rates

    def observed_hours(self, now: datetime) -> float:
        c = self.cfg
        if self.start is None:
            return c.min_observed_h
        lo = max(self.start, now - timedelta(hours=c.history_h))
        return max(c.min_observed_h, (now - lo).total_seconds() / 3600.0)

    def hod_factor(self, now: datetime) -> float:
        """ET hour-of-day rate factor, shrunk to 1 with ``hod_prior`` pseudo-sweeps."""
        if self._hod_cache is not None and abs(
                (self._hod_cache[0] - now).total_seconds()) < 30:
            return self._hod_cache[1]
        c = self.cfg
        val = 1.0
        if self._all and self.start is not None:
            total_h = self.observed_hours(now)
            r = len(self._all) / total_h
            hour = now.astimezone(ET).hour
            n_h = sum(1 for e in self._all if e.ts.astimezone(ET).hour == hour)
            lo = max(self.start, now - timedelta(hours=c.history_h))
            t_h = 0.0
            t = lo
            while t < now:
                nxt = t.astimezone(ET).replace(minute=0, second=0, microsecond=0) + timedelta(
                    hours=1)
                end = min(nxt, now)
                if t.astimezone(ET).hour == hour:
                    t_h += (end - t).total_seconds() / 3600.0
                t = end
            if r > 0:
                r_h = (n_h + c.hod_prior) / (t_h + c.hod_prior / r)
                val = min(c.hod_max, max(c.hod_min, r_h / r))
        self._hod_cache = (now, val)
        return val

    def cluster_p(self) -> float:
        """P(another sweep on the same key within ``cluster_window_s``), shrunk to the
        research prior."""
        c = self.cfg
        if self._cluster is None:
            win = timedelta(seconds=c.cluster_window_s)
            followed = eligible = 0
            last = self._all[-1].ts if self._all else None
            for lst in self._by_key.values():
                for i, e in enumerate(lst):
                    nxt = lst[i + 1] if i + 1 < len(lst) else None
                    if nxt is not None and nxt.ts - e.ts <= win:
                        followed += 1
                        eligible += 1
                    elif last is not None and last - e.ts >= win:
                        eligible += 1  # window fully observed, no follow-up
            self._cluster = (followed, eligible)
        f, n = self._cluster
        return (f + c.cluster_prior_weight * c.cluster_prior_p) / (n + c.cluster_prior_weight)

    def last_sweep(self, key: SideKey) -> SweepEvent | None:
        lst = self._by_key.get(key)
        return lst[-1] if lst else None

    def hot(self, key: SideKey, now: datetime) -> bool:
        ev = self.last_sweep(key)
        return ev is not None and timedelta(0) <= now - ev.ts <= timedelta(
            seconds=self.cfg.cluster_window_s)

    def rate(self, key: SideKey, now: datetime, n_keys: int) -> float:
        """Expected sweeps per hour on ``key`` now (base x hour factor + hot boost)."""
        c = self.cfg
        hours = self.observed_hours(now)
        n = len(self._by_key.get(key, ()))
        rbar = len(self._all) / hours / max(1, n_keys)
        base = (n + c.rate_prior_h * rbar) / (hours + c.rate_prior_h)
        r = base * self.hod_factor(now)
        if self.hot(key, now):
            r += self.cluster_p() / (c.cluster_window_s / 3600.0)
        return r

    def samples(self, key: SideKey) -> list[Sample]:
        c = self.cfg
        own = [Sample(e.reach, e.shares, e.dollars, 1.0) for e in self._by_key.get(key, ())]
        pool = [e for e in self._all[-(c.pool_size + len(own)):] if e.key != key][-c.pool_size:]
        if pool and c.shape_prior_weight > 0:
            w = c.shape_prior_weight / len(pool)
            own.extend(Sample(e.reach, e.shares, e.dollars, w) for e in pool)
        return own

    def key_stats(self, key: SideKey, now: datetime, n_keys: int = 1) -> dict[str, Any]:
        evs = self._by_key.get(key, [])
        reaches = sorted(e.reach for e in evs)
        sizes = sorted(e.shares for e in evs)
        dollars = sorted(e.dollars for e in evs)

        def med(v: list[float]) -> float | None:
            return v[len(v) // 2] if v else None

        return {"sweeps": len(evs), "rate_per_h": round(self.rate(key, now, n_keys), 3),
                "hot": self.hot(key, now), "median_reach": med(reaches),
                "median_shares": med(sizes), "median_dollars": med(dollars),
                "gift": round(sum(e.gift for e in evs), 0)}

    def summary(self, now: datetime, top: int = 10, n_keys: int = 1) -> dict[str, Any]:
        gift: dict[SideKey, float] = {}
        for e in self._all:
            gift[e.key] = gift.get(e.key, 0.0) + e.gift
        return {
            "sweeps": len(self._all), "keys": len(self._by_key),
            "observed_h": round(self.observed_hours(now), 2),
            "hod_factor": round(self.hod_factor(now), 3),
            "cluster_p": round(self.cluster_p(), 3),
            "top": [{"exchange_id": k[0], "catch_side": k[1].value,
                     **self.key_stats(k, now, n_keys)}
                    for k in sorted(gift, key=lambda k: -gift[k])[:top]],
        }


def events_from_prints(prints: Iterable[Print], fair_at: Callable[[str, datetime], float | None],
                       config: SweepModelConfig) -> list[SweepEvent]:
    """Offline: trades -> sweep events (no books: direction from fair value)."""
    res = replay(prints, [], config=config.detector_config(), fair_at=fair_at)
    out: list[SweepEvent] = []
    for r in res.sweeps:
        ev = event_from_record(r, min_move=config.min_move)
        if ev is not None and ev.reach >= config.min_through - EPS:
            out.append(ev)
    return out


def expected_fill(samples: Sequence[Sample], *, through: float, price: float,
                  ahead_shares: float, ahead_cost: float, qty: float,
                  size_model: SizeModel = "dollars",
                  beyond_reach_weight: float = 0.5) -> tuple[float, float, float]:
    """(P(fill), E[fill shares], max useful shares) for one bucket of ``qty`` at
    catch-side ``price`` (``through`` past fair) behind ``ahead_*`` of competitor depth.

    Per sample: shares the sweep still has when it reaches us = (dollars - cost of the
    depth ahead) / (1 - price) ("dollars") or shares - depth ahead ("shares"). Samples whose
    observed reach stopped short of ``through`` count with ``beyond_reach_weight``."""
    tw = sum(s.weight for s in samples)
    if tw <= 0 or qty <= 0:
        return 0.0, 0.0, 0.0
    pf = ef = 0.0
    useful = 0.0
    sweeper_px = 1.0 - price
    for s in samples:
        w = s.weight if s.reach >= through - EPS else s.weight * beyond_reach_weight
        if w <= 0:
            continue
        if size_model == "dollars":
            if sweeper_px <= EPS:
                continue
            avail = (s.dollars - ahead_cost) / sweeper_px
        else:
            avail = s.shares - ahead_shares
        if avail <= EPS:
            continue
        useful = max(useful, avail)
        f = min(qty, avail)
        pf += w
        ef += w * f
    return pf / tw, ef / tw, useful


# --------------------------------------------------------------------------------------
# Competition map
# --------------------------------------------------------------------------------------


def side_bids(book: OrderBook | None, side: Side) -> list[tuple[float, float]]:
    """Resting bids for ``side`` in side-relative prices, best (nearest fair) first. NO
    bids are YES asks."""
    if book is None:
        return []
    if side is Side.YES:
        return [(round(b.price, 3), float(b.quantity))
                for b in sorted(book.bids, key=lambda b: -b.price)]
    return [(round(1 - a.price, 3), float(a.quantity))
            for a in sorted(book.asks, key=lambda a: a.price)]


@dataclass(frozen=True)
class Ahead:
    shares: float = 0.0
    cost: float = 0.0  # what the sweeper pays to eat it (sum qty x (1 - side price))


def depth_ahead(book: OrderBook | None, side: Side, price: float,
                own: Mapping[float, float] | None = None) -> Ahead:
    """Competitor depth a sweep eats before reaching ``price`` on ``side``: every level at
    a better-or-equal side price (equal = time priority ahead of a new order). Our own
    resting size is excluded."""
    shares = cost = 0.0
    for p, q in side_bids(book, side):
        if p < price - EPS:
            break
        other = q - (own or {}).get(p, 0.0)
        if other > EPS:
            shares += other
            cost += other * (1.0 - p)
    return Ahead(shares, cost)


@dataclass(frozen=True)
class CompLevel:
    price: float
    through: float
    qty: float  # competitor qty at this price
    ahead_shares: float  # cumulative competitor depth down to and including this level


def competition_map(book: OrderBook | None, side: Side, fair_side: float,
                    own: Mapping[float, float] | None = None) -> list[CompLevel]:
    out: list[CompLevel] = []
    cum = 0.0
    for p, q in side_bids(book, side):
        other = q - (own or {}).get(p, 0.0)
        if other <= EPS:
            continue
        cum += other
        out.append(CompLevel(p, round(fair_side - p, 4), other, cum))
    return out


def catcher_density(book: OrderBook | None, side: Side, fair_side: float, through: float,
                    own: Mapping[float, float] | None = None) -> float:
    """Shares a sweep must eat before reaching a bucket ``through`` past fair."""
    price = round_to_tick(max(MIN_PRICE, fair_side - through), "down")
    return depth_ahead(book, side, price, own).shares


def sig_mid(book: OrderBook | None, own_yes: Mapping[float, float] | None = None,
            own_no: Mapping[float, float] | None = None, max_spread: float = 0.25
            ) -> float | None:
    """SIG's mid (YES terms) from the best bid and ask that are NOT our own resting
    orders (our own quote must never drag the reference). None when the book is
    missing, one-sided, crossed or >= ``max_spread`` wide (research rule: only trust a
    mid when the book is not empty/wide)."""
    if book is None:
        return None
    bid = next((p for p, q in side_bids(book, Side.YES)
                if q - (own_yes or {}).get(p, 0.0) > EPS), None)
    nb = next((p for p, q in side_bids(book, Side.NO)
               if q - (own_no or {}).get(p, 0.0) > EPS), None)
    if bid is None or nb is None:
        return None
    ask = 1.0 - nb
    if ask < bid - EPS or ask - bid >= max_spread - EPS:
        return None
    return (bid + ask) / 2.0


def reference_side(side: Side, fair: float, mid: float | None) -> float:
    """Catch-side reference price: the WORSE (for us) of our fair and SIG's mid, i.e.
    the lower of the two in the terms of the side we buy (a smaller edge)."""
    fs = fair if side is Side.YES else 1.0 - fair
    if mid is None or not math.isfinite(mid):
        return fs
    return min(fs, mid if side is Side.YES else 1.0 - mid)


@dataclass(frozen=True)
class NearLevel:
    idx: int  # index into BucketConfig.near_levels (0 = nearest the reference)
    side: Side  # catch side (we buy)
    price: float  # catch-side price, on tick
    qty: int
    through_ref: float  # configured distance through the reference
    through_fair: float  # fair_side - price
    gift_per_cash: float
    ref_side: float

    @property
    def cost(self) -> float:
        return self.price * self.qty


def near_ladder_levels(cfg: BucketConfig, side: Side, fair: float, mid: float | None
                       ) -> list[NearLevel]:
    """Near-ladder levels for the catch ``side`` of one exchange (pure). Empty unless
    the fair value is a longshot (<= ``near_fair_extreme`` or >= 1 - it). Level i sits
    ``near_levels[i]`` through the reference (rounded DOWN to the tick: never closer),
    must be >= ``near_min_through_fair`` through our own fair and earn >=
    ``near_min_gift_per_cash`` = (fair_side - price) / price: for a buy-sweep catch (we
    buy NO at 1 - p) that is (p - fair) / (1 - p), for a sell-sweep catch (we buy YES at
    p) (fair - p) / p. Size = ``near_level_costs[i]`` of cost."""
    if not (math.isfinite(fair) and 0.0 <= fair <= 1.0):
        return []
    x = cfg.near_fair_extreme
    if not (fair <= x + EPS or fair >= 1.0 - x - EPS):
        return []
    fs = fair if side is Side.YES else 1.0 - fair
    ref = reference_side(side, fair, mid)
    out: list[NearLevel] = []
    seen: set[float] = set()
    for i, (d, cost) in enumerate(zip(cfg.near_levels, cfg.near_level_costs, strict=True)):
        raw = ref - d
        if raw < max(cfg.min_price, MIN_PRICE) - EPS:
            continue
        price = round_to_tick(raw, "down")
        tf = fs - price
        if price in seen or tf < cfg.near_min_through_fair - EPS:
            continue
        gpc = tf / price
        if gpc < cfg.near_min_gift_per_cash - EPS:
            continue
        qty = math.floor(cost / price + EPS)
        if qty < 1:
            continue
        seen.add(price)
        out.append(NearLevel(i, side, price, qty, d, round(tf, 4), gpc, ref))
    return out


# --------------------------------------------------------------------------------------
# Forecasts
# --------------------------------------------------------------------------------------


class ForecastError(ValueError):
    pass


class SweepForecast(BaseModel):
    """A validated sweep forecast. ``side`` = the side the SWEEPER buys; ``max_price`` =
    the YES-normalized price the sweep is expected to reach (highest for a YES sweep,
    lowest for a NO sweep)."""

    model_config = ConfigDict(frozen=True)

    exchange_id: str
    side: Side
    window_start: datetime
    window_end: datetime
    expected_size: float
    max_price: float | None = None
    confidence: float
    source: str
    forecast_id: str = ""
    received_at: datetime | None = None
    origin: str = "api"

    @property
    def catch_side(self) -> Side:
        return self.side.opposite

    @property
    def catch_key(self) -> SideKey:
        return (self.exchange_id, self.catch_side)

    def active(self, now: datetime, lead_s: float) -> bool:
        return self.window_start - timedelta(seconds=lead_s) <= now < self.window_end

    def reach_price(self) -> float | None:
        """Catch-side price the sweep reaches (our bucket at or above it gets hit)."""
        if self.max_price is None:
            return None
        return round(1.0 - self.max_price, 4) if self.side is Side.YES else self.max_price

    def describe(self) -> str:
        mp = f", to {self.max_price:.3f}" if self.max_price is not None else ""
        return (f"{self.exchange_id} sweeper buys {self.side.value.upper()} "
                f"~{self.expected_size:,.0f} sh{mp}, "
                f"{self.window_start.astimezone(ET):%H:%M:%S}-"
                f"{self.window_end.astimezone(ET):%H:%M:%S} ET, conf {self.confidence:.2f}, "
                f"{self.source}")


FORECAST_FIELDS = frozenset({"exchange_id", "side", "window_start", "window_end",
                             "expected_size", "max_price", "confidence", "source"})
FORECAST_REQUIRED = FORECAST_FIELDS - {"max_price"}


def _num(raw: Any, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ForecastError(f"{name} must be a number")
    v = float(raw)
    if not math.isfinite(v):
        raise ForecastError(f"{name} must be finite")
    return v


def _when(raw: Any, name: str) -> datetime:
    if not isinstance(raw, str):
        raise ForecastError(f"{name} must be an ISO-8601 string")
    try:
        t = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ForecastError(f"{name} is not ISO-8601: {raw!r}") from exc
    if t.tzinfo is None or t.utcoffset() is None:
        raise ForecastError(f"{name} needs a timezone")
    return t


def parse_forecast(raw: Mapping[str, Any] | str, *, now: datetime, mappings: MappingProvider,
                   max_window_s: float = 7_200.0, max_ahead_s: float = 12 * 3600.0,
                   max_size: float = 10_000_000.0, origin: str = "api") -> SweepForecast:
    """Strict validation. Raises ``ForecastError`` with a plain reason."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ForecastError(f"not valid JSON: {exc.msg}") from exc
    if not isinstance(raw, Mapping):
        raise ForecastError("forecast must be a JSON object")
    unknown = sorted(set(raw) - FORECAST_FIELDS)
    if unknown:
        raise ForecastError(f"unknown field(s): {', '.join(unknown)}")
    missing = sorted(f for f in FORECAST_REQUIRED if f not in raw)
    if missing:
        raise ForecastError(f"missing field(s): {', '.join(missing)}")
    ex_raw = raw["exchange_id"]
    if isinstance(ex_raw, bool) or not isinstance(ex_raw, (int, str)):
        raise ForecastError("exchange_id must be an integer or a string")
    ex = str(ex_raw).strip()
    if not ex.isdigit():
        raise ForecastError(f"exchange_id {ex_raw!r} is not a SIG exchange id")
    side_raw = raw["side"]
    if not isinstance(side_raw, str) or side_raw.strip().lower() not in ("yes", "no"):
        raise ForecastError("side must be YES or NO (the side the sweeper buys)")
    side = Side(side_raw.strip().lower())
    start = _when(raw["window_start"], "window_start")
    end = _when(raw["window_end"], "window_end")
    size = _num(raw["expected_size"], "expected_size")
    if size <= 0 or size > max_size:
        raise ForecastError(f"expected_size must be in (0, {max_size:,.0f}] shares")
    mp_raw = raw.get("max_price")
    mp = None
    if mp_raw is not None:
        mp = _num(mp_raw, "max_price")
        if not 0.0 < mp < 1.0:
            raise ForecastError("max_price must be strictly between 0 and 1 (YES terms)")
    conf = _num(raw["confidence"], "confidence")
    if not 0.0 <= conf <= 1.0:
        raise ForecastError("confidence must be in [0, 1]")
    src = raw["source"]
    if not isinstance(src, str) or not src.strip() or len(src) > 64:
        raise ForecastError("source must be a non-empty string of <= 64 characters")
    if end <= start:
        raise ForecastError("window_end must be after window_start")
    if end <= now:
        raise ForecastError("window is in the past")
    if (end - start).total_seconds() > max_window_s + EPS:
        raise ForecastError(f"window longer than {max_window_s / 3600:g} h")
    if (start - now).total_seconds() > max_ahead_s:
        raise ForecastError(f"window starts more than {max_ahead_s / 3600:g} h ahead")
    if mappings.get(ex) is None:
        raise ForecastError(f"unknown exchange {ex}")
    if not mappings.is_verified(ex):
        raise ForecastError(f"exchange {ex} mapping is not verified")
    canon = json.dumps({"e": ex, "s": side.value, "a": start.isoformat(), "b": end.isoformat(),
                        "z": size, "m": mp, "c": conf, "src": src.strip()}, sort_keys=True)
    fid = str(uuid.uuid5(uuid.NAMESPACE_URL, "sigcup-sweep-forecast:" + canon))
    return SweepForecast(exchange_id=ex, side=side, window_start=start, window_end=end,
                         expected_size=size, max_price=mp, confidence=conf,
                         source=src.strip(), forecast_id=fid, received_at=now, origin=origin)


class ForecastBook:
    def __init__(self, lead_s: float = 120.0) -> None:
        self.lead_s = lead_s
        self.items: dict[str, SweepForecast] = {}
        self.acted: set[str] = set()
        self.notes: dict[str, str] = {}  # forecast id -> latest "why no action"
        self.received = 0
        self.rejected = 0
        self.expired_no_action = 0

    def add(self, f: SweepForecast) -> bool:
        if f.forecast_id in self.items:
            return False
        self.items[f.forecast_id] = f
        return True

    def active(self, exchange_id: str, catch_side: Side, now: datetime) -> list[SweepForecast]:
        return [f for f in self.items.values()
                if f.exchange_id == exchange_id and f.catch_side is catch_side
                and f.active(now, self.lead_s)]

    def active_all(self, now: datetime) -> list[SweepForecast]:
        return [f for f in self.items.values() if f.active(now, self.lead_s)]

    def exchanges(self) -> set[str]:
        return {f.exchange_id for f in self.items.values()}

    def prune(self, now: datetime) -> list[SweepForecast]:
        gone = [f for f in self.items.values() if now >= f.window_end]
        for f in gone:
            del self.items[f.forecast_id]
        return gone

    def status(self, now: datetime) -> dict[str, Any]:
        return {"pending": len(self.items), "active": len(self.active_all(now)),
                "received": self.received, "rejected": self.rejected,
                "acted": len(self.acted), "expired_no_action": self.expired_no_action,
                "items": [{"id": f.forecast_id[:8], "what": f.describe(),
                           "active": f.active(now, self.lead_s),
                           "acted": f.forecast_id in self.acted,
                           "note": self.notes.get(f.forecast_id, "")}
                          for f in sorted(self.items.values(), key=lambda f: f.window_start)]}


class ForecastFileTail:
    """Reads new complete lines appended to a JSON-lines file (restart: from the top;
    truncation / replacement: from the top again)."""

    MAX_READ = 1 << 20

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.inode: int | None = None
        self.buf = ""

    def read_new(self) -> list[str]:
        try:
            st = self.path.stat()
        except (FileNotFoundError, NotADirectoryError):
            return []
        if self.inode != st.st_ino or st.st_size < self.offset:
            self.offset, self.buf, self.inode = 0, "", st.st_ino
        if st.st_size == self.offset:
            return []
        with self.path.open("rb") as fh:
            fh.seek(self.offset)
            data = fh.read(self.MAX_READ)
        self.offset += len(data)
        lines = (self.buf + data.decode("utf-8", errors="replace")).split("\n")
        self.buf = lines.pop()
        return [ln.strip() for ln in lines if ln.strip()]


# --------------------------------------------------------------------------------------
# Planner
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SideInput:
    exchange_id: str
    market_id: str
    title: str
    side: Side  # catch side (we buy)
    fair: float  # YES terms
    confidence: float
    book: OrderBook | None
    own: Mapping[float, float] = field(default_factory=dict)  # our resting qty by price
    current_price: float | None = None  # our resting bucket on this side
    d_sign: int = 0

    @property
    def key(self) -> SideKey:
        return (self.exchange_id, self.side)

    @property
    def fair_side(self) -> float:
        return self.fair if self.side is Side.YES else 1.0 - self.fair


@dataclass(frozen=True)
class Candidate:
    exchange_id: str
    market_id: str
    title: str
    side: Side
    price: float
    qty: int
    fair: float
    confidence: float
    through: float
    ahead_shares: float
    ahead_cost: float
    rate: float
    p_fill: float
    exp_fill: float
    base_ev_h: float
    forecast_ev_h: float = 0.0
    forecast_ids: tuple[str, ...] = ()
    front_of: float | None = None  # competitor level price we sit one tick ahead of
    hot: bool = False
    d_sign: int = 0
    computed_at: datetime | None = None
    spend_h: float = 0.0  # expected cash spent on fills per hour (base + forecast)
    capital_charge: float = 0.0
    # Backed by an active forecast with confidence >= the high-confidence threshold
    # (Nate 10-02): sized and placed under the exemption rules (module doc).
    high_conf: bool = False
    # "" = a deep bucket (the original logic); "near" = a near-ladder level; "forecast"
    # = a forecast-ladder level. Ladder orders are managed apart from the deep buckets.
    ladder: str = ""
    level: int = -1  # near ladder: index into BucketConfig.near_levels
    ref_side: float | None = None  # ladders: catch-side reference price at planning
    manual_id: str = ""  # ladder == "manual": the ManualBucket it belongs to

    @property
    def key(self) -> SideKey:
        return (self.exchange_id, self.side)

    @property
    def ev_h(self) -> float:
        return self.base_ev_h + self.forecast_ev_h

    @property
    def score_h(self) -> float:
        """Ranking value: EV/h minus the shadow cost of the cash it would use."""
        return self.ev_h - self.capital_charge * self.spend_h

    @property
    def cost(self) -> float:
        return self.price * self.qty

    @property
    def fair_side(self) -> float:
        return self.fair if self.side is Side.YES else 1.0 - self.fair

    def scaled_to(self, qty: int) -> Candidate:
        """Smaller bucket; EV scaled linearly (a lower bound: E[fill] is concave in qty)."""
        f = qty / self.qty if self.qty else 0.0
        return replace(self, qty=qty, exp_fill=self.exp_fill * f,
                       base_ev_h=self.base_ev_h * f, forecast_ev_h=self.forecast_ev_h * f,
                       spend_h=self.spend_h * f)

    def brief(self) -> dict[str, Any]:
        return {"exchange_id": self.exchange_id, "side": self.side.value,
                "price": self.price, "qty": self.qty, "cost": round(self.cost, 0),
                "through": round(self.through, 3), "ahead": round(self.ahead_shares, 0),
                "rate_h": round(self.rate, 3), "ev_h": round(self.ev_h, 1),
                "score_h": round(self.score_h, 1),
                "forecast": bool(self.forecast_ids), "hot": self.hot,
                "high_conf": self.high_conf,
                "front_of": self.front_of, "title": self.title,
                **({"ladder": self.ladder} if self.ladder else {})}


def confidence_factor(conf: float) -> float:
    """Policy section 2: size scales linearly from confidence 0.5 (0) to 1.0 (full)."""
    return min(1.0, max(0.0, (conf - 0.5) / 0.5))


class BucketPlanner:
    """Pure: best bucket per side, then the global allocation."""

    def __init__(self, config: BucketConfig, model: SweepModel, forecasts: ForecastBook,
                 high_conf_threshold: Callable[[], float | None] | None = None) -> None:
        self.cfg = config
        self.model = model
        self.forecasts = forecasts
        self._high_conf_threshold = high_conf_threshold

    def high_conf_threshold(self) -> float | None:
        """Forecast confidence from which the high-confidence exemption applies (the
        risk config's, read live); None = exemption off or not wired."""
        if self._high_conf_threshold is None:
            return None
        try:
            v = self._high_conf_threshold()
        except Exception:  # unknown = no exemption (today's sizing)
            log.exception("bucket.high_conf_threshold_failed")
            return None
        return float(v) if v is not None and math.isfinite(v) else None

    def _reach_weight(self, f: SweepForecast, price: float, through: float,
                      samples: Sequence[Sample], tw: float) -> float:
        """How surely forecast ``f`` reaches our ``price``: 1 one tick in front of its
        reach price, 0.5 at it, 0 beyond; without a reach price, the model's share of
        sweeps that got this far."""
        rp = f.reach_price()
        if rp is not None:
            rpt = round_to_tick(min(max(rp, self.cfg.min_price), 0.995), "up")
            return 1.0 if price >= rpt + TICK - EPS else 0.5 if price >= rpt - EPS else 0.0
        return (sum(smp.weight for smp in samples if smp.reach >= through - EPS)
                / tw) if tw > 0 else 0.0

    def candidate_prices(self, si: SideInput, fcs: Sequence[SweepForecast]
                         ) -> dict[float, float | None]:
        """price -> competitor level it front-runs (None = grid / forecast / current)."""
        cfg = self.cfg
        fs = si.fair_side
        top = fs - cfg.min_through
        out: dict[float, float | None] = {}

        def ok(p: float) -> bool:
            return cfg.min_price - EPS <= p <= top + EPS and fs - p >= cfg.min_through - EPS

        d = cfg.min_through
        while fs - d >= cfg.min_price - EPS:
            p = round_to_tick(fs - d, "down")
            if ok(p):
                out.setdefault(p, None)
            d += cfg.grid_step
        lo = round_to_tick(cfg.min_price, "up")
        if ok(lo):
            out.setdefault(lo, None)
        for p, q in side_bids(si.book, si.side):
            other = q - si.own.get(p, 0.0)
            if other >= cfg.front_run_min_qty - EPS:
                fp = round(p + TICK, 3)
                if ok(fp):
                    out[fp] = p if out.get(fp) is None else out[fp]
        for f in fcs:
            # The forecast says the sweep reaches ``rp``: one tick in front of it is
            # surely reached (with size left); ``rp`` itself only maybe.
            rp = f.reach_price()
            if rp is not None:
                p = round_to_tick(min(max(rp, cfg.min_price), 0.995), "up")
                for cand in (round(p + TICK, 3), p):
                    if ok(cand):
                        out.setdefault(cand, None)
        if si.current_price is not None and ok(si.current_price):
            out.setdefault(round(si.current_price, 3), None)
        return out

    def evaluate(self, si: SideInput, *, cash: float, now: datetime, n_keys: int
                 ) -> list[Candidate]:
        cfg = self.cfg
        cf = confidence_factor(si.confidence)
        fs = si.fair_side
        if cf <= 0 or fs - cfg.min_through < cfg.min_price - EPS or cash <= 0:
            return []
        key = si.key
        rate = self.model.rate(key, now, n_keys)
        hot = self.model.hot(key, now)
        samples = self.model.samples(key)
        fcs = self.forecasts.active(si.exchange_id, si.side, now)
        frac = (max(cfg.forecast_cash_fraction, cfg.cash_fraction_per_bucket) if fcs
                else cfg.hot_cash_fraction if hot else cfg.cash_fraction_per_bucket)
        cost_cap = frac * cash * cf
        thr = self.high_conf_threshold() if fcs else None
        tw = sum(smp.weight for smp in samples)
        out: list[Candidate] = []
        for price, front in self.candidate_prices(si, fcs).items():
            through = fs - price
            ahead = depth_ahead(si.book, si.side, price, si.own)
            # High-confidence exemption (Nate 10-02): a price that a forecast with
            # confidence >= the threshold reaches with size left may use up to
            # high_conf_cash_fraction x cash, not scaled by the FV confidence factor.
            hc = thr is not None and any(
                f.confidence >= thr and f.expected_size - ahead.shares > 0
                and self._reach_weight(f, price, through, samples, tw) > 0 for f in fcs)
            cap_here = max(cost_cap, cfg.high_conf_cash_fraction * cash) if hc else cost_cap
            q_cost = math.floor(cap_here / price + EPS) if price > 0 else 0
            # Per sample: weight and the shares it still has when it reaches us.
            avail = self._avail(samples, through, price, ahead)
            useful = max((a for _, a in avail), default=0.0)
            for f in fcs:
                useful = max(useful, f.expected_size - ahead.shares)
            qty = int(min(q_cost, math.ceil(useful - EPS), cfg.max_bucket_shares))
            if qty < 1:
                continue
            pf = ef = 0.0
            for w, a in avail:
                pf += w
                ef += w * min(float(qty), a)
            p_fill = pf / tw if tw > 0 else 0.0
            e_fill = ef / tw if tw > 0 else 0.0
            base_ev = rate * e_fill * through
            spend = rate * e_fill * price
            fc_ev = 0.0
            fids: list[str] = []
            for f in fcs:
                reach_w = self._reach_weight(f, price, through, samples, tw)
                fill = max(0.0, min(float(qty), f.expected_size - ahead.shares))
                if reach_w <= 0 or fill <= 0:
                    continue
                hours_left = max(cfg.forecast_min_hours_left,
                                 (f.window_end - now).total_seconds() / 3600.0)
                fc_ev += f.confidence * reach_w * fill * through / hours_left
                spend += f.confidence * reach_w * fill * price / hours_left
                fids.append(f.forecast_id)
            out.append(Candidate(
                si.exchange_id, si.market_id, si.title, si.side, price, qty, si.fair,
                si.confidence, round(through, 4), ahead.shares, ahead.cost, rate, p_fill,
                e_fill, base_ev, fc_ev, tuple(fids), front, hot, si.d_sign, now, spend,
                cfg.capital_charge, hc))
        return out

    def forecast_ladder(self, si: SideInput, *, cash: float, now: datetime,
                        mid: float | None) -> list[Candidate]:
        """Forecast ladder for one side (pure), deepest level first; [] = no ladder
        (switch off, no active forecast with a ``max_price``, nothing qualifies): the
        side is then handled by ``best`` exactly as before.

        Levels: one tick in front of every competitor level between the reference
        (worse of our fair and SIG's ``mid``) and the forecast's reach, sized like the
        level it front-runs (the edge + the ``forecast_ladder_max_levels`` - 1 largest),
        plus the edge level one tick in front of the reach with whatever
        ``forecast_ladder_size_mult`` x expected_size leaves after the competitor depth
        ahead of it. Funding is deepest-first (most gift per unit of cash) under ONE
        cost cap for the whole ladder: the forecast cash rule, or
        ``high_conf_cash_fraction`` x cash (not scaled by the FV confidence factor)
        when a forecast is at/above the high-confidence threshold."""
        cfg = self.cfg
        if not cfg.forecast_ladder_enabled or cash <= 0:
            return []
        fcs = [f for f in self.forecasts.active(si.exchange_id, si.side, now)
               if f.reach_price() is not None]
        cf = confidence_factor(si.confidence)
        if not fcs or cf <= 0:
            return []
        f = max(fcs, key=lambda x: (x.confidence, x.expected_size))
        rp = f.reach_price()
        assert rp is not None
        fs = si.fair_side
        ref = reference_side(si.side, si.fair, mid)
        rpt = round_to_tick(min(max(rp, cfg.min_price), 0.995), "up")
        m = cfg.forecast_ladder_min_through
        top = ref - m

        def ok(p: float) -> bool:
            return (cfg.min_price - EPS <= p <= top + EPS and fs - p >= m - EPS
                    and (fs - p) / p >= cfg.near_min_gift_per_cash - EPS)

        total = min(cfg.forecast_ladder_size_mult * f.expected_size, cfg.max_bucket_shares)
        want: dict[float, tuple[float, float | None]] = {}  # price -> (shares, front of)
        comp: list[tuple[float, float]] = []
        for p, q in side_bids(si.book, si.side):
            other = q - si.own.get(p, 0.0)
            fp = round(p + TICK, 3)
            if other >= 1.0 and p >= rpt - EPS and ok(fp):
                comp.append((fp, other))
        edge = round(rpt + TICK, 3)
        comp.sort(key=lambda x: -x[1])
        for fp, other in comp[:max(0, cfg.forecast_ladder_max_levels - 1)]:
            if abs(fp - edge) > EPS:
                want[fp] = (other, round(fp - TICK, 3))
        if ok(edge):
            ahead_edge = depth_ahead(si.book, si.side, edge, si.own).shares
            left = total - ahead_edge
            if left >= 1.0:
                want[edge] = (left, None)
        if not want:
            return []
        thr = self.high_conf_threshold()
        hc = thr is not None and any(x.confidence >= thr for x in fcs)
        frac = max(cfg.forecast_cash_fraction, cfg.cash_fraction_per_bucket)
        cost_left = frac * cash * cf
        if hc:
            cost_left = max(cost_left, cfg.high_conf_cash_fraction * cash)
        shares_left = total
        hours_left = max(cfg.forecast_min_hours_left,
                         (f.window_end - now).total_seconds() / 3600.0)
        ids = tuple(x.forecast_id for x in fcs)
        out: list[Candidate] = []
        for price in sorted(want):  # deepest first
            shares, front = want[price]
            qty = int(min(shares, shares_left, math.floor(cost_left / price + EPS)))
            if qty < 1 or qty * price < cfg.forecast_ladder_min_level_cost - EPS:
                continue
            through = fs - price
            ahead = depth_ahead(si.book, si.side, price, si.own)
            ev = f.confidence * qty * through / hours_left
            out.append(Candidate(
                si.exchange_id, si.market_id, si.title, si.side, price, qty, si.fair,
                si.confidence, round(through, 4), ahead.shares, ahead.cost, 0.0, 0.0, 0.0,
                0.0, ev, ids, front, False, si.d_sign, now,
                f.confidence * qty * price / hours_left, cfg.capital_charge, hc,
                ladder="forecast", ref_side=ref))
            shares_left -= qty
            cost_left -= qty * price
        return out

    def _avail(self, samples: Sequence[Sample], through: float, price: float,
               ahead: Ahead) -> list[tuple[float, float]]:
        """(weight, shares left at our level) per sample that reaches us with size left
        (same rule as ``expected_fill``)."""
        cfg = self.cfg
        out: list[tuple[float, float]] = []
        sweeper_px = 1.0 - price
        for smp in samples:
            w = smp.weight if smp.reach >= through - EPS else smp.weight * cfg.beyond_reach_weight
            if w <= 0:
                continue
            if cfg.size_model == "dollars":
                if sweeper_px <= EPS:
                    continue
                a = (smp.dollars - ahead.cost) / sweeper_px
            else:
                a = smp.shares - ahead.shares
            if a > EPS:
                out.append((w, a))
        return out

    def best(self, si: SideInput, *, cash: float, now: datetime, n_keys: int
             ) -> Candidate | str:
        """Best candidate for one side (hysteresis for the resting price) or a skip
        reason."""
        cands = self.evaluate(si, cash=cash, now=now, n_keys=n_keys)
        if not cands:
            return "no_candidate"
        best = max(cands, key=lambda c: (c.score_h, c.through))
        if si.current_price is not None:
            keep = next((c for c in cands if abs(c.price - si.current_price) < EPS), None)
            if keep is not None and keep.score_h > 0 and (
                    best.score_h <= keep.score_h * (1 + self.cfg.reprice_gain) + EPS):
                best = keep
        if best.ev_h <= EPS or best.score_h <= EPS:
            return "no_ev"
        return best

    def allocate(self, cands: Iterable[Candidate], *, budget: float,
                 keep: Iterable[SideKey] = ()) -> tuple[list[Candidate], list[Candidate]]:
        """Highest EV/h first (resting buckets get the hysteresis bonus); each bucket must
        clear ``min_ev_per_hour`` (forecast buckets exempt), at most ``max_buckets``,
        total cost <= ``budget`` (a bucket is shrunk to the remaining budget if still >=
        ``min_bucket_cost``). High-confidence forecast buckets (Nate 10-02) are funded
        first and do not count against ``max_buckets``; the budget still applies."""
        cfg = self.cfg
        kept = set(keep)
        remaining = max(0.0, budget)
        funded: list[Candidate] = []
        unfunded: list[Candidate] = []

        def rank(c: Candidate) -> tuple[bool, float, float]:
            bonus = 1.0 + cfg.reprice_gain if c.key in kept else 1.0
            return (not c.high_conf, -(c.score_h * bonus), -c.through)

        n_base = 0  # funded buckets that count against max_buckets
        for c in sorted(cands, key=rank):
            if (c.ev_h < cfg.min_ev_per_hour - EPS and not c.forecast_ids) or (
                    n_base >= cfg.max_buckets and not c.high_conf):
                unfunded.append(c)
                continue
            if c.cost > remaining + EPS:
                q = math.floor(remaining / c.price + EPS) if c.price > 0 else 0
                if q < 1 or q * c.price < cfg.min_bucket_cost - EPS:
                    unfunded.append(c)
                    continue
                c = c.scaled_to(q)
            if c.cost < cfg.min_bucket_cost - EPS and not c.forecast_ids:
                unfunded.append(c)
                continue
            remaining -= c.cost
            funded.append(c)
            n_base += not c.high_conf
        return funded, unfunded


def split_qty(qty: int, price: float, cost_cap: float) -> list[int]:
    """Split one bucket into orders of worst-case cost <= ``cost_cap`` each."""
    if qty <= 0 or price <= 0:
        return []
    per = max(1, math.floor(cost_cap / price + EPS)) if math.isfinite(cost_cap) else qty
    while per > 1 and per * price > cost_cap + 1e-6:
        per -= 1
    if per * price > cost_cap + 1e-6:
        return []
    out = [per] * (qty // per)
    if qty % per:
        out.append(qty % per)
    return out


# --------------------------------------------------------------------------------------
# The bot
# --------------------------------------------------------------------------------------

# A traded size SIG reported on an order (ack / order update) is counted as a fill
# after this long without its fill event (the event carries the exact price and time).
FILL_EVENT_GRACE_S = 20.0
# CPU (2026-10-02: the bot loop was ~58% of the app's CPU because every finished order
# was rescanned 10+ times a tick, forever). Live-order scans walk ``_active`` only: an
# order leaves it once closed, or this long past expiration + grace (slack: a later
# ``expiry_grace_s`` tune can never revive an order already dropped). A finished order
# stays in ``orders`` (fill sync, attribution) for ``ORDER_RETAIN_S`` after it left
# ``_active`` (2 h: SIG's fills list lagged 90 min on 10-02, 963) and while a reported
# fill is still waiting to be counted; its fill sync runs every ``FINISHED_SYNC_S``.
# Fill events for pruned orders are still matched by order id (``_by_order_id``).
ACTIVE_SLACK_S = 600.0
ORDER_RETAIN_S = 7_200.0
FINISHED_SYNC_S = 15.0

_CLOSED = frozenset({OrderStatus.FILLED, OrderStatus.PARTIAL, OrderStatus.CANCELLED,
                     OrderStatus.EXPIRED, OrderStatus.REJECTED})
def admission_cancelled(record: OrderRecord | None) -> bool:
    """True iff SIG's answer to the PLACEMENT says the order is cancelled with nothing
    traded (HTTP 200, ``open: false``; usually no order id). It never rested."""
    return (record is not None and record.status is OrderStatus.CANCELLED
            and float(record.quantity_traded or 0.0) <= EPS)


LIMIT_REJECTIONS = frozenset({
    RejectReason.MAX_ORDER_COST, RejectReason.MAX_EXCHANGE_POSITION,
    RejectReason.MAX_CAPITAL_AT_RISK, RejectReason.MAX_D_DELTA,
    RejectReason.STRATEGY_BUDGET, RejectReason.STRATEGY_EXCHANGE_CAP,
    RejectReason.MAPPING_NOT_VERIFIED, RejectReason.PARTY_UNKNOWN, RejectReason.OFF_TICK,
    RejectReason.MAX_RACE_EXPOSURE,
    # Exchange quarantined by reconciliation (risk/quarantine.py, 30 min): long cooldown.
    RejectReason.QUARANTINED,
})
HALT_REJECTIONS = frozenset({
    RejectReason.KILL_SWITCH, RejectReason.LOSS_STOP_PAUSED, RejectReason.BOT_DISABLED,
    RejectReason.STRATEGY_DISABLED,
})
# Halts the bot PAUSES on (resumes on release, no restart), whatever else the decision
# carries; only the hard reasons (bot/strategy disabled) still stop it (10-03 review: a
# KILL_SWITCH + LOSS_STOP_PAUSED rejection used to take the exit path).
PAUSE_REJECTIONS = frozenset({RejectReason.KILL_SWITCH, RejectReason.LOSS_STOP_PAUSED})
HARD_HALT_REJECTIONS = HALT_REJECTIONS - PAUSE_REJECTIONS
# Cancel reasons of the halt pauses (cleared on resume if not sent yet).
KILL_CANCEL = "kill switch"
PAUSE_CANCEL = "trading_paused"
QUARANTINE_CANCEL = "quarantined"


@dataclass
class BucketOrder:
    intent: OrderIntent
    cand: Candidate
    placed_at: datetime
    record: OrderRecord | None = None
    filled_qty: float = 0.0
    filled_cost: float = 0.0
    # Shares of this order already in the fill counters (spend, markouts, near budget),
    # and the part of them counted WITHOUT a fill event (from the exposure book / the
    # order's reported traded size): a fill event arriving later is absorbed by it.
    counted_qty: float = 0.0
    synth_qty: float = 0.0
    gap_since: datetime | None = None  # reported traded > counted since (grace clock)
    closed: bool = False
    cancel_requested: bool = False
    cancel_reason: str = ""
    cancel_sent: bool = False
    ended_at: datetime | None = None  # when it left the bot's live-order index

    @property
    def key(self) -> SideKey:
        return self.cand.key

    @property
    def ladder(self) -> str:
        return self.cand.ladder

    @property
    def price(self) -> float:
        return self.intent.price

    @property
    def expiration(self) -> datetime:
        assert self.intent.expiration is not None
        return self.intent.expiration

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


class _LazyRaceRooms:
    """The per-race room tracker, built (one full exposure view) on first use only: most
    ticks have nothing to place and need none (CPU, 2026-10-02). A failed build = no
    pre-check (unlimited room), as before; the risk manager still enforces the cap."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._factory = factory
        self._rooms: Any = None
        self._built = False

    def _get(self) -> Any:
        if not self._built:
            self._built = True
            try:
                self._rooms = self._factory()
            except Exception:  # never crash planning on a view read; risk still checks
                log.exception("bucket.race_rooms_failed")
        return self._rooms

    def max_qty(self, exchange_id: str, side: Side, price: float) -> float:
        r = self._get()
        return math.inf if r is None else float(r.max_qty(exchange_id, side, price))

    def take(self, exchange_id: str, side: Side, price: float, qty: float) -> bool:
        r = self._get()
        return True if r is None else bool(r.take(exchange_id, side, price, qty))


@dataclass(frozen=True)
class NearFill:
    ts: datetime
    exchange_id: str
    side: Side
    level: int
    qty: float
    cost: float
    gift: float  # at fill, on OUR fair value


class SweepBuckets:
    """Run with ``await SweepBuckets(...).run()``.

    Dependencies:
      gateway / extra_gateways  OrderGateway(s) bound to the bot's key(s): the only way to
                                trade (risk-gated).
      fair_values / mappings / books   providers.
      cash          callable -> live SIG cash estimate (``ExposureBook.cash_estimate``);
                    None result = unknown -> nothing new is placed.
      capital_room  callable -> extra resting notional the account's capital-at-risk limit
                    allows now (app: ``_maker_capital_room``); None = not pre-checked.
      max_order_cost callable -> the risk config's per-order cost cap.
      race_rooms    callable -> per-race cap room tracker (``ExposureView.race_rooms()``:
                    ``max_qty``/``take``); placements are trimmed to it (Nate ~21:00 ET
                    10-01). None = not pre-checked (the risk manager still enforces it).
      high_conf_threshold  callable -> forecast confidence from which the high-confidence
                    exemption applies (the risk config's; None result = switched off).
                    Not given = no exemption anywhere in the bot (Nate 10-02).
      position_qty  callable(exchange) -> our signed position (+ YES, - NO shares;
                    ``ExposureBook.position_qty``): lets the near ladder's "cost still
                    held" budget fall when the recycler sells. Not given = every near
                    fill counts as held for the whole session (stricter).
      order_filled  callable(order id) -> shares of that order the exposure book has
                    applied (``ExposureBook.order_applied_qty``). Checked every tick:
                    a fill that never reached the bot as a FillEvent (reconciliation
                    applies REST fills to the book only) is counted from it, once.
      position_cost callable(exchange, side) -> cost basis we hold on that side
                    (``ExposureBook.position_side_cost``): second bound for the near
                    ladder's held budget that needs no fill event at all.
      storage       optional; ``fetch`` (Postgres) seeds the sweep model on startup.
      bus           consumes FV/Book/Trade/Fill/OrderRecord/OrderUpdate/Kill/Pause events,
                    publishes AlertEvents.
    """

    def __init__(
        self,
        *,
        gateway: OrderGateway,
        fair_values: FairValueProvider,
        mappings: MappingProvider,
        books: BookProvider,
        clock: Clock | None = None,
        config: BucketConfig | None = None,
        bus: EventBus | None = None,
        cash: Callable[[], float | None] | None = None,
        capital_room: Callable[[], float | None] | None = None,
        max_order_cost: Callable[[], float] | None = None,
        extra_gateways: Mapping[KeyName, OrderGateway] | None = None,
        storage: Any = None,
        model: SweepModel | None = None,
        race_rooms: Callable[[], Any] | None = None,
        high_conf_threshold: Callable[[], float | None] | None = None,
        position_qty: Callable[[str], float] | None = None,
        order_filled: Callable[[str], float] | None = None,
        position_cost: Callable[[str, Side], float] | None = None,
        manual_path: Path | None = None,
    ) -> None:
        self.cfg = config or BucketConfig()
        self._pending_cfg: BucketConfig | None = None
        self._in_step = False
        self._race_rooms = race_rooms
        self._position_qty = position_qty
        self._order_filled = order_filled
        self._position_cost = position_cost
        bound = getattr(gateway, "bot", None)
        if isinstance(bound, KeyName) and bound is not self.cfg.key:
            raise ValueError(f"bucket gateway is bound to {bound.value}, "
                             f"config key is {self.cfg.key.value}")
        self.gateway = gateway
        self.fair_values = fair_values
        self.mappings = mappings
        self.books = books
        self.clock: Clock = clock or SystemClock()
        self._cash = cash
        self._capital_room = capital_room
        self._max_order_cost = max_order_cost
        self.storage = storage
        self._bus = bus
        self._sub: Subscription | None = (
            bus.subscribe(FairValueEvent, FillEvent, OrderRecordEvent, OrderUpdateEvent,
                          KillEvent, PauseEvent, BookUpdate, TradeEvent, QuarantineEvent,
                          name="bucket")
            if bus is not None else None)
        self.model = model or SweepModel(self.cfg.model)
        self.forecasts = ForecastBook(self.cfg.forecast_lead_s)
        self.planner = BucketPlanner(self.cfg, self.model, self.forecasts,
                                     high_conf_threshold)
        self.detector = SweepDetector(self.cfg.model.detector_config())
        self._tail = (ForecastFileTail(self.cfg.forecast_path)
                      if self.cfg.forecast_path is not None else None)
        self._last_forecast_poll: datetime | None = None
        self._fc_active: set[str] = set()
        self._grace = timedelta(seconds=self.cfg.expiry_grace_s)
        self.pacer = WritePacer(self.cfg.writes_per_min, self.cfg.min_write_spacing_s)
        self.lanes: list[Lane] = [Lane(self.cfg.key, gateway, self.pacer)]
        for k, gw in (extra_gateways or {}).items():
            if any(ln.key is k for ln in self.lanes):
                continue
            b = getattr(gw, "bot", None)
            if isinstance(b, KeyName) and b is not k:
                raise ValueError(f"bucket extra gateway for {k.value} is bound to {b.value}")
            self.lanes.append(Lane(k, gw, WritePacer(self.cfg.writes_per_min,
                                                     self.cfg.min_write_spacing_s)))
        self._rr = 0
        self.markouts = FvMarkouts(self.cfg.markout_horizon_s, self.cfg.markout_give_up_s)

        # Recent orders (live + finished within ORDER_RETAIN_S; see there) and the
        # live-order index (every order that may still be live).
        self.orders: list[BucketOrder] = []
        self._active: list[BucketOrder] = []
        self._live_cache: tuple[datetime, list[BucketOrder]] | None = None
        self._finished_synced_at: datetime | None = None
        self._pruned_at: datetime | None = None
        self.orders_pruned = 0
        # Lifetime totals (``summary``): ``orders`` no longer holds every order.
        self._orders_total = 0
        self._filled_cost_total = 0.0
        self._gift_total = 0.0
        self._by_key: dict[str, BucketOrder] = {}
        self._by_order_id: dict[str, BucketOrder] = {}
        # Fill events whose order id is not bound yet, by order id (replayed when it is).
        self._pending_fills: dict[str, list[Fill]] = {}
        self._n_pending_fills = 0
        self._seen_fills: set[str] = set()
        self._prev_books: dict[str, OrderBook] = {}
        self.cands: dict[SideKey, Candidate] = {}
        self.cand_skips: dict[SideKey, str] = {}
        self._evaluated_at: dict[str, datetime] = {}  # exchange -> last evaluation
        self._dirty: set[str] = set()
        self._forced: set[str] = set()
        self.targets: dict[SideKey, Candidate] = {}
        self.unfunded: list[Candidate] = []
        self.refill_at: dict[SideKey, datetime] = {}
        self.cooldown: dict[SideKey, tuple[datetime, str]] = {}
        self.spend: deque[tuple[datetime, float]] = deque()
        self.brake = False
        self.stopped = False
        self.stop_reason = ""
        self.killed = False
        # Kill switch active: paused (not stopped); resumes on KillEvent(active=False) or
        # when ``kill_active`` (optional poll, wired by start_sweep_buckets) says so.
        self.kill_paused = False
        self.kill_pause_reason = ""
        self.kill_active: Callable[[], bool] | None = None
        # Why ``kill_paused`` is set: "kill" (kill switch) or "pause" (loss stop / risk
        # crash pause: RiskState.paused); ``pause_active`` (optional poll, wired by
        # start_sweep_buckets) lets a "pause" resume once the state clears.
        self.pause_cause = ""
        self.pause_active: Callable[[], bool] | None = None
        self.closed_by_cancel_all = 0  # live orders closed locally after a kill
        self.quarantine_cancels = 0  # orders marked for cancel by a QuarantineEvent
        self.seeded = 0
        self.seed_ok = False
        self.seed_attempts = 0
        self.seed_error: str | None = None
        self.seed_chunk_splits = 0  # fair-value chunks retried at half length
        self._seen_trade_q: deque[tuple[str, str]] = deque()
        self._seen_trade_set: set[tuple[str, str]] = set()
        self.dup_trades = 0
        self.polled_trades = 0  # REST-polled prints given to the detector
        self.polled_too_old = 0
        self._seed_since: datetime | None = None  # window start, fixed at the 1st attempt
        self._seed_lo: datetime | None = None  # fair values are read up to here
        self._seed_fvs: list[Mapping[str, Any]] = []
        self._seed_task: asyncio.Task[None] | None = None
        # True while the FIRST history seed attempt runs in the background (``run`` with
        # ``seed_in_background``): the model-driven deep buckets / forecast ladders wait
        # for it (``plan``); manual buckets and the near ladder do not.
        self.model_loading = False
        self.model_ready_at: datetime | None = None
        self.run_started_at: datetime | None = None
        self._manual_start_logged: set[str] = set()
        self.live_sweeps = 0
        self.rejections: Counter[str] = Counter()
        self._alerted_codes: set[str] = set()
        # (side, manual bucket id) whose last order SIG cancelled at admission: one alert
        # per episode, cleared by the next order that rests or trades there.
        self._admission_alerted: set[tuple[SideKey, str]] = set()
        self.admission_cancels = 0
        self.alerts: list[AlertEvent] = []
        self.batches_sent = 0
        self.cancels_sent = 0
        self.cancel_all_calls = 0  # must stay 0
        self.last_cash: float | None = None
        self.last_budget: float = 0.0
        self.no_place_reason = ""
        self.race_capped = 0  # placements trimmed/skipped by the per-race cap
        self.high_conf_orders = 0  # orders sent under the high-confidence exemption
        # ---- forecast ladder (Nate 10-02): plan per side, funded levels per side
        self.fc_plans: dict[SideKey, list[Candidate]] = {}
        self._fc_plan_meta: dict[SideKey, tuple[datetime, tuple[str, ...]]] = {}
        self.fc_targets: dict[SideKey, list[Candidate]] = {}
        # ---- near ladder (Nate 10-02 overnight test)
        self.near_targets: dict[SideKey, list[Candidate]] = {}
        self.near_exchanges: list[str] = []
        self._near_planned_at: datetime | None = None
        self.near_hold = ""  # why nothing new is placed (cash unknown, spend brake)
        self.near_paused = False  # test budget reached (resumes when back under)
        self.near_pause_reason = ""
        self.near_halted = False  # near-wide markout stop (session)
        self.near_halt_reason = ""
        self.near_stopped_ex: dict[str, str] = {}  # per-exchange markout stop (session)
        self.near_fills: list[NearFill] = []
        self.near_spend: deque[tuple[datetime, float]] = deque()
        self.near_held: dict[SideKey, list[float]] = {}  # [qty, cost] bought, cumulative
        # Position fallback for the held budget: cost held on a side when its first
        # near order went out, and the cost of our non-near fills there since.
        self._near_base: dict[SideKey, float] = {}
        self._other_cost: dict[SideKey, float] = {}
        self.fills_from_book = 0  # fills counted without a fill event
        self.near_markouts = FvMarkouts(self.cfg.markout_horizon_s,
                                        self.cfg.markout_give_up_s)
        self.near_markouts_long = FvMarkouts(self.cfg.near_markout_long_s,
                                             self.cfg.markout_give_up_s)
        self.near_cooldown: dict[SideKey, tuple[datetime, str]] = {}
        self.near_refill_at: dict[SideKey, datetime] = {}
        self.near_pacer = WritePacer(max(1, self.cfg.near_writes_per_min),
                                     self.cfg.min_write_spacing_s)
        self.near_batches = 0
        self.near_orders_placed = 0
        # ---- manual deep buckets (Nate 10-02 ~10:45 ET)
        self.manual_path = manual_path
        self.manual: dict[str, ManualBucket] = {}
        self.manual_hold: dict[str, str] = {}  # id -> why it is not resting now
        self._manual_warned: set[str] = set()
        self.manual_cooldown: dict[str, tuple[datetime, str]] = {}
        self._manual_refill_at: dict[str, datetime] = {}
        self.manual_orders_placed = 0
        self._load_manual()

    # ---------------------------------------------------------------- live config

    @property
    def config(self) -> BucketConfig:
        """The config in force (or about to be, at the next tick)."""
        return self._pending_cfg or self.cfg

    def set_config(self, cfg: BucketConfig) -> None:
        """Swap the whole config on the running bot (POST /tune). Applied between
        ticks: at once when no tick is in progress, else at the start of the next one,
        so one tick never mixes old and new values. Fields in ``BUCKET_RESTART_ONLY``
        must be unchanged (the tuner rejects them)."""
        if self._in_step:
            self._pending_cfg = cfg
        else:
            self._apply_config(cfg)

    def _apply_config(self, cfg: BucketConfig) -> None:
        self._pending_cfg = None
        self.cfg = cfg
        self.planner.cfg = cfg
        self.forecasts.lead_s = cfg.forecast_lead_s
        self._grace = timedelta(seconds=cfg.expiry_grace_s)
        self._touch()
        spacing = timedelta(seconds=cfg.min_write_spacing_s)
        for ln in self.lanes:
            ln.pacer.per_min = cfg.writes_per_min
            ln.pacer.spacing = spacing
        self.near_pacer.per_min = max(1, cfg.near_writes_per_min)
        self.near_pacer.spacing = spacing
        # Re-plan everything with the new values now (budgeted per tick as usual).
        self._evaluated_at.clear()
        self._near_planned_at = None
        self._fc_plan_meta.clear()
        log.warning("bucket.config_swapped")

    # ---------------------------------------------------------------- lanes

    @property
    def key_values(self) -> tuple[str, ...]:
        return tuple(ln.key.value for ln in self.lanes)

    def lane_for(self, key: KeyName) -> Lane | None:
        return next((ln for ln in self.lanes if ln.key is key), None)

    def ready_lanes(self, now: datetime) -> list[Lane]:
        n = len(self.lanes)
        order = [self.lanes[(self._rr + i) % n] for i in range(n)]
        return [ln for ln in order if ln.pacer.ready(now)]

    def _used(self, lane: Lane, now: datetime) -> None:
        lane.pacer.record(now)
        lane.writes += 1
        self._rr = (self.lanes.index(lane) + 1) % len(self.lanes)

    # ---------------------------------------------------------------- state

    def _touch(self) -> None:
        """An order's liveness may have changed: drop the per-tick live-order cache."""
        self._live_cache = None

    def _refresh_active(self, now: datetime) -> None:
        """Drop orders that can never be live again from the live-order index."""
        slack = self._grace + timedelta(seconds=ACTIVE_SLACK_S)
        keep: list[BucketOrder] = []
        for o in self._active:
            if o.closed or now >= o.expiration + slack:
                o.ended_at = now
            else:
                keep.append(o)
        if len(keep) != len(self._active):
            self._active = keep

    def live_orders(self, now: datetime | None = None) -> list[BucketOrder]:
        now = now or self.clock.now()
        # Within a tick (no await in between -> nothing changes unless a mutation
        # site calls ``_touch``) the list is computed once per ``now``.
        c = self._live_cache
        if c is not None and self._in_step and c[0] == now:
            return list(c[1])
        self._refresh_active(now)
        live = [o for o in self._active if o.live(now, self._grace)]
        self._live_cache = (now, live) if self._in_step else None
        return list(live)

    def _prune_orders(self, now: datetime) -> None:
        """Forget finished orders ``ORDER_RETAIN_S`` after they left the live index
        (unless a reported fill there is still waiting to be counted). Runs every
        ``FINISHED_SYNC_S`` (the list scan is the only per-tick cost of history)."""
        last = self._pruned_at
        if last is not None and (now - last).total_seconds() < FINISHED_SYNC_S:
            return
        self._pruned_at = now
        self._refresh_active(now)
        cutoff = now - timedelta(seconds=ORDER_RETAIN_S)
        keep = [o for o in self.orders
                if o.ended_at is None or o.ended_at > cutoff or o.gap_since is not None]
        if len(keep) != len(self.orders):
            self.orders_pruned += len(self.orders) - len(keep)
            self.orders = keep

    def open_notional(self, now: datetime | None = None, *, near: bool | None = None
                      ) -> float:
        """Resting notional; ``near`` True = near-ladder orders only, False = everything
        else (deep buckets + forecast ladders), None = all."""
        now = now or self.clock.now()
        return sum(o.open_notional(now, self._grace) for o in self.live_orders(now)
                   if near is None or (o.ladder == "near") is near)

    def own_levels(self, now: datetime) -> dict[SideKey, dict[float, float]]:
        out: dict[SideKey, dict[float, float]] = {}
        for o in self.live_orders(now):
            lv = out.setdefault(o.key, {})
            lv[o.price] = lv.get(o.price, 0.0) + o.remaining()
        return out

    def current_price(self, key: SideKey, now: datetime) -> float | None:
        """Price of our resting (not cancelling) bucket on ``key``: the largest one."""
        best: tuple[float, float] | None = None
        for o in self.live_orders(now):
            if o.key == key and not o.cancel_requested and not o.ladder:
                rem = o.remaining()
                if best is None or rem > best[1]:
                    best = (o.price, rem)
        return best[0] if best is not None else None

    def cash(self) -> float | None:
        if self.cfg.fixed_cash is not None:
            return self.cfg.fixed_cash
        if self._cash is None:
            return None
        try:
            v = self._cash()
        except Exception:  # never crash on a read; unknown = no new buckets
            log.exception("bucket.cash_failed")
            return None
        return float(v) if v is not None and math.isfinite(v) else None

    def order_cost_cap(self) -> float:
        if self._max_order_cost is None:
            return 15_000.0
        try:
            v = float(self._max_order_cost())
        except Exception:
            log.exception("bucket.max_order_cost_failed")
            return 15_000.0
        return v if math.isfinite(v) and v > 0 else 15_000.0

    def capital_room(self) -> float:
        if self._capital_room is None:
            return math.inf
        try:
            v = self._capital_room()
        except Exception:
            log.exception("bucket.capital_room_failed")
            return 0.0
        return float(v) if v is not None and math.isfinite(v) else math.inf

    def fv_problem(self, fv: FairValue | None, now: datetime) -> str | None:
        if fv is None:
            return "fv_missing"
        if not (math.isfinite(fv.p) and 0.0 <= fv.p <= 1.0 and math.isfinite(fv.confidence)):
            return "fv_invalid"
        if fv.confidence < self.cfg.min_confidence - EPS:
            return "low_confidence"
        if fv.age_s(now) > self.cfg.fv_max_age_s:
            return "fv_stale"
        return None

    def universe(self) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for row in self.mappings.rows():
            ex = row.sig_exchange_id
            if ex not in seen:
                seen.add(ex)
                out.append(ex)
        return out

    # ---------------------------------------------------------------- forecasts

    def _alert(self, level: AlertLevel, title: str, body: str = "") -> None:
        ev = AlertEvent(level=level, title=title, body=body, ts=self.clock.now())
        self.alerts.append(ev)
        log.info("bucket.alert", level=level.value, title=title, body=body)
        if self._bus is not None:
            self._bus.publish_nowait(ev)

    def submit_forecast(self, raw: Mapping[str, Any] | str, *, origin: str = "api",
                        alert_rejection: bool = True) -> dict[str, Any]:
        """Validate + store one forecast (control API / file). Data only: it changes
        where buckets rest at the next plan, never sends an order itself."""
        now = self.clock.now()
        cfg = self.cfg
        try:
            f = parse_forecast(raw, now=now, mappings=self.mappings,
                               max_window_s=cfg.forecast_max_window_s,
                               max_ahead_s=cfg.forecast_max_ahead_s,
                               max_size=cfg.forecast_max_size, origin=origin)
        except ForecastError as exc:
            self.forecasts.rejected += 1
            log.warning("bucket.forecast_rejected", origin=origin, error=str(exc))
            if alert_rejection:
                self._alert(AlertLevel.WARN, "Sweep forecast REJECTED",
                            f"{origin}: {exc}. Nothing changed.")
            return {"ok": False, "error": str(exc)}
        if not self.forecasts.add(f):
            return {"ok": True, "forecast_id": f.forecast_id, "action": "duplicate (ignored)"}
        self.forecasts.received += 1
        self._forced.add(f.exchange_id)
        if self.stopped:
            action = "bucket bot is stopped: stored, no action"
        elif f.active(now, cfg.forecast_lead_s):
            action = (f"active now: will enlarge/pre-position the {f.catch_side.value.upper()} "
                      "bucket at the next plan")
        else:
            lead = f.window_start - timedelta(seconds=cfg.forecast_lead_s)
            action = (f"will pre-position the {f.catch_side.value.upper()} bucket from "
                      f"{lead.astimezone(ET):%H:%M:%S} ET")
        log.info("bucket.forecast", origin=origin, id=f.forecast_id, what=f.describe(),
                 action=action)
        self._alert(AlertLevel.INFO, "Sweep forecast received",
                    f"{f.describe()} ({origin}). Action: {action}.")
        return {"ok": True, "forecast_id": f.forecast_id, "action": action}

    def forecast_confidence(self, exchange_id: str, side: Side,
                            now: datetime | None = None) -> float | None:
        """Highest confidence among the forecasts ACTIVE now (lead included) whose
        sweep we would catch by buying ``side`` on ``exchange_id``; None = none. Read-only:
        this is what the risk manager asks before it applies the high-confidence
        exemption (``RiskManager.set_forecast_confidence``)."""
        fcs = self.forecasts.active(exchange_id, side, now or self.clock.now())
        return max((f.confidence for f in fcs), default=None)

    def high_conf_now(self, key: SideKey, now: datetime) -> bool:
        """True while the exemption is on and ``key`` has an active forecast with
        confidence >= the threshold (the same test the risk manager runs)."""
        thr = self.planner.high_conf_threshold()
        if thr is None:
            return False
        conf = self.forecast_confidence(key[0], key[1], now)
        return conf is not None and conf >= thr

    def _poll_forecast_file(self, now: datetime) -> None:
        if self._tail is None:
            return
        if self._last_forecast_poll is not None and (
                now - self._last_forecast_poll).total_seconds() < self.cfg.forecast_poll_s:
            return
        first = self._last_forecast_poll is None
        self._last_forecast_poll = now
        try:
            lines = self._tail.read_new()
        except OSError as exc:
            log.warning("bucket.forecast_file_failed", error=repr(exc))
            return
        stale = 0
        for ln in lines:
            # Lines already in the file at startup: past windows are expected, so they
            # are counted instead of alerted one by one.
            res = self.submit_forecast(ln, origin="file", alert_rejection=not first)
            if first and not res.get("ok") and "past" in str(res.get("error")):
                stale += 1
        if first and stale:
            log.info("bucket.forecast_file_stale_lines", n=stale)

    def _expire_forecasts(self, now: datetime) -> None:
        # A window opening (lead included) re-evaluates its exchange at once.
        for f in self.forecasts.active_all(now):
            if f.forecast_id not in self._fc_active:
                self._fc_active.add(f.forecast_id)
                self._forced.add(f.exchange_id)
        for f in self.forecasts.prune(now):
            self._fc_active.discard(f.forecast_id)
            self._forced.add(f.exchange_id)
            if f.forecast_id in self.forecasts.acted:
                self.forecasts.acted.discard(f.forecast_id)
                continue
            self.forecasts.expired_no_action += 1
            why = self.forecasts.notes.pop(f.forecast_id, "") or "never funded"
            self._alert(AlertLevel.INFO, "Sweep forecast expired, no action",
                        f"{f.describe()}: {why}.")

    # ---------------------------------------------------------------- events

    def handle_event(self, event: Event) -> None:
        if isinstance(event, FairValueEvent):
            self._dirty.add(event.fair_value.exchange_id)
        elif isinstance(event, BookUpdate):
            ex = event.book.exchange_id
            cur = self.books.get(ex)
            if cur is not None and cur is not event.book:
                self._prev_books[ex] = cur
            self._dirty.add(ex)
        elif isinstance(event, TradeEvent):
            self._on_trade(event)
        elif isinstance(event, KillEvent):
            # Pause, not exit (10-02: every kill used to cost `sigcup enable` + a 9-min
            # restart): the kill switch has cancelled everything (confirmed: our live
            # orders are closed locally, no per-order cancels), place nothing while
            # killed and resume on release.
            if event.active:
                self._kill_pause(f"kill switch engaged ({event.reason})",
                                 cancelled_all=event.cancel_all_confirmed)
            else:
                self._kill_resume(f"kill switch released ({event.reason})")
        elif isinstance(event, PauseEvent):
            scope = event.scope.lower()
            if event.active and scope == "all":
                # Loss stop / risk-crash pause (RiskState.paused): pause, resume on release.
                self._trading_pause(f"paused ({event.scope}: {event.reason})")
            elif event.active and scope in (STRATEGY, *self.key_values):
                self._stop(f"paused ({event.scope}: {event.reason})", AlertLevel.WARN)
        elif isinstance(event, QuarantineEvent):
            self._on_quarantine(event)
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
                self._touch()
        elif isinstance(event, FillEvent):
            self.detector.on_fill(event.fill)
            self._on_fill(event.fill)

    def _trade_is_new(self, t: Trade) -> bool:
        """False for an ``(exchange, trade id)`` already given to the detector: the same
        print can arrive over the feed and from the REST poller (same id, verified
        10-02), in either order. Trades without an id always pass."""
        if t.trade_id is None:
            return True
        k = (t.exchange_id, str(t.trade_id))
        if k in self._seen_trade_set:
            self.dup_trades += 1
            return False
        self._seen_trade_set.add(k)
        self._seen_trade_q.append(k)
        while len(self._seen_trade_q) > max(1, self.cfg.trade_dedupe_keep):
            self._seen_trade_set.discard(self._seen_trade_q.popleft())
        return True

    def on_polled_trades(self, trades: Iterable[Trade]) -> int:
        """Trades the REST poller stored for the first time (feed silent / lagging):
        late, and in no particular order. Returns how many reached the detector.

        Differences from a feed trade: prints are sorted by execution time per exchange
        first (a visit returns them newest first, which would read as a sweep in the
        other direction); the burst direction comes from the fair value, as in the
        offline seed, because the book we hold now is the book AFTER the trade; prints
        older than ``polled_trade_max_age_s`` are left to the next seed. The detector
        groups by execution time and the model stamps the sweep with it, so the hot
        boost only lasts for what is left of the cluster window."""
        cfg = self.cfg
        if not cfg.polled_trades_enabled or self.stopped:
            return 0
        now = self.clock.now()
        n = 0
        for t in sorted(trades, key=lambda t: (t.exchange_id, t.executed_at,
                                               t.sequence if t.sequence is not None else 0)):
            if (now - t.executed_at).total_seconds() > cfg.polled_trade_max_age_s:
                self.polled_too_old += 1
                continue
            if not self._trade_is_new(t):
                continue
            fv = self.fair_values.get(t.exchange_id)
            fair = fv.p if fv is not None and math.isfinite(fv.p) else None
            self.detector.on_print(
                Print(t.exchange_id, t.market_id, float(t.price), float(t.quantity),
                      t.executed_at, fair, t.trade_id),
                pre_state_from(None, None), arrival=now)
            n += 1
        self.polled_trades += n
        return n

    def _on_trade(self, event: TradeEvent) -> None:
        t = event.trade
        if not self._trade_is_new(t):
            return
        fv = self.fair_values.get(t.exchange_id)
        fair = fv.p if fv is not None and math.isfinite(fv.p) else None
        p = Print(t.exchange_id, t.market_id, float(t.price), float(t.quantity), t.executed_at,
                  fair, t.trade_id)
        book = self._prev_books.get(t.exchange_id) or self.books.get(t.exchange_id)
        self.detector.on_print(p, lambda: pre_state_from(book, None),
                               arrival=self.clock.now())

    def _flush_detector(self, now: datetime) -> None:
        for r in self.detector.flush(now):
            ev = event_from_record(r, min_move=self.cfg.model.min_move)
            if ev is None or not self.model.add(ev):
                continue
            self.live_sweeps += 1
            self._forced.add(ev.exchange_id)
            self.refill_at[ev.key] = now + timedelta(seconds=self.cfg.refill_delay_s)
            log.info("bucket.sweep", exchange_id=ev.exchange_id,
                     catch_side=ev.catch_side.value, reach=ev.reach, shares=ev.shares,
                     dollars=ev.dollars, gift=ev.gift,
                     late_s=round((now - ev.ts).total_seconds(), 1),
                     hot=self.model.hot(ev.key, now))

    def _set_record(self, o: BucketOrder, rec: OrderRecord) -> None:
        o.record = rec
        self._touch()
        if rec.status in _CLOSED:
            o.closed = True
        if rec.order_id:
            self._by_order_id[rec.order_id] = o
            # Only this order's parked fills can match now (a parked fill matches by
            # order id alone): replay those, not every parked fill of the account.
            pending = self._pending_fills.pop(rec.order_id, [])
            self._n_pending_fills -= len(pending)
            for f in pending:
                self._on_fill(f)

    def _match_fill(self, fill: Fill) -> BucketOrder | None:
        if fill.order_id:
            return self._by_order_id.get(fill.order_id)
        now = self.clock.now()
        side_price = fill.price if fill.side is Side.YES else round(1 - fill.price, 3)
        for o in self._active:
            if (o.intent.exchange_id == fill.exchange_id and o.intent.side is fill.side
                    and abs(o.intent.price - side_price) < 1e-6 and o.live(now, self._grace)):
                return o
        return None

    def _on_fill(self, fill: Fill) -> None:
        o = self._match_fill(fill)
        if o is None:
            if fill.order_id and fill.order_id not in self._by_order_id and (
                    self._n_pending_fills < 10_000):
                self._pending_fills.setdefault(fill.order_id, []).append(fill)
                self._n_pending_fills += 1
            return
        key = fill.dedupe_key
        if key in self._seen_fills:
            return
        self._seen_fills.add(key)
        qty = float(fill.quantity)
        # Already counted from the exposure book / the reported traded size
        # (``_sync_fills``): this event is the same execution arriving late.
        absorbed = min(qty, o.synth_qty)
        o.synth_qty -= absorbed
        # Never more than the order's size (the same execution can arrive from two
        # sources under different dedupe keys).
        qty = min(qty - absorbed, max(0.0, o.intent.quantity - o.counted_qty))
        if qty <= EPS:
            return
        if abs(qty - float(fill.quantity)) > EPS:
            fill = fill.model_copy(update={"quantity": qty})
        self._count_fill(o, fill, "event")

    def _sync_fills(self, now: datetime) -> None:
        """Count every fill of our orders that no FillEvent delivered (2026-10-02: a
        near-ladder fill found by reconciliation from SIG's REST fills updated the
        exposure book only, so the near test budget never saw it). Sources, per order:
        the shares the exposure book applied (at once), and the traded size SIG
        reported on the ack / an order update (after ``FILL_EVENT_GRACE_S``, so the
        fill event normally wins). Counted at the order's limit price, stamped now.
        Finished orders (out of the live index) are checked every ``FINISHED_SYNC_S``."""
        last = self._finished_synced_at
        finished_too = last is None or (now - last).total_seconds() >= FINISHED_SYNC_S
        if finished_too:
            self._finished_synced_at = now
        for o in self.orders:
            if o.counted_qty >= o.intent.quantity - EPS:
                continue
            if o.ended_at is not None and not finished_too and o.gap_since is None:
                continue
            oid = o.record.order_id if o.record is not None else None
            applied = 0.0
            if oid and self._order_filled is not None:
                try:
                    applied = float(self._order_filled(oid))
                except Exception:  # never crash the loop on a read
                    log.exception("bucket.order_filled_failed", order_id=oid)
            cap = float(o.intent.quantity)
            gap = min(applied, cap) - o.counted_qty
            if gap <= EPS:
                reported = min(o.traded(), cap) - o.counted_qty
                if reported <= EPS:
                    o.gap_since = None
                    continue
                if o.gap_since is None:
                    o.gap_since = now
                if (now - o.gap_since).total_seconds() < FILL_EVENT_GRACE_S:
                    continue
                gap = reported
            o.gap_since = None
            o.synth_qty += gap
            self.fills_from_book += 1
            i = o.intent
            self._count_fill(o, Fill(
                order_id=oid, exchange_id=i.exchange_id, market_id=i.market_id,
                side=i.side, price=i.yes_price, quantity=gap, executed_at=now), "book")

    def _count_fill(self, o: BucketOrder, fill: Fill, source: str) -> None:
        """The one place a fill enters the counters (spend brake, markouts, near
        budget). Callers guarantee each execution gets here once."""
        now = self.clock.now()
        qty = float(fill.quantity)
        cost_ps = fill.price if fill.side is Side.YES else 1 - fill.price
        o.counted_qty += qty
        o.filled_qty = max(o.filled_qty, o.counted_qty)
        o.filled_cost += qty * cost_ps
        self._filled_cost_total += qty * cost_ps
        self._gift_total += qty * o.cand.fair_side - qty * cost_ps
        if o.remaining() <= EPS:
            o.closed = True
        self._touch()
        self.spend.append((max(now, fill.executed_at), qty * cost_ps))
        near = o.ladder == "near"
        manual = o.ladder == "manual"
        if near:
            self.near_refill_at[o.key] = max(now, fill.executed_at) + timedelta(
                seconds=self.cfg.near_refill_delay_s)
        elif manual:
            self._manual_refill_at[o.cand.manual_id] = max(now, fill.executed_at) + timedelta(
                seconds=self.cfg.refill_delay_s)
        else:
            self.refill_at[o.key] = max(now, fill.executed_at) + timedelta(
                seconds=self.cfg.refill_delay_s)
        self._forced.add(o.intent.exchange_id)
        fv_now = self.fair_values.get(fill.exchange_id)
        ref = fv_now.p if fv_now is not None and math.isfinite(fv_now.p) else o.cand.fair
        fair_side = ref if o.intent.side is Side.YES else 1 - ref
        edge = fair_side - cost_ps
        if near:
            # Tracked apart from the deep buckets (own budget, own markout stops).
            self.near_markouts.add(fill, o.intent.side, ref)
            self.near_markouts_long.add(fill, o.intent.side, ref)
            self.near_spend.append((max(now, fill.executed_at), qty * cost_ps))
            held = self.near_held.setdefault(o.key, [0.0, 0.0])
            held[0] += qty
            held[1] += qty * cost_ps
            self.near_fills.append(NearFill(max(now, fill.executed_at), fill.exchange_id,
                                            o.intent.side, o.cand.level, qty,
                                            qty * cost_ps, qty * edge))
        else:
            self._other_cost[o.key] = self._other_cost.get(o.key, 0.0) + qty * cost_ps
            self.markouts.add(fill, o.intent.side, ref)
            mb = self.manual.get(o.cand.manual_id) if manual else None
            if mb is not None:
                mb.fills += 1
                mb.filled_qty += qty
                mb.filled_cost += qty * cost_ps
                mb.gift += qty * edge
                if not mb.refill:
                    mb.done = True
                self._save_manual()
        log.info("bucket.fill", exchange_id=fill.exchange_id, side=o.intent.side.value,
                 qty=qty, price=round(cost_ps, 3), fair=round(ref, 4), edge=round(edge, 4),
                 gift=round(qty * edge, 2), order_id=fill.order_id,
                 ladder=o.ladder or "deep", source=source)
        self._alert(AlertLevel.INFO,
                    f"{'Near-ladder' if near else 'Manual bucket' if manual else 'Bucket'}"
                    f" filled: {o.cand.title} "
                    f"{o.intent.side.value.upper()} "
                    f"{qty:g} @ {cost_ps:.3f}, fair {fair_side:.3f}, edge {edge:+.3f}, "
                    f"gift {qty * edge:,.0f}"
                    + ("" if source == "event" else
                       " (no fill event: counted from the exposure book)"))

    def _drain(self) -> None:
        if self._sub is None:
            return
        while (ev := self._sub.get_nowait()) is not None:
            self.handle_event(ev)

    def _stop(self, reason: str, level: AlertLevel | None = None) -> None:
        if self.stopped:
            return
        self.stopped = True
        self.stop_reason = reason
        log.warning("bucket.stop", reason=reason)
        if level is not None:
            self._alert(level, "Sweep buckets stopped", reason)

    def _kill_pause(self, reason: str, *, cancelled_all: bool = False) -> None:
        """Kill switch engaged: stop placing, keep running, resume on release
        (``_kill_resume``). ``cancelled_all`` (the kill switch's cancel-all confirmed on
        every key): our live orders are already cancelled on SIG, so they are closed
        LOCALLY, no cancel write each (10-03 review: ~700 NOT_FOUND cancels = ~30 min
        of URGENT writes, then drained before anything new after re-enable; anything
        still open is re-adopted or closed by reconciliation). Not confirmed (yet):
        per-order cancels are queued as before (the bot's own cleanup) until the
        confirmed KillEvent closes the rest."""
        self.killed = True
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
            self._request_halt_cancels(KILL_CANCEL)
        log.warning("bucket.kill_paused", reason=reason, cancelled_all=cancelled_all)
        self._alert(AlertLevel.WARN, "Sweep buckets paused (kill switch)",
                    f"{reason}. No new orders; resumes on its own when the kill switch "
                    "is released (no restart needed).")

    def _trading_pause(self, reason: str) -> None:
        """Trading paused (hourly loss stop / risk-crash pause, ``RiskState.paused``):
        like the kill pause, but nobody cancelled our orders, so each live bucket order
        is cancelled (URGENT; the old exit path's ``wind_down`` did the same). Resumes
        on release (``enable`` -> KillEvent(active=False), or ``pause_active`` False)."""
        if self.stopped or self.kill_paused:
            return
        self.kill_paused = True
        self.pause_cause = "pause"
        self.kill_pause_reason = reason
        self._request_halt_cancels(PAUSE_CANCEL)
        log.warning("bucket.trading_paused", reason=reason)
        self._alert(AlertLevel.WARN, "Sweep buckets paused (trading paused)",
                    f"{reason}. No new orders; resumes on its own when trading is "
                    "re-enabled (no restart needed).")

    def _request_halt_cancels(self, reason: str) -> None:
        for o in self.live_orders():
            if not o.cancel_requested:
                o.cancel_requested = True
                o.cancel_reason = reason
        self._touch()

    def _close_by_cancel_all(self) -> int:
        """Mark every live order closed locally: the kill switch's confirmed cancel-all
        cancelled it on SIG (account-wide, after in-flight writes settled)."""
        n = 0
        for o in self.live_orders():
            o.closed = True
            o.cancel_requested = True
            o.cancel_reason = "cancel_all"
            n += 1
        if n:
            self.closed_by_cancel_all += n
            self._touch()
            log.warning("bucket.closed_by_cancel_all", orders=n)
        return n

    def _kill_resume(self, reason: str) -> None:
        self.killed = False
        if not self.kill_paused:
            return
        self.kill_paused = False
        self.pause_cause = ""
        self.kill_pause_reason = ""
        # Halt cancels not sent yet are dropped: the queue must not be drained (one
        # write each) before anything new goes out; normal guards re-judge every order.
        dropped = 0
        for o in self.live_orders():
            if (o.cancel_requested and not o.cancel_sent
                    and o.cancel_reason in (KILL_CANCEL, PAUSE_CANCEL)):
                o.cancel_requested = False
                o.cancel_reason = ""
                dropped += 1
        self._touch()
        self._forced.update(ex for ex, _ in self.cands)  # re-evaluate everything at once
        log.warning("bucket.kill_resumed", reason=reason, dropped_cancels=dropped)
        self._alert(AlertLevel.INFO, "Sweep buckets resumed", reason)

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
            log.exception("bucket.kill_poll_failed")
            return
        if active and self.pause_cause != "kill":
            self._kill_pause("kill switch engaged (state polled)")
        elif paused and not active and not self.kill_paused:
            self._trading_pause("trading paused (state polled)")
        elif self.kill_paused and not active and (
                paused is False or (paused is None and self.pause_cause == "kill")):
            self._kill_resume("kill switch released (state polled)")

    def _on_quarantine(self, event: QuarantineEvent) -> None:
        """Reconciliation quarantined an exchange: cancel our resting opening orders
        there (URGENT) so they cannot keep filling; the risk manager already blocks new
        ones (10-03 review)."""
        n = 0
        for o in self.live_orders():
            if (o.intent.exchange_id != event.exchange_id or o.intent.risk_reducing
                    or o.cancel_sent):
                continue
            o.cancel_requested = True
            o.cancel_reason = QUARANTINE_CANCEL
            n += 1
        self.quarantine_cancels += n
        self._touch()
        log.warning("bucket.quarantine_cancels", exchange_id=event.exchange_id, orders=n)

    def _check_markouts(self, now: datetime) -> None:
        self.markouts.update(now, self.fair_values)
        measured = self.markouts.measured()
        mean = self.markouts.mean()
        if (not self.stopped and len(measured) >= self.cfg.markout_min_fills
                and mean is not None and mean < self.cfg.markout_stop_below):
            self._stop(f"markout guard: mean 5-min markout {mean:+.3f} over "
                       f"{len(measured)} fills")
            self._alert(AlertLevel.CRITICAL, "Sweep buckets markout guard tripped",
                        f"Mean 5-minute fair-value markout {mean:+.3f} across "
                        f"{len(measured)} fills (limit {self.cfg.markout_stop_below:+.2f}). "
                        "Bot stopped and is cancelling its buckets: the sweepers seem "
                        "to know better.")

    # ---------------------------------------------------------------- planning

    def _side_inputs(self, ex: str, now: datetime,
                     own: Mapping[SideKey, Mapping[float, float]]) -> list[SideInput] | str:
        row = self.mappings.get(ex)
        if row is None or not self.mappings.is_verified(ex):
            return "mapping_not_verified"
        party = self.mappings.party(ex)
        if party is None or d_sign_for(party, Side.YES) is None:
            return "party_unknown"
        fv = self.fair_values.get(ex)
        problem = self.fv_problem(fv, now)
        if problem is not None or fv is None:
            return problem or "fv_missing"
        book = self.books.get(ex)
        out = []
        for side in (Side.YES, Side.NO):
            key = (ex, side)
            out.append(SideInput(ex, row.sig_market_id, row.title, side, fv.p, fv.confidence,
                                 book, own.get(key, {}), self.current_price(key, now),
                                 d_sign_for(party, side) or 0))
        return out

    def _refresh_candidates(self, now: datetime, cash: float) -> bool:
        """Re-evaluate forced exchanges, then dirty ones, then stale ones (budgeted per
        tick). Returns True if anything changed."""
        cfg = self.cfg
        universe = self.universe()
        n_keys = 2 * max(1, len(universe))
        stale_before = now - timedelta(seconds=cfg.replan_s)
        forced = [ex for ex in universe if ex in self._forced]
        dirty = [ex for ex in universe if ex in self._dirty and ex not in self._forced
                 and (self._evaluated_at.get(ex) is None
                      or now - self._evaluated_at[ex] >= timedelta(seconds=2))]
        stale = sorted((ex for ex in universe if ex not in self._forced
                        and ex not in self._dirty
                        and (self._evaluated_at.get(ex) is None
                             or self._evaluated_at[ex] <= stale_before)),
                       key=lambda e: self._evaluated_at.get(e, datetime.min.replace(
                           tzinfo=now.tzinfo)))
        budget = max(cfg.side_evals_per_tick // 2, 1)
        todo = forced + dirty[:max(0, budget - len(forced))]
        todo += stale[:max(0, budget - len(todo))]
        if not todo:
            return False
        own = self.own_levels(now)
        for ex in todo:
            self._forced.discard(ex)
            self._dirty.discard(ex)
            self._evaluated_at[ex] = now
            sis = self._side_inputs(ex, now, own)
            for side in (Side.YES, Side.NO):
                self.cands.pop((ex, side), None)
            if isinstance(sis, str):
                for side in (Side.YES, Side.NO):
                    self.cand_skips[(ex, side)] = sis
                continue
            for si in sis:
                res = self.planner.best(si, cash=cash, now=now, n_keys=n_keys)
                if isinstance(res, str):
                    self.cand_skips[si.key] = res
                    for f in self.forecasts.active(ex, si.side, now):
                        self.forecasts.notes[f.forecast_id] = res
                else:
                    self.cands[si.key] = res
                    self.cand_skips.pop(si.key, None)
        # Drop candidates for exchanges no longer in the universe.
        uni = set(universe)
        for k in [k for k in self.cands if k[0] not in uni]:
            del self.cands[k]
        return True

    def _budget(self, now: datetime, cash: float) -> float:
        mult = self.cfg.max_total_resting_cash_multiple
        cap = mult * cash if math.isfinite(mult) else math.inf  # inf * 0 cash would be nan
        return min(cap, self.open_notional(now, near=False) + self.capital_room())

    def _plan_forecast_ladders(self, now: datetime, cash: float) -> None:
        """(Re-)plan the forecast ladder of every side with an active forecast that has
        a ``max_price``: at most every ``forecast_ladder_replan_s`` per side, at once
        when its set of forecasts changes. Sides without one lose their plan."""
        cfg = self.cfg
        if not cfg.forecast_ladder_enabled:
            return
        active: dict[SideKey, list[str]] = {}
        for f in self.forecasts.active_all(now):
            if f.reach_price() is not None:
                active.setdefault(f.catch_key, []).append(f.forecast_id)
        for key in [k for k in self.fc_plans if k not in active]:
            del self.fc_plans[key]
            self._fc_plan_meta.pop(key, None)
        own: dict[SideKey, dict[float, float]] | None = None
        for key, id_list in active.items():
            ids = tuple(sorted(id_list))
            meta = self._fc_plan_meta.get(key)
            if meta is not None and meta[1] == ids and (
                    now - meta[0]).total_seconds() < cfg.forecast_ladder_replan_s:
                continue
            if own is None:
                own = self.own_levels(now)
            ex, side = key
            sis = self._side_inputs(ex, now, own)
            plan: list[Candidate] = []
            if isinstance(sis, str):
                for fid in ids:
                    self.forecasts.notes[fid] = sis
            else:
                si = next(x for x in sis if x.side is side)
                mid = sig_mid(si.book, own.get((ex, Side.YES)), own.get((ex, Side.NO)),
                              cfg.near_max_mid_spread)
                plan = self.planner.forecast_ladder(si, cash=cash, now=now, mid=mid)
            self.fc_plans[key] = plan
            self._fc_plan_meta[key] = (now, ids)

    def _fund_forecast_ladders(self, budget: float) -> float:
        """Fund the planned ladders (high-confidence first, then by EV), each deepest
        level first, inside ``budget``. Returns the budget left for the deep buckets."""
        self.fc_targets = {}
        remaining = max(0.0, budget)
        plans = [(k, p) for k, p in self.fc_plans.items() if p]
        plans.sort(key=lambda kp: (not kp[1][0].high_conf, -sum(c.ev_h for c in kp[1])))
        for key, plan in plans:
            funded: list[Candidate] = []
            for c in sorted(plan, key=lambda c: c.price):
                if c.cost > remaining + EPS:
                    q = math.floor(remaining / c.price + EPS) if c.price > 0 else 0
                    if q < 1 or q * c.price < self.cfg.forecast_ladder_min_level_cost - EPS:
                        continue
                    c = c.scaled_to(q)
                remaining -= c.cost
                funded.append(c)
            if funded:
                self.fc_targets[key] = funded
            else:
                for fid in plan[0].forecast_ids:
                    self.forecasts.notes[fid] = f"ladder unfunded (budget {budget:,.0f})"
        return remaining

    def _allocate(self, now: datetime, cash: float) -> None:
        budget = self._budget(now, cash)
        self.last_budget = budget
        keep = {o.key for o in self.live_orders(now)
                if not o.cancel_requested and not o.ladder}
        self._plan_forecast_ladders(now, cash)
        # A side with a forecast ladder is not also given a deep bucket.
        laddered = {k for k, p in self.fc_plans.items() if p}
        if laddered:
            budget = self._fund_forecast_ladders(budget)
        else:
            self.fc_targets = {}
        funded, unfunded = self.planner.allocate(
            [c for c in self.cands.values() if c.key not in laddered] if laddered
            else self.cands.values(), budget=budget, keep=keep)
        self.targets = {c.key: c for c in funded}
        self.unfunded = unfunded
        for c in unfunded:
            for fid in c.forecast_ids:
                self.forecasts.notes[fid] = (f"unfunded (EV/h {c.ev_h:,.0f}, budget "
                                             f"{budget:,.0f})")

    def _spend_last_hour(self, now: datetime) -> float:
        cutoff = now - timedelta(hours=1)
        while self.spend and self.spend[0][0] < cutoff:
            self.spend.popleft()
        return sum(c for _, c in self.spend)

    def _check_brake(self, now: datetime, cash: float | None) -> bool:
        spent = self._spend_last_hour(now)
        on = cash is not None and spent > self.cfg.max_spend_per_hour_frac * (
            max(cash, 0.0) + spent) + EPS and spent > 0
        if on and not self.brake:
            self._alert(AlertLevel.WARN, "Sweep buckets spend brake ON",
                        f"Bucket fills spent {spent:,.0f} in the last hour, over "
                        f"{self.cfg.max_spend_per_hour_frac:.0%} of cash + spend "
                        f"(cash {cash or 0:,.0f}). No new buckets until it falls back.")
        elif not on and self.brake:
            self._alert(AlertLevel.INFO, "Sweep buckets spend brake off", "")
        self.brake = on
        return on

    def _scan_guards(self, now: datetime) -> None:
        cfg = self.cfg
        for o in self.live_orders(now):
            if o.cancel_requested:
                continue
            ex = o.intent.exchange_id
            reason: str | None = None
            if not self.mappings.is_verified(ex):
                reason = "mapping_not_verified"
            else:
                fv = self.fair_values.get(ex)
                reason = self.fv_problem(fv, now)
                if reason is None and fv is not None and o.ladder not in (
                        "near", "manual") and abs(
                        fv.p - o.cand.fair) >= cfg.reprice_fv_move - EPS:
                    reason = "fv_moved"
                if reason is None and o.cand.high_conf and not self.high_conf_now(o.key, now):
                    # Placed under the high-confidence exemption, which no longer holds
                    # (window over / switched off): cancel; the next plan re-places a
                    # bucket inside the normal caps. Checked here, not in the plan
                    # cancels, so it also happens when nothing is targeted.
                    reason = "high_conf_ended"
            if reason is not None:
                o.cancel_requested = True
                o.cancel_reason = reason
                self._forced.add(ex)

    def _mark_plan_cancels(self, now: datetime) -> None:
        """Resting buckets whose side lost its target, or whose target moved price."""
        min_age = timedelta(seconds=self.cfg.reprice_min_age_s)
        for o in self.live_orders(now):
            if o.cancel_requested or o.ladder or now - o.placed_at < min_age:
                continue
            t = self.targets.get(o.key)
            if t is None:
                # Only when the side was re-evaluated: a stale cache never cancels.
                if o.key in self.cands or o.key in self.cand_skips:
                    o.cancel_requested, o.cancel_reason = True, "not_funded"
            elif abs(t.price - o.price) > EPS:
                o.cancel_requested, o.cancel_reason = True, f"reprice {o.price}->{t.price}"
            elif (o.cand.forecast_ids and not t.forecast_ids
                  and not any(f in self.forecasts.items for f in o.cand.forecast_ids)):
                # Window over: revert to the base bucket (re-placed at base size).
                o.cancel_requested, o.cancel_reason = True, "forecast_ended"

    def _mark_ladder_cancels(self, now: datetime) -> None:
        """Forecast-ladder orders whose level is no longer planned (window over,
        re-planned elsewhere), and deep buckets on a side a forecast ladder took over.
        No-op while there is no forecast ladder and no forecast-ladder order."""
        min_age = timedelta(seconds=self.cfg.reprice_min_age_s)
        laddered = {k for k, p in self.fc_plans.items() if p}
        for o in self.live_orders(now):
            if o.cancel_requested or o.ladder in ("near", "manual"):
                continue
            if o.ladder == "forecast":
                if o.key not in laddered:
                    o.cancel_requested, o.cancel_reason = True, "forecast_ended"
                elif now - o.placed_at >= min_age and not any(
                        abs(c.price - o.price) < EPS for c in self.fc_targets.get(o.key, ())):
                    o.cancel_requested, o.cancel_reason = True, "ladder_replanned"
            elif o.key in laddered and now - o.placed_at >= min_age:
                o.cancel_requested, o.cancel_reason = True, "forecast_ladder"

    # ---------------------------------------------------------------- near ladder

    def near_resting_cost(self, now: datetime) -> float:
        return self.open_notional(now, near=True)

    def near_spent_last_hour(self, now: datetime) -> float:
        cutoff = now - timedelta(hours=1)
        while self.near_spend and self.near_spend[0][0] < cutoff:
            self.near_spend.popleft()
        return sum(c for _, c in self.near_spend)

    def near_open_cost(self) -> float:
        """Cost of near-ladder fills still held. With ``position_qty`` wired: per side,
        the near cost scaled by min(1, shares now held on that side / near shares
        bought) (shares bought there by other means count as ours: stricter). Not
        wired, or a failing read: every near fill counts as held.

        Second bound, needing no fill event (``position_cost`` wired): on every side
        that carried a near ladder this session, the cost we hold there now minus what
        we held when its first near order went out and minus our own non-near fills
        since. Per side the larger of the two counts, so a lost fill still uses the
        budget."""
        counted: dict[SideKey, float] = {}
        for (ex, side), (qty, cost) in self.near_held.items():
            share = 1.0
            if self._position_qty is not None and qty > EPS:
                try:
                    pos = float(self._position_qty(ex))
                    held = max(0.0, pos if side is Side.YES else -pos)
                    if math.isfinite(held):
                        share = min(1.0, held / qty)
                except Exception:  # unknown = still held
                    log.exception("bucket.position_qty_failed", exchange_id=ex)
            counted[(ex, side)] = cost * share
        if self._position_cost is not None:
            for key, base in self._near_base.items():
                try:
                    pos = float(self._position_cost(key[0], key[1]))
                except Exception:  # unknown = the fill-based figure stands
                    log.exception("bucket.position_cost_failed", exchange_id=key[0])
                    continue
                if math.isfinite(pos):
                    extra = pos - base - self._other_cost.get(key, 0.0)
                    counted[key] = max(counted.get(key, 0.0), extra)
        return sum(counted.values())

    def _check_near_budget(self, now: datetime) -> bool:
        """TEST BUDGET: True (paused) while near fills in the last hour or near cost
        still held are at/over their limits. Alerts on every change."""
        cfg = self.cfg
        spent = self.near_spent_last_hour(now)
        held = self.near_open_cost()
        why = ""
        if spent >= cfg.near_max_filled_cost_per_hour - EPS:
            why = (f"near-ladder fills cost {spent:,.0f} in the last hour (limit "
                   f"{cfg.near_max_filled_cost_per_hour:,.0f})")
        elif held >= cfg.near_max_open_position_cost - EPS:
            why = (f"near-ladder positions still held cost {held:,.0f} (limit "
                   f"{cfg.near_max_open_position_cost:,.0f})")
        if why and not self.near_paused:
            self._alert(AlertLevel.WARN, "Near ladder TEST BUDGET reached",
                        f"{why}. The near ladder is cancelling its orders and places "
                        "nothing until it is back under. Deep buckets are not affected.")
        elif not why and self.near_paused:
            self._alert(AlertLevel.INFO, "Near ladder back under its test budget",
                        f"last hour {spent:,.0f}, held {held:,.0f}: placing again.")
        self.near_paused = bool(why)
        self.near_pause_reason = why
        return self.near_paused

    def _check_near_markouts(self, now: datetime) -> None:
        """Per exchange: mean fair-value markout of its near fills < 0 after >=
        ``near_markout_min_fills`` measured fills -> off on that exchange for the
        session. Near-wide: the deep guard's thresholds -> the near ladder is off."""
        cfg = self.cfg
        self.near_markouts.update(now, self.fair_values)
        self.near_markouts_long.update(now, self.fair_values)
        by_ex: dict[str, list[float]] = {}
        for t in self.near_markouts.measured():
            assert t.markout is not None
            by_ex.setdefault(t.fill.exchange_id, []).append(t.markout)
        for ex, ms in by_ex.items():
            mean = sum(ms) / len(ms)
            if (ex not in self.near_stopped_ex and len(ms) >= cfg.near_markout_min_fills
                    and mean < -EPS):
                why = f"mean 5-min markout {mean:+.3f} over {len(ms)} near fills"
                self.near_stopped_ex[ex] = why
                self._alert(AlertLevel.WARN, f"Near ladder stopped on exchange {ex}",
                            f"{why}: fair value moved against our near-ladder fills "
                            "there. No near ladder on that exchange for the rest of the "
                            "session; its orders are being cancelled.")
        allm = [m for ms in by_ex.values() for m in ms]
        if (not self.near_halted and len(allm) >= cfg.markout_min_fills
                and sum(allm) / len(allm) < cfg.markout_stop_below):
            mean = sum(allm) / len(allm)
            self.near_halted = True
            self.near_halt_reason = (f"near markout guard: mean 5-min markout {mean:+.3f} "
                                     f"over {len(allm)} fills")
            self._alert(AlertLevel.CRITICAL, "Near ladder markout guard tripped",
                        f"{self.near_halt_reason} (limit {cfg.markout_stop_below:+.2f}). "
                        "The near ladder is off for the session and cancelling its "
                        "orders. Deep buckets keep running.")

    def _near_off_reason(self) -> str:
        """Why the near ladder is OFF (its orders are cancelled): markout halt or the
        test budget. '' = on."""
        if self.near_halted:
            return self.near_halt_reason
        if self.near_paused:
            return "test budget: " + self.near_pause_reason
        return ""

    def _near_hold_reason(self, cash: float | None, braked: bool) -> str:
        """Why the near ladder places nothing NEW (resting orders stay, like the deep
        buckets'): cash unknown / too low, or the spend brake."""
        if cash is None or cash < self.cfg.min_cash:
            return "cash unknown or below the minimum"
        if braked:
            return "spend brake"
        return ""

    def _near_rank(self, ex: str, sides: Mapping[SideKey, Sequence[Candidate]],
                   book: OrderBook | None, own: Mapping[SideKey, Mapping[float, float]]
                   ) -> tuple[float, float]:
        """(gift the model saw on the sides we would ladder, competitor depth within
        ``near_thin_window`` of fair on those sides)."""
        gift = depth = 0.0
        for key, levels in sides.items():
            gift += sum(e.gift for e in self.model.events(key))
            fs = levels[0].fair_side
            px = round_to_tick(max(MIN_PRICE, fs - self.cfg.near_thin_window), "down")
            depth += depth_ahead(book, key[1], px, own.get(key)).shares
        return gift, depth

    def _plan_near(self, now: datetime, cash: float | None, braked: bool) -> None:
        """Near-ladder targets (at most every ``near_replan_s``): the levels of
        ``near_ladder_levels`` on up to ``near_max_exchanges`` exchanges, chosen by the
        gift the sweep model saw on that exchange+side, then by the thinnest book near
        fair; an exchange already carrying a ladder keeps its place among equals."""
        cfg = self.cfg
        if not cfg.near_ladder_enabled:
            return
        self._check_near_markouts(now)
        self._check_near_budget(now)
        self.near_hold = self._near_hold_reason(cash, braked)
        if self._near_off_reason():
            self.near_targets = {}
            self.near_exchanges = []
            self._near_planned_at = None
            return
        if self._near_planned_at is not None and (
                now - self._near_planned_at).total_seconds() < cfg.near_replan_s:
            return
        self._near_planned_at = now
        own = self.own_levels(now)
        carriers = {o.intent.exchange_id for o in self.live_orders(now)
                    if o.ladder == "near" and not o.cancel_requested}
        found: dict[str, dict[SideKey, list[Candidate]]] = {}
        rank: dict[str, tuple[int, int, float, float]] = {}
        for ex in self.universe():
            if ex in self.near_stopped_ex:
                continue
            sis = self._side_inputs(ex, now, own)
            if isinstance(sis, str) or not sis or sis[0].book is None:
                continue  # unverified / stale / low-confidence FV, or no book seen yet
            book = sis[0].book
            mid = sig_mid(book, own.get((ex, Side.YES)), own.get((ex, Side.NO)),
                          cfg.near_max_mid_spread)
            sides: dict[SideKey, list[Candidate]] = {}
            for si in sis:
                levels = near_ladder_levels(cfg, si.side, si.fair, mid)
                if levels:
                    sides[si.key] = [self._near_candidate(si, lv, now) for lv in levels]
            if not sides:
                continue
            gift, depth = self._near_rank(ex, sides, book, own)
            found[ex] = sides
            rank[ex] = (0 if gift > 0 else 1, 0 if ex in carriers else 1, -gift, depth)
        chosen = sorted(found, key=lambda e: rank[e])[:max(0, cfg.near_max_exchanges)]
        self.near_exchanges = chosen
        self.near_targets = {k: v for ex in chosen for k, v in found[ex].items()}

    def _near_candidate(self, si: SideInput, lv: NearLevel, now: datetime) -> Candidate:
        ahead = depth_ahead(si.book, si.side, lv.price, si.own)
        return Candidate(
            si.exchange_id, si.market_id, si.title, si.side, lv.price, lv.qty, si.fair,
            si.confidence, lv.through_fair, ahead.shares, ahead.cost, 0.0, 0.0, 0.0, 0.0,
            d_sign=si.d_sign, computed_at=now, ladder="near", level=lv.idx,
            ref_side=lv.ref_side)

    def _mark_near_cancels(self, now: datetime, off: str) -> None:
        """Near orders to cancel: the ladder is off (``off``: test budget, markout
        halt) or its exchange is stopped/dropped; < ``near_cancel_edge`` through
        our CURRENT fair (at once); the level is gone or its reference moved >=
        ``near_reprice_ref_move`` AND the order is >= ``near_reprice_min_age_s`` old."""
        cfg = self.cfg
        old = timedelta(seconds=cfg.near_reprice_min_age_s)
        for o in self.live_orders(now):
            if o.ladder != "near" or o.cancel_requested:
                continue
            ex = o.intent.exchange_id
            reason = ""
            if off:
                reason = f"stop: near ladder off ({off})"
            elif ex in self.near_stopped_ex:
                reason = "stop: near markout stop on this exchange"
            elif o.key not in self.near_targets:
                reason = "near_dropped"
            else:
                fv = self.fair_values.get(ex)
                if fv is not None and math.isfinite(fv.p):
                    fs = fv.p if o.intent.side is Side.YES else 1.0 - fv.p
                    if fs - o.price < cfg.near_cancel_edge - EPS:
                        reason = "near_edge_gone"
                if not reason and now - o.placed_at >= old:
                    t = next((c for c in self.near_targets[o.key]
                              if c.level == o.cand.level), None)
                    if t is None:
                        reason = "near_level_gone"
                    elif (t.ref_side is not None and o.cand.ref_side is not None
                          and abs(t.ref_side - o.cand.ref_side)
                          >= cfg.near_reprice_ref_move - EPS
                          and abs(t.price - o.price) > EPS):
                        reason = "near_reprice"
            if reason:
                o.cancel_requested, o.cancel_reason = True, reason

    def near_placements(self, now: datetime) -> list[tuple[Candidate, int]]:
        """Missing near-ladder levels to send now (one batch = one write), in exchange
        rank order, inside the resting cap and the capital-at-risk room; nothing once
        the test budget is used up. Levels keep their full size until then, so the
        budget is "reached" by a fill (pause + alert), never silently approached. A
        level with any live order (even one being cancelled) is left alone, so a level
        never rests twice."""
        cfg = self.cfg
        if not self.near_targets or self.near_hold:
            return []
        have = {(o.key, o.cand.level) for o in self.live_orders(now) if o.ladder == "near"}
        room = min(
            cfg.near_max_resting_cost - self.near_resting_cost(now),
            self.capital_room())
        if min(cfg.near_max_filled_cost_per_hour - self.near_spent_last_hour(now),
               cfg.near_max_open_position_cost - self.near_open_cost()) <= EPS:
            return []
        races = (_LazyRaceRooms(self._race_rooms) if self._race_rooms is not None
                 else None)
        out: list[tuple[Candidate, int]] = []
        for ex in self.near_exchanges:
            for side in (Side.YES, Side.NO):
                key = (ex, side)
                levels = self.near_targets.get(key)
                if not levels:
                    continue
                cd = self.near_cooldown.get(key)
                if cd is not None and now < cd[0]:
                    continue
                ra = self.near_refill_at.get(key)
                if ra is not None and now < ra:
                    continue
                for c in levels:
                    if (key, c.level) in have:
                        continue
                    q = min(c.qty, math.floor(max(0.0, room) / c.price + EPS))
                    if races is not None and q >= 1:
                        rq = races.max_qty(ex, side, c.price)
                        if math.isfinite(rq) and rq < q:
                            q = max(0, int(rq))  # race at/near its cap in this direction
                            self.race_capped += 1
                    if q < 1 or q * c.price < min(cfg.min_bucket_cost, c.cost) * 0.5 - EPS:
                        continue
                    if races is not None:
                        races.take(ex, side, c.price, q)
                    room -= q * c.price
                    out.append((c, int(q)))
        return out

    NEAR_PACED_CANCELS = frozenset({"near_reprice", "near_level_gone", "near_dropped"})

    def cancel_queue(self, now: datetime) -> list[BucketOrder]:
        q = [o for o in self.live_orders(now) if o.cancel_requested and not o.cancel_sent
             and o.record is not None and o.record.order_id]
        if q and not self.near_pacer.ready(now):
            # Near-ladder re-pricing is paced apart (24 writes/min for ALL bots).
            q = [o for o in q if o.cancel_reason not in self.NEAR_PACED_CANCELS]
        urgent = ("fv_stale", "fv_missing", "fv_invalid", "low_confidence",
                  "mapping_not_verified", "fv_moved", "near_edge_gone",
                  "manual_edge_gone", "manual_removed", QUARANTINE_CANCEL, PAUSE_CANCEL)

        def prio(o: BucketOrder) -> tuple[int, float]:
            return (0 if o.cancel_reason in urgent or o.cancel_reason.startswith("stop")
                    else 2 if o.cancel_reason in self.NEAR_PACED_CANCELS
                    else 1, -o.open_notional(now, self._grace))

        return sorted(q, key=prio)

    async def _cancel_one(self, o: BucketOrder, now: datetime, lane: Lane | None = None) -> None:
        assert o.record is not None and o.record.order_id is not None
        lane = lane or self.lane_for(o.intent.bot) or self.lanes[0]
        o.cancel_sent = True
        self._used(lane, now)
        self.cancels_sent += 1
        if o.cancel_reason in self.NEAR_PACED_CANCELS:
            self.near_pacer.record(now)
        reason = f"bucket: {o.cancel_reason or 'stop'}"
        try:
            ok = await lane.gateway.cancel_order(o.record.order_id, reason=reason)
        except Exception as exc:  # never crash the loop on a cancel
            log.error("bucket.cancel_failed", order_id=o.record.order_id, error=repr(exc))
            ok = False
        log.info("bucket.cancel", order_id=o.record.order_id, exchange_id=o.intent.exchange_id,
                 side=o.intent.side.value, reason=reason, cancelled=ok, key=lane.key.value)
        if ok:
            o.closed = True
            self._touch()

    def placements(self, now: datetime, *, high_conf_only: bool = False
                   ) -> list[tuple[Candidate, int]]:
        """(target, order qty) to send now: missing size at each target price, split by
        the per-order cost cap; highest EV first. High-confidence forecast buckets (Nate
        10-02; re-checked against the forecast store here) go first, are not trimmed to
        the race room and are split by ``high_conf_max_order_cost`` instead;
        ``high_conf_only`` (spend brake on) sends nothing else."""
        cfg = self.cfg
        out: list[tuple[Candidate, int]] = []
        # Deep buckets + funded forecast-ladder levels (deepest level first per ladder).
        fc_ev = {k: sum(c.ev_h for c in lv) for k, lv in self.fc_targets.items()}
        all_targets = list(self.targets.values()) + [
            c for lv in self.fc_targets.values() for c in lv]
        if not all_targets:
            return out
        cap = self.order_cost_cap()
        live = [o for o in self.live_orders(now) if not o.cancel_requested]
        races = (_LazyRaceRooms(self._race_rooms) if self._race_rooms is not None
                 else None)
        exempt = {t.key for t in all_targets
                  if t.high_conf and self.high_conf_now(t.key, now)}
        refilled: set[SideKey] = set()

        def order(c: Candidate) -> tuple[bool, float, float]:
            if c.ladder:
                return (c.key not in exempt, -fc_ev.get(c.key, c.ev_h), c.price)
            return (c.key not in exempt, -c.ev_h, 0.0)

        for t in sorted(all_targets, key=order):
            hc = t.key in exempt
            if (high_conf_only or t.high_conf) and not hc:
                # Spend brake on, or a target sized under an exemption that just ended:
                # wait for the re-plan instead of sending it under the normal caps.
                continue
            cd = self.cooldown.get(t.key)
            if cd is not None and now < cd[0]:
                continue
            ra = self.refill_at.get(t.key)
            if ra is not None and t.key not in refilled:
                if now < ra:
                    continue
                del self.refill_at[t.key]
                refilled.add(t.key)
            resting = sum(o.remaining() for o in live
                          if o.key == t.key and abs(o.price - t.price) < EPS
                          and o.ladder == t.ladder)
            missing = t.qty - resting
            if resting > EPS and missing < max(1.0, cfg.topup_frac * t.qty):
                continue
            q = math.floor(missing + EPS)
            rq = (races.max_qty(t.exchange_id, t.side, t.price)
                  if races is not None and q >= 1 else math.inf)
            if not hc and math.isfinite(rq) and rq < q:
                q = max(0, int(rq))  # race at/near its cap in this direction
                self.race_capped += 1
            floor = (cfg.forecast_ladder_min_level_cost if t.ladder
                     else cfg.min_bucket_cost * 0.5)
            if q < 1 or q * t.price < floor - EPS:
                continue
            if races is not None:
                # An exempt bucket uses up whatever race room is left, so later
                # (non-exempt) targets in the same race are trimmed in this pass too.
                races.take(t.exchange_id, t.side, t.price,
                           min(q, int(rq)) if hc and math.isfinite(rq) else q)
            out.extend((t, part) for part in split_qty(
                q, t.price, cfg.high_conf_max_order_cost if hc else cap))
        return out

    def _intent(self, c: Candidate, qty: int, now: datetime, key: KeyName) -> OrderIntent:
        where = (f"one tick ahead of {c.front_of:.3f}" if c.front_of is not None
                 else f"{c.ahead_shares:,.0f} sh ahead")
        fc = f", forecast x{len(c.forecast_ids)}" if c.forecast_ids else ""
        if c.high_conf:
            fc += " HIGH-CONF (per-order/per-race caps exempt, Nate 10-02)"
        ttl = timedelta(seconds=self.cfg.order_ttl_s)
        if c.ladder == "manual":
            min_edge = self.cfg.manual_min_through
            mb = self.manual.get(c.manual_id)
            if mb is not None:
                ttl = max(timedelta(seconds=5), min(ttl, mb.expires_at - now))
            reason = (f"bucket manual {c.manual_id}: {c.through:.3f} through fair "
                      f"{c.fair:.3f}, {where} (Nate 10-02: operator-placed deep bucket)")
        elif c.ladder == "near":
            # Near ladder (Nate 10-02 overnight test): >= near_min_through_fair through
            # OUR fair; the risk manager re-checks that against the live fair value.
            min_edge = self.cfg.near_min_through_fair
            reason = (f"bucket near-ladder L{c.level}: {c.through:.3f} through fair "
                      f"{c.fair:.3f}, reference {c.ref_side or 0.0:.3f} (side), {where}")
        else:
            min_edge = (self.cfg.forecast_ladder_min_through if c.ladder
                        else self.cfg.min_through)
            reason = (f"bucket{' forecast-ladder' if c.ladder else ''}: {c.through:.3f} "
                      f"through fair {c.fair:.3f}, {where}, "
                      f"EV/h {c.ev_h:,.0f}{' hot' if c.hot else ''}{fc}")
        return OrderIntent(
            bot=key, strategy=STRATEGY, speed=Speed.FAST, exchange_id=c.exchange_id,
            market_id=c.market_id, side=c.side, action=Action.BUY, quantity=qty,
            price=c.price, expiration=now + ttl,
            fair_value=c.fair, min_edge=min_edge, reason=reason, created_at=now)

    async def place_batch(self, items: Sequence[tuple[Candidate, int]], now: datetime,
                          lane: Lane | None = None) -> None:
        if not items:
            return
        lane = lane or self.lanes[0]
        intents = [self._intent(c, q, now, lane.key) for c, q in items]
        if self._position_cost is not None:
            for c, _ in items:
                if c.ladder == "near" and c.key not in self._near_base:
                    # What we hold on that side BEFORE its first near order (not ours
                    # to count against the near budget). Unknown = 0 (stricter).
                    try:
                        base = float(self._position_cost(c.exchange_id, c.side))
                    except Exception:
                        log.exception("bucket.position_cost_failed",
                                      exchange_id=c.exchange_id)
                        base = 0.0
                    self._near_base[c.key] = base if math.isfinite(base) else 0.0
                    # Only non-near fills from here on are subtracted from the bound.
                    self._other_cost[c.key] = 0.0
        self.high_conf_orders += sum(1 for c, _ in items if c.high_conf)
        self._used(lane, now)
        self.batches_sent += 1
        for c, _ in items:
            for fid in c.forecast_ids:
                if fid not in self.forecasts.acted and fid in self.forecasts.items:
                    self.forecasts.acted.add(fid)
                    f = self.forecasts.items[fid]
                    self._alert(AlertLevel.INFO, "Sweep forecast acted on",
                                f"{f.describe()}: {c.side.value.upper()} bucket "
                                f"{c.qty:,} @ {c.price:.3f} ({c.through:.2f} through fair, "
                                f"{c.ahead_shares:,.0f} sh ahead, EV/h {c.ev_h:,.0f}).")
        try:
            results = await lane.gateway.submit_batch(intents)
        except Exception as exc:
            log.exception("bucket.submit_failed")
            self._alert(AlertLevel.WARN, "Bucket batch outcome unknown",
                        f"{len(intents)} orders; counted as resting until they expire: "
                        f"{exc!r}")
            for (c, _), intent in zip(items, intents, strict=True):
                self._track(BucketOrder(intent=intent, cand=c, placed_at=now))
            return
        for (c, _), intent, (decision, record) in zip(items, intents, results, strict=True):
            self._handle_result(c, intent, decision, record, now, lane.pacer)

    def _track(self, o: BucketOrder) -> None:
        self.orders.append(o)
        self._active.append(o)
        self._orders_total += 1
        self._touch()
        if o.record is not None:
            self._by_key[str(o.record.idempotency_key)] = o
            self._set_record(o, o.record)

    def _cool(self, key: SideKey, now: datetime, seconds: float, why: str,
              near: bool = False, manual_id: str = "") -> None:
        # A rejected near-ladder order pauses the near ladder on that side only; a
        # rejected manual bucket pauses that manual bucket only.
        until = (now + timedelta(seconds=seconds), why)
        if manual_id:
            self.manual_cooldown[manual_id] = until
            return
        (self.near_cooldown if near else self.cooldown)[key] = until

    def _handle_result(self, c: Candidate, intent: OrderIntent, decision: RiskDecision,
                       record: OrderRecord | None, now: datetime, pacer: WritePacer) -> None:
        cfg = self.cfg
        near = c.ladder == "near"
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
                self._cool(c.key, now, cfg.reject_cooldown_s, label, near, c.manual_id)
            elif RejectReason.RATE_LIMIT in reasons:
                pacer.block(now, 5.0)
            else:
                self._cool(c.key, now, cfg.transient_cooldown_s, label, near, c.manual_id)
            log.info("bucket.rejected", exchange_id=c.exchange_id, side=c.side.value,
                     price=c.price, qty=intent.quantity, reasons=label, detail=decision.detail)
            return
        o = BucketOrder(intent=intent, cand=c, placed_at=now, record=record)
        self._track(o)
        if record is not None and record.status is OrderStatus.REJECTED:
            code = f"sig:{record.http_status}:{record.error_code}"
            self.rejections[code] += 1
            if record.http_status == 429 or record.error_code in ("RATE_LIMITED",
                                                                  "LOCAL_RATE_LIMITED"):
                pacer.block(now, cfg.rate_limit_backoff_s)
                self._cool(c.key, now, cfg.transient_cooldown_s, code, near, c.manual_id)
            else:
                self._cool(c.key, now, cfg.reject_cooldown_s, code, near, c.manual_id)
                if code not in self._alerted_codes:
                    self._alerted_codes.add(code)
                    self._alert(AlertLevel.WARN, "Bucket order rejected by SIG",
                                f"{code} {record.error_message or ''} on {c.title}; that side "
                                f"pauses {cfg.reject_cooldown_s:.0f}s")
        elif admission_cancelled(record):
            assert record is not None
            # Not placed: SIG's engine took the request and cancelled it in the same
            # answer. Re-sending the same order gets the same answer, so pause instead.
            code = "sig:admission_cancelled"
            self.rejections[code] += 1
            self.admission_cancels += 1
            pause = cfg.admission_cancel_cooldown_s
            self._cool(c.key, now, pause, code, near, c.manual_id)
            what = ("manual bucket " + c.manual_id if c.manual_id
                    else f"{c.ladder or 'deep'} bucket")
            cost = round(c.price * intent.quantity, 2)
            log.warning("bucket.admission_cancelled", exchange_id=c.exchange_id,
                        side=c.side.value, price=c.price, qty=intent.quantity, cost=cost,
                        ladder=c.ladder or "deep", manual_id=c.manual_id or None,
                        order_id=record.order_id,
                        terminal_reason=record.terminal_reason_code, pause_s=pause)
            tag = (c.key, c.manual_id)
            if tag not in self._admission_alerted:
                self._admission_alerted.add(tag)
                self._alert(
                    AlertLevel.WARN, "SIG cancelled a bucket order on arrival",
                    f"{c.title}: {what}, {c.side.value.upper()} {intent.quantity:,} @ "
                    f"{c.price:.3f} (cost {cost:,.0f}) came back cancelled with nothing "
                    f"traded (reason from SIG: {record.terminal_reason_code or 'none'}). "
                    f"Not re-sent for {pause:.0f}s; no further alert for this one until "
                    "an order rests there again.")
        else:
            self._admission_alerted.discard((c.key, c.manual_id))
            log.info("bucket.placed", exchange_id=c.exchange_id, side=c.side.value,
                     price=c.price, qty=intent.quantity, ev_h=round(c.ev_h, 1),
                     through=c.through, ahead=round(c.ahead_shares, 0),
                     forecast=bool(c.forecast_ids))

    # ---------------------------------------------------------------- manual buckets

    def _load_manual(self) -> None:
        if self.manual_path is None:
            return
        try:
            raw = json.loads(self.manual_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            log.error("bucket.manual_load_failed", path=str(self.manual_path),
                      error=repr(exc))
            return
        now = self.clock.now()
        for row in raw if isinstance(raw, list) else []:
            try:
                mb = ManualBucket.model_validate(row)
            except ValueError as exc:
                log.error("bucket.manual_row_invalid", row=row, error=repr(exc))
                continue
            if mb.expires_at > now:
                self.manual[mb.id] = mb
                log.warning("bucket.manual_loaded", **self._manual_brief(mb))

    def _save_manual(self) -> None:
        if self.manual_path is None:
            return
        try:
            self.manual_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.manual_path.with_name(self.manual_path.name + ".tmp")
            tmp.write_text(json.dumps([m.model_dump(mode="json")
                                       for m in self.manual.values()], indent=2) + "\n",
                           encoding="utf-8")
            os.replace(tmp, self.manual_path)
        except OSError as exc:
            log.error("bucket.manual_save_failed", path=str(self.manual_path),
                      error=repr(exc))

    @staticmethod
    def _manual_brief(mb: ManualBucket) -> dict[str, Any]:
        return {"id": mb.id, "exchange_id": mb.exchange_id, "side": mb.catch_side.value,
                "price": mb.price, "cost": mb.cost, "qty": mb.qty,
                "expires_at": mb.expires_at.isoformat(), "refill": mb.refill,
                "note": mb.note}

    def _manual_through(self, mb: ManualBucket) -> float | None:
        """How far ``mb.price`` is through OUR fair on the side we buy (None: no fair)."""
        fv = self.fair_values.get(mb.exchange_id)
        if fv is None or not math.isfinite(fv.p):
            return None
        return (fv.p if mb.catch_side is Side.YES else 1.0 - fv.p) - mb.price

    def manual_exchanges(self) -> list[str]:
        """Exchanges that have a manual bucket still in play (read-only; the app's
        priority book refresh keeps these books current)."""
        return list(dict.fromkeys(m.exchange_id for m in self.manual.values()
                                  if not m.done))

    def add_manual(self, raw: Mapping[str, Any], *, origin: str = "api") -> dict[str, Any]:
        """Validate + store one manual bucket. DATA only: the order goes out from the
        next tick through the risk-gated gateway like every other bucket order.

        ``price`` is the price of the side WE BUY (``catch_side``). Example: someone
        market-buys YES on a longshot with fair 0.01 up to 0.60 -> we buy NO at 0.40:
        ``{"exchange_id": "1077", "catch_side": "no", "price": 0.40, "cost": 5000}``."""
        cfg = self.cfg
        now = self.clock.now()
        try:
            known = {"exchange_id", "catch_side", "price", "cost", "ttl_h", "note", "refill"}
            extra = sorted(set(raw) - known)
            if extra:
                raise ForecastError(f"unknown field(s): {', '.join(extra)}")
            ex = str(raw.get("exchange_id", "")).strip()
            if not ex or self.mappings.get(ex) is None:
                raise ForecastError(f"unknown exchange_id '{ex}' (not in the mapping table)")
            side_raw = str(raw.get("catch_side", "")).strip().lower()
            if side_raw not in ("yes", "no"):
                raise ForecastError("catch_side must be 'yes' or 'no' (the side WE buy)")
            side = Side(side_raw)
            price = _num(raw.get("price"), "price")
            if not (MIN_PRICE - EPS <= price <= 1.0 - MIN_PRICE + EPS):
                raise ForecastError(f"price must be in [{MIN_PRICE}, {1 - MIN_PRICE}]")
            if abs(round_to_tick(price, "nearest") - price) > 1e-6:
                raise ForecastError(f"price must be on the {TICK} tick grid: {price}")
            price = round_to_tick(price, "nearest")
            cost = _num(raw.get("cost"), "cost")
            if cost <= 0:
                raise ForecastError("cost must be > 0 (dollars at risk if fully filled)")
            qty = math.floor(cost / price + EPS)
            if qty < 1:
                raise ForecastError(f"cost {cost:g} buys no share at {price:g}")
            if qty > SIG_MAX_ORDER_SHARES:
                raise ForecastError(f"{qty:,} shares is over SIG's per-order limit "
                                    f"({SIG_MAX_ORDER_SHARES:,})")
            ttl_h = _num(raw.get("ttl_h", cfg.manual_default_ttl_h), "ttl_h")
            if not (0.0 < ttl_h <= 24.0 * 14):
                raise ForecastError("ttl_h must be in (0, 336] hours")
            refill = raw.get("refill", True)
            if not isinstance(refill, bool):
                raise ForecastError("refill must be true or false")
            mb = ManualBucket(
                id=uuid.uuid4().hex[:8], exchange_id=ex, catch_side=side, price=price,
                cost=cost, qty=int(qty), refill=refill, note=str(raw.get("note", ""))[:200],
                created_at=now, expires_at=now + timedelta(hours=ttl_h))
            through = self._manual_through(mb)
            if through is not None and through < cfg.manual_min_through - EPS:
                fair_side = through + price
                raise ForecastError(
                    f"buying {side.value.upper()} at {price:.3f} is only {through:+.3f} "
                    f"through our fair ({side.value.upper()} fair {fair_side:.3f}); a manual "
                    f"bucket needs >= {cfg.manual_min_through:.2f}. Wrong side or price? "
                    "(price is the price of the side WE buy)")
        except ForecastError as exc:
            log.warning("bucket.manual_rejected", origin=origin, error=str(exc), raw=dict(raw))
            return {"ok": False, "error": str(exc)}
        self.manual[mb.id] = mb
        self._save_manual()
        log.warning("bucket.manual_added", origin=origin, **self._manual_brief(mb))
        return {"ok": True, "bucket": self._manual_row(mb, now)}

    def remove_manual(self, manual_id: str, *, origin: str = "api") -> dict[str, Any]:
        """Drop a manual bucket; its resting orders are cancelled from the next tick."""
        mb = self.manual.pop(manual_id, None)
        if mb is None:
            return {"ok": False, "error": f"no manual bucket '{manual_id}'"}
        self._save_manual()
        for d in (self.manual_hold, self.manual_cooldown, self._manual_refill_at):
            d.pop(manual_id, None)
        self._manual_warned.discard(manual_id)
        now = self.clock.now()
        n = self._mark_manual_cancels(now)
        log.warning("bucket.manual_removed", origin=origin, cancelling=n,
                    **self._manual_brief(mb))
        return {"ok": True, "removed": self._manual_brief(mb), "orders_cancelling": n}

    def _manual_live(self, now: datetime) -> dict[str, list[BucketOrder]]:
        out: dict[str, list[BucketOrder]] = {}
        for o in self.live_orders(now):
            if o.ladder == "manual":
                out.setdefault(o.cand.manual_id, []).append(o)
        return out

    def _manual_row(self, mb: ManualBucket, now: datetime,
                    live: Mapping[str, Sequence[BucketOrder]] | None = None
                    ) -> dict[str, Any]:
        orders = (live if live is not None else self._manual_live(now)).get(mb.id, [])
        resting = sum(o.remaining() for o in orders if not o.cancel_requested)
        through = self._manual_through(mb)
        cd = self.manual_cooldown.get(mb.id)
        state = ("done (filled, refill off)" if mb.done
                 else "resting" if resting > EPS
                 else f"cooldown: {cd[1]}" if cd is not None and now < cd[0]
                 else f"held: {self.manual_hold[mb.id]}" if self.manual_hold.get(mb.id)
                 else "waiting to place")
        return {**self._manual_brief(mb), "state": state,
                "resting_qty": round(resting, 0), "resting_cost": round(resting * mb.price, 0),
                "through_fair": round(through, 4) if through is not None else None,
                "fills": mb.fills, "filled_qty": round(mb.filled_qty, 0),
                "filled_cost": round(mb.filled_cost, 0), "gift": round(mb.gift, 0)}

    def list_manual(self) -> list[dict[str, Any]]:
        now = self.clock.now()
        live = self._manual_live(now)
        return [self._manual_row(mb, now, live) for mb in self.manual.values()]

    def manual_summary(self, now: datetime | None = None) -> dict[str, Any]:
        now = now or self.clock.now()
        rows = self.list_manual()
        return {"count": len(rows),
                "resting": sum(1 for r in rows if r["resting_qty"] > 0),
                "resting_cost": round(sum(r["resting_cost"] for r in rows), 0),
                "fills": sum(r["fills"] for r in rows),
                "filled_cost": round(sum(r["filled_cost"] for r in rows), 0),
                "gift": round(sum(r["gift"] for r in rows), 0),
                "orders_placed": self.manual_orders_placed,
                "buckets": rows}

    def _mark_manual_cancels(self, now: datetime) -> int:
        """Manual orders to cancel: the bucket was removed / expired / is done, or its
        price is no longer ``manual_min_through`` through our CURRENT fair. (Unverified
        mapping and stale / low-confidence fair values: ``_scan_guards``.)"""
        expired = [m for m in self.manual.values() if now >= m.expires_at]
        for gone in expired:
            del self.manual[gone.id]
            log.warning("bucket.manual_expired", **self._manual_brief(gone))
        if expired:
            self._save_manual()
        n = 0
        for o in self.live_orders(now):
            if o.ladder != "manual" or o.cancel_requested:
                continue
            mb = self.manual.get(o.cand.manual_id)
            reason = ""
            if mb is None or mb.done:
                reason = "manual_removed"
            else:
                through = self._manual_through(mb)
                if through is not None and through < self.cfg.manual_min_through - EPS:
                    reason = "manual_edge_gone"
            if reason:
                o.cancel_requested, o.cancel_reason = True, reason
                n += 1
        return n

    def manual_placements(self, now: datetime) -> list[tuple[Candidate, int]]:
        """Manual buckets with no live order, to send now (one batch = one write). Held
        (and WARNed once) while the mapping is not verified, the fair value is missing /
        stale / low-confidence, or the price is under ``manual_min_through`` through our
        fair. Not bounded by cash (SIG shrinks an order to the balance), the EV floor,
        ``max_buckets`` or the spend brake."""
        if not self.manual:
            return []
        cfg = self.cfg
        live = self._manual_live(now)
        own: dict[SideKey, dict[float, float]] | None = None
        out: list[tuple[Candidate, int]] = []
        for mb in self.manual.values():
            if mb.done or now >= mb.expires_at or mb.id in live:
                continue
            cd = self.manual_cooldown.get(mb.id)
            if cd is not None and now < cd[0]:
                continue
            ra = self._manual_refill_at.get(mb.id)
            if ra is not None and now < ra:
                continue
            if own is None:
                own = self.own_levels(now)
            sis = self._side_inputs(mb.exchange_id, now, own)
            hold = ""
            si: SideInput | None = None
            if isinstance(sis, str):
                hold = sis
            else:
                si = next(x for x in sis if x.side is mb.catch_side)
                through = si.fair_side - mb.price
                if through < cfg.manual_min_through - EPS:
                    hold = (f"price {mb.price:.3f} is only {through:+.3f} through fair "
                            f"{si.fair_side:.3f} (needs {cfg.manual_min_through:.2f})")
            if hold or si is None:
                self.manual_hold[mb.id] = hold
                if mb.id not in self._manual_warned and self._in_start_grace(now):
                    if mb.id not in self._manual_start_logged:  # once, not every tick
                        self._manual_start_logged.add(mb.id)
                        log.info("bucket.manual_held_at_start", manual_id=mb.id, why=hold)
                elif mb.id not in self._manual_warned:
                    self._manual_warned.add(mb.id)
                    self._alert(AlertLevel.WARN, "Manual bucket held",
                                f"{mb.id} on {mb.exchange_id} {mb.catch_side.value.upper()} "
                                f"@ {mb.price:.3f}: {hold}. It is not resting; it goes "
                                "back by itself when this clears.")
                continue
            self.manual_hold.pop(mb.id, None)
            self._manual_warned.discard(mb.id)
            ahead = depth_ahead(si.book, si.side, mb.price, si.own)
            out.append((Candidate(
                si.exchange_id, si.market_id, si.title, si.side, mb.price, mb.qty, si.fair,
                si.confidence, si.fair_side - mb.price, ahead.shares, ahead.cost, 0.0, 0.0,
                0.0, 0.0, d_sign=si.d_sign, computed_at=now, ladder="manual",
                manual_id=mb.id), mb.qty))
        return out

    # ---------------------------------------------------------------- loop

    def plan(self, now: datetime | None = None) -> dict[SideKey, Candidate]:
        """Refresh candidates (budgeted) and allocate. Returns the targets."""
        now = now or self.clock.now()
        self.model.prune(now)
        cash = self.cash()
        self.last_cash = cash
        if cash is None or cash < self.cfg.min_cash:
            self.no_place_reason = ("cash unknown" if cash is None
                                    else f"cash {cash:,.0f} < {self.cfg.min_cash:,.0f}")
            self.targets = {}
            self.fc_targets = {}
            return self.targets
        self.no_place_reason = ""
        if self.model_loading:
            # Fast restart: no model-driven targets until the history seed is in (an
            # empty / live-only model would misprice them). Nothing is placed yet, so
            # there is nothing for the empty plan to cancel.
            self.targets = {}
            self.fc_targets = {}
            return self.targets
        self._refresh_candidates(now, cash)
        self._allocate(now, cash)
        return self.targets

    async def step(self) -> None:
        if self._pending_cfg is not None:
            self._apply_config(self._pending_cfg)
        self._in_step = True
        self._touch()
        try:
            await self._step()
        finally:
            self._in_step = False
            self._touch()

    async def _step(self) -> None:
        self._drain()
        now = self.clock.now()
        self._sync_fills(now)
        self._prune_orders(now)
        self._check_markouts(now)
        if self.stopped:
            return
        self._check_kill_state()
        if self.kill_paused:
            # Killed: only our own cancels (risk-reducing), nothing new.
            for lane in self.ready_lanes(now):
                self._touch()  # the live-order cache never spans an await
                queue = self.cancel_queue(now)
                if not queue:
                    break
                await self._cancel_one(queue[0], now, lane)
            return
        self._poll_forecast_file(now)
        self._flush_detector(now)
        self._expire_forecasts(now)
        self._scan_guards(now)
        targets = self.plan(now)
        if targets:
            self._mark_plan_cancels(now)
        self._mark_ladder_cancels(now)
        braked = self._check_brake(now, self.last_cash)
        if self.cfg.near_ladder_enabled:
            self._plan_near(now, self.last_cash, braked)
            self._mark_near_cancels(now, self._near_off_reason())
        self._mark_manual_cancels(now)
        for lane in self.ready_lanes(now):
            # Other tasks ran during the previous await (records may have changed in
            # place): the live-order cache never spans an await.
            self._touch()
            if self.stopped or self.kill_paused:
                return
            queue = self.cancel_queue(now)
            if queue:
                await self._cancel_one(queue[0], now, lane)
                continue
            if self.cfg.until is not None and now >= self.cfg.until:
                self._stop("window ended")
                return
            # Manual buckets first (Nate 10-02 ~10:45 ET): always funded, one batch = one
            # write; not held back by cash, the spend brake, max_buckets or the model.
            man = self.manual_placements(now)
            if man:
                self.manual_orders_placed += min(len(man), self.cfg.batch_size)
                await self.place_batch(man[: self.cfg.batch_size], now, lane)
                continue
            # Spend brake: only high-confidence forecast buckets still go out (Nate 10-02).
            items = self.placements(now, high_conf_only=braked)
            if items:
                await self.place_batch(items[: self.cfg.batch_size], now, lane)
                continue
            # Near ladder: after the deep buckets, one batch per write, own pacing.
            near = self.near_placements(now) if self.near_pacer.ready(now) else []
            if not near:
                return
            self.near_pacer.record(now)
            self.near_batches += 1
            self.near_orders_placed += min(len(near), self.cfg.batch_size)
            await self.place_batch(near[: self.cfg.batch_size], now, lane)

    async def seed(self) -> int:
        """Daily refit: sweep events from Postgres trades + fair values of the last
        ``seed_hours`` (``storage.fetch``; no-op for storages without it).

        Sets ``seed_ok``. A failed attempt keeps the fair values it already read and the
        window start, so the next attempt (``_seed_retry_loop``) resumes where this one
        stopped instead of repeating the slow queries."""
        fetch = getattr(self.storage, "fetch", None)
        now = self.clock.now()
        if self._seed_since is None:
            self._seed_since = now - timedelta(hours=self.cfg.seed_hours)
            self._seed_lo = self._seed_since
        since = self._seed_since
        if not callable(fetch):
            self.model.observe_from(now)
            self.seed_ok = True
            return 0
        self.seed_attempts += 1
        full = timedelta(minutes=max(1.0, self.cfg.seed_fv_chunk_min))
        floor = min(full, timedelta(minutes=max(0.5, self.cfg.seed_fv_chunk_floor_min)))
        step = full
        try:
            lo = self._seed_lo or since
            while lo < now:
                hi = min(now, lo + step)
                try:
                    rows = await fetch(
                        "SELECT DISTINCT ON (exchange_id, date_trunc('minute', ts)) ts, "
                        "exchange_id, p FROM fair_values WHERE ts >= $1 AND ts < $2 "
                        "ORDER BY exchange_id, date_trunc('minute', ts), ts DESC", lo, hi)
                except Exception:
                    if step / 2 < floor:
                        raise
                    step = step / 2  # slow chunk: same start, half the length, at once
                    self.seed_chunk_splits += 1
                    continue
                self._seed_fvs.extend(rows)
                lo = hi
                self._seed_lo = lo  # progress survives a failed attempt
                step = full
            trades = await fetch(
                "SELECT ts, trade_id, exchange_id, market_id, price, quantity FROM trades "
                "WHERE ts >= $1 ORDER BY ts", since)
        except Exception as exc:  # start without history rather than not at all
            self.seed_error = repr(exc)
            log.warning("bucket.seed_failed", error=self.seed_error,
                        attempt=self.seed_attempts, fair_value_rows=len(self._seed_fvs),
                        read_through=self._seed_lo.isoformat() if self._seed_lo else None)
            self.model.observe_from(now)
            return 0
        late = self.seed_attempts > 1
        n = self.seed_rows(trades, self._seed_fvs, since=since, now=now)
        self.seed_ok = True
        self.seed_error = None
        self._seed_fvs = []
        log.info("bucket.seeded", sweeps=n, trades=len(trades), attempt=self.seed_attempts,
                 model_sweeps=len(self.model), live_sweeps=self.live_sweeps)
        self._alert(AlertLevel.INFO, "Sweep buckets seeded",
                    f"{n} sweeps from {len(trades):,} trades in the last "
                    f"{self.cfg.seed_hours:g} h"
                    + (f" (attempt {self.seed_attempts}; merged with {self.live_sweeps} "
                       f"seen live since the start)." if late else "."))
        return n

    async def _seed_retry_loop(self) -> None:
        """Background: retry a failed seed every ``seed_retry_s`` (never blocks the run
        loop). The model keeps learning live sweeps meanwhile; ``seed_rows`` merges."""
        cfg = self.cfg
        for _ in range(max(0, cfg.seed_retry_attempts)):
            await asyncio.sleep(cfg.seed_retry_s)
            if self.stopped or self.seed_ok:
                return
            try:
                await self.seed()
            except Exception as exc:  # a seed bug must not kill the bot
                self.seed_error = repr(exc)
                log.exception("bucket.seed_retry_failed")
            if self.seed_ok:
                return
        log.warning("bucket.seed_gave_up", attempts=self.seed_attempts, error=self.seed_error)
        self._alert(AlertLevel.WARN, "Sweep buckets: model seed failed",
                    f"{self.seed_attempts} attempts failed ({self.seed_error}). The model "
                    "only knows sweeps seen live since the start.")

    def seed_rows(self, trades: Sequence[Mapping[str, Any]], fvs: Sequence[Mapping[str, Any]],
                  *, since: datetime, now: datetime) -> int:
        fv: dict[str, list[tuple[datetime, float]]] = {}
        for r in fvs:
            fv.setdefault(str(r["exchange_id"]), []).append((r["ts"], float(r["p"])))
        for v in fv.values():
            v.sort(key=lambda x: x[0])
        fair_at = fair_lookup(fv)
        prints = [Print(str(r["exchange_id"]), str(r["market_id"]), float(r["price"]),
                        float(r["quantity"]), r["ts"], None,
                        str(r["trade_id"]) if r.get("trade_id") is not None else None)
                  for r in trades]
        n = 0
        tol = self.cfg.seed_dup_tolerance_s
        for ev in events_from_prints(prints, fair_at, self.cfg.model):
            # Late seed: the live detector may already hold this sweep (its start can
            # differ by a hair from the offline replay's), so match with a tolerance.
            if self.live_sweeps and self.model.near(ev.key, ev.ts, tol):
                continue
            n += int(self.model.add(ev))
        # Observed time starts at the window start, or at the first stored trade when
        # the data begin later (2026-10-02: the tape starts 13:26 ET 10-01, so a 30 h
        # window at noon would count 7 h without data and dilute every rate by 23%).
        start = min(since, now)
        first = min((r["ts"] for r in trades), default=None)
        if first is not None and first > start:
            start = min(first, now)
        self.model.observe_from(start if (trades or n) else now)
        self.seeded += n
        return n

    def _in_start_grace(self, now: datetime) -> bool:
        t0 = self.run_started_at
        return t0 is not None and (now - t0).total_seconds() < self.cfg.manual_hold_alert_grace_s

    async def _background_seed(self) -> None:
        """First history seed off the run loop (``seed_in_background``), then the usual
        retry loop if it failed. The model-driven deep buckets are enabled when the first
        attempt is done, success or not (exactly when the old blocking start began
        placing them); live sweeps seen meanwhile are merged by ``seed_rows``."""
        t0 = time.monotonic()
        try:
            await self.seed()
        except Exception as exc:  # a seed bug must not kill the bot: live-only model
            self.seed_error = repr(exc)
            log.exception("bucket.seed_crashed")
            self.model.observe_from(self.clock.now())
        self._model_ready(time.monotonic() - t0)  # not on cancel (the bot is stopping)
        if not self.seed_ok and self.cfg.seed_retry_attempts > 0 and not self.stopped:
            await self._seed_retry_loop()

    def _model_ready(self, took_s: float) -> None:
        self.model_loading = False
        self.model_ready_at = self.clock.now()
        self._near_planned_at = None  # re-rank the near ladder with the model now
        log.info("bucket.model_ready", seconds=round(took_s, 1), seed_ok=self.seed_ok,
                 model_sweeps=len(self.model), live_sweeps=self.live_sweeps)

    async def run(self) -> dict[str, Any]:
        cfg = self.cfg
        self.run_started_at = self.clock.now()
        if cfg.seed_in_background:
            # Fast restart: manual buckets + near ladder go out from the first step.
            self.model_loading = True
            self._seed_task = asyncio.ensure_future(self._background_seed())
        else:
            t0 = time.monotonic()
            await self.seed()
            self._model_ready(time.monotonic() - t0)
            if not self.seed_ok and cfg.seed_retry_attempts > 0:
                self._seed_task = asyncio.ensure_future(self._seed_retry_loop())
        self._alert(AlertLevel.INFO, "Sweep buckets started",
                    f"min {cfg.min_through:.2f} through fair, {cfg.cash_fraction_per_bucket:.0%}"
                    f" of cash per bucket (hot {cfg.hot_cash_fraction:.0%}, forecast "
                    f"{cfg.forecast_cash_fraction:.0%}, high-confidence forecast "
                    f"{self._high_conf_text()}), resting <= "
                    f"{cfg.max_total_resting_cash_multiple:g}x cash, max {cfg.max_buckets} "
                    f"buckets, keys {','.join(self.key_values)}, model "
                    + ("loading in the background (deep buckets start when it is in), "
                       if self.model_loading else f"{len(self.model)} sweeps, ")
                    + f"forecasts {cfg.forecast_path or 'API only'} "
                    f"({'ladder' if cfg.forecast_ladder_enabled else 'single bucket'}, "
                    f"lead {cfg.forecast_lead_s:.0f}s); near ladder "
                    + (f"ON (TEST: longshots only, levels "
                       f"{'/'.join(f'{d * 100:g}' for d in cfg.near_levels)} pts through "
                       f"the reference, <= {cfg.near_max_filled_cost_per_hour:,.0f} of "
                       f"fills per hour, <= {cfg.near_max_open_position_cost:,.0f} held, "
                       f"<= {cfg.near_max_resting_cost:,.0f} resting, <= "
                       f"{cfg.near_max_exchanges} exchanges)"
                       if cfg.near_ladder_enabled else "off"))
        tick = timedelta(seconds=cfg.tick_s)
        try:
            while not self.stopped:
                await self.step()
                if self.stopped:
                    break
                await self.clock.sleep_until(self.clock.now() + tick)
        finally:
            if self._seed_task is not None:
                self._seed_task.cancel()
            await self.wind_down()
        return self.summary()

    def _high_conf_text(self) -> str:
        thr = self.planner.high_conf_threshold()
        if thr is None:
            return "exemption OFF"
        return (f"(confidence >= {thr:.2f}) {self.cfg.high_conf_cash_fraction:.0%}, "
                "no per-order / per-race cap")

    async def wind_down(self) -> None:
        """Cancel every live bucket order (paced) until none is left."""
        tick = timedelta(seconds=self.cfg.tick_s)
        for o in self.live_orders():
            if not o.cancel_requested:
                o.cancel_requested = True
                o.cancel_reason = f"stop: {self.stop_reason or 'shutdown'}"
        while True:
            self._drain()
            now = self.clock.now()
            if not self.cancel_queue(now):
                break
            ready = self.ready_lanes(now)
            if not ready:
                await self.clock.sleep_until(now + tick)
                continue
            for lane in ready:
                queue = self.cancel_queue(now)
                if not queue:
                    break
                await self._cancel_one(queue[0], now, lane)
        log.info("bucket.wound_down", reason=self.stop_reason, cancels=self.cancels_sent)

    # ---------------------------------------------------------------- status

    def summary(self) -> dict[str, Any]:
        now = self.clock.now()
        live = self.live_orders(now)
        n_keys = 2 * max(1, len(self.universe()))
        return {
            "stopped": self.stopped,
            "stop_reason": self.stop_reason,
            "kill_paused": self.kill_paused,
            "pause_cause": self.pause_cause,
            "closed_by_cancel_all": self.closed_by_cancel_all,
            "quarantine_cancels": self.quarantine_cancels,
            "cash": self.last_cash,
            "no_place_reason": self.no_place_reason,
            "budget": round(self.last_budget, 0),
            "spend_brake": self.brake,
            "spent_last_hour": round(self._spend_last_hour(now), 0),
            "orders_placed": self._orders_total,
            "orders_tracked": len(self.orders),
            "orders_pruned": self.orders_pruned,
            "race_capped": self.race_capped,
            "high_conf_threshold": self.planner.high_conf_threshold(),
            "high_conf_orders": self.high_conf_orders,
            "live_orders": len(live),
            "open_notional": round(self.open_notional(now), 0),
            "fills": len(self.markouts.fills),
            "filled_cost": round(self._filled_cost_total, 0),
            "gift_at_fill": round(self._gift_total, 0),
            "fills_without_event": self.fills_from_book,
            "mean_markout": self.markouts.mean(),
            "targets": [c.brief() for c in sorted(self.targets.values(),
                                                  key=lambda c: -c.ev_h)[:15]],
            "unfunded_top": [c.brief() for c in sorted(self.unfunded,
                                                       key=lambda c: -c.ev_h)[:5]],
            "model": {**self.model.summary(now, top=8, n_keys=n_keys),
                      "seeded": self.seeded, "live_sweeps": self.live_sweeps,
                      "loading": self.model_loading,
                      "ready_at": (self.model_ready_at.isoformat()
                                   if self.model_ready_at is not None else None),
                      "seed_ok": self.seed_ok, "seed_attempts": self.seed_attempts,
                      "seed_error": self.seed_error,
                      "seed_chunk_splits": self.seed_chunk_splits,
                      "polled_trades": self.polled_trades,
                      "polled_too_old": self.polled_too_old,
                      "dup_trades": self.dup_trades},
            "forecasts": self.forecasts.status(now),
            "forecast_ladders": [
                {"exchange_id": k[0], "side": k[1].value,
                 "levels": [{"price": c.price, "qty": c.qty} for c in lv],
                 "cost": round(sum(c.cost for c in lv), 0), "high_conf": lv[0].high_conf}
                for k, lv in self.fc_targets.items()],
            "near_ladder": self.near_summary(now),
            "manual": self.manual_summary(now),
            "batches": self.batches_sent,
            "cancels": self.cancels_sent,
            "rejections": dict(self.rejections),
            "writes_by_key": {ln.key.value: ln.writes for ln in self.lanes},
        }

    def near_summary(self, now: datetime | None = None) -> dict[str, Any]:
        """The near ladder on its own, so the test can be judged: fills, cost, gift at
        fill on our fair, mean fair-value markout at 5 and 30 min, budget and stops."""
        now = now or self.clock.now()
        cfg = self.cfg
        if not cfg.near_ladder_enabled:
            return {"enabled": False}
        live = [o for o in self.live_orders(now) if o.ladder == "near"]
        by_ex: dict[str, dict[str, float]] = {}
        for f in self.near_fills:
            d = by_ex.setdefault(f.exchange_id, {"fills": 0, "cost": 0.0, "gift": 0.0})
            d["fills"] += 1
            d["cost"] += f.cost
            d["gift"] += f.gift
        m5 = self.near_markouts.measured()
        m30 = self.near_markouts_long.measured()
        off = self._near_off_reason()
        return {
            "enabled": True,
            "state": ("OFF: " + off) if off else ("holding: " + self.near_hold)
            if self.near_hold else "on",
            "exchanges": len(self.near_exchanges),
            "levels_targeted": sum(len(v) for v in self.near_targets.values()),
            "live_orders": len(live),
            "resting_cost": round(self.near_resting_cost(now), 0),
            "resting_cost_cap": cfg.near_max_resting_cost,
            "orders_placed": self.near_orders_placed,
            "batches": self.near_batches,
            "fills": len(self.near_fills),
            "filled_shares": round(sum(f.qty for f in self.near_fills), 0),
            "filled_cost": round(sum(f.cost for f in self.near_fills), 0),
            "gift_at_fill": round(sum(f.gift for f in self.near_fills), 0),
            "filled_cost_last_hour": round(self.near_spent_last_hour(now), 0),
            "budget_per_hour": cfg.near_max_filled_cost_per_hour,
            "open_position_cost": round(self.near_open_cost(), 0),
            "budget_open_position": cfg.near_max_open_position_cost,
            "mean_markout_5m": self.near_markouts.mean(),
            "measured_5m": len(m5),
            "mean_markout_30m": self.near_markouts_long.mean(),
            "measured_30m": len(m30),
            "stopped_exchanges": dict(self.near_stopped_ex),
            "by_exchange": {ex: {"fills": int(d["fills"]), "cost": round(d["cost"], 0),
                                 "gift": round(d["gift"], 0)}
                            for ex, d in sorted(by_ex.items(), key=lambda kv: -kv[1]["cost"])},
        }

    def status(self) -> str:
        s = self.summary()
        if self.stopped:
            return f"stopped ({self.stop_reason})"
        if self.kill_paused:
            what = "the kill switch" if self.pause_cause == "kill" else "a trading pause"
            return f"paused by {what} ({self.kill_pause_reason}); resumes on release"
        why = f", not placing: {self.no_place_reason}" if self.no_place_reason else ""
        brake = ", SPEND BRAKE" if self.brake else ""
        if self.model_loading:
            brake += ", sweep model loading (deep buckets wait)"
        near = ""
        if self.cfg.near_ladder_enabled:
            n = s["near_ladder"]
            near = (f"; near ladder {n['state']}: {n['live_orders']} live orders on "
                    f"{n['exchanges']} exchanges, {n['fills']} fills costing "
                    f"{n['filled_cost']:,.0f}, gift {n['gift_at_fill']:,.0f}")
        return (f"running, {len(self.targets)} buckets targeted, {s['live_orders']} live "
                f"orders, {s['open_notional']:,.0f} resting, {s['fills']} fills{why}{brake}"
                f"{near}")


def fair_lookup(fv: Mapping[str, Sequence[tuple[datetime, float]]], max_age_s: float = 900.0
                ) -> Callable[[str, datetime], float | None]:
    keys = {ex: [t for t, _ in v] for ex, v in fv.items()}

    def at(ex: str, ts: datetime) -> float | None:
        v = fv.get(ex)
        if not v:
            return None
        i = bisect.bisect_right(keys[ex], ts) - 1
        if i < 0 or (ts - v[i][0]).total_seconds() > max_age_s:
            return None
        return v[i][1]

    return at


# --------------------------------------------------------------------------------------
# App wiring (called from App._start_bots for ``--bots bucket``)
# --------------------------------------------------------------------------------------


def start_sweep_buckets(app: Any) -> SweepBuckets | None:
    """Wire the bot on its own key(s) (``KeyAssignment.bucket``: EXTRA4; never another
    bot's key). Family ``bucket``: LIVE only with ``bucket`` in --live-strategies."""
    o, sup = app.options, app.supervisor
    keys = [k for k in o.keys.bucket if k in app.gateways]
    if not keys:
        log.error("app.bucket_no_key", wanted=[k.value for k in o.keys.bucket])
        app.alert(AlertLevel.CRITICAL, "Sweep buckets NOT started",
                  f"Its key ({','.join(k.value for k in o.keys.bucket)}) is missing or failed "
                  "the startup check; it never borrows another bot's key.")
        return None
    base = o.bucket_config or BucketConfig(
        forecast_path=DEFAULT_FORECAST_PATH if o.target == "live" else None)
    cfg = base.model_copy(update={"key": keys[0]})
    manager, exposure = app.manager, app.exposure

    def high_conf_threshold() -> float | None:
        # One source of truth for the switch and the threshold: the risk limits.
        lim = manager.config.limits
        if not lim.high_conf_forecast_exempt or STRATEGY not in lim.high_conf_forecast_families:
            return None
        return float(lim.high_conf_forecast_min_confidence)

    bot = SweepBuckets(
        gateway=app.gateways[keys[0]],
        extra_gateways={k: app.gateways[k] for k in keys[1:]},
        fair_values=app.fv, mappings=app.mapping, books=app.books, clock=app.clock,
        config=cfg, bus=app.bus, cash=exposure.cash_estimate,
        capital_room=app._maker_capital_room,
        max_order_cost=lambda: float(manager.config.limits.max_order_cost),
        storage=app.storage,
        race_rooms=lambda: exposure.view().race_rooms(),
        high_conf_threshold=high_conf_threshold,
        position_qty=exposure.position_qty,
        order_filled=exposure.order_applied_qty,
        position_cost=exposure.position_side_cost,
        # Beside the kill-switch state file: data/ live, data/paper/ and data/mock/
        # otherwise, so a paper / mock run never reads the live manual buckets.
        manual_path=app.state_dir() / MANUAL_FILE,
    )
    # The risk manager verifies the exemption against the forecast store itself.
    manager.set_forecast_confidence(bot.forecast_confidence)
    # Pause/resume on the kill switch without a restart: poll its state as a backup to
    # the KillEvents (bus).
    ks = getattr(app, "kill_switch", None)
    if ks is not None:
        bot.kill_active = lambda: bool(ks.active)
        # ks.active (polled first) refreshes the shared state file.
        bot.pause_active = lambda: bool(ks.state.paused)
    app.key_roles["bucket"] = [k.value for k in keys]
    log.warning("app.bucket", keys=[k.value for k in keys], mode=app._mode(STRATEGY).value,
                forecast_path=str(cfg.forecast_path) if cfg.forecast_path else None)
    sup.spawn("sweep_buckets", bot.run, restart=False)
    return bot


# --------------------------------------------------------------------------------------
# CLI: python -m sigcup.bots.sweep_buckets backtest --data <dir>
# --------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    from sigcup.bots.sweep_buckets_backtest import main as backtest_main

    backtest_main(argv)


if __name__ == "__main__":
    main()
