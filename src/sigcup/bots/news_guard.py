"""News guard: protect our resting orders from sudden REAL moves (approved by Nate ~15:50 ET).

Deterministic code only; no LLM in this path. PUBLIC information only (Kalshi public
quotes, VoteHub public polls). Every write goes through the risk-gated ``OrderGateway``.

Shock detection (per race, D-direction: +1 = Democrats more likely, -1 = Republicans):

- KALSHI: the mid of a mapped Kalshi ticker moves >= ``kalshi_move_threshold`` (0.05)
  within ``kalshi_window_s`` (60 s). Quotes with a missing side or a spread wider than
  ``kalshi_max_spread`` are ignored (a pulled book is not news). The ticker's window is
  reset after a shock so one move fires once.
- POLL: a new ``PollReleased`` for a race whose D-minus-R margin differs from the
  fair-value-implied margin by >= ``poll_margin_threshold`` (5 points). Implied margin
  ``m = margin_sd * Phi^-1(p_D)``; both margins are clamped to the margin at
  ``margin_clamp_p`` (so a D+30 poll in a 99% race is not a "shock").

PROTECTIVE mode (default ON): on a shock the race is BLOCKED and every one of OUR open
orders on that race's exchanges that would now be adversely selected is cancelled via
``gateway.cancel_order`` (never ``cancel_all``: that would cancel other bots' orders
everywhere). Adverse = a canonical BUY of the side that just became LESS likely: on a
D exchange after a D-ward shock that is NO bids (equivalently YES offers / YES sells).
Opposite-direction shocks while blocked -> direction 0 -> both sides are adverse.
While blocked, the race is re-swept every ``resweep_s`` (orders placed before the
shock, or within ``settle_s`` after it, are cancelled as they show up). The block lifts
once ``cooldown_s`` (120 s) passed since the last shock AND every exchange of the race
has a fair value computed from inputs at/after that shock (or after ``max_block_s``).
``is_blocked(exchange_id)`` lets other bots (catcher) consult the block.

DIRECTIONAL mode (default OFF): during ``directional_window_s`` after a shock, if SIG's
book still offers the side that became MORE likely at >= ``directional_min_edge``
(0.06) below the UPDATED fair value (engine FV with inputs newer than the shock), take
it: limit BUY at the worst level still inside the edge, short expiry, strategy "news",
at most ``directional_max_cost_per_race`` (2,000 SUSQies, worst-case cost) per race per
block. Never while any of our own adverse orders on that exchange is still open (no
self-trades), never under kill/pause.

Alerts: one INFO ``AlertEvent`` per shock (throttled per race), WARN on cancel failures.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from statistics import NormalDist
from typing import Any, Literal, Protocol

import structlog
from pydantic import BaseModel, ConfigDict

from sigcup.bots.common import KeyWriteWindow
from sigcup.clients.polls_client import PollReleased
from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import Clock, SystemClock
from sigcup.core.interfaces import BookProvider, FairValueProvider, MappingProvider, OrderGateway
from sigcup.core.models import (
    Action,
    AlertEvent,
    AlertLevel,
    Event,
    ExternalQuote,
    ExternalQuoteEvent,
    FairValue,
    KeyName,
    KillEvent,
    MappingRow,
    MappingStatus,
    OrderIntent,
    Party,
    PauseEvent,
    RaceKey,
    Side,
    Source,
    Speed,
    round_to_tick,
)

log = structlog.get_logger(__name__)

STRATEGY = "news"
EPS = 1e-9
_ND = NormalDist()


# --------------------------------------------------------------------------------------
# Config and small types
# --------------------------------------------------------------------------------------


class NewsGuardConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    protective_enabled: bool = True
    directional_enabled: bool = False

    # Kalshi shock
    kalshi_move_threshold: float = 0.05
    kalshi_window_s: float = 60.0
    kalshi_max_spread: float = 0.10

    # Poll shock
    poll_enabled: bool = True
    poll_margin_threshold: float = 5.0  # points
    margin_sd: float = 6.0  # P(D) = Phi(m / sd); research: ~6 at Oct 1, ~5.5 at eve
    margin_clamp_p: float = 0.98  # clamp p to [1-x, x] before inverting
    poll_skip_internal: bool = True
    poll_skip_partisan: bool = False
    poll_min_sample: int = 0
    poll_max_age_days: int = 21  # ignore polls whose fieldwork ended longer ago

    # Block / protective cancels
    cooldown_s: float = 120.0
    max_block_s: float = 900.0
    settle_s: float = 5.0  # orders created this long after the shock are trusted
    resweep_s: float = 2.0
    cancel_writes_per_min: int = 10  # per gateway key (keys also serve other bots)
    max_cancel_attempts: int = 3
    alert_min_interval_s: float = 60.0

    # Directional
    directional_key: KeyName = KeyName.SNIPER
    directional_min_edge: float = 0.06
    directional_max_cost_per_race: float = 2_000.0
    directional_order_ttl_s: float = 10.0
    directional_window_s: float = 30.0
    directional_min_confidence: float = 0.7
    directional_fv_max_age_s: float = 60.0
    directional_retry_s: float = 5.0

    step_interval_s: float = 0.25
    mapping_reload_s: float = 300.0


@dataclass(frozen=True, slots=True)
class OpenOrder:
    """One of our resting orders in CANONICAL BUY terms (sell YES@p == buy NO@1-p)."""

    order_id: str
    exchange_id: str
    buy_side: Side
    price: float  # side-relative price of the canonical buy
    remaining: float = 0.0
    created_at: datetime | None = None
    strategy: str = ""


OpenOrdersProvider = Callable[[str], Sequence[OpenOrder]]


class _EntryLike(Protocol):  # risk.exposure.OrderEntry (duck-typed; no risk import)
    order_id: str | None
    exchange_id: str
    side: Side
    price: float
    remaining: float
    open: bool
    paper: bool
    created_at: datetime | None
    strategy: str

    def live_remaining(self, now: datetime) -> float: ...


class _BookLike(Protocol):
    orders: Mapping[Any, _EntryLike]


def open_orders_from_exposure_book(book: _BookLike, clock: Clock) -> OpenOrdersProvider:
    """Adapter for ``risk.exposure.ExposureBook`` (entries are already canonical buys)."""

    def provider(exchange_id: str) -> list[OpenOrder]:
        now = clock.now()
        out: list[OpenOrder] = []
        for e in list(book.orders.values()):
            if e.exchange_id != exchange_id or not e.order_id or e.paper:
                continue
            rem = e.live_remaining(now)
            if rem <= 0:
                continue
            out.append(OpenOrder(order_id=e.order_id, exchange_id=e.exchange_id,
                                 buy_side=e.side, price=e.price, remaining=rem,
                                 created_at=e.created_at, strategy=e.strategy))
        return out

    return provider


@dataclass(frozen=True, slots=True)
class Shock:
    race: RaceKey
    direction: int  # +1 toward D, -1 toward R, 0 unknown/both
    source: Literal["kalshi", "poll"]
    magnitude: float  # Kalshi: |mid move| in prob; poll: |margin diff| in points
    detail: str
    at: datetime  # observation time of the triggering input


@dataclass
class RaceBlock:
    race: RaceKey
    direction: int
    started_at: datetime
    last_shock_at: datetime
    shocks: list[Shock] = field(default_factory=list)
    requested: dict[str, int] = field(default_factory=dict)  # order id -> attempts
    cancelled: set[str] = field(default_factory=set)
    last_sweep: datetime | None = None
    directional_until: datetime | None = None
    directional_spent: float = 0.0
    directional_cooldown: dict[str, datetime] = field(default_factory=dict)
    last_alert: datetime | None = None


@dataclass
class _Lane:
    key: KeyName
    gateway: OrderGateway
    window: KeyWriteWindow


def implied_margin(p_dem: float, sd: float, clamp_p: float) -> float:
    """D margin (points) implied by P(D wins) under P = Phi(m / sd), clamped."""
    lo = 1.0 - clamp_p
    p = min(clamp_p, max(lo, p_dem))
    return sd * _ND.inv_cdf(p)


def margin_clamp(sd: float, clamp_p: float) -> float:
    return sd * _ND.inv_cdf(clamp_p)


def race_of(row: MappingRow) -> RaceKey | None:
    if row.office is None or row.state is None:
        return None
    return RaceKey(office=row.office, state=row.state, district=row.district)


def party_dir(party: Party | None) -> int:
    if party is Party.DEM:
        return 1
    if party is Party.REP:
        return -1
    return 0


def adverse_side(row: MappingRow, direction: int) -> Side | None:
    """The canonical buy side of ``row``'s exchange that a ``direction`` shock makes
    adversely selected. None = both sides (direction 0 or unknown party)."""
    pd = party_dir(row.party)
    if direction == 0 or pd == 0:
        return None
    yes_more_likely = direction * pd > 0
    return Side.NO if yes_more_likely else Side.YES


def favoured_side(row: MappingRow, direction: int) -> Side | None:
    adv = adverse_side(row, direction)
    return None if adv is None else adv.opposite


# --------------------------------------------------------------------------------------
# Guard
# --------------------------------------------------------------------------------------


class NewsGuard:
    def __init__(
        self,
        *,
        bus: EventBus | None,
        gateways: Mapping[KeyName, OrderGateway],
        fair_values: FairValueProvider,
        mappings: MappingProvider,
        books: BookProvider,
        open_orders_provider: OpenOrdersProvider,
        polls_client: Any | None = None,
        clock: Clock | None = None,
        config: NewsGuardConfig | None = None,
    ) -> None:
        if not gateways:
            raise ValueError("news guard needs at least one gateway (for cancels)")
        self.cfg = config or NewsGuardConfig()
        self.bus = bus
        self.gateways = dict(gateways)
        self.fair_values = fair_values
        self.mappings = mappings
        self.books = books
        self.open_orders = open_orders_provider
        self.polls_client = polls_client
        self.clock: Clock = clock or SystemClock()
        self.lanes = [_Lane(k, gw, KeyWriteWindow(self.cfg.cancel_writes_per_min, 60.0))
                      for k, gw in self.gateways.items()]
        self._rr = 0
        self._sub: Subscription | None = (
            bus.subscribe(ExternalQuoteEvent, PollReleased, KillEvent, PauseEvent,
                          name="news_guard") if bus is not None else None
        )
        self._kalshi_hist: dict[str, deque[tuple[datetime, float]]] = {}
        self._rows_by_ticker: dict[str, list[MappingRow]] = {}
        self._rows_by_race: dict[RaceKey, list[MappingRow]] = {}
        self._mapping_loaded_at: datetime | None = None
        self.blocks: dict[RaceKey, RaceBlock] = {}
        self.shocks: list[Shock] = []
        self.alerts: list[AlertEvent] = []
        self.killed = False
        self.paused = False
        self.cancels_sent = 0
        self.cancel_failures = 0
        self.directional_submits = 0
        self.cancel_all_calls = 0  # must stay 0
        self.reload_mapping()

    # ---------------------------------------------------------------- mapping

    def reload_mapping(self) -> None:
        by_ticker: dict[str, list[MappingRow]] = {}
        by_race: dict[RaceKey, list[MappingRow]] = {}
        for r in self.mappings.rows():
            if r.status is MappingStatus.REJECTED:
                continue
            race = race_of(r)
            if race is None:
                continue
            by_race.setdefault(race, []).append(r)
            if r.kalshi_ticker:
                by_ticker.setdefault(r.kalshi_ticker, []).append(r)
        self._rows_by_ticker = by_ticker
        self._rows_by_race = by_race
        self._mapping_loaded_at = self.clock.now()

    def known_races(self) -> list[RaceKey]:
        return list(self._rows_by_race)

    def race_rows(self, race: RaceKey) -> list[MappingRow]:
        return list(self._rows_by_race.get(race, []))

    def race_for_exchange(self, exchange_id: str) -> RaceKey | None:
        row = self.mappings.get(exchange_id)
        return race_of(row) if row is not None else None

    def is_blocked(self, exchange_id: str) -> bool:
        race = self.race_for_exchange(exchange_id)
        return race is not None and race in self.blocks

    def blocked_side(self, exchange_id: str) -> Side | Literal["both"] | None:
        """Adverse canonical buy side currently blocked on this exchange ("both" if
        direction unknown); None if not blocked."""
        race = self.race_for_exchange(exchange_id)
        row = self.mappings.get(exchange_id)
        if race is None or row is None or race not in self.blocks:
            return None
        adv = adverse_side(row, self.blocks[race].direction)
        return "both" if adv is None else adv

    # ---------------------------------------------------------------- shock detection

    def on_quote(self, q: ExternalQuote) -> Shock | None:
        if q.source is not Source.KALSHI:
            return None
        rows = self._rows_by_ticker.get(q.external_id)
        if not rows:
            return None
        mid = q.mid
        spread = q.spread
        if mid is None or spread is None or spread < -EPS or spread > self.cfg.kalshi_max_spread:
            return None
        hist = self._kalshi_hist.setdefault(q.external_id, deque())
        if hist and q.ts < hist[-1][0]:
            return None  # out of order
        horizon = q.ts - timedelta(seconds=self.cfg.kalshi_window_s)
        while hist and hist[0][0] < horizon:
            hist.popleft()
        hist.append((q.ts, mid))
        best: tuple[float, datetime] | None = None
        for ts, m in hist:
            d = mid - m
            if best is None or abs(d) > abs(best[0]):
                best = (d, ts)
        if best is None or abs(best[0]) < self.cfg.kalshi_move_threshold - EPS:
            return None
        delta, since = best
        row = rows[0]
        race = race_of(row)
        if race is None:
            return None
        sig_delta = delta * row.kalshi_sign
        direction = int(math.copysign(1, sig_delta)) * party_dir(row.party)
        hist.clear()
        hist.append((q.ts, mid))  # one move fires once
        secs = (q.ts - since).total_seconds()
        return Shock(race=race, direction=direction, source="kalshi", magnitude=abs(delta),
                     detail=(f"Kalshi {q.external_id} mid {mid - delta:.3f} -> {mid:.3f} "
                             f"({delta * 100:+.1f}c in {secs:.0f}s)"),
                     at=q.ts)

    def dem_probability(self, race: RaceKey) -> tuple[float, FairValue] | None:
        """P(D wins) from our fair values (D exchange, else 1 - R exchange)."""
        rows = self._rows_by_race.get(race, [])
        for party in (Party.DEM, Party.REP):
            for r in rows:
                if r.party is not party:
                    continue
                fv = self.fair_values.get(r.sig_exchange_id)
                if fv is None or not math.isfinite(fv.p):
                    continue
                return (fv.p if party is Party.DEM else 1.0 - fv.p), fv
        return None

    def on_poll(self, ev: PollReleased) -> Shock | None:
        cfg = self.cfg
        if not cfg.poll_enabled or ev.race is None or ev.margin_d is None:
            return None
        if ev.race not in self._rows_by_race:
            return None
        if cfg.poll_skip_internal and ev.internal:
            return None
        if cfg.poll_skip_partisan and ev.partisan:
            return None
        if ev.sample_size is not None and ev.sample_size < cfg.poll_min_sample:
            return None
        now = self.clock.now()
        if ev.end_date is not None and (now.date() - ev.end_date).days > cfg.poll_max_age_days:
            return None
        got = self.dem_probability(ev.race)
        if got is None:
            log.info("news.poll_no_fv", race=ev.race.label, poll_id=ev.poll_id)
            return None
        p_dem, _fv = got
        implied = implied_margin(p_dem, cfg.margin_sd, cfg.margin_clamp_p)
        cap = margin_clamp(cfg.margin_sd, cfg.margin_clamp_p)
        poll_m = max(-cap, min(cap, ev.margin_d))
        diff = poll_m - implied
        log.info("news.poll", race=ev.race.label, poll_id=ev.poll_id, margin=ev.margin_d,
                 implied=round(implied, 2), diff=round(diff, 2), pollster=ev.pollster)
        if abs(diff) < cfg.poll_margin_threshold - EPS:
            return None
        direction = 1 if diff > 0 else -1
        return Shock(
            race=ev.race, direction=direction, source="poll", magnitude=abs(diff),
            detail=(f"{ev.pollster} poll ({ev.end_date}, n={ev.sample_size}): "
                    f"{ev.dem_candidate} {ev.dem_pct} - {ev.rep_candidate} {ev.rep_pct} "
                    f"= D{ev.margin_d:+.1f} vs our FV-implied D{implied:+.1f} "
                    f"(P(D)={p_dem:.2f})"),
            at=now,
        )

    # ---------------------------------------------------------------- blocks

    def apply_shock(self, shock: Shock) -> RaceBlock:
        now = self.clock.now()
        self.shocks.append(shock)
        blk = self.blocks.get(shock.race)
        if blk is None:
            blk = RaceBlock(race=shock.race, direction=shock.direction, started_at=now,
                            last_shock_at=shock.at)
            self.blocks[shock.race] = blk
        else:
            if blk.direction != shock.direction:
                blk.direction = 0  # conflicting news: both sides adverse
            blk.last_shock_at = max(blk.last_shock_at, shock.at)
        blk.shocks.append(shock)
        blk.last_sweep = None  # sweep now
        if self.cfg.directional_enabled and shock.direction != 0:
            blk.directional_until = now + timedelta(seconds=self.cfg.directional_window_s)
        log.info("news.shock", race=shock.race.label, direction=shock.direction,
                 source=shock.source, magnitude=shock.magnitude, detail=shock.detail)
        if blk.last_alert is None or (now - blk.last_alert).total_seconds() >= (
            self.cfg.alert_min_interval_s
        ):
            blk.last_alert = now
            toward = {1: "toward Democrats", -1: "toward Republicans", 0: "both ways"}
            action = ("pulling our bids on the side that just got less likely"
                      if self.cfg.protective_enabled else "protective mode OFF (alert only)")
            self._alert(AlertLevel.INFO,
                        f"News shock: {shock.race.label} moved {toward[blk.direction]}",
                        f"{shock.detail}. {action}; re-allowed after fair value refreshes "
                        f"and {self.cfg.cooldown_s:.0f}s pass.")
        return blk

    def _release_due(self, blk: RaceBlock, now: datetime) -> bool:
        since_shock = (now - blk.last_shock_at).total_seconds()
        if (now - blk.started_at).total_seconds() >= self.cfg.max_block_s:
            return True
        if since_shock < self.cfg.cooldown_s:
            return False
        for r in self._rows_by_race.get(blk.race, []):
            fv = self.fair_values.get(r.sig_exchange_id)
            if fv is None or fv.input_ts < blk.last_shock_at:
                return False  # FV not yet computed from post-shock inputs
        return True

    def adverse_orders(self, blk: RaceBlock) -> list[OpenOrder]:
        trust_after = blk.last_shock_at + timedelta(seconds=self.cfg.settle_s)
        out: list[OpenOrder] = []
        for r in self._rows_by_race.get(blk.race, []):
            adv = adverse_side(r, blk.direction)
            try:
                orders = self.open_orders(r.sig_exchange_id)
            except Exception:
                log.exception("news.open_orders_failed", exchange_id=r.sig_exchange_id)
                continue
            for o in orders:
                if adv is not None and o.buy_side is not adv:
                    continue
                if o.created_at is not None and o.created_at > trust_after:
                    continue  # placed after the shock settled: priced off the new FV
                if o.order_id in blk.cancelled:
                    continue
                if blk.requested.get(o.order_id, 0) >= self.cfg.max_cancel_attempts:
                    continue
                out.append(o)
        # most exposed first: highest side-relative price (closest to the new fair)
        out.sort(key=lambda o: -o.price)
        return out

    def _lane(self, now: datetime) -> _Lane | None:
        n = len(self.lanes)
        for i in range(n):
            lane = self.lanes[(self._rr + i) % n]
            if lane.window.available(now) > 0:
                self._rr = (self._rr + i + 1) % n
                return lane
        return None

    async def _cancel(self, blk: RaceBlock, o: OpenOrder, lane: _Lane) -> None:
        reason = f"news_guard: {blk.race.label} shock dir {blk.direction:+d}"
        try:
            ok = await lane.gateway.cancel_order(o.order_id, reason=reason)
        except Exception as exc:
            self.cancel_failures += 1
            log.error("news.cancel_failed", order_id=o.order_id, error=repr(exc))
            if blk.requested.get(o.order_id, 0) >= self.cfg.max_cancel_attempts:
                self._alert(AlertLevel.WARN, "News guard could not cancel an order",
                            f"order {o.order_id} on exchange {o.exchange_id} "
                            f"({blk.race.label}) after {self.cfg.max_cancel_attempts} tries: "
                            f"{exc!r}")
            return
        log.info("news.cancel", order_id=o.order_id, exchange_id=o.exchange_id,
                 side=o.buy_side.value, price=o.price, cancelled=ok, key=lane.key.value)
        blk.cancelled.add(o.order_id)  # False = already closed: also done

    async def sweep(self, blk: RaceBlock, now: datetime) -> int:
        """Cancel adverse orders on a blocked race, concurrently across lanes."""
        if not self.cfg.protective_enabled:
            return 0
        blk.last_sweep = now
        jobs = []
        for o in self.adverse_orders(blk):
            lane = self._lane(now)
            if lane is None:
                break
            lane.window.record(now)
            blk.requested[o.order_id] = blk.requested.get(o.order_id, 0) + 1
            self.cancels_sent += 1
            jobs.append(self._cancel(blk, o, lane))
        if jobs:
            await asyncio.gather(*jobs)
        return len(jobs)

    # ---------------------------------------------------------------- directional

    def _take_plan(self, row: MappingRow, side: Side, fv: FairValue,
                   budget: float) -> tuple[float, int] | None:
        """(side-relative limit price, qty) to lift stale offers of ``side``."""
        book = self.books.get(row.sig_exchange_id)
        if book is None:
            return None
        min_edge = self.cfg.directional_min_edge
        fair_side = fv.p if side is Side.YES else 1.0 - fv.p
        max_price = fair_side - min_edge + EPS
        if side is Side.YES:
            levels = [(lv.price, lv.quantity) for lv in book.asks]
        else:
            levels = [(round(1.0 - lv.price, 3), lv.quantity) for lv in book.bids]
        qty_total = 0.0
        limit: float | None = None
        for price, qty in levels:  # best-first for the taker
            if price > max_price or qty <= 0:
                break
            qty_total += qty
            limit = price
        if limit is None or qty_total <= 0:
            return None
        limit = round_to_tick(limit, "down")
        if fair_side - limit < min_edge - EPS:
            return None
        n = int(min(qty_total, math.floor(budget / limit + EPS)))
        if n < 1:
            return None
        return limit, n

    async def directional(self, blk: RaceBlock, now: datetime) -> int:
        cfg = self.cfg
        if (not cfg.directional_enabled or self.killed or self.paused
                or blk.directional_until is None or now > blk.directional_until
                or blk.direction == 0):
            return 0
        gw = self.gateways.get(cfg.directional_key)
        if gw is None:
            return 0
        sent = 0
        for r in self._rows_by_race.get(blk.race, []):
            if not r.tradable:
                continue
            remaining = cfg.directional_max_cost_per_race - blk.directional_spent
            if remaining < 1.0:
                break
            eid = r.sig_exchange_id
            cool = blk.directional_cooldown.get(eid)
            if cool is not None and now < cool:
                continue
            side = favoured_side(r, blk.direction)
            fv = self.fair_values.get(eid)
            if side is None or fv is None or not math.isfinite(fv.p):
                continue
            if (fv.input_ts < blk.last_shock_at or fv.confidence < cfg.directional_min_confidence
                    or fv.age_s(now) > cfg.directional_fv_max_age_s):
                continue  # FV has not caught up with the news yet (or is unusable)
            try:
                own = self.open_orders(eid)
            except Exception:
                continue
            if any(o.buy_side is side.opposite for o in own):
                continue  # our own adverse orders still rest there: no self-trade
            plan = self._take_plan(r, side, fv, remaining)
            if plan is None:
                continue
            price, qty = plan
            intent = OrderIntent(
                bot=cfg.directional_key, strategy=STRATEGY, speed=Speed.FAST,
                exchange_id=eid, market_id=r.sig_market_id, side=side, action=Action.BUY,
                quantity=qty, price=price,
                expiration=now + timedelta(seconds=cfg.directional_order_ttl_s),
                fair_value=fv.p, min_edge=cfg.directional_min_edge,
                reason=(f"news: {blk.race.label} shock dir {blk.direction:+d}; lift stale "
                        f"{side.value} at {price:.3f} vs fair "
                        f"{(fv.p if side is Side.YES else 1 - fv.p):.3f}"),
                created_at=now,
            )
            blk.directional_cooldown[eid] = now + timedelta(seconds=cfg.directional_retry_s)
            try:
                decision, _rec = await gw.submit(intent)
            except Exception:
                log.exception("news.directional_submit_failed", exchange_id=eid)
                blk.directional_spent += price * qty  # unknown outcome: count it
                continue
            self.directional_submits += 1
            sent += 1
            if decision.approved:
                blk.directional_spent += price * qty
                self._alert(AlertLevel.INFO, f"News trade: {blk.race.label}",
                            f"Bought {qty} {side.value.upper()} on exchange {eid} at "
                            f"{price:.3f} (fair {fv.p:.3f} YES) after: "
                            f"{blk.shocks[-1].detail}")
            else:
                log.info("news.directional_rejected", exchange_id=eid,
                         reasons=[x.value for x in decision.reasons], detail=decision.detail)
        return sent

    # ---------------------------------------------------------------- events / loop

    def handle_event(self, ev: Event) -> Shock | None:
        if isinstance(ev, ExternalQuoteEvent):
            shock = self.on_quote(ev.quote)
        elif isinstance(ev, PollReleased):
            shock = self.on_poll(ev)
        elif isinstance(ev, KillEvent):
            self.killed = ev.active
            return None
        elif isinstance(ev, PauseEvent):
            if ev.scope in ("all", STRATEGY, self.cfg.directional_key.value):
                self.paused = ev.active
            return None
        else:
            return None
        if shock is not None:
            self.apply_shock(shock)
        return shock

    def _drain(self) -> None:
        if self._sub is None:
            return
        while (ev := self._sub.get_nowait()) is not None:
            try:
                self.handle_event(ev)
            except Exception:
                log.exception("news.event_failed", kind=getattr(ev, "kind", "?"))

    async def step(self) -> None:
        now = self.clock.now()
        if (self._mapping_loaded_at is None
                or (now - self._mapping_loaded_at).total_seconds() >= self.cfg.mapping_reload_s):
            self.reload_mapping()
        self._drain()
        for race, blk in list(self.blocks.items()):
            if self._release_due(blk, now):
                del self.blocks[race]
                log.info("news.released", race=race.label, cancelled=len(blk.cancelled),
                         directional_spent=blk.directional_spent)
                continue
            if blk.last_sweep is None or (now - blk.last_sweep).total_seconds() >= (
                self.cfg.resweep_s
            ):
                await self.sweep(blk, now)
            await self.directional(blk, now)

    async def run(self) -> None:
        tasks: list[asyncio.Task[Any]] = []
        if self.polls_client is not None and hasattr(self.polls_client, "run"):
            tasks.append(asyncio.create_task(self.polls_client.run(), name="votehub"))
        try:
            while True:
                try:
                    await self.step()
                except Exception:
                    log.exception("news.step_failed")
                await asyncio.sleep(self.cfg.step_interval_s)
        finally:
            for t in tasks:
                t.cancel()
            if self._sub is not None:
                self._sub.close()

    def _alert(self, level: AlertLevel, title: str, body: str = "") -> None:
        ev = AlertEvent(level=level, title=title, body=body, ts=self.clock.now())
        self.alerts.append(ev)
        if self.bus is not None:
            self.bus.publish_nowait(ev)

    def status(self) -> dict[str, Any]:
        return {
            "protective": self.cfg.protective_enabled,
            "directional": self.cfg.directional_enabled,
            "blocked_races": [b.race.label for b in self.blocks.values()],
            "shocks": len(self.shocks), "cancels_sent": self.cancels_sent,
            "cancel_failures": self.cancel_failures,
            "directional_submits": self.directional_submits,
            "polls": self.polls_client.stats() if self.polls_client is not None
            and hasattr(self.polls_client, "stats") else None,
        }


def build_news_guard(
    *,
    bus: EventBus | None,
    gateways: Mapping[KeyName, OrderGateway],
    fair_values: FairValueProvider,
    mappings: MappingProvider,
    books: BookProvider,
    open_orders_provider: OpenOrdersProvider,
    polls_client: Any | None = None,
    clock: Clock | None = None,
    config: NewsGuardConfig | None = None,
) -> NewsGuard:
    """Wire a NewsGuard. ``polls_client`` (a ``VoteHubPollsClient`` publishing to the
    same bus) is started by ``NewsGuard.run()``; its ``known_races`` is pointed at the
    guard's races if unset."""
    guard = NewsGuard(bus=bus, gateways=gateways, fair_values=fair_values, mappings=mappings,
                      books=books, open_orders_provider=open_orders_provider,
                      polls_client=polls_client, clock=clock, config=config)
    setter = getattr(polls_client, "set_known_races", None)
    if callable(setter) and not getattr(polls_client, "has_known_races", True):
        setter(guard.known_races)
    return guard


__all__ = [
    "STRATEGY", "NewsGuard", "NewsGuardConfig", "OpenOrder", "OpenOrdersProvider", "RaceBlock",
    "Shock", "adverse_side", "build_news_guard", "favoured_side", "implied_margin",
    "open_orders_from_exposure_book",
]
