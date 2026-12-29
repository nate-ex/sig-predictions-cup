"""Opening sniper (strategy L1, day-1 spec section G).

At 12:00:00 ET, buy SIG market-maker quotes that are far from the Kalshi/Polymarket
consensus, before anyone else does. Deterministic code only: no LLM in this path.

Timeline (ET, all configurable via ``SniperConfig``):

- 11:55:00  compute candidates (verified mapping, FV confidence >= 0.7, edge >= tier).
- 11:59:50  refresh top of book via ``QuoteReader`` (bulk GET /exchanges/prices), recompute.
- 11:59:59.5 pre-build the order intents (so nothing slow happens at the open).
- 12:00:00.000  submit everything via ``OrderGateway.submit_batch`` in parallel, batches
  of <= 50 alternating the ``sniper`` and ``ops`` keys.
- If SIG answers "not open yet": retry about every second, alternating keys, with fresh
  intents (fresh idempotency keys from the gateway), until 12:02:00; then stop + CRITICAL.
- 12:00-12:15  re-scan every 30 s and re-fire where edge persists and budget remains.
- Markout guard: 10+ fills with mean 5-minute markout below -0.03 -> cancel our open
  orders, stop, CRITICAL alert.
- Stops at once on KillEvent(active) or PauseEvent(all/sniper).
- Writes ``reports/sniper-report-2026-10-01.md`` at 12:15 and again when it exits.
- Event-driven sniping (Nate, 2026-10-01 12:20 ET; ``SniperConfig.event_driven``): during
  the re-scan window every ``BookUpdate`` for a verified, open, confident exchange is
  evaluated at once with the pushed book. Triggers arriving within ``event_coalesce_s``
  (150 ms) go out as one batch; each exchange fires at most every ``event_min_gap_s``;
  event batches are capped at ``event_global_max_per_s`` and never use a key's last
  ``event_key_reserve`` writes of its 24/min window (kept for the re-scan backstop).
  Same tiers, sizing, caps, D-delta, budget, ``_submit`` path and risk gate as re-scans.
- Fade the pump (Nate ~15:35 ET; ``fade_enabled``): on a DECIDED market (verified, FV <=
  ``fade_decided_lo`` or >= ``fade_decided_hi``, confidence >= ``fade_min_confidence``) a
  quote >= ``fade_edge`` (0.20) through fair, side-relative (a YES bid >= fair + 0.20 ->
  buy NO at 1 - bid; a YES ask <= fair - 0.20 -> buy YES), is taken up to its visible
  size with per-exchange cap min(``fade_exchange_cap``, the risk-config cap from
  ``fade_cap``) instead of ``sniper_exchange_cap``. Strategy ``"sniper:fade"`` (risk
  family "sniper"), min_edge = ``fade_edge``, expiry ``fade_ttl_s``. Every other
  candidate keeps the normal per-exchange cap: the larger size exists only on this path.

Every order still goes through the risk manager inside the gateway; the limits here are a
pre-filter so the opening seconds are not wasted on rejections. Paper vs live is the
gateway's concern: the sniper behaves identically in both.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import math
import re
import statistics
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import structlog
from pydantic import BaseModel, ConfigDict, Field

from sigcup.bots.common import (
    EPS,
    KeyWriteWindow,
    MarkoutTracker,
    QuoteReader,
    chunked,
    confidence_factor,
    d_delta_sign,
    floor_shares,
    max_cost_within_d_limit,
    min_edge_tier,
    quotes_of,
    split_order_quantities,
)
from sigcup.bots.sniper_report import FillLine, OrderLine, SniperSummary, write_report
from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import ET, OPEN_AT, Clock, SystemClock
from sigcup.core.config import PROJECT_ROOT, RiskLimits
from sigcup.core.interfaces import BookProvider, FairValueProvider, MappingProvider, OrderGateway
from sigcup.core.models import (
    Action,
    AlertEvent,
    AlertLevel,
    BookUpdate,
    Event,
    FairValue,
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
    Party,
    PauseEvent,
    Quote,
    RejectReason,
    RiskDecision,
    Side,
    Speed,
    is_on_tick,
)

log = structlog.get_logger(__name__)

STRATEGY = "sniper"
FADE_STRATEGY = "sniper:fade"  # risk family / spend bucket stays "sniper"
# Live-sweep exception (risk/limits.py exact-name config with the old 4 pt floor).
SWEEP_STRATEGY = "sniper:sweep"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "sniper-report-2026-10-01.md"



class DRoom(Protocol):
    """``risk.exposure.DRoom`` (bots never import the risk package): remaining D room in
    one direction for every active D measure."""

    def fits(self, exchange_id: str, side: Side, price: float, qty: float) -> bool: ...

    def take(self, exchange_id: str, side: Side, price: float, qty: float) -> bool: ...


class RaceRoomLike(Protocol):
    """``risk.exposure.RaceRoom``: remaining per-race cap room (one planning pass)."""

    def max_qty(self, exchange_id: str, side: Side, price: float) -> float: ...

    def take(self, exchange_id: str, side: Side, price: float, qty: float) -> bool: ...


class AccountView(Protocol):
    """``risk.exposure.ExposureView``: the account-wide exposure the risk manager uses.
    (``race_rooms()`` -> RaceRoomLike is read via getattr: optional on fakes.)"""

    def d_room(self, direction: int, share: float = 1.0) -> DRoom: ...


CandidateSink = Callable[[dict[str, Any]], Awaitable[None] | None]
# Fetches REST books for the given exchange ids (e.g. SigClient.get_exchange_orderbook in a
# loop, rate-limited by the caller). Used at 11:55 to seed exchanges the realtime cache
# does not have yet. Books are readable pre-open.
BookSeeder = Callable[[Sequence[str]], Awaitable[Iterable[OrderBook]]]


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


class SniperConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    # Candidate selection
    min_confidence: float = 0.7
    # Nate ~19:30 ET: normal minimum edge 15 pts (was 0.04 two sources / 0.07 one
    # source). Keep edge_tight == risk/limits.py SNIPER_MIN_EDGE (the risk floor).
    edge_tight: float = 0.15
    edge_loose: float = 0.15
    agree_within: float = 0.05
    skip_disagreement: float = 0.10
    # Live-sweep exception: if the book moved >= ``sweep_move`` in our favour within the
    # last ``sweep_window_s`` and now sits through fair, the old tiers apply (strategy
    # "sniper:sweep", risk floor SNIPER_SWEEP_MIN_EDGE). Orders live ``sweep_ttl_s``.
    sweep_enabled: bool = True
    sweep_edge_tight: float = 0.04
    sweep_edge_loose: float = 0.07
    sweep_move: float = 0.10
    sweep_window_s: float = 5.0
    sweep_ttl_s: float = 15.0

    # Timeline
    open_at: datetime = OPEN_AT
    precompute_lead_s: float = 300.0  # 11:55:00
    refresh_lead_s: float = 10.0  # 11:59:50
    prebuild_lead_s: float = 0.5  # build intents at 11:59:59.5
    not_open_window_s: float = 120.0  # retry "not open" until 12:02:00
    rescan_window_s: float = 900.0  # re-scan until 12:15:00
    tail_s: float = 300.0  # keep guarding markouts / open orders after 12:15
    retry_interval_s: float = 1.0
    # Our clock vs SIG's: the parallel batches at 12:00:00.000 can straddle SIG's open, so
    # some are refused "not open" while others are accepted. Exchanges refused this way
    # within ``open_skew_grace_s`` of the first acceptance are retried every
    # ``retry_interval_s`` instead of being skipped for the rest of the run.
    open_skew_grace_s: float = 10.0
    rescan_interval_s: float = 30.0
    tick_s: float = 0.5  # housekeeping cadence while waiting
    order_ttl_s: float = 180.0  # expiration = now + 3 min
    expiry_grace_s: float = 5.0  # after this, an unconfirmed open order is assumed expired

    # Transport planning
    batch_size: int = 50
    prices_chunk: int = 100
    keys: tuple[KeyName, ...] = (KeyName.SNIPER, KeyName.OPS)
    writes_per_key_per_min: int = 24
    rate_limit_cooldown_s: float = 60.0
    # A risk-LIMIT rejection (D-delta, capital, per-exchange, budget, ...) pauses that
    # exchange for this long, then it is re-evaluated from scratch with fresh exposure
    # (never re-sent with parameters altered to fit). Was: blocked for the whole run.
    limit_reject_cooldown_s: float = 300.0
    refresh_on_rescan: bool = True
    seed_max_books: int = 60  # REST book reads at 11:55 (read budget ~80/min/key)

    # Event-driven sniping on BookUpdate pushes (active during the re-scan window only)
    event_driven: bool = True
    event_coalesce_s: float = 0.15  # batch triggers arriving within this window
    event_min_gap_s: float = 1.0  # per-exchange: at most one event submission per gap
    event_global_max_per_s: float = 2.0  # event batch writes/s across all exchanges
    event_key_reserve: int = 1  # writes per key the event path leaves to the re-scan
    event_retry_s: float = 0.25  # re-check cadence while rate/write budget is exhausted

    # Fade the pump on decided markets (Nate ~15:35 ET)
    fade_enabled: bool = True
    fade_edge: float = 0.20
    fade_min_confidence: float = 0.7
    fade_decided_lo: float = 0.05
    fade_decided_hi: float = 0.95
    # Fade per-exchange cap: None = follow the risk config (``fade_cap`` callable, else
    # ``RiskLimits.sniper_exchange_cap``); a number = min(number, that).
    fade_exchange_cap: float | None = None
    fade_ttl_s: float = 15.0
    # Every NON-fade sniper candidate stays at this per-exchange cap (Nate 13:00: 5,000)
    # even if the risk limits allow more: the larger size is only for the fade path.
    # None = the risk limits' ``sniper_exchange_cap``.
    normal_exchange_cap: float | None = None  # AGGRESSIVE (Nate ~17:45 ET); was 5,000

    # Markout guard
    markout_horizon_s: float = 300.0
    markout_min_fills: int = 10
    markout_stop_below: float = -0.03

    # "Not open yet" detection (VERIFY the real code at 12:00; see report).
    not_open_codes: frozenset[str] = Field(
        default=frozenset(
            {
                "MARKET_NOT_OPEN",
                "MARKET_CLOSED",
                "TRADING_NOT_OPEN",
                "TRADING_CLOSED",
                "TOURNAMENT_NOT_STARTED",
                "TOURNAMENT_NOT_OPEN",
                "TOURNAMENT_NOT_ACTIVE",
                "EXCHANGE_CLOSED",
            }
        )
    )
    # Any 403 except ``never_retry_codes`` counts as "not open": api-1.json documents 403
    # for "tournament trading state ... rejected the order" without naming the code, so
    # an unknown 403 code at 12:00 must not permanently skip our best exchanges.
    not_open_forbidden: bool = True
    not_open_message_pattern: str = (
        r"not (yet )?(open|started|active)|has(n't| not) (yet )?(started|opened)"
        r"|(trading|market|tournament) (is |has )?(closed|paused|ended)|before .*start"
    )
    never_retry_codes: frozenset[str] = Field(
        default=frozenset(
            {
                "TERMS_NOT_ACKNOWLEDGED",
                "INSUFFICIENT_SCOPES",
                "INVALID_API_KEY",
                "MISSING_API_KEY",
                "API_KEY_EXPIRED",
                "API_KEY_REVOKED",
                "UNAUTHORIZED",
                "ACCOUNT_BANNED",
                "RESIDENCE_UPDATE_REQUIRED",
            }
        )
    )

    @property
    def precompute_at(self) -> datetime:
        return self.open_at - timedelta(seconds=self.precompute_lead_s)

    @property
    def refresh_at(self) -> datetime:
        return self.open_at - timedelta(seconds=self.refresh_lead_s)

    @property
    def prebuild_at(self) -> datetime:
        return self.open_at - timedelta(seconds=self.prebuild_lead_s)

    @property
    def not_open_until(self) -> datetime:
        return self.open_at + timedelta(seconds=self.not_open_window_s)

    @property
    def rescan_until(self) -> datetime:
        return self.open_at + timedelta(seconds=self.rescan_window_s)


# --------------------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """One exchange's evaluation. ``decision`` is ``selected`` or ``skip:<reason>``
    (``eligible`` before budget allocation)."""

    exchange_id: str
    market_id: str
    title: str
    decision: str
    party: Party | None = None
    side: Side | None = None
    price: float | None = None  # side-relative limit price (= cost per share)
    fair: float | None = None  # YES terms
    confidence: float | None = None
    conf_factor: float = 0.0
    best_bid: float | None = None
    best_ask: float | None = None
    displayed_qty: float | None = None
    qty_estimated: bool = False  # displayed size inferred (quote price not in cached book)
    book_source: str | None = None  # "book" / "quote"
    min_edge: float | None = None
    tier: str = ""
    edge: float | None = None  # side-relative
    qty: int = 0
    d_sign: int = 0
    note: str = ""
    strategy: str = STRATEGY  # FADE_STRATEGY on the fade path

    @property
    def fade(self) -> bool:
        return self.strategy == FADE_STRATEGY

    @property
    def sweep(self) -> bool:
        return self.strategy == SWEEP_STRATEGY

    @property
    def fair_side(self) -> float | None:
        if self.fair is None or self.side is None:
            return None
        return self.fair if self.side is Side.YES else 1 - self.fair

    @property
    def cost(self) -> float:
        return (self.price or 0.0) * self.qty

    @property
    def ev(self) -> float:
        return (self.edge or 0.0) * self.qty

    @property
    def selected(self) -> bool:
        return self.decision == "selected"

    def as_row(self, phase: str, ts: datetime) -> dict[str, Any]:
        return {
            "phase": phase,
            "ts": ts.isoformat(),
            "exchange_id": self.exchange_id,
            "market_id": self.market_id,
            "title": self.title,
            "party": self.party.value if self.party else None,
            "side": self.side.value if self.side else None,
            "price": self.price,
            "fair": self.fair,
            "fair_side": self.fair_side,
            "confidence": self.confidence,
            "best_bid": self.best_bid,
            "best_ask": self.best_ask,
            "displayed_qty": self.displayed_qty,
            "qty_estimated": self.qty_estimated,
            "book_source": self.book_source,
            "min_edge": self.min_edge,
            "edge": self.edge,
            "qty": self.qty,
            "cost": self.cost,
            "ev": self.ev,
            "decision": self.decision,
            "note": self.note,
            "strategy": self.strategy,
        }


@dataclass
class ExposureView:
    """What the sniper has already committed (fills + still-open orders)."""

    total_committed: float = 0.0
    per_exchange: dict[str, float] = field(default_factory=dict)
    d_delta: float = 0.0  # base (existing positions) + sniper commitments
    open_sides: dict[str, set[Side]] = field(default_factory=dict)
    closed_exchanges: set[str] = field(default_factory=set)


def _level_qty(levels: Sequence[Any], price: float) -> float | None:
    for lvl in levels:
        if abs(lvl.price - price) < 1e-9:
            return float(lvl.quantity)
    return None


@dataclass(frozen=True)
class _Top:
    bid: float | None
    bid_qty: float | None
    ask: float | None
    ask_qty: float | None
    source: str
    estimated: bool


def resolve_top(book: OrderBook | None, quote: Quote | None) -> _Top | None:
    """Top of book from the realtime book, overridden by a newer bulk quote.

    A quote has no sizes: use the cached book's size at the same price, else the cached
    book's top size on that side (flagged ``estimated``)."""
    if quote is not None and (book is None or quote.ts > book.received_at):
        est = False
        bid_qty: float | None = None
        ask_qty: float | None = None
        if book is not None:
            if quote.best_bid is not None:
                bid_qty = _level_qty(book.bids, quote.best_bid)
                if bid_qty is None and book.bids:
                    bid_qty, est = float(book.bids[0].quantity), True
            if quote.best_ask is not None:
                ask_qty = _level_qty(book.asks, quote.best_ask)
                if ask_qty is None and book.asks:
                    ask_qty, est = float(book.asks[0].quantity), True
        return _Top(quote.best_bid, bid_qty, quote.best_ask, ask_qty, "quote", est)
    if book is None:
        return None
    return _Top(
        book.best_bid,
        float(book.bids[0].quantity) if book.bids else None,
        book.best_ask,
        float(book.asks[0].quantity) if book.asks else None,
        "book",
        False,
    )


def max_qty_in_room(room: DRoom, c: Candidate, upper: int) -> int:
    """Largest ``q <= upper`` whose D charge fits ``room`` in every measure (charges are
    non-decreasing in ``q``, so a binary search is exact)."""
    if c.side is None or c.price is None or upper < 1:
        return 0
    side, price = c.side, c.price
    if room.fits(c.exchange_id, side, price, upper):
        return upper
    lo, hi = 0, upper  # fits(lo) (0 shares charge 0), not fits(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if room.fits(c.exchange_id, side, price, mid):
            lo = mid
        else:
            hi = mid
    return lo


class CandidateEngine:
    """Pure candidate evaluation + greedy allocation (shared by live run and preview)."""

    def __init__(
        self,
        *,
        fair_values: FairValueProvider,
        mappings: MappingProvider,
        books: BookProvider,
        limits: RiskLimits,
        config: SniperConfig,
        fade_cap: Callable[[], float | None] | None = None,
        account_view: Callable[[], AccountView | None] | None = None,
    ) -> None:
        self.fade_cap = fade_cap
        self.account_view = account_view
        self.fair_values = fair_values
        self.mappings = mappings
        self.books = books
        self.extra_books: dict[str, OrderBook] = {}  # REST-seeded fallbacks
        self.limits = limits
        self.cfg = config
        # Top-of-book history per exchange (ts, best bid, best ask) for sweep detection.
        self.tops: dict[str, deque[tuple[datetime, float | None, float | None]]] = {}

    # ---------------------------------------------------------------- sweep detection

    def observe(self, exchange_id: str, at: datetime, bid: float | None,
                ask: float | None) -> None:
        """Record a top of book (YES terms); keeps ``sweep_window_s`` of history."""
        h = self.tops.setdefault(exchange_id, deque(maxlen=256))
        h.append((at, bid, ask))
        cutoff = at - timedelta(seconds=self.cfg.sweep_window_s)
        while h and h[0][0] < cutoff:
            h.popleft()

    def observe_book(self, book: OrderBook, at: datetime) -> None:
        self.observe(book.exchange_id, at, book.best_bid, book.best_ask)

    def sweep_sides(self, exchange_id: str, now: datetime) -> set[Side]:
        """Sides we may buy under the sweep exception: YES if the ask fell >= sweep_move
        within the window, NO if the bid rose >= sweep_move (YES terms). The edge vs fair
        (the "through fair" part) is checked by ``evaluate``."""
        cfg = self.cfg
        out: set[Side] = set()
        if not cfg.sweep_enabled:
            return out
        h = self.tops.get(exchange_id)
        if not h:
            return out
        cutoff = now - timedelta(seconds=cfg.sweep_window_s)
        pts = [(b, a) for ts, b, a in h if ts >= cutoff]
        if len(pts) < 2:
            return out
        cur_b, cur_a = pts[-1]
        asks = [a for _, a in pts if a is not None]
        bids = [b for b, _ in pts if b is not None]
        if cur_a is not None and asks and max(asks) - cur_a >= cfg.sweep_move - EPS:
            out.add(Side.YES)
        if cur_b is not None and bids and cur_b - min(bids) >= cfg.sweep_move - EPS:
            out.add(Side.NO)
        return out

    def book(self, exchange_id: str) -> OrderBook | None:
        """Newest of the realtime book and any REST-seeded book."""
        live = self.books.get(exchange_id)
        seeded = self.extra_books.get(exchange_id)
        if live is None:
            return seeded
        if seeded is None:
            return live
        return seeded if seeded.received_at > live.received_at else live

    def universe(self) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for row in self.mappings.rows():
            ex = row.sig_exchange_id
            if ex in seen:
                continue
            seen.add(ex)
            if self.mappings.is_verified(ex):
                out.append(ex)
        return out

    def refresh_ids(self, now: datetime) -> list[str]:
        """Exchanges worth a bulk price refresh (verified, confident, fresh FV)."""
        ids: list[str] = []
        for ex in self.universe():
            fv = self.fair_values.get(ex)
            if fv is None or fv.confidence < self.cfg.min_confidence - EPS:
                continue
            if fv.age_s(now) > self.limits.fv_stale_fast_s:
                continue
            ids.append(ex)
        return ids

    def evaluate(
        self,
        exchange_id: str,
        *,
        now: datetime,
        quote: Quote | None,
        exposure: ExposureView,
        book: OrderBook | None = None,
    ) -> Candidate:
        """``book`` overrides the cached book (event path: the pushed book)."""
        cfg, lim = self.cfg, self.limits
        row = self.mappings.get(exchange_id)
        title = row.title if row else exchange_id
        market_id = row.sig_market_id if row else ""
        base = Candidate(exchange_id=exchange_id, market_id=market_id, title=title, decision="")

        def skip(reason: str, **kw: Any) -> Candidate:
            return dataclasses.replace(base, decision=f"skip:{reason}", **kw)

        if not self.mappings.is_verified(exchange_id):
            return skip("not_verified")
        party = self.mappings.party(exchange_id)
        if party is None:
            return skip("party_unknown")
        if exchange_id in exposure.closed_exchanges:
            return skip("blocked_exchange", party=party)
        fv = self.fair_values.get(exchange_id)
        if fv is None:
            return skip("no_fair_value", party=party)
        if fv.confidence < cfg.min_confidence - EPS:
            return skip("low_confidence", party=party, fair=fv.p, confidence=fv.confidence)
        if fv.age_s(now) > lim.fv_stale_fast_s:
            return skip("fv_stale", party=party, fair=fv.p, confidence=fv.confidence)
        tier = min_edge_tier(
            fv,
            tight=cfg.edge_tight,
            loose=cfg.edge_loose,
            agree_within=cfg.agree_within,
            skip_above=cfg.skip_disagreement,
        )
        info: dict[str, Any] = dict(
            party=party, fair=fv.p, confidence=fv.confidence, tier=tier.reason
        )
        if tier.min_edge is None:
            return skip("sources_disagree" if tier.n_sources == 2 else "no_source", **info)
        info["min_edge"] = tier.min_edge
        top = resolve_top(book if book is not None else self.book(exchange_id), quote)
        if top is None:
            return skip("no_book", **info)
        info.update(best_bid=top.bid, best_ask=top.ask, book_source=top.source)
        self.observe(exchange_id, now, top.bid, top.ask)

        options: list[tuple[float, Side, float, float | None]] = []
        if top.ask is not None:
            options.append((fv.p - top.ask, Side.YES, round(top.ask, 3), top.ask_qty))
        if top.bid is not None:
            options.append((top.bid - fv.p, Side.NO, round(1 - top.bid, 3), top.bid_qty))
        normal = [o for o in options if o[0] >= tier.min_edge - EPS]
        sweep: list[tuple[float, Side, float, float | None]] = []
        sweep_tier = None
        if not normal and cfg.sweep_enabled:
            sides = self.sweep_sides(exchange_id, now)
            if sides:
                sweep_tier = min_edge_tier(
                    fv, tight=cfg.sweep_edge_tight, loose=cfg.sweep_edge_loose,
                    agree_within=cfg.agree_within, skip_above=cfg.skip_disagreement)
                if sweep_tier.min_edge is not None:
                    sweep = [o for o in options
                             if o[1] in sides and o[0] >= sweep_tier.min_edge - EPS]
        if not normal and not sweep:
            return skip("no_edge", **info)
        edge, side, price, disp = max(normal or sweep, key=lambda o: o[0])
        if not normal and sweep_tier is not None and sweep_tier.min_edge is not None:
            info["strategy"] = SWEEP_STRATEGY
            info["min_edge"] = sweep_tier.min_edge
            info["tier"] = f"sweep>={sweep_tier.min_edge:.2f} ({sweep_tier.reason})"
        info.update(side=side, price=price, edge=edge, displayed_qty=disp)
        info["qty_estimated"] = top.estimated
        info["d_sign"] = d_delta_sign(party, side)
        if not is_on_tick(price):
            return skip("off_tick", **info)
        if side.opposite in exposure.open_sides.get(exchange_id, set()):
            return skip("opposite_open_order", **info)
        if not disp or disp < 1:
            return skip("no_depth", **info)

        cf = confidence_factor(fv.confidence, lim.min_confidence, 1.0)
        info["conf_factor"] = cf
        ex_cap = self.normal_exchange_cap()
        if self.is_fade(fv, edge):
            info["strategy"] = FADE_STRATEGY
            info["min_edge"] = max(tier.min_edge, cfg.fade_edge)
            info["tier"] = f"fade>={cfg.fade_edge:.2f}"
            ex_cap = max(ex_cap, self.fade_exchange_cap())
        cap_left = ex_cap - exposure.per_exchange.get(exchange_id, 0.0)
        base_qty = min(math.floor(disp + EPS), floor_shares(cap_left, price))
        qty = math.floor(base_qty * cf + EPS)
        if qty < 1:
            reason = "exchange_cap" if floor_shares(cap_left, price) < 1 else "size_zero"
            return skip(reason, **info)
        return dataclasses.replace(base, decision="eligible", qty=qty, **info)

    def is_fade(self, fv: FairValue, edge: float) -> bool:
        """Decided market, confident FV, quote >= ``fade_edge`` through fair."""
        cfg = self.cfg
        if not cfg.fade_enabled:
            return False
        decided = fv.p <= cfg.fade_decided_lo + EPS or fv.p >= cfg.fade_decided_hi - EPS
        return (decided and fv.confidence >= cfg.fade_min_confidence - EPS
                and edge >= cfg.fade_edge - EPS)

    def normal_exchange_cap(self) -> float:
        cap = self.limits.sniper_exchange_cap
        n = self.cfg.normal_exchange_cap
        return min(cap, n) if n is not None else cap

    def fade_exchange_cap(self) -> float:
        """Live risk-config cap for "sniper:fade" (else the limits' sniper cap), lowered
        by ``fade_exchange_cap`` if set. A failing risk read falls back to the normal cap."""
        risk: float | None = None
        if self.fade_cap is not None:
            try:
                risk = self.fade_cap()
            except Exception:
                log.exception("sniper.fade_cap_failed")
                return self.normal_exchange_cap()
        cap = (float(risk) if risk is not None and math.isfinite(risk)
               else self.limits.sniper_exchange_cap)
        if self.cfg.fade_exchange_cap is not None:
            cap = min(cap, self.cfg.fade_exchange_cap)
        return cap

    def _account_rooms(self) -> tuple[dict[int, DRoom] | None, RaceRoomLike | None]:
        """From ONE read of the risk layer's ExposureView: the account D room per
        direction (every active measure: 1-sigma + tail in swing mode, cost in v0 mode)
        and the per-race cap room (Nate ~21:00 ET 10-01). (None, None) without a view."""
        if self.account_view is None:
            return None, None
        try:
            view = self.account_view()
        except Exception:  # never crash planning on a view read; risk still checks
            log.exception("sniper.account_view_failed")
            return None, None
        if view is None:
            return None, None
        rooms = {1: view.d_room(1), -1: view.d_room(-1)}
        races: RaceRoomLike | None = None
        fn = getattr(view, "race_rooms", None)
        if callable(fn):
            try:
                races = fn()
            except Exception:
                log.exception("sniper.race_rooms_failed")
        return rooms, races

    def allocate(self, cands: Iterable[Candidate], exposure: ExposureView) -> list[Candidate]:
        """Greedy by expected value (edge x size) under the sniper budget and D-delta.

        D pre-filter: with an account view (``account_view``) each leg must fit the risk
        layer's ``ExposureView.d_room`` in its direction for EVERY active measure (the
        same charges the risk manager applies); the view already includes our resting
        orders, and each selected leg is deducted. Without a view: the legacy cost rule
        (sign x cost vs ``max_abs_d_delta``) on the sniper's own commitments.

        Race pre-filter (Nate ~21:00 ET 10-01): with a view offering ``race_rooms()``,
        each leg is trimmed to its race's remaining cap room in its direction (skipped
        as ``skip:race_cap`` at 0) and deducted, so the risk manager's
        MAX_RACE_EXPOSURE is not spammed."""
        lim = self.limits
        budget_left = lim.sniper_budget - exposure.total_committed
        d_now = exposure.d_delta
        rooms, races = self._account_rooms()
        out: list[Candidate] = []
        eligible: list[Candidate] = []
        for c in cands:
            (eligible if c.decision == "eligible" else out).append(c)
        eligible.sort(key=lambda c: (-c.ev, -(c.edge or 0.0), c.exchange_id))
        for c in eligible:
            assert c.price is not None
            by_budget = floor_shares(budget_left, c.price)
            room = rooms.get(c.d_sign) if rooms is not None else None
            if rooms is not None:
                by_delta = (max_qty_in_room(room, c, min(c.qty, by_budget))
                            if room is not None else 0)
            else:
                by_delta = floor_shares(
                    max_cost_within_d_limit(d_now, c.d_sign, lim.max_abs_d_delta), c.price
                )
            # Per-race cap (worst case of all same-direction legs of the race).
            by_race = c.qty
            if races is not None and c.side is not None:
                rq = races.max_qty(c.exchange_id, c.side, c.price)
                if math.isfinite(rq):
                    by_race = max(0, int(rq))
            qty = min(c.qty, by_budget, by_delta, by_race)
            if qty < 1:
                reason = ("budget" if by_budget < 1 else "d_delta" if by_delta < 1
                          else "race_cap")
                out.append(dataclasses.replace(c, decision=f"skip:{reason}", qty=0))
                continue
            note = c.note
            if qty < c.qty:
                why = ("budget" if by_budget == qty else "d_delta" if by_delta == qty
                       else "race_cap")
                note = f"trimmed from {c.qty} by {why}"
            sel = dataclasses.replace(c, decision="selected", qty=qty, note=note)
            budget_left -= sel.cost
            d_now += c.d_sign * sel.cost
            if room is not None and c.side is not None:
                room.take(c.exchange_id, c.side, c.price, qty)
            if races is not None and c.side is not None:
                races.take(c.exchange_id, c.side, c.price, qty)
            out.append(sel)
        return out

    def candidates(
        self,
        *,
        now: datetime,
        quotes: dict[str, Quote],
        exposure: ExposureView,
        only: set[str] | None = None,
    ) -> list[Candidate]:
        evals = [
            self.evaluate(ex, now=now, quote=quotes.get(ex), exposure=exposure)
            for ex in self.universe()
            if only is None or ex in only
        ]
        return self.allocate(evals, exposure)


def freshest_book(pushed: OrderBook | None, cached: OrderBook | None) -> OrderBook | None:
    """Newer of two books for one exchange: by engine version when both have one, else
    by receive time. Ties go to ``pushed``."""
    if pushed is None:
        return cached
    if cached is None:
        return pushed
    if pushed.as_of is not None and cached.as_of is not None:
        return cached if cached.as_of.newer_than(pushed.as_of) else pushed
    return cached if cached.received_at > pushed.received_at else pushed


def selected_sorted(cands: Iterable[Candidate]) -> list[Candidate]:
    return sorted(
        (c for c in cands if c.selected),
        key=lambda c: (-(c.edge or 0.0), -c.ev, c.exchange_id),
    )


# --------------------------------------------------------------------------------------
# Order tracking
# --------------------------------------------------------------------------------------

_TERMINAL_FILLED = (
    OrderStatus.FILLED,
    OrderStatus.PARTIAL,
    OrderStatus.CANCELLED,
    OrderStatus.EXPIRED,
)


@dataclass
class TrackedOrder:
    intent: OrderIntent
    candidate: Candidate
    phase: str
    sent_at: datetime
    decision: RiskDecision | None = None
    record: OrderRecord | None = None
    error: str | None = None  # gateway raised; outcome unknown

    @property
    def approved(self) -> bool:
        return self.decision is None or self.decision.approved

    @property
    def price(self) -> float:
        return self.intent.price

    def filled_cost(self) -> float:
        rec = self.record
        if rec is None:
            return 0.0
        if rec.total_cost:
            return abs(rec.total_cost)
        return rec.quantity_traded * self.price

    def remaining(self) -> float:
        rec = self.record
        if rec is None:
            return float(self.intent.quantity)
        if rec.remaining_quantity is not None:
            return max(0.0, rec.remaining_quantity)
        qty = rec.quantity if rec.quantity is not None else self.intent.quantity
        return max(0.0, qty - rec.quantity_traded)

    def is_open(self, now: datetime, grace: timedelta) -> bool:
        if not self.approved or self.record is None:
            return False
        if self.record.status not in (
            OrderStatus.PENDING,
            OrderStatus.SENT,
            OrderStatus.RESTING,
            OrderStatus.UNKNOWN,
        ):
            return False
        exp = self.intent.expiration
        return not (exp is not None and now > exp + grace) and self.remaining() > 0

    def committed(self, now: datetime, grace: timedelta) -> float:
        """Budget this order uses: fills plus the worst case of what is still open."""
        if not self.approved:
            return 0.0
        rec = self.record
        if rec is None:
            # The gateway raised: we cannot know whether it was sent. Be conservative.
            return self.intent.max_cost
        if rec.status is OrderStatus.PAPER:
            return self.intent.max_cost  # paper: assume a hit at the displayed price fills
        if rec.status is OrderStatus.REJECTED or rec.status in _TERMINAL_FILLED:
            return self.filled_cost()
        if self.is_open(now, grace):
            return self.filled_cost() + self.remaining() * self.price
        return self.filled_cost()

    def status_label(self) -> str:
        if not self.approved:
            return "risk_rejected"
        if self.record is None:
            return "error"
        return self.record.status.value


@dataclass
class AttemptOutcome:
    accepted: int = 0
    not_open: int = 0
    retryable: int = 0  # rate limited
    rejected: int = 0  # other rejections (risk or SIG)
    errors: int = 0  # gateway raised
    not_open_exchanges: set[str] = field(default_factory=set)
    rejected_codes: Counter[str] = field(default_factory=Counter)


# Risk rejections for a hard limit: that exchange is skipped for
# ``limit_reject_cooldown_s`` (5 min), then re-evaluated from scratch (policy section 5:
# rejected intents are never re-sent with parameters altered to get around a limit).
_LIMIT_REJECTIONS = frozenset(
    {
        RejectReason.MAX_ORDER_COST,
        RejectReason.MAX_EXCHANGE_POSITION,
        RejectReason.MAX_CAPITAL_AT_RISK,
        RejectReason.MAX_D_DELTA,
        RejectReason.MAX_RACE_EXPOSURE,
        RejectReason.STRATEGY_BUDGET,
        RejectReason.STRATEGY_EXCHANGE_CAP,
        RejectReason.MAPPING_NOT_VERIFIED,
        RejectReason.PARTY_UNKNOWN,
        RejectReason.OFF_TICK,
    }
)
# Risk rejections meaning "stop trading altogether".
_HALT_REJECTIONS = frozenset(
    {
        RejectReason.KILL_SWITCH,
        RejectReason.LOSS_STOP_PAUSED,
        RejectReason.BOT_DISABLED,
        RejectReason.STRATEGY_DISABLED,
    }
)


def rejection_label(decision: RiskDecision, record: OrderRecord | None) -> str | None:
    if not decision.approved:
        return "risk:" + ",".join(r.value for r in decision.reasons)
    if record is not None and record.status is OrderStatus.REJECTED:
        return f"sig:{record.http_status}:{record.error_code}"
    return None


def make_not_open_predicate(
    cfg: SniperConfig,
) -> Callable[[RiskDecision, OrderRecord | None], bool]:
    pattern = re.compile(cfg.not_open_message_pattern, re.IGNORECASE)

    def is_not_open(decision: RiskDecision, record: OrderRecord | None) -> bool:
        if not decision.approved:
            return RejectReason.MARKET_NOT_OPEN in decision.reasons
        if record is None or record.status is not OrderStatus.REJECTED:
            return False
        code = record.error_code
        if code in cfg.never_retry_codes:
            return False
        if code in cfg.not_open_codes:
            return True
        if cfg.not_open_forbidden and record.http_status == 403:
            return True
        msg = record.error_message or ""
        return record.http_status in (400, 403, 409, 422) and bool(pattern.search(msg))

    return is_not_open


@dataclass
class _Trigger:
    """A pending event trigger: the freshest pushed book and when we first saw it."""

    book: OrderBook
    first_seen: datetime


@dataclass
class EventStats:
    """Event-driven path counters (for the report and the status line)."""

    updates: int = 0  # BookUpdates seen while the event path was live
    triggers: int = 0  # ... that passed the cheap filters (verified, open, FV ok)
    evaluations: int = 0
    fires: int = 0  # exchanges sent in an event batch
    orders: int = 0
    batches: int = 0
    deferred_rate: int = 0  # fire postponed by the global rate cap
    deferred_budget: int = 0  # fire postponed: no key with write budget left
    dropped_orders: int = 0  # more batches than rate/budget allowed (lowest edges)
    live_since: datetime | None = None
    live_until: datetime | None = None
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=2000))

    def seconds_live(self, now: datetime) -> float:
        if self.live_since is None:
            return 0.0
        return max(0.0, ((self.live_until or now) - self.live_since).total_seconds())

    def describe(self, now: datetime) -> str:
        secs = self.seconds_live(now)
        if self.live_since is None:
            return "event-driven: not active"
        rate = self.triggers / secs if secs > 0 else 0.0
        lat = sorted(self.latencies_ms)
        lat_s = (
            f", book-to-submit latency median {statistics.median(lat):.0f} ms, "
            f"p90 {lat[min(len(lat) - 1, int(0.9 * len(lat)))]:.0f} ms"
            if lat
            else ""
        )
        return (
            f"event-driven: {self.triggers} triggers ({rate:.2f}/s over {secs:.0f} s), "
            f"{self.fires} exchange fires, {self.orders} orders in {self.batches} batches"
            f"{lat_s}; deferred by rate cap {self.deferred_rate}, by write budget "
            f"{self.deferred_budget}"
        )


# --------------------------------------------------------------------------------------
# The sniper
# --------------------------------------------------------------------------------------


class OpeningSniper:
    """Run with ``await OpeningSniper(...).run()``; returns a ``SniperSummary``.

    Dependencies:
      gateway         OrderGateway (risk manager + executor); the only way to trade.
                      Production gateways (``RiskGatedExecutor``) are bound to ONE key and
                      reject intents for any other key, so pass ``gateways`` with one
                      gateway per key in ``config.keys``. A single ``gateway`` with a
                      ``bot`` attribute is used only for that key; one without ``bot``
                      (test fakes) is used for every key.
      gateways        optional {KeyName: OrderGateway}; keys without a gateway are unused
      fair_values     FairValueProvider
      mappings        MappingProvider (verification + party)
      books           BookProvider (realtime SIG books, also used for markouts)
      quote_reader    QuoteReader (SIG bulk prices) or None to skip the 11:59:50 refresh
      clock           Clock (SystemClock in production, FakeClock in tests)
      existing_d_delta  callable -> account D-delta of existing positions (read once at
                      start; the sniper adds its own commitments on top)
      record_sniper_candidate  optional sink for every evaluated candidate (dict)
      bus             optional EventBus: consumes Fill/OrderRecord/OrderUpdate/Kill/Pause
                      (and BookUpdate when ``config.event_driven``) events, publishes
                      AlertEvents
      fade_cap        callable -> live per-exchange cap the risk config applies to
                      "sniper:fade" intents (None = unknown: ``fade_exchange_cap``)
    """

    def __init__(
        self,
        *,
        gateway: OrderGateway | None = None,
        gateways: Mapping[KeyName, OrderGateway] | None = None,
        fair_values: FairValueProvider,
        mappings: MappingProvider,
        books: BookProvider,
        quote_reader: QuoteReader | None = None,
        book_seeder: BookSeeder | None = None,
        clock: Clock | None = None,
        limits: RiskLimits | None = None,
        config: SniperConfig | None = None,
        existing_d_delta: Callable[[], float] | None = None,
        record_sniper_candidate: CandidateSink | None = None,
        bus: EventBus | None = None,
        report_path: Path | None = DEFAULT_REPORT_PATH,
        mode_note: str = "",
        fade_cap: Callable[[], float | None] | None = None,
        account_view: Callable[[], AccountView | None] | None = None,
    ) -> None:
        self.gateways: dict[KeyName, OrderGateway] = dict(gateways or {})
        if gateway is not None:
            bound = getattr(gateway, "bot", None)
            if isinstance(bound, KeyName):
                self.gateways.setdefault(bound, gateway)
            else:
                for k in (config or SniperConfig()).keys:
                    self.gateways.setdefault(k, gateway)
        if not self.gateways:
            raise ValueError("OpeningSniper needs at least one OrderGateway")
        self.books = books
        self.mappings = mappings
        self.quote_reader = quote_reader
        self.book_seeder = book_seeder
        self.clock: Clock = clock or SystemClock()
        self.limits = limits or RiskLimits()
        self.cfg = config or SniperConfig()
        self.engine = CandidateEngine(
            fair_values=fair_values,
            mappings=mappings,
            books=books,
            limits=self.limits,
            config=self.cfg,
            fade_cap=fade_cap,
            account_view=account_view,
        )
        self._existing_d_delta = existing_d_delta or (lambda: 0.0)
        self._sink = record_sniper_candidate
        self._bus = bus
        sub_types: list[type[Event]] = [
            FillEvent, OrderRecordEvent, OrderUpdateEvent, KillEvent, PauseEvent,
        ]
        if self.cfg.event_driven:
            sub_types.append(BookUpdate)
        self._sub: Subscription | None = (
            bus.subscribe(*sub_types, name="sniper") if bus is not None else None
        )
        self.report_path = report_path
        self.mode_note = mode_note
        self._is_not_open = make_not_open_predicate(self.cfg)
        self._grace = timedelta(seconds=self.cfg.expiry_grace_s)

        self.quotes: dict[str, Quote] = {}
        self.orders: list[TrackedOrder] = []
        self._by_key: dict[str, TrackedOrder] = {}  # idempotency key -> order
        self._by_order_id: dict[str, TrackedOrder] = {}
        self._pending_fills: list[Fill] = []
        self.markouts = MarkoutTracker(horizon_s=self.cfg.markout_horizon_s)
        self.windows = {
            k: KeyWriteWindow(self.cfg.writes_per_key_per_min) for k in self.cfg.keys
        }
        self._paused_keys: set[KeyName] = set()
        self._key_turn = 0
        # Exchanges we no longer try: still "not open" after the open, or rejected by SIG
        # with a non-retryable per-order code.
        self.closed_exchanges: set[str] = set()
        # Risk-limit rejections: exchange -> not re-evaluated before this instant.
        self.limit_cooldown_until: dict[str, datetime] = {}
        # Refused "not open" right around SIG's open (clock skew): retried shortly.
        self._skew_retry: set[str] = set()
        self.rejections: Counter[str] = Counter()
        self.alerts: list[AlertEvent] = []
        self.not_open_attempts = 0
        self.opened_at: datetime | None = None
        self.candidates_at_open = 0
        self.stopped = False
        self.stop_reason = "window ended"
        self._base_d = 0.0
        self._started_at: datetime | None = None
        self.last_candidates: list[Candidate] = []
        # Event-driven path (live only inside the re-scan window)
        self._events_live = False
        self._pending: dict[str, _Trigger] = {}
        self._last_event_submit: dict[str, datetime] = {}
        self._event_retry_at: datetime | None = None
        # Global event write cap as a strict sliding window: at most ``cap`` event writes
        # in any ``cap / rate`` seconds (2/s -> 2 in any 1 s; 0.5/s -> 1 in any 2 s).
        rate = max(self.cfg.event_global_max_per_s, 1e-6)
        cap = max(1, math.floor(rate + EPS))
        self._event_rate = KeyWriteWindow(cap, window_s=cap / rate)
        self.event_stats = EventStats()

    # ---------------------------------------------------------------- state / exposure

    def set_limits(self, limits: RiskLimits) -> None:
        """Live size change (risk/autoscale.py): sizing, budget, per-market cap and order
        splitting read ``self.limits`` / ``engine.limits`` on every scan."""
        self.limits = limits
        self.engine.limits = limits

    def cooling(self, now: datetime) -> set[str]:
        """Exchanges still inside their risk-limit rejection cooldown."""
        return {ex for ex, until in self.limit_cooldown_until.items() if until > now}

    def exposure(self, now: datetime | None = None) -> ExposureView:
        now = now or self.clock.now()
        view = ExposureView(d_delta=self._base_d,
                            closed_exchanges=self.closed_exchanges | self.cooling(now))
        for o in self.orders:
            c = o.committed(now, self._grace)
            if c <= 0:
                continue
            ex = o.intent.exchange_id
            view.total_committed += c
            view.per_exchange[ex] = view.per_exchange.get(ex, 0.0) + c
            view.d_delta += o.candidate.d_sign * c
            if o.is_open(now, self._grace):
                view.open_sides.setdefault(ex, set()).add(o.intent.side)
        return view

    def active_keys(self) -> list[KeyName]:
        return [
            k for k in self.cfg.keys if k not in self._paused_keys and k in self.gateways
        ]

    # ---------------------------------------------------------------- events

    def handle_event(self, event: Event) -> None:
        if isinstance(event, KillEvent):
            if event.active:
                self._stop(f"kill switch engaged ({event.reason})", AlertLevel.WARN)
        elif isinstance(event, PauseEvent):
            self._on_pause(event)
        elif isinstance(event, OrderRecordEvent):
            tracked = self._by_key.get(str(event.record.idempotency_key))
            if tracked is not None:
                self._set_record(tracked, event.record)
        elif isinstance(event, OrderUpdateEvent):
            tracked = self._by_order_id.get(event.order_id)
            if tracked is not None and tracked.record is not None:
                self._apply_update(tracked, event)
        elif isinstance(event, FillEvent):
            self._on_fill(event.fill)
        elif isinstance(event, BookUpdate):
            self._on_book(event.book)

    def _on_pause(self, event: PauseEvent) -> None:
        scope = event.scope.lower()
        if scope in ("all", STRATEGY, KeyName.SNIPER.value):
            if event.active:
                self._stop(f"paused ({event.scope}: {event.reason})", AlertLevel.WARN)
            return
        for k in self.cfg.keys:
            if scope == k.value:
                if event.active:
                    self._paused_keys.add(k)
                else:
                    self._paused_keys.discard(k)

    def _set_record(self, tracked: TrackedOrder, record: OrderRecord) -> None:
        tracked.record = record
        if record.order_id:
            self._by_order_id[record.order_id] = tracked
            self._match_pending_fills()

    def _apply_update(self, tracked: TrackedOrder, ev: OrderUpdateEvent) -> None:
        rec = tracked.record
        assert rec is not None
        qty = rec.quantity if rec.quantity is not None else tracked.intent.quantity
        remaining = max(0.0, qty - ev.quantity_traded)
        if ev.open:
            status = OrderStatus.RESTING
        elif remaining <= EPS:
            status = OrderStatus.FILLED
        elif ev.quantity_traded > 0:
            status = OrderStatus.PARTIAL
        else:
            status = OrderStatus.CANCELLED
        tracked.record = rec.model_copy(
            update={
                "status": status,
                "quantity_traded": ev.quantity_traded,
                "total_cost": ev.total_cost,
                "remaining_quantity": remaining,
                "updated_at": ev.ts,
            }
        )

    def _on_fill(self, fill: Fill) -> None:
        tracked = self._by_order_id.get(fill.order_id or "")
        if tracked is None:
            self._pending_fills.append(fill)
            return
        c = tracked.candidate
        ref_mid = (
            (c.best_bid + c.best_ask) / 2
            if c.best_bid is not None and c.best_ask is not None
            else None
        )
        if self.markouts.add(fill, tracked.intent.fair_value, ref_mid):
            log.info(
                "sniper.fill",
                exchange_id=fill.exchange_id,
                side=fill.side.value,
                price=fill.price,
                quantity=fill.quantity,
                order_id=fill.order_id,
            )

    def _match_pending_fills(self) -> None:
        pending, self._pending_fills = self._pending_fills, []
        for f in pending:
            self._on_fill(f)

    def _drain(self) -> None:
        if self._sub is None:
            return
        while (ev := self._sub.get_nowait()) is not None:
            self.handle_event(ev)

    # ---------------------------------------------------------------- alerts / stop

    def _alert(self, level: AlertLevel, title: str, body: str = "") -> None:
        ev = AlertEvent(level=level, title=title, body=body, ts=self.clock.now())
        self.alerts.append(ev)
        log.warning("sniper.alert", level=level.value, title=title, body=body)
        if self._bus is not None:
            self._bus.publish_nowait(ev)

    def _stop(self, reason: str, level: AlertLevel | None = None) -> None:
        if self.stopped:
            return
        self.stopped = True
        self.stop_reason = reason
        self._events_live = False
        self._pending.clear()
        log.warning("sniper.stop", reason=reason)
        if level is not None:
            self._alert(level, "Sniper stopped", reason)

    async def _housekeeping(self) -> None:
        self._drain()
        now = self.clock.now()
        self.markouts.update(now, self.books)
        measured = self.markouts.measured()
        mean = self.markouts.mean_markout()
        if (
            not self.stopped
            and len(measured) >= self.cfg.markout_min_fills
            and mean is not None
            and mean < self.cfg.markout_stop_below
        ):
            self._stop(f"markout guard: mean 5-min markout {mean:+.3f} over {len(measured)} fills")
            n = await self._cancel_open_orders("sniper markout guard")
            self._alert(
                AlertLevel.CRITICAL,
                "Sniper markout guard tripped",
                f"Mean 5-minute markout {mean:+.3f} across {len(measured)} fills (limit "
                f"{self.cfg.markout_stop_below:+.2f}). Sniper stopped; cancelled {n} "
                "order(s) on its exchanges. SIG's market maker may be picking us off.",
            )

    async def _cancel_open_orders(self, reason: str) -> int:
        now = self.clock.now()
        # Cancel on the key that placed each order (a gateway cancels on its own key).
        targets: dict[int, tuple[OrderGateway, set[str]]] = {}
        for o in self.orders:
            if not o.is_open(now, self._grace):
                continue
            gw = self.gateways.get(o.intent.bot)
            if gw is None:
                continue
            targets.setdefault(id(gw), (gw, set()))[1].add(o.intent.exchange_id)
        total = 0
        for gw, exchanges in targets.values():
            for ex in sorted(exchanges):
                try:
                    total += await gw.cancel_all(exchange_id=ex, reason=reason)
                except Exception as exc:  # keep cancelling the rest
                    log.error("sniper.cancel_failed", exchange_id=ex, error=repr(exc))
                    self._alert(AlertLevel.CRITICAL, "Sniper cancel failed", f"{ex}: {exc!r}")
        return total

    async def _wait_until(
        self, when: datetime, done: Callable[[], bool] | None = None
    ) -> bool:
        """Sleep until ``when`` in ``tick_s`` steps, handling events in between.
        Returns False if the sniper stopped meanwhile."""
        tick = timedelta(seconds=self.cfg.tick_s)
        while True:
            await self._housekeeping()
            if self.stopped:
                return False
            if self._pending:
                await self._maybe_fire_events()
                if self.stopped:
                    return False
            now = self.clock.now()
            if now >= when or (done is not None and done()):
                return True
            target = min(when, now + tick)
            nxt = self._next_event_at()
            if nxt is not None:
                # never a zero-length sleep (no busy loop while budget is exhausted)
                target = min(target, max(nxt, now + timedelta(milliseconds=5)))
            await self._sleep_until(target)

    async def _sleep_until(self, target: datetime) -> None:
        """Sleep until ``target``; while the event path is live, wake early on the first
        bus event (handled at once, so a BookUpdate is acted on within the coalescing
        window instead of the next ``tick_s``)."""
        sub = self._sub
        if not self._events_live or sub is None:
            await self.clock.sleep_until(target)
            return
        if not sub.queue.empty():
            await asyncio.sleep(0)
            return
        sleeper = asyncio.ensure_future(self.clock.sleep_until(target))
        waiter = asyncio.ensure_future(sub.get())
        try:
            await asyncio.wait({sleeper, waiter}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (sleeper, waiter):
                if not t.done():
                    t.cancel()  # a cancelled Queue.get never loses an item
        if waiter.done() and not waiter.cancelled():
            self.handle_event(waiter.result())

    # ---------------------------------------------------------------- event-driven path

    def _on_book(self, book: OrderBook) -> None:
        """Cheap filters only; evaluation happens in ``_maybe_fire_events``."""
        if self.cfg.sweep_enabled and not self.stopped:
            self.engine.observe_book(book, self.clock.now())  # sweep history (cheap)
        if not self._events_live or self.stopped:
            return
        cfg = self.cfg
        now = self.clock.now()
        if now < cfg.open_at or now >= cfg.rescan_until:
            return
        self.event_stats.updates += 1
        ex = book.exchange_id
        if ex in self.closed_exchanges or not self.mappings.is_verified(ex):
            return
        until = self.limit_cooldown_until.get(ex)
        if until is not None and until > now:
            return
        fv = self.engine.fair_values.get(ex)
        if (
            fv is None
            or fv.confidence < cfg.min_confidence - EPS
            or fv.age_s(now) > self.limits.fv_stale_fast_s
        ):
            return
        self.event_stats.triggers += 1
        prev = self._pending.get(ex)
        if prev is None:
            self._pending[ex] = _Trigger(book=book, first_seen=now)
        else:
            prev.book = freshest_book(book, prev.book) or book

    def _trigger_due(self, ex: str, trig: _Trigger) -> datetime:
        due = trig.first_seen + timedelta(seconds=self.cfg.event_coalesce_s)
        last = self._last_event_submit.get(ex)
        if last is not None:
            due = max(due, last + timedelta(seconds=self.cfg.event_min_gap_s))
        return due

    def _next_event_at(self) -> datetime | None:
        if not self._pending:
            return None
        due = min(self._trigger_due(ex, t) for ex, t in self._pending.items())
        if self._event_retry_at is not None:
            due = max(due, self._event_retry_at)
        return due

    def _event_keys(self, now: datetime) -> dict[KeyName, int]:
        """Keys the event path may write on now -> how many writes it may use."""
        out: dict[KeyName, int] = {}
        for k in self.active_keys():
            free = self.windows[k].available(now) - self.cfg.event_key_reserve
            if free >= 1:
                out[k] = free
        return out

    def _in_flight_or_resting(self, ex: str, side: Side, price: float, now: datetime) -> bool:
        """A sniper order on ``ex`` at this side/price is still open (or its outcome is
        unknown because the gateway raised)."""
        for o in self.orders:
            i = o.intent
            if i.exchange_id != ex or i.side is not side or abs(i.price - price) > 1e-9:
                continue
            if o.is_open(now, self._grace):
                return True
            if o.record is None and o.approved and o.error is not None:
                exp = i.expiration
                if exp is None or now <= exp + self._grace:
                    return True
        return False

    async def _maybe_fire_events(self) -> None:
        cfg = self.cfg
        if not self._pending or self.stopped:
            return
        now = self.clock.now()
        if not self._events_live or now >= cfg.rescan_until:
            self._pending.clear()
            return
        nxt = self._next_event_at()
        if nxt is None or nxt > now:
            return
        self._event_retry_at = None
        gap = timedelta(seconds=cfg.event_min_gap_s)
        ready = sorted(
            ex
            for ex in self._pending
            if (last := self._last_event_submit.get(ex)) is None or last + gap <= now
        )
        if not ready:
            return
        if self._event_rate.available(now) < 1:
            self.event_stats.deferred_rate += 1
            self._event_retry_at = self._event_rate.next_free_at(now)
            return
        keys = self._event_keys(now)
        if not keys:
            self.event_stats.deferred_budget += 1
            self._event_retry_at = now + timedelta(seconds=cfg.event_retry_s)
            if self.event_stats.deferred_budget % 20 == 1:
                log.warning("sniper.event_no_write_budget", pending=len(self._pending))
            return

        exposure = self.exposure(now)
        evals: list[Candidate] = []
        used_books: dict[str, OrderBook] = {}
        for ex in ready:
            trig = self._pending.pop(ex)
            book = freshest_book(trig.book, self.engine.book(ex)) or trig.book
            used_books[ex] = book
            # The pushed book is the freshest view: bulk quotes are not consulted here.
            c = self.engine.evaluate(ex, now=now, quote=None, exposure=exposure, book=book)
            if (
                c.decision == "eligible"
                and c.side is not None
                and c.price is not None
                and self._in_flight_or_resting(ex, c.side, c.price, now)
            ):
                c = dataclasses.replace(c, decision="skip:order_resting")
            evals.append(c)
        self.event_stats.evaluations += len(evals)
        cands = self.engine.allocate(evals, exposure)
        specs = self._order_specs(cands)
        if not specs:
            return

        submit_at = self.clock.now()
        allowed = self._event_rate.available(submit_at)
        batches: list[tuple[KeyName, list[tuple[OrderIntent, Candidate]]]] = []
        order = [k for k in self.active_keys() if k in keys]
        dropped = 0
        for chunk in chunked(specs, cfg.batch_size):
            key: KeyName | None = None
            if len(batches) < allowed:
                for i in range(len(order)):
                    k = order[(self._key_turn + i) % len(order)]
                    if keys[k] >= 1:
                        key = k
                        self._key_turn = (self._key_turn + i + 1) % max(1, len(order))
                        break
            if key is None:
                dropped += len(chunk)
                continue
            keys[key] -= 1
            batches.append((key, [(self._intent(c, q, key, submit_at), c) for c, q in chunk]))
        if dropped:
            self.event_stats.dropped_orders += dropped
            log.warning("sniper.event_orders_dropped", dropped_orders=dropped)
        if not batches or self.stopped:
            return

        fired: dict[str, Candidate] = {}
        for _, batch in batches:
            for _, c in batch:
                fired.setdefault(c.exchange_id, c)
        for ex, c in fired.items():
            book = used_books[ex]
            lat_recv = (submit_at - book.received_at).total_seconds() * 1000
            lat_asof = (
                (submit_at - book.as_of.at).total_seconds() * 1000
                if book.as_of is not None
                else None
            )
            self.event_stats.latencies_ms.append(lat_recv)
            log.info(
                "sniper.event_trigger",
                exchange_id=ex,
                side=c.side.value if c.side else None,
                price=c.price,
                fair=c.fair,
                edge=round(c.edge or 0.0, 4),
                qty=c.qty,
                latency_received_ms=round(lat_recv, 1),
                latency_as_of_ms=round(lat_asof, 1) if lat_asof is not None else None,
                book_origin=book.origin,
            )
        self._event_rate.record(submit_at, len(batches))
        for ex in fired:
            self._last_event_submit[ex] = submit_at
        self.event_stats.fires += len(fired)
        self.event_stats.batches += len(batches)
        self.event_stats.orders += sum(len(b) for _, b in batches)
        outcome = await self._submit(batches, "event")
        if outcome.accepted:
            self._mark_open(outcome)
        self._alert_rejections(outcome, "event")
        # Storage: only candidates that had an edge (no_edge evaluations would flood it).
        await self._log_candidates([c for c in cands if c.edge is not None], "event")

    def _set_events_live(self, live: bool) -> None:
        now = self.clock.now()
        self._events_live = live and self.cfg.event_driven and not self.stopped
        if self._events_live:
            if self.event_stats.live_since is None:
                self.event_stats.live_since = now
            self.event_stats.live_until = None
            log.info("sniper.event_driven_on", until=self.cfg.rescan_until.isoformat())
        else:
            self._pending.clear()
            if self.event_stats.live_since is not None and self.event_stats.live_until is None:
                self.event_stats.live_until = now
                log.info("sniper.event_driven_off", stats=self.event_stats.describe(now))

    # ---------------------------------------------------------------- candidates

    def compute(
        self, now: datetime | None = None, only: set[str] | None = None
    ) -> list[Candidate]:
        now = now or self.clock.now()
        cands = self.engine.candidates(
            now=now, quotes=self.quotes, exposure=self.exposure(now), only=only
        )
        self.last_candidates = cands
        return cands

    async def _log_candidates(self, cands: Sequence[Candidate], phase: str) -> None:
        now = self.clock.now()
        sel = [c for c in cands if c.selected]
        log.info(
            "sniper.candidates",
            phase=phase,
            evaluated=len(cands),
            selected=len(sel),
            cost=round(sum(c.cost for c in sel), 2),
            ev=round(sum(c.ev for c in sel), 2),
        )
        for c in cands:
            row = c.as_row(phase, now)
            if c.decision not in ("skip:not_verified",):
                log.debug("sniper.candidate", **row)
            if self._sink is not None:
                try:
                    res = self._sink(row)
                    if inspect.isawaitable(res):
                        await res
                except Exception as exc:  # storage must never break trading
                    log.error("sniper.candidate_sink_failed", error=repr(exc))

    async def seed_books(self) -> int:
        """At 11:55: fetch REST books for candidate exchanges the realtime cache lacks."""
        if self.book_seeder is None:
            return 0
        missing = [
            ex for ex in self.engine.refresh_ids(self.clock.now()) if self.books.get(ex) is None
        ][: self.cfg.seed_max_books]
        if not missing:
            return 0
        try:
            fetched = list(await self.book_seeder(missing))
        except Exception as exc:
            log.warning("sniper.book_seed_failed", error=repr(exc))
            return 0
        for b in fetched:
            self.engine.extra_books[b.exchange_id] = b
        log.info("sniper.books_seeded", requested=len(missing), got=len(fetched))
        return len(fetched)

    async def refresh_quotes(self) -> int:
        if self.quote_reader is None:
            return 0
        ids = self.engine.refresh_ids(self.clock.now())
        if not ids:
            return 0
        chunks = list(chunked(ids, self.cfg.prices_chunk))
        results = await asyncio.gather(
            *(self.quote_reader.get_prices(c) for c in chunks), return_exceptions=True
        )
        n = 0
        for res in results:
            if isinstance(res, BaseException):
                log.warning("sniper.quote_refresh_failed", error=repr(res))
                continue
            for q in quotes_of(res):
                self.quotes[q.exchange_id] = q
                n += 1
        return n

    # ---------------------------------------------------------------- order building

    def _order_specs(self, cands: Iterable[Candidate]) -> list[tuple[Candidate, int]]:
        specs: list[tuple[Candidate, int]] = []
        for c in selected_sorted(cands):
            assert c.price is not None
            for q in split_order_quantities(c.qty, c.price, self.limits.max_order_cost):
                specs.append((c, q))
        return specs

    def _intent(self, c: Candidate, qty: int, key: KeyName, at: datetime) -> OrderIntent:
        assert c.side is not None and c.price is not None and c.fair_side is not None
        ttl = (self.cfg.fade_ttl_s if c.fade else self.cfg.sweep_ttl_s if c.sweep
               else self.cfg.order_ttl_s)
        return OrderIntent(
            bot=key,
            strategy=c.strategy,
            speed=Speed.FAST,
            exchange_id=c.exchange_id,
            market_id=c.market_id,
            side=c.side,
            action=Action.BUY,
            quantity=qty,
            price=c.price,
            expiration=at + timedelta(seconds=ttl),
            fair_value=c.fair,
            min_edge=c.min_edge or 0.0,
            reason=(
                f"{'sniper fade' if c.fade else 'sniper sweep' if c.sweep else 'sniper'}: "
                f"buy {c.side.value.upper()} "
                f"at {c.price:.3f}, fair "
                f"{c.fair_side:.3f}, edge {c.edge or 0:+.3f} ({c.tier})"
            ),
            created_at=at,
        )

    def _next_key(self, need: int = 1, reserve: int = 0) -> KeyName | None:
        """Round-robin over active keys with at least ``need + reserve`` writes free."""
        keys = self.active_keys()
        now = self.clock.now()
        for i in range(len(keys)):
            k = keys[(self._key_turn + i) % len(keys)]
            if self.windows[k].available(now) >= need + reserve:
                self._key_turn = (self._key_turn + i + 1) % len(keys)
                return k
        return None

    def _assign_batches(
        self, specs: Sequence[tuple[Candidate, int]], at: datetime
    ) -> list[tuple[KeyName, list[tuple[OrderIntent, Candidate]]]]:
        """Chunk into <= batch_size orders (best edge first), alternating keys.
        Batches that no key has write budget for are dropped (logged)."""
        out: list[tuple[KeyName, list[tuple[OrderIntent, Candidate]]]] = []
        planned: Counter[KeyName] = Counter()
        now = self.clock.now()
        keys = self.active_keys()
        for chunk in chunked(list(specs), self.cfg.batch_size):
            key: KeyName | None = None
            for i in range(len(keys)):
                k = keys[(self._key_turn + i) % len(keys)]
                if self.windows[k].available(now) - planned[k] >= 1:
                    key = k
                    self._key_turn = (self._key_turn + i + 1) % len(keys)
                    break
            if key is None:
                log.warning("sniper.no_write_budget", dropped_orders=len(chunk))
                continue
            planned[key] += 1
            out.append((key, [(self._intent(c, q, key, at), c) for c, q in chunk]))
        return out

    # ---------------------------------------------------------------- submission

    async def _submit(
        self,
        batches: Sequence[tuple[KeyName, list[tuple[OrderIntent, Candidate]]]],
        phase: str,
    ) -> AttemptOutcome:
        outcome = AttemptOutcome()
        if not batches:
            return outcome
        now = self.clock.now()
        for key, _ in batches:
            self.windows[key].record(now)
        results = await asyncio.gather(
            *(self.gateways[k].submit_batch([i for i, _ in b]) for k, b in batches),
            return_exceptions=True,
        )
        sent_at = now
        for (key, batch), res in zip(batches, results, strict=True):
            if isinstance(res, BaseException):
                if isinstance(res, asyncio.CancelledError):
                    raise res
                log.error("sniper.batch_failed", key=key.value, phase=phase, error=repr(res))
                self._alert(
                    AlertLevel.WARN,
                    "Sniper batch failed",
                    f"{len(batch)} orders on key {key.value}: {res!r}. Outcome unknown; "
                    "their budget stays reserved and they are not retried.",
                )
                for intent, cand in batch:
                    self._track(TrackedOrder(intent, cand, phase, sent_at, error=repr(res)))
                    outcome.errors += 1
                    self.rejections["error:gateway_exception"] += 1
                continue
            if len(res) != len(batch):
                log.error("sniper.batch_result_mismatch", sent=len(batch), got=len(res))
            for idx, (intent, cand) in enumerate(batch):
                if idx >= len(res):
                    self._track(TrackedOrder(intent, cand, phase, sent_at, error="no result"))
                    outcome.errors += 1
                    continue
                decision, record = res[idx]
                tracked = TrackedOrder(intent, cand, phase, sent_at, decision=decision)
                self._track(tracked)
                if record is not None:
                    self._set_record(tracked, record)
                self._classify(key, decision, record, intent, outcome)
        log.info(
            "sniper.submitted",
            phase=phase,
            batches=len(batches),
            accepted=outcome.accepted,
            not_open=outcome.not_open,
            rejected=outcome.rejected,
            retryable=outcome.retryable,
            errors=outcome.errors,
        )
        return outcome

    def _track(self, tracked: TrackedOrder) -> None:
        self.orders.append(tracked)
        if tracked.decision is not None and tracked.decision.idempotency_key is not None:
            self._by_key[str(tracked.decision.idempotency_key)] = tracked

    def _classify(
        self,
        key: KeyName,
        decision: RiskDecision,
        record: OrderRecord | None,
        intent: OrderIntent,
        outcome: AttemptOutcome,
    ) -> None:
        label = rejection_label(decision, record)
        if label is None:
            if decision.approved and record is None:
                outcome.errors += 1
                self.rejections["error:no_record"] += 1
            else:
                outcome.accepted += 1
            return
        self.rejections[label] += 1
        if self._is_not_open(decision, record):
            outcome.not_open += 1
            outcome.not_open_exchanges.add(intent.exchange_id)
            return
        rate_limited = (not decision.approved and RejectReason.RATE_LIMIT in decision.reasons) or (
            record is not None
            and (record.http_status == 429 or record.error_code == "RATE_LIMITED")
        )
        if rate_limited:
            if record is not None and record.http_status == 429:
                self.windows[key].block_for(self.clock.now(), self.cfg.rate_limit_cooldown_s)
            outcome.retryable += 1
            return
        outcome.rejected += 1
        outcome.rejected_codes[label] += 1
        if not decision.approved:
            reasons = set(decision.reasons)
            if reasons & _HALT_REJECTIONS:
                self._stop(f"risk manager refuses trading ({label})", AlertLevel.CRITICAL)
            elif reasons & _LIMIT_REJECTIONS:
                # Short cooldown, not the rest of the day: limits are state-dependent
                # (exposure moves, bankroll-scaled caps) and the next try is a fresh
                # evaluation under the then-current view.
                self.limit_cooldown_until[intent.exchange_id] = self.clock.now() + timedelta(
                    seconds=self.cfg.limit_reject_cooldown_s)
            return
        if record is not None:
            if record.error_code in self.cfg.never_retry_codes:
                # Key/account problem (terms, scopes, revoked key): stop using this key.
                if key not in self._paused_keys:
                    self._paused_keys.add(key)
                    self._alert(
                        AlertLevel.CRITICAL,
                        f"Sniper key '{key.value}' disabled",
                        f"SIG answered {record.http_status} {record.error_code}: "
                        f"{record.error_message or ''}. Fix the key/account; not retrying.",
                    )
                if not self.active_keys():
                    self._stop("no usable API key left")
            else:
                # Per-order SIG rejection: do not keep re-sending to this exchange.
                self.closed_exchanges.add(intent.exchange_id)

    def _mark_open(self, outcome: AttemptOutcome) -> None:
        now = self.clock.now()
        if self.opened_at is None:
            self.opened_at = now
            log.info("sniper.market_open", at=self.opened_at.isoformat())
        if not outcome.not_open_exchanges:
            return
        if now <= self.opened_at + timedelta(seconds=self.cfg.open_skew_grace_s):
            # Probably sent a few ms before SIG's open: retry these soon.
            self._skew_retry |= outcome.not_open_exchanges
            return
        self._close_not_open(outcome.not_open_exchanges)

    def _close_not_open(self, exchanges: set[str]) -> None:
        if exchanges:
            self.closed_exchanges |= exchanges
            self._alert(
                AlertLevel.WARN,
                "Sniper: some markets closed after the open",
                f"{len(exchanges)} exchange(s) still refuse orders as not "
                f"open; skipping them: {sorted(exchanges)[:20]}",
            )

    def _alert_rejections(self, outcome: AttemptOutcome, phase: str) -> None:
        if outcome.rejected_codes:
            top = ", ".join(f"{k} x{v}" for k, v in outcome.rejected_codes.most_common(5))
            self._alert(
                AlertLevel.CRITICAL if phase == "open" else AlertLevel.WARN,
                f"Sniper orders rejected ({phase})",
                f"{outcome.rejected} rejected, not retried: {top}",
            )

    # ---------------------------------------------------------------- phases

    async def run(self) -> SniperSummary:
        self._started_at = self.clock.now()
        try:
            self._base_d = float(self._existing_d_delta())
        except Exception as exc:
            self._stop(f"could not read existing D-delta: {exc!r}", AlertLevel.CRITICAL)
        if not self.stopped and not self.active_keys():
            self._stop("no gateway for any configured key", AlertLevel.CRITICAL)
        try:
            if not self.stopped:
                await self._run_phases()
        except asyncio.CancelledError:
            self.stop_reason = "cancelled"
            self.stopped = True
            raise
        except Exception as exc:
            log.exception("sniper.crashed")
            self._stop(f"crashed: {exc!r}", AlertLevel.CRITICAL)
        finally:
            summary = self.summary()
            self._write_report(summary)
            if self._sub is not None:
                self._sub.close()
        return summary

    async def _run_phases(self) -> None:
        cfg = self.cfg
        if self.clock.now() < cfg.open_at:
            if not await self._wait_until(cfg.precompute_at):
                return
            await self.seed_books()
            await self._log_candidates(self.compute(), "precompute")
            if not await self._wait_until(cfg.refresh_at):
                return
            await self.refresh_quotes()
            await self._log_candidates(self.compute(), "refresh")
            if not await self._wait_until(cfg.prebuild_at):
                return
            cands = self.compute()
            batches = self._assign_batches(self._order_specs(cands), cfg.open_at)
            if not await self._wait_until(cfg.open_at):
                return
        else:
            await self.refresh_quotes()
            cands = self.compute()
            batches = self._assign_batches(self._order_specs(cands), self.clock.now())
        self.candidates_at_open = sum(1 for c in cands if c.selected)
        outcome = await self._submit(batches, "open")
        await self._log_candidates(cands, "open")

        proceed = await self._after_first_attempt(outcome)
        if proceed and not self.stopped:
            await self._skew_retry_loop()
        if proceed and not self.stopped:
            await self._rescan_loop()
        if not self.stopped:
            self._write_report(self.summary())  # 12:15 report; rewritten on exit
            await self._tail()

    async def _after_first_attempt(self, outcome: AttemptOutcome) -> bool:
        if outcome.accepted:
            self._mark_open(outcome)
            self._alert_rejections(outcome, "open")
            return True
        if outcome.not_open or (outcome.retryable and not outcome.rejected):
            if outcome.not_open:
                self.not_open_attempts += 1
            return await self._not_open_loop()
        if outcome.rejected:
            self._alert_rejections(outcome, "open")
        elif not outcome.errors:
            log.info("sniper.nothing_to_fire_at_open")
        return True

    async def _not_open_loop(self) -> bool:
        cfg = self.cfg
        interval = timedelta(seconds=cfg.retry_interval_s)
        last = self.clock.now()
        while True:
            next_at = last + interval
            if next_at >= cfg.not_open_until:
                await self._wait_until(cfg.not_open_until)
                if self.stopped:
                    return False
                self._alert(
                    AlertLevel.CRITICAL,
                    "Sniper: SIG still not open at 12:02",
                    f"{self.not_open_attempts} attempts refused as not open "
                    f"({dict(self.rejections.most_common(3))}). Sniper stopped. Check the "
                    "tournament status, membership and the not-open error code.",
                )
                self._stop("market never opened before the retry deadline")
                return False
            if not await self._wait_until(next_at):
                return False
            cands = self.compute()
            specs = self._order_specs(cands)
            if not specs:
                last = self.clock.now()
                continue
            first, rest = specs[: cfg.batch_size], specs[cfg.batch_size :]
            n_rest = math.ceil(len(rest) / cfg.batch_size)
            reserve = math.ceil(n_rest / max(1, len(self.active_keys())))
            key = self._next_key(need=1, reserve=reserve)
            if key is None:
                log.info("sniper.retry_skipped_no_write_budget")
                last = self.clock.now()
                continue
            now = self.clock.now()
            batch = [(self._intent(c, q, key, now), c) for c, q in first]
            outcome = await self._submit([(key, batch)], "retry")
            last = self.clock.now()
            if outcome.accepted:
                self._mark_open(outcome)
                self._alert_rejections(outcome, "open")
                if rest and not self.stopped:
                    rest_out = await self._submit(
                        self._assign_batches(rest, self.clock.now()), "open-rest"
                    )
                    if rest_out.not_open_exchanges:
                        self._mark_open(rest_out)
                    self._alert_rejections(rest_out, "open")
                await self._log_candidates(cands, "open-after-retry")
                return True
            if outcome.not_open:
                self.not_open_attempts += 1
                continue
            if outcome.retryable and not outcome.rejected:
                continue
            self._alert_rejections(outcome, "open")
            return True

    async def _skew_retry_loop(self) -> None:
        """Re-fire exchanges refused "not open" in the first seconds after SIG opened."""
        if not self._skew_retry or self.opened_at is None:
            return
        cfg = self.cfg
        deadline = self.opened_at + timedelta(seconds=cfg.open_skew_grace_s)
        interval = timedelta(seconds=cfg.retry_interval_s)
        while self._skew_retry and not self.stopped:
            next_at = self.clock.now() + interval
            if next_at > deadline:
                break
            if not await self._wait_until(next_at):
                return
            pending, self._skew_retry = self._skew_retry, set()
            cands = self.compute(only=pending)
            batches = self._assign_batches(self._order_specs(cands), self.clock.now())
            if not batches:
                # Edge gone or no write budget: nothing to resend for these now.
                continue
            outcome = await self._submit(batches, "open-skew-retry")
            self._skew_retry |= outcome.not_open_exchanges & pending
            self._alert_rejections(outcome, "open")
            await self._log_candidates(cands, "open-skew-retry")
        if self._skew_retry:
            self._close_not_open(self._skew_retry)
            self._skew_retry = set()

    async def _rescan_loop(self) -> None:
        self._set_events_live(True)
        try:
            await self._rescan_loop_inner()
        finally:
            self._set_events_live(False)

    async def _rescan_loop_inner(self) -> None:
        cfg = self.cfg
        interval = timedelta(seconds=cfg.rescan_interval_s)
        next_scan = (self.opened_at or self.clock.now()) + interval
        while next_scan < cfg.rescan_until:
            if not await self._wait_until(next_scan):
                return
            if cfg.refresh_on_rescan:
                await self.refresh_quotes()
            cands = self.compute()
            await self._log_candidates(cands, "rescan")
            batches = self._assign_batches(self._order_specs(cands), self.clock.now())
            if batches:
                outcome = await self._submit(batches, "rescan")
                if outcome.accepted:
                    self._mark_open(outcome)
                self._alert_rejections(outcome, "rescan")
            next_scan += interval
        await self._wait_until(cfg.rescan_until)

    async def _tail(self) -> None:
        """After 12:15: no new orders; keep the markout guard alive while orders rest
        or fills still await their 5-minute markout."""
        end = self.cfg.rescan_until + timedelta(seconds=self.cfg.tail_s)

        def done() -> bool:
            now = self.clock.now()
            open_orders = any(o.is_open(now, self._grace) for o in self.orders)
            pending = any(
                t.markout is None and not t.unmeasurable for t in self.markouts.fills
            )
            return not open_orders and not pending

        await self._wait_until(end, done)

    # ---------------------------------------------------------------- reporting

    def summary(self) -> SniperSummary:
        now = self.clock.now()
        order_lines = [
            OrderLine(
                exchange_id=o.intent.exchange_id,
                title=o.candidate.title,
                side=o.intent.side.value.upper(),
                price=o.intent.price,
                quantity=o.intent.quantity,
                key=o.intent.bot.value,
                status=o.status_label(),
                fair_value=o.intent.fair_value,
                edge=o.intent.edge(),
                error_code=o.record.error_code if o.record else None,
            )
            for o in self.orders
        ]
        fills = []
        for tf in self.markouts.fills:
            row = self.mappings.get(tf.fill.exchange_id)
            fills.append(
                FillLine(
                    exchange_id=tf.fill.exchange_id,
                    title=row.title if row else tf.fill.exchange_id,
                    side=tf.fill.side.value.upper(),
                    price=tf.cost_per_share,
                    quantity=tf.fill.quantity,
                    cost=tf.fill.cost,
                    edge=tf.edge,
                    markout_5m=tf.markout,
                    markout_now=self.markouts.current_markout(tf, self.books),
                )
            )
        return SniperSummary(
            started_at=self._started_at or now,
            ended_at=now,
            mode_note=self._mode_note(now),
            stop_reason=self.stop_reason,
            opened_at=self.opened_at,
            not_open_attempts=self.not_open_attempts,
            orders=order_lines,
            fills=fills,
            rejections=Counter(self.rejections),
            alerts=[f"[{a.level.value}] {a.title}: {a.body}" for a in self.alerts],
            budget=self.limits.sniper_budget,
            committed=self.exposure(now).total_committed,
            candidates_at_open=self.candidates_at_open,
        )

    def _mode_note(self, now: datetime) -> str:
        if not self.cfg.event_driven:
            return self.mode_note
        ev = self.event_stats.describe(now)
        return f"{self.mode_note}; {ev}" if self.mode_note else ev

    def _write_report(self, summary: SniperSummary) -> None:
        if self.report_path is None:
            return
        try:
            write_report(summary, self.report_path)
        except Exception as exc:
            log.error("sniper.report_failed", error=repr(exc))


# --------------------------------------------------------------------------------------
# Dry-run preview for the 11:00 go-live review
# --------------------------------------------------------------------------------------


async def preview(
    *,
    fair_values: FairValueProvider,
    mappings: MappingProvider,
    books: BookProvider,
    quote_reader: QuoteReader | None = None,
    book_seeder: BookSeeder | None = None,
    clock: Clock | None = None,
    limits: RiskLimits | None = None,
    config: SniperConfig | None = None,
    existing_d_delta: Callable[[], float] | None = None,
) -> list[Candidate]:
    """Compute what the sniper would buy right now (no orders). Returns every evaluated
    candidate; selected ones first, best edge first."""
    clock = clock or SystemClock()
    limits = limits or RiskLimits()
    cfg = config or SniperConfig()
    engine = CandidateEngine(
        fair_values=fair_values, mappings=mappings, books=books, limits=limits, config=cfg
    )
    now = clock.now()
    quotes: dict[str, Quote] = {}
    ids = engine.refresh_ids(now)
    if book_seeder is not None:
        missing = [ex for ex in ids if books.get(ex) is None][: cfg.seed_max_books]
        if missing:
            for b in await book_seeder(missing):
                engine.extra_books[b.exchange_id] = b
    if quote_reader is not None:
        for chunk in chunked(ids, cfg.prices_chunk):
            for q in quotes_of(await quote_reader.get_prices(chunk)):
                quotes[q.exchange_id] = q
    exposure = ExposureView(d_delta=float((existing_d_delta or (lambda: 0.0))()))
    cands = engine.candidates(now=now, quotes=quotes, exposure=exposure)
    sel = selected_sorted(cands)
    rest = sorted((c for c in cands if not c.selected), key=lambda c: (c.decision, c.exchange_id))
    return sel + rest


def _pct(p: float | None) -> str:
    return "n/a" if p is None else f"{p * 100:.1f}%"


def format_preview_table(cands: Sequence[Candidate], top: int = 20) -> str:
    """Plain-English table of the top candidates for Nate's go/no-go review."""
    sel = selected_sorted(cands)
    lines = [
        f"Sniper preview: {len(sel)} market(s) selected, total cost "
        f"{sum(c.cost for c in sel):,.0f} SUSQies, expected profit "
        f"{sum(c.ev for c in sel):,.0f} if our fair values are right.",
        "",
        "Prices are for the side we buy (a NO share costs 1 minus the YES price).",
        "",
        "| # | Market | We buy | Our fair value | SIG price | Edge | Size (shares) | Cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, c in enumerate(sel[:top], 1):
        side = c.side.value.upper() if c.side else "?"
        lines.append(
            f"| {i} | {c.title.replace('|', '/')} | {side} | {_pct(c.fair_side)} | "
            f"{_pct(c.price)} | {(c.edge or 0) * 100:+.1f} pts | {c.qty:,} | {c.cost:,.0f} |"
        )
    if not sel:
        lines.append("| - | no candidates | | | | | | |")
    skipped = Counter(c.decision for c in cands if not c.selected)
    if skipped:
        lines.append("")
        lines.append(
            "Skipped: "
            + ", ".join(f"{k.removeprefix('skip:')} {v}" for k, v in skipped.most_common())
        )
    return "\n".join(lines)


async def main_preview(
    *,
    fair_values: FairValueProvider,
    mappings: MappingProvider,
    books: BookProvider,
    quote_reader: QuoteReader | None = None,
    book_seeder: BookSeeder | None = None,
    clock: Clock | None = None,
    limits: RiskLimits | None = None,
    config: SniperConfig | None = None,
    existing_d_delta: Callable[[], float] | None = None,
    top: int = 20,
) -> str:
    """CLI entry (the lead wires deps): returns the plain-English top-``top`` table."""
    cands = await preview(
        fair_values=fair_values,
        mappings=mappings,
        books=books,
        quote_reader=quote_reader,
        book_seeder=book_seeder,
        clock=clock,
        limits=limits,
        config=config,
        existing_d_delta=existing_d_delta,
    )
    when = (clock or SystemClock()).now().astimezone(ET).strftime("%H:%M:%S ET")
    return f"Generated {when}\n\n" + format_preview_table(cands, top=top)
