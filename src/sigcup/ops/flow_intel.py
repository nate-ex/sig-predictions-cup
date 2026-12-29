"""Live leader & sweep tracker: bucket map, sweep detector, flow stats (Nate ~15:50 ET).

Read-only intelligence. Nothing here places or cancels orders; it is fed by the bus and
exposes query methods that bots (the deep catcher) may call.

Pieces (pure logic first, so tests need no event loop):

- ``BucketMap``: from full pushed books, tracks big resting levels ("buckets": >= 20,000
  shares at one price, >= 0.20 from fair), with first-seen time, size history and how
  much of the level is OURS (from our open orders). ``best_competitor_bucket`` returns
  the competitor bucket nearest to fair on one side; the deep catcher prices one tick
  better than it so a sweep reaches us first.
- ``SweepDetector``: groups trade prints into bursts (one taker walking levels within
  ~2 s, prices monotonic) and finalizes sweeps (>= 5,000 shares and >= 2 levels, or a
  single print >= 0.20 from fair). Records direction, size, price range, VWAP, levels,
  our catch (from our FillEvents) vs others', and the "gift" (sum |price - fair| x size).
  Flags "just-placed bucket filled by a balance-sized sweep" for Nate (never acted on).
- ``FlowStats``: rolling sweep volume / gift by exchange and ET hour-of-day;
  ``hot_exchanges(top_n)``.
- ``VwapMarks``: per-exchange VWAP of tournament trades (SIG values positions at a VWAP;
  see plan-new-strategies 2.1). Leader inference regresses P&L changes on these.
- ``FlowIntel``: the in-process runner (bus subscriber, alerts, persistence).
- ``FlowIntelWriter``: persists sweeps/buckets to ``flow_sweeps``/``flow_buckets``
  (``infra/sql/002_flow_intel.sql``), falling back to the generic ``events`` table.

Price conventions: every price here is YES-normalized. Book side "bid" = resting YES
buyers; "ask" = resting YES sellers (= NO buyers). A sweep "buy" walks the asks upward
(the taker buys YES); "sell" walks the bids downward.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol

import structlog
from pydantic import BaseModel, ConfigDict

from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import ET, Clock, SystemClock
from sigcup.core.config import PROJECT_ROOT
from sigcup.core.models import (
    MAX_PRICE,
    MIN_PRICE,
    TICK,
    AlertEvent,
    AlertLevel,
    BookUpdate,
    Event,
    Fill,
    FillEvent,
    OrderBook,
    Side,
    TradeEvent,
)

log = structlog.get_logger(__name__)

BookSide = Literal["bid", "ask"]
Direction = Literal["buy", "sell"]
LevelKey = tuple[BookSide, float]

SCHEMA_PATH = PROJECT_ROOT / "infra" / "sql" / "002_flow_intel.sql"
_EPS = 1e-9


def pkey(price: float) -> float:
    """Canonical price key (3 dp; SIG ticks are 0.005)."""
    return round(price, 3)


def norm_side(side: Side | str) -> BookSide:
    """YES buyers rest on the bid side; NO buyers (= YES sellers) rest on the ask side."""
    s = side.value if isinstance(side, Side) else str(side).lower()
    if s in ("yes", "bid", "buy"):
        return "bid"
    if s in ("no", "ask", "sell"):
        return "ask"
    raise ValueError(f"unknown side {side!r}")


class FlowIntelConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    # Buckets
    bucket_min_shares: float = 20_000
    bucket_min_distance: float = 0.20  # |price - fair| in YES points
    bucket_history_len: int = 50
    closed_bucket_keep: int = 2_000
    bucket_persist_every_s: float = 60.0
    # Sweeps
    sweep_window_s: float = 2.0  # max gap between prints of one burst
    sweep_max_span_s: float = 10.0  # max total burst duration
    sweep_min_shares: float = 5_000
    sweep_min_levels: int = 2
    sweep_far_distance: float = 0.20  # a single-level print this far from fair counts
    sweep_alert_shares: float = 20_000
    fill_grace_s: float = 3.0  # wait for our (slower) fill events before finalizing
    recent_sweeps_keep: int = 2_000
    # Suspicious pattern: big bucket placed shortly before a balance-sized sweep hits it.
    suspicious_bucket_age_s: float = 30.0
    suspicious_min_shares: float = 50_000
    suspicious_min_distance: float = 0.30
    suspicious_min_fill_frac: float = 0.5
    # Stats
    stats_retention_h: float = 168.0
    hot_window_h: float = 6.0
    # VWAP marks: None = since first trade seen; else rolling window in hours.
    vwap_window_h: float | None = None
    # Runtime
    tick_s: float = 0.5
    persist: bool = True
    alerts: bool = True


# --------------------------------------------------------------------------------------
# Our resting orders
# --------------------------------------------------------------------------------------


class _OrderLike(Protocol):
    """Duck type of ``risk.exposure.OrderEntry`` (canonical BUY side, side-relative price)."""

    exchange_id: str
    side: Side
    price: float


OurOrdersSource = Callable[[], Iterable[Any]]


def our_resting_levels(
    entries: Iterable[Any], now: datetime
) -> dict[str, dict[LevelKey, float]]:
    """Map our open orders to resting YES-normalized book levels.

    Accepts ``risk.exposure.OrderEntry`` objects (canonical BUY ``side`` and side-relative
    ``price``): a YES buy at p rests as a bid at p; a NO buy at q rests as an ask at 1-q.
    Paper orders and closed/expired ones are skipped.
    """
    out: dict[str, dict[LevelKey, float]] = {}
    for e in entries:
        if getattr(e, "paper", False) or not getattr(e, "open", True):
            continue
        live = getattr(e, "live_remaining", None)
        qty = float(live(now)) if callable(live) else float(getattr(e, "remaining", 0.0) or 0.0)
        if qty <= 0:
            continue
        side = Side(e.side)
        price = float(e.price)
        key: LevelKey = ("bid", pkey(price)) if side is Side.YES else ("ask", pkey(1 - price))
        lv = out.setdefault(str(e.exchange_id), {})
        lv[key] = lv.get(key, 0.0) + qty
    return out


# --------------------------------------------------------------------------------------
# Bucket map
# --------------------------------------------------------------------------------------


@dataclass
class Bucket:
    exchange_id: str
    market_id: str
    side: BookSide
    price: float
    size: float
    ours: float
    first_seen: datetime
    last_seen: datetime
    ref_price: float  # fair (or fallback reference) at the last update
    size_first: float = 0.0
    peak: float = 0.0
    history: list[tuple[datetime, float]] = field(default_factory=list)
    gone_at: datetime | None = None
    last_persisted: datetime | None = None

    @property
    def bucket_id(self) -> str:
        return f"{self.exchange_id}:{self.side}:{self.price:.3f}:{self.first_seen.isoformat()}"

    @property
    def competitor(self) -> float:
        return max(self.size - self.ours, 0.0)

    @property
    def is_ours(self) -> bool:
        """True when (almost) all of the level is our own order."""
        return self.ours > 0 and self.competitor < 1.0

    @property
    def distance(self) -> float:
        return abs(self.price - self.ref_price)

    def age_s(self, now: datetime) -> float:
        return (now - self.first_seen).total_seconds()

    def to_row(self) -> dict[str, Any]:
        return {
            "bucket_id": self.bucket_id,
            "exchange_id": self.exchange_id,
            "market_id": self.market_id,
            "side": self.side,
            "price": self.price,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "gone_at": self.gone_at,
            "size_first": self.size_first,
            "size_last": self.size,
            "size_peak": self.peak,
            "ours_last": self.ours,
            "ref_price": self.ref_price,
            "history": [[t.isoformat(), s] for t, s in self.history],
        }


@dataclass
class BucketChanges:
    opened: list[Bucket] = field(default_factory=list)
    changed: list[Bucket] = field(default_factory=list)
    closed: list[Bucket] = field(default_factory=list)


class BucketMap:
    def __init__(self, config: FlowIntelConfig | None = None) -> None:
        self.cfg = config or FlowIntelConfig()
        self._live: dict[str, dict[LevelKey, Bucket]] = {}
        self.closed: deque[Bucket] = deque(maxlen=self.cfg.closed_bucket_keep)

    def update(
        self,
        book: OrderBook,
        ref: float | None,
        ours: Mapping[LevelKey, float] | None,
        now: datetime,
    ) -> BucketChanges:
        """Apply one FULL book. Levels absent from the book close their bucket."""
        ch = BucketChanges()
        ex = book.exchange_id
        live = self._live.setdefault(ex, {})
        ours = ours or {}
        seen: set[LevelKey] = set()
        if ref is not None:
            for side, levels in (("bid", book.bids), ("ask", book.asks)):
                for lv in levels:
                    if lv.quantity < self.cfg.bucket_min_shares:
                        continue
                    if abs(lv.price - ref) < self.cfg.bucket_min_distance - _EPS:
                        continue
                    key: LevelKey = (side, pkey(lv.price))  # type: ignore[assignment]
                    seen.add(key)
                    mine = min(ours.get(key, 0.0), lv.quantity)
                    b = live.get(key)
                    if b is None:
                        b = Bucket(
                            exchange_id=ex, market_id=book.market_id, side=key[0],
                            price=key[1], size=lv.quantity, ours=mine, first_seen=now,
                            last_seen=now, ref_price=ref, size_first=lv.quantity,
                            peak=lv.quantity, history=[(now, lv.quantity)],
                        )
                        live[key] = b
                        ch.opened.append(b)
                        continue
                    b.last_seen = now
                    b.ref_price = ref
                    b.ours = mine
                    if abs(lv.quantity - b.size) >= 1.0:
                        b.size = lv.quantity
                        b.peak = max(b.peak, lv.quantity)
                        b.history.append((now, lv.quantity))
                        if len(b.history) > self.cfg.bucket_history_len:
                            del b.history[1 : len(b.history) - self.cfg.bucket_history_len + 1]
                        ch.changed.append(b)
        for key in [k for k in live if k not in seen]:
            b = live.pop(key)
            b.gone_at = now
            self.closed.append(b)
            ch.closed.append(b)
        return ch

    def buckets(self, exchange_id: str | None = None,
                side: Side | str | None = None) -> list[Bucket]:
        exs = [exchange_id] if exchange_id is not None else list(self._live)
        want = norm_side(side) if side is not None else None
        out = [
            b for ex in exs for b in self._live.get(ex, {}).values()
            if want is None or b.side == want
        ]
        return out

    def level(self, exchange_id: str, side: BookSide, price: float) -> Bucket | None:
        return self._live.get(exchange_id, {}).get((side, pkey(price)))

    def competitor_buckets(self, exchange_id: str, side: Side | str) -> list[Bucket]:
        """Competitor buckets (competitor part >= min size), nearest to fair first."""
        s = norm_side(side)
        out = [
            b for b in self._live.get(exchange_id, {}).values()
            if b.side == s and b.competitor >= self.cfg.bucket_min_shares
        ]
        out.sort(key=lambda b: -b.price if s == "bid" else b.price)
        return out

    def best_competitor_bucket(
        self, exchange_id: str, side: Side | str, *, beyond: float | None = None
    ) -> tuple[float, float] | None:
        """(YES price, competitor shares) of the competitor bucket a sweep reaches first.

        ``side``: ``Side.YES``/"bid" = YES-bid buckets (we compete with a YES buy);
        ``Side.NO``/"ask" = YES-ask buckets (we compete with a NO buy).
        ``beyond``: only buckets at or deeper than this YES price (bids <= it, asks >= it).
        """
        s = norm_side(side)
        for b in self.competitor_buckets(exchange_id, s):
            if beyond is not None and (
                (s == "bid" and b.price > beyond + _EPS)
                or (s == "ask" and b.price < beyond - _EPS)
            ):
                continue
            return b.price, b.competitor
        return None

    def catcher_price(
        self, exchange_id: str, side: Side | str, *, fair: float, min_edge: float,
        beyond: float | None = None,
    ) -> float | None:
        """Side-relative limit price one tick better than the best competitor bucket,
        or None if there is no bucket or the improved price would have edge < min_edge.

        YES (bid buckets): price = bucket + 1 tick; edge = fair - price.
        NO (ask buckets): YES ask = bucket - 1 tick; NO price = 1 - that; edge = yes_ask - fair.
        """
        s = norm_side(side)
        best = self.best_competitor_bucket(exchange_id, s, beyond=beyond)
        if best is None:
            return None
        if s == "bid":
            p = pkey(best[0] + TICK)
            if p > MAX_PRICE + _EPS or fair - p < min_edge - _EPS:
                return None
            return p
        yes_ask = pkey(best[0] - TICK)
        if yes_ask < MIN_PRICE - _EPS or yes_ask - fair < min_edge - _EPS:
            return None
        return pkey(1 - yes_ask)

    def drop_exchange(self, exchange_id: str, now: datetime) -> list[Bucket]:
        out = list(self._live.pop(exchange_id, {}).values())
        for b in out:
            b.gone_at = now
            self.closed.append(b)
        return out


# --------------------------------------------------------------------------------------
# Sweep detector
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Print:
    """One tournament trade print as the detector sees it."""

    exchange_id: str
    market_id: str
    price: float
    qty: float
    ts: datetime  # executed_at
    fair: float | None = None
    trade_id: str | None = None


@dataclass(frozen=True)
class LevelHit:
    price: float
    qty: float  # printed at this price during the sweep
    ours: float  # our fills at this price during the sweep
    resting_before: float  # level size in the pre-sweep book (0 = not visible)
    ours_resting_before: float


@dataclass(frozen=True)
class SweepRecord:
    sweep_id: str
    exchange_id: str
    market_id: str
    direction: Direction
    started_at: datetime
    ended_at: datetime
    total_shares: float
    price_lo: float
    price_hi: float
    vwap: float
    levels: tuple[LevelHit, ...]
    fair_value: float | None
    gift: float  # sum |price - fair| x qty (0 when fair unknown)
    ours_shares: float
    ours_gift: float
    flags: tuple[str, ...] = ()

    @property
    def levels_hit(self) -> int:
        return len(self.levels)

    @property
    def others_shares(self) -> float:
        return max(self.total_shares - self.ours_shares, 0.0)

    def to_row(self) -> dict[str, Any]:
        return {
            "sweep_id": self.sweep_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "exchange_id": self.exchange_id,
            "market_id": self.market_id,
            "direction": self.direction,
            "total_shares": self.total_shares,
            "price_lo": self.price_lo,
            "price_hi": self.price_hi,
            "vwap": self.vwap,
            "levels_hit": self.levels_hit,
            "fair_value": self.fair_value,
            "gift": self.gift,
            "ours_shares": self.ours_shares,
            "others_shares": self.others_shares,
            "ours_gift": self.ours_gift,
            "levels": [
                {"price": lv.price, "qty": lv.qty, "ours": lv.ours,
                 "resting_before": lv.resting_before,
                 "ours_resting_before": lv.ours_resting_before}
                for lv in self.levels
            ],
            "flags": list(self.flags),
        }


@dataclass
class PreSweepState:
    """Book context captured when a burst opens (pre-sweep, if we can tell)."""

    best_bid: float | None = None
    best_ask: float | None = None
    levels: dict[LevelKey, float] = field(default_factory=dict)
    ours: dict[LevelKey, float] = field(default_factory=dict)
    buckets: dict[LevelKey, tuple[float, datetime]] = field(default_factory=dict)  # comp, first


def pre_state_from(book: OrderBook | None, ours: Mapping[LevelKey, float] | None,
                   buckets: Iterable[Bucket] = ()) -> PreSweepState:
    st = PreSweepState(ours=dict(ours or {}))
    if book is not None:
        st.best_bid, st.best_ask = book.best_bid, book.best_ask
        for lv in book.bids:
            st.levels[("bid", pkey(lv.price))] = lv.quantity
        for lv in book.asks:
            st.levels[("ask", pkey(lv.price))] = lv.quantity
    for b in buckets:
        st.buckets[(b.side, b.price)] = (b.competitor, b.first_seen)
    return st


@dataclass
class _Burst:
    exchange_id: str
    market_id: str
    prints: list[Print]
    pre: PreSweepState
    direction: int = 0  # +1 buy, -1 sell, 0 unknown
    last_arrival: datetime | None = None
    first_arrival: datetime | None = None

    @property
    def last(self) -> Print:
        return self.prints[-1]


def _infer_direction(p: Print, pre: PreSweepState) -> int:
    if pre.best_ask is not None and p.price >= pre.best_ask - _EPS:
        return 1
    if pre.best_bid is not None and p.price <= pre.best_bid + _EPS:
        return -1
    ref = p.fair
    if ref is None and pre.best_bid is not None and pre.best_ask is not None:
        ref = (pre.best_bid + pre.best_ask) / 2
    if ref is None:
        return 0
    return 1 if p.price > ref else -1


def sweep_id_for(exchange_id: str, first: Print) -> str:
    base = f"{exchange_id}|{first.trade_id or ''}|{first.ts.isoformat()}|{first.price}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "sigcup-sweep:" + base))


class SweepDetector:
    """Groups prints into bursts and finalizes sweeps.

    Usage: ``on_print`` for every trade (returns sweeps finalized because the new print
    could not join the open burst), ``on_fill`` for every one of our fills, and
    ``flush(now)`` periodically (returns bursts whose grace period has passed).
    """

    def __init__(self, config: FlowIntelConfig | None = None, fill_keep: int = 500) -> None:
        self.cfg = config or FlowIntelConfig()
        self._fill_keep = fill_keep
        self._open: dict[str, _Burst] = {}
        self._closing: list[_Burst] = []  # no longer accepting prints; waiting fill grace
        self._fills: dict[str, deque[Fill]] = {}
        self.discarded = 0

    def open_bursts(self) -> int:
        return len(self._open) + len(self._closing)

    def on_fill(self, fill: Fill) -> None:
        dq = self._fills.setdefault(fill.exchange_id, deque(maxlen=self._fill_keep))
        dq.append(fill)

    def on_print(self, p: Print, pre: PreSweepState | Callable[[], PreSweepState],
                 arrival: datetime | None = None) -> list[SweepRecord]:
        arrival = arrival or p.ts
        out: list[SweepRecord] = []
        b = self._open.get(p.exchange_id)
        if b is not None and not self._joins(b, p):
            self._close(b)
            b = None
        if b is None:
            state = pre() if callable(pre) else pre
            b = _Burst(p.exchange_id, p.market_id, [p], state, first_arrival=arrival)
            b.direction = _infer_direction(p, state)
            self._open[p.exchange_id] = b
        else:
            prev = b.last
            if b.direction == 0 and abs(p.price - prev.price) > _EPS:
                b.direction = 1 if p.price > prev.price else -1
            b.prints.append(p)
        b.last_arrival = arrival
        return out

    def _joins(self, b: _Burst, p: Print) -> bool:
        gap = (p.ts - b.last.ts).total_seconds()
        span = (p.ts - b.prints[0].ts).total_seconds()
        if gap > self.cfg.sweep_window_s or gap < -self.cfg.sweep_window_s:
            return False
        if span > self.cfg.sweep_max_span_s:
            return False
        d = p.price - b.last.price
        if b.direction > 0 and d < -_EPS:
            return False
        if b.direction < 0 and d > _EPS:
            return False
        if b.direction == 0 and abs(d) > _EPS:
            # Direction gets set from the move; but the move must agree with the first
            # print's side relative to the pre-book when that is known.
            inferred = _infer_direction(b.prints[0], b.pre)
            if inferred != 0 and (d > 0) != (inferred > 0):
                return False
        return True

    def _close(self, b: _Burst) -> None:
        self._open.pop(b.exchange_id, None)
        self._closing.append(b)

    def flush(self, now: datetime, *, force: bool = False) -> list[SweepRecord]:
        """Close idle bursts and finalize those past the fill grace period."""
        win = timedelta(seconds=self.cfg.sweep_window_s)
        grace = timedelta(seconds=self.cfg.sweep_window_s + self.cfg.fill_grace_s)
        for b in list(self._open.values()):
            if force or (b.last_arrival is not None and now - b.last_arrival > win):
                self._close(b)
        out: list[SweepRecord] = []
        keep: list[_Burst] = []
        for b in self._closing:
            if force or (b.last_arrival is not None and now - b.last_arrival >= grace):
                rec = self.finalize(b)
                if rec is not None:
                    out.append(rec)
            else:
                keep.append(b)
        self._closing = keep
        return out

    def _our_fills(self, b: _Burst) -> list[Fill]:
        lo = b.prints[0].ts - timedelta(seconds=1.0)
        hi = b.last.ts + timedelta(seconds=self.cfg.sweep_window_s)
        return [f for f in self._fills.get(b.exchange_id, ()) if lo <= f.executed_at <= hi]

    def finalize(self, b: _Burst) -> SweepRecord | None:
        total = sum(p.qty for p in b.prints)
        by_price: dict[float, float] = {}
        for p in b.prints:
            by_price[pkey(p.price)] = by_price.get(pkey(p.price), 0.0) + p.qty
        fairs = [p.fair for p in b.prints if p.fair is not None]
        fair = fairs[0] if fairs else None
        max_dist = max((abs(p.price - fair) for p in b.prints), default=0.0) if fair else 0.0
        is_sweep = total >= self.cfg.sweep_min_shares - _EPS and (
            len(by_price) >= self.cfg.sweep_min_levels
            or (fair is not None and max_dist >= self.cfg.sweep_far_distance - _EPS)
        )
        if not is_sweep:
            self.discarded += 1
            return None
        direction = b.direction or _infer_direction(b.prints[0], b.pre) or 1
        hit_side: BookSide = "ask" if direction > 0 else "bid"
        fills = self._our_fills(b)
        ours_by_price: dict[float, float] = {}
        for f in fills:
            ours_by_price[pkey(f.price)] = ours_by_price.get(pkey(f.price), 0.0) + f.quantity
        levels: list[LevelHit] = []
        prices = sorted(by_price, reverse=direction < 0)
        for px in prices:
            q = by_price[px]
            levels.append(LevelHit(
                price=px, qty=q, ours=min(ours_by_price.get(px, 0.0), q),
                resting_before=b.pre.levels.get((hit_side, px), 0.0),
                ours_resting_before=b.pre.ours.get((hit_side, px), 0.0),
            ))
        ours_total = min(sum(lv.ours for lv in levels), total)
        gift = 0.0
        for p in b.prints:
            fv = p.fair if p.fair is not None else fair
            if fv is not None:
                gift += abs(p.price - fv) * p.qty
        ours_gift = sum(abs(lv.price - fair) * lv.ours for lv in levels) if fair else 0.0
        flags = self._flags(b, levels, hit_side, total, fair)
        vwap = sum(p.price * p.qty for p in b.prints) / total if total else 0.0
        return SweepRecord(
            sweep_id=sweep_id_for(b.exchange_id, b.prints[0]), exchange_id=b.exchange_id,
            market_id=b.market_id, direction="buy" if direction > 0 else "sell",
            started_at=b.prints[0].ts, ended_at=b.last.ts, total_shares=total,
            price_lo=min(by_price), price_hi=max(by_price), vwap=round(vwap, 5),
            levels=tuple(levels), fair_value=fair, gift=round(gift, 2),
            ours_shares=ours_total, ours_gift=round(ours_gift, 2), flags=tuple(flags),
        )

    def _flags(self, b: _Burst, levels: Sequence[LevelHit], side: BookSide, total: float,
               fair: float | None) -> list[str]:
        """Possible rule-breaking pattern (for Nate only; never acted on): a big competitor
        bucket placed seconds before a balance-sized sweep fills most of it."""
        out: list[str] = []
        if fair is None or total < self.cfg.suspicious_min_shares:
            return out
        start = b.prints[0].ts
        for lv in levels:
            info = b.pre.buckets.get((side, lv.price))
            if info is None:
                continue
            comp, first_seen = info
            age = (start - first_seen).total_seconds()
            if (
                comp >= self.cfg.suspicious_min_shares
                and abs(lv.price - fair) >= self.cfg.suspicious_min_distance
                and age <= self.cfg.suspicious_bucket_age_s
                and lv.qty - lv.ours >= self.cfg.suspicious_min_fill_frac * comp
            ):
                out.append(
                    f"just_placed_bucket_hit: {comp:,.0f} @ {lv.price:.3f} placed {age:.0f}s "
                    f"before a {total:,.0f}-share sweep (fair {fair:.3f})"
                )
        return out


# --------------------------------------------------------------------------------------
# Flow stats and VWAP marks
# --------------------------------------------------------------------------------------


@dataclass
class FlowStat:
    count: int = 0
    shares: float = 0.0
    gift: float = 0.0
    ours_shares: float = 0.0
    ours_gift: float = 0.0

    def add(self, r: SweepRecord) -> None:
        self.count += 1
        self.shares += r.total_shares
        self.gift += r.gift
        self.ours_shares += r.ours_shares
        self.ours_gift += r.ours_gift

    def as_dict(self) -> dict[str, float]:
        return {"count": self.count, "shares": round(self.shares), "gift": round(self.gift),
                "ours_shares": round(self.ours_shares), "ours_gift": round(self.ours_gift)}


class FlowStats:
    def __init__(self, config: FlowIntelConfig | None = None) -> None:
        self.cfg = config or FlowIntelConfig()
        self._recs: deque[SweepRecord] = deque()

    def add(self, r: SweepRecord) -> None:
        self._recs.append(r)
        cutoff = r.started_at - timedelta(hours=self.cfg.stats_retention_h)
        while self._recs and self._recs[0].started_at < cutoff:
            self._recs.popleft()

    def records(self, since: datetime | None = None) -> list[SweepRecord]:
        return [r for r in self._recs if since is None or r.started_at >= since]

    def window(self, now: datetime, hours: float = 1.0) -> dict[str, FlowStat]:
        """Per-exchange stats over the last ``hours``."""
        out: dict[str, FlowStat] = {}
        for r in self.records(now - timedelta(hours=hours)):
            out.setdefault(r.exchange_id, FlowStat()).add(r)
        return out

    def by_hour_of_day(self, exchange_id: str | None = None) -> dict[int, FlowStat]:
        """ET hour-of-day (0-23) -> stats, over the retention window."""
        out: dict[int, FlowStat] = {}
        for r in self._recs:
            if exchange_id is None or r.exchange_id == exchange_id:
                out.setdefault(r.started_at.astimezone(ET).hour, FlowStat()).add(r)
        return dict(sorted(out.items()))

    def hourly_series(self, exchange_id: str | None = None) -> dict[datetime, FlowStat]:
        """Calendar ET hour (truncated) -> stats."""
        out: dict[datetime, FlowStat] = {}
        for r in self._recs:
            if exchange_id is None or r.exchange_id == exchange_id:
                h = r.started_at.astimezone(ET).replace(minute=0, second=0, microsecond=0)
                out.setdefault(h, FlowStat()).add(r)
        return dict(sorted(out.items()))

    def hot_exchanges(self, top_n: int = 10, *, now: datetime | None = None,
                      hours: float | None = None, by: Literal["gift", "shares", "count"] = "gift"
                      ) -> list[tuple[str, FlowStat]]:
        """Exchanges ranked by sweep gift (default), shares or count over the window."""
        if now is None:
            now = self._recs[-1].started_at if self._recs else datetime.now(UTC)
        stats = self.window(now, hours if hours is not None else self.cfg.hot_window_h)
        ranked = sorted(stats.items(), key=lambda kv: getattr(kv[1], by), reverse=True)
        return ranked[:top_n]


class VwapMarks:
    """Per-exchange VWAP of tournament prints (SIG's valuation price is a VWAP)."""

    def __init__(self, window_h: float | None = None) -> None:
        self.window = timedelta(hours=window_h) if window_h else None
        self._sum: dict[str, list[float]] = {}  # ex -> [notional, qty]
        self._q: dict[str, deque[tuple[datetime, float, float]]] = {}

    def seed(self, exchange_id: str, notional: float, qty: float) -> None:
        """Seed with an aggregate (e.g. since-open from Postgres). Ignored if windowed."""
        if self.window is None and qty > 0:
            s = self._sum.setdefault(exchange_id, [0.0, 0.0])
            s[0] += notional
            s[1] += qty

    def add(self, exchange_id: str, price: float, qty: float, ts: datetime) -> None:
        s = self._sum.setdefault(exchange_id, [0.0, 0.0])
        s[0] += price * qty
        s[1] += qty
        if self.window is not None:
            dq = self._q.setdefault(exchange_id, deque())
            dq.append((ts, price, qty))
            cutoff = ts - self.window
            while dq and dq[0][0] < cutoff:
                _, p0, q0 = dq.popleft()
                s[0] -= p0 * q0
                s[1] -= q0

    def mark(self, exchange_id: str) -> float | None:
        s = self._sum.get(exchange_id)
        if not s or s[1] <= 1e-9:
            return None
        return s[0] / s[1]

    def marks(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for ex in self._sum:
            m = self.mark(ex)
            if m is not None:
                out[ex] = m
        return out


# --------------------------------------------------------------------------------------
# Alerts
# --------------------------------------------------------------------------------------


def fmt_shares(x: float) -> str:
    return f"{x:,.0f}"


def sweep_alert(r: SweepRecord, label: str | None = None) -> AlertEvent:
    """'Sweep: <market> <n> shares <dir> through <lo>–<hi>; we caught X, others caught Y'."""
    name = label or f"exchange {r.exchange_id}"
    dir_txt = "buy YES" if r.direction == "buy" else "sell YES"
    lo, hi = (r.price_lo, r.price_hi)
    title = (
        f"Sweep: {name} {fmt_shares(r.total_shares)} shares {dir_txt} through "
        f"{lo:.3f}–{hi:.3f}; we caught {fmt_shares(r.ours_shares)}, "
        f"others caught {fmt_shares(r.others_shares)}"
    )
    fair = f"{r.fair_value:.3f}" if r.fair_value is not None else "n/a"
    body = (
        f"VWAP {r.vwap:.3f}, fair {fair}, {r.levels_hit} levels, gift "
        f"{fmt_shares(r.gift)} (ours {fmt_shares(r.ours_gift)})"
    )
    if r.flags:
        body += "\nFLAG for Nate (no action taken): " + "; ".join(r.flags)
    return AlertEvent(level=AlertLevel.INFO, title=title, body=body)


# --------------------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------------------


class FlowRecordEvent(Event):
    """Fallback persistence into the generic ``events`` table (kind flow_sweep/bucket)."""

    kind: Literal["flow_sweep", "flow_bucket"]
    payload: dict[str, Any]


SWEEP_COLS = ("sweep_id", "started_at", "ended_at", "exchange_id", "market_id", "direction",
              "total_shares", "price_lo", "price_hi", "vwap", "levels_hit", "fair_value",
              "gift", "ours_shares", "others_shares", "ours_gift", "levels", "flags")
BUCKET_COLS = ("bucket_id", "exchange_id", "market_id", "side", "price", "first_seen",
               "last_seen", "gone_at", "size_first", "size_last", "size_peak", "ours_last",
               "ref_price", "history")


def _ph(n: int, start: int = 1) -> str:
    return ", ".join(f"${i}" for i in range(start, start + n))


SWEEP_SQL = (
    f"INSERT INTO flow_sweeps ({', '.join(SWEEP_COLS)}) VALUES ({_ph(len(SWEEP_COLS))}) "
    "ON CONFLICT (sweep_id) DO NOTHING"
)
BUCKET_SQL = (
    f"INSERT INTO flow_buckets ({', '.join(BUCKET_COLS)}) VALUES ({_ph(len(BUCKET_COLS))}) "
    "ON CONFLICT (bucket_id) DO UPDATE SET last_seen = EXCLUDED.last_seen, "
    "gone_at = EXCLUDED.gone_at, size_last = EXCLUDED.size_last, "
    "size_peak = EXCLUDED.size_peak, ours_last = EXCLUDED.ours_last, "
    "ref_price = EXCLUDED.ref_price, history = EXCLUDED.history"
)


def ddl_statements(path: Path = SCHEMA_PATH) -> list[str]:
    """Split 002_flow_intel.sql into single statements (it has no DO blocks)."""
    text = "\n".join(
        line for line in path.read_text().splitlines() if not line.strip().startswith("--")
    )
    return [s.strip() for s in text.split(";") if s.strip()]


class FlowIntelWriter:
    """Never blocks the caller: rows are queued and written by ``run()``.

    With a Postgres ``Storage`` (has ``fetch``) rows go to ``flow_sweeps``/``flow_buckets``
    (DDL applied once, idempotently). Otherwise, or if the tables cannot be used, rows go
    to the ``events`` table via ``record_event`` (kind ``flow_sweep`` / ``flow_bucket``).
    """

    def __init__(self, storage: Any, *, max_queue: int = 20_000,
                 schema_path: Path = SCHEMA_PATH) -> None:
        self._storage = storage
        self._q: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(max_queue)
        self._schema_path = schema_path
        self._tables_ok: bool | None = None if hasattr(storage, "fetch") else False
        self.written = 0
        self.fallback = 0
        self.dropped = 0

    def submit_sweep(self, rec: SweepRecord) -> None:
        self._put("flow_sweep", rec.to_row())

    def submit_bucket(self, b: Bucket) -> None:
        self._put("flow_bucket", b.to_row())

    def _put(self, kind: str, row: dict[str, Any]) -> None:
        try:
            self._q.put_nowait((kind, row))
        except asyncio.QueueFull:
            self.dropped += 1

    async def _ensure_tables(self) -> bool:
        if self._tables_ok is not None:
            return self._tables_ok
        try:
            for stmt in ddl_statements(self._schema_path):
                await self._storage.fetch(stmt)
            self._tables_ok = True
        except Exception as exc:
            log.warning("flow_intel.ddl_failed", error=type(exc).__name__, detail=str(exc)[:200])
            self._tables_ok = False
        return self._tables_ok

    @staticmethod
    def _args(kind: str, row: Mapping[str, Any]) -> list[Any]:
        import json

        cols = SWEEP_COLS if kind == "flow_sweep" else BUCKET_COLS
        out: list[Any] = []
        for c in cols:
            v = row.get(c)
            if c in ("levels", "history"):
                v = json.dumps(v)
            out.append(v)
        return out

    async def write(self, kind: str, row: dict[str, Any]) -> None:
        if await self._ensure_tables():
            try:
                sql = SWEEP_SQL if kind == "flow_sweep" else BUCKET_SQL
                await self._storage.fetch(sql, *self._args(kind, row))
                self.written += 1
                return
            except Exception as exc:
                log.warning("flow_intel.write_failed", kind=kind, error=type(exc).__name__,
                            detail=str(exc)[:200])
        payload = {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in row.items()}
        try:
            await self._storage.record_event(FlowRecordEvent(kind=kind, payload=payload))
            self.fallback += 1
        except Exception as exc:
            self.dropped += 1
            log.warning("flow_intel.fallback_failed", error=type(exc).__name__)

    async def drain(self) -> int:
        n = 0
        while not self._q.empty():
            kind, row = self._q.get_nowait()
            await self.write(kind, row)
            n += 1
        return n

    async def run(self) -> None:
        while True:
            kind, row = await self._q.get()
            await self.write(kind, row)

    def pending(self) -> int:
        return self._q.qsize()


# --------------------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------------------


class _FvProvider(Protocol):
    def get(self, exchange_id: str) -> Any: ...


class _BookProvider(Protocol):
    def get(self, exchange_id: str) -> OrderBook | None: ...


class FlowIntel:
    """Bus-fed runner. Call ``run()`` as a supervised task; query methods are sync."""

    def __init__(
        self,
        *,
        bus: EventBus | None,
        books: _BookProvider | None,
        fair_values: _FvProvider | None,
        exposure_view: OurOrdersSource | None,
        storage: Any | None,
        clock: Clock | None = None,
        config: FlowIntelConfig | None = None,
        labels: Callable[[str], str | None] | None = None,
    ) -> None:
        self.cfg = config or FlowIntelConfig()
        self._clock = clock or SystemClock()
        self._books = books
        self._fv = fair_values
        self._ours_src = exposure_view
        self._labels = labels
        self._bus = bus
        self.buckets = BucketMap(self.cfg)
        self.detector = SweepDetector(self.cfg)
        self.stats = FlowStats(self.cfg)
        self.marks = VwapMarks(self.cfg.vwap_window_h)
        self.writer = FlowIntelWriter(storage) if storage is not None and self.cfg.persist \
            else None
        self.recent: deque[SweepRecord] = deque(maxlen=self.cfg.recent_sweeps_keep)
        self._cur: dict[str, OrderBook] = {}
        self._prev: dict[str, OrderBook] = {}
        self._last_trade_px: dict[str, float] = {}
        self._seen_trades: deque[tuple[str, str]] = deque(maxlen=20_000)
        self._seen_set: set[tuple[str, str]] = set()
        self._ours_cache: tuple[datetime, dict[str, dict[LevelKey, float]]] | None = None
        self.counts = {"books": 0, "trades": 0, "fills": 0, "sweeps": 0, "alerts": 0,
                       "dup_trades": 0, "errors": 0}
        self._sub: Subscription | None = (
            bus.subscribe(BookUpdate, TradeEvent, FillEvent, name="flow_intel")
            if bus is not None else None
        )

    # ---- inputs -------------------------------------------------------------------------

    def label(self, exchange_id: str) -> str | None:
        if self._labels is None:
            return None
        try:
            return self._labels(exchange_id)
        except Exception:
            return None

    def fair(self, exchange_id: str) -> float | None:
        if self._fv is None:
            return None
        try:
            fv = self._fv.get(exchange_id)
        except Exception:
            return None
        p = getattr(fv, "p", fv)
        return float(p) if isinstance(p, int | float) else None

    def _ref(self, book: OrderBook) -> float | None:
        f = self.fair(book.exchange_id)
        if f is not None:
            return f
        if book.mid is not None:
            return book.mid
        return self._last_trade_px.get(book.exchange_id)

    def ours(self, exchange_id: str) -> dict[LevelKey, float]:
        now = self._clock.now()
        if self._ours_cache is None or (now - self._ours_cache[0]).total_seconds() > 0.25:
            levels: dict[str, dict[LevelKey, float]] = {}
            if self._ours_src is not None:
                try:
                    src = self._ours_src()
                    if hasattr(src, "open_entries"):
                        src = src.open_entries()
                    levels = our_resting_levels(src, now)
                except Exception as exc:
                    self.counts["errors"] += 1
                    log.warning("flow_intel.ours_failed", error=type(exc).__name__)
            self._ours_cache = (now, levels)
        return self._ours_cache[1].get(exchange_id, {})

    def on_book(self, book: OrderBook) -> BucketChanges:
        self.counts["books"] += 1
        ex = book.exchange_id
        cur = self._cur.get(ex)
        if cur is not None:
            self._prev[ex] = cur
        self._cur[ex] = book
        ch = self.buckets.update(book, self._ref(book), self.ours(ex), self._clock.now())
        if self.writer is not None:
            now = self._clock.now()
            for b in ch.opened + ch.closed:
                b.last_persisted = now
                self.writer.submit_bucket(b)
            for b in ch.changed:
                if b.last_persisted is None or (
                    (now - b.last_persisted).total_seconds() >= self.cfg.bucket_persist_every_s
                ):
                    b.last_persisted = now
                    self.writer.submit_bucket(b)
        return ch

    def _pre_book(self, ex: str, trade_ts: datetime) -> OrderBook | None:
        cur = self._cur.get(ex)
        if cur is None and self._books is not None:
            with contextlib.suppress(Exception):
                cur = self._books.get(ex)
        if cur is None:
            return None
        at = cur.as_of.at if cur.as_of is not None else None
        if at is not None and at >= trade_ts:
            return self._prev.get(ex)  # the held book already reflects the sweep
        return cur

    def on_trade(self, ex: str, market_id: str, price: float, qty: float, ts: datetime,
                 trade_id: str | None = None) -> list[SweepRecord]:
        if trade_id is not None:
            k = (ex, trade_id)
            if k in self._seen_set:
                self.counts["dup_trades"] += 1
                return []
            if len(self._seen_trades) == self._seen_trades.maxlen:
                self._seen_set.discard(self._seen_trades[0])
            self._seen_trades.append(k)
            self._seen_set.add(k)
        self.counts["trades"] += 1
        self.marks.add(ex, price, qty, ts)
        self._last_trade_px[ex] = price
        p = Print(ex, market_id, price, qty, ts, self.fair(ex), trade_id)

        def pre() -> PreSweepState:
            return pre_state_from(self._pre_book(ex, ts), self.ours(ex),
                                  self.buckets.buckets(ex))

        return self.detector.on_print(p, pre, arrival=self._clock.now())

    def on_fill(self, fill: Fill) -> None:
        self.counts["fills"] += 1
        self.detector.on_fill(fill)

    def handle(self, event: Event) -> None:
        try:
            if isinstance(event, BookUpdate):
                self.on_book(event.book)
            elif isinstance(event, TradeEvent):
                t = event.trade
                self.on_trade(t.exchange_id, t.market_id, t.price, t.quantity, t.executed_at,
                              t.trade_id)
            elif isinstance(event, FillEvent):
                self.on_fill(event.fill)
        except Exception as exc:
            self.counts["errors"] += 1
            log.exception("flow_intel.handle_error", error=type(exc).__name__)

    def tick(self, *, force: bool = False) -> list[SweepRecord]:
        """Finalize due sweeps: record, persist, alert. Returns the finalized sweeps."""
        done = self.detector.flush(self._clock.now(), force=force)
        for r in done:
            self._record(r)
        return done

    def _record(self, r: SweepRecord) -> None:
        self.counts["sweeps"] += 1
        self.recent.append(r)
        self.stats.add(r)
        if self.writer is not None:
            self.writer.submit_sweep(r)
        log.info("flow_intel.sweep", exchange_id=r.exchange_id, direction=r.direction,
                 shares=r.total_shares, lo=r.price_lo, hi=r.price_hi, gift=r.gift,
                 ours=r.ours_shares, flags=list(r.flags))
        if self._bus is not None and self.cfg.alerts and (
            r.total_shares >= self.cfg.sweep_alert_shares or r.flags
        ):
            self._bus.publish_nowait(sweep_alert(r, self.label(r.exchange_id)))
            self.counts["alerts"] += 1

    async def run(self) -> None:
        writer_task = (asyncio.create_task(self.writer.run(), name="flow_intel_writer")
                       if self.writer is not None else None)
        try:
            while True:
                if self._sub is None:
                    await asyncio.sleep(self.cfg.tick_s)
                else:
                    try:
                        ev = await asyncio.wait_for(self._sub.get(), timeout=self.cfg.tick_s)
                    except TimeoutError:
                        pass
                    else:
                        self.handle(ev)
                        while (more := self._sub.get_nowait()) is not None:
                            self.handle(more)
                self.tick()
        finally:
            if writer_task is not None:
                writer_task.cancel()
            if self._sub is not None:
                with contextlib.suppress(Exception):
                    self._sub.close()

    async def bootstrap_marks(self, storage: Any, since: datetime) -> int:
        """Seed VWAP marks with since-``since`` aggregates from Postgres (best effort)."""
        if not hasattr(storage, "fetch"):
            return 0
        try:
            rows = await storage.fetch(
                "SELECT exchange_id, sum(price*quantity) AS n, sum(quantity) AS q "
                "FROM trades WHERE ts >= $1 GROUP BY exchange_id", since)
        except Exception as exc:
            log.warning("flow_intel.bootstrap_failed", error=type(exc).__name__)
            return 0
        for r in rows:
            self.marks.seed(str(r["exchange_id"]), float(r["n"] or 0), float(r["q"] or 0))
        return len(rows)

    # ---- query API ----------------------------------------------------------------------

    def best_competitor_bucket(self, exchange_id: str, side: Side | str, *,
                               beyond: float | None = None) -> tuple[float, float] | None:
        return self.buckets.best_competitor_bucket(exchange_id, side, beyond=beyond)

    def catcher_price(self, exchange_id: str, side: Side | str, *, fair: float,
                      min_edge: float, beyond: float | None = None) -> float | None:
        return self.buckets.catcher_price(exchange_id, side, fair=fair, min_edge=min_edge,
                                          beyond=beyond)

    def hot_exchanges(self, top_n: int = 10, hours: float | None = None
                      ) -> list[tuple[str, FlowStat]]:
        return self.stats.hot_exchanges(top_n, now=self._clock.now(), hours=hours)

    def sweeps_between(self, start: datetime, end: datetime) -> list[SweepRecord]:
        return [r for r in self.recent if start < r.started_at <= end]

    def status(self) -> dict[str, Any]:
        live = self.buckets.buckets()
        return {
            **self.counts,
            "live_buckets": len(live),
            "competitor_buckets": sum(1 for b in live if b.competitor >= 1),
            "open_bursts": self.detector.open_bursts(),
            "writer_pending": self.writer.pending() if self.writer else 0,
            "hot": [(ex, s.as_dict()) for ex, s in self.hot_exchanges(5)],
        }


def build_flow_intel(
    *,
    bus: EventBus | None,
    books: _BookProvider | None,
    fair_values: _FvProvider | None,
    exposure_view: OurOrdersSource | None,
    storage: Any | None,
    clock: Clock | None = None,
    config: FlowIntelConfig | None = None,
    mappings: Any | None = None,
) -> FlowIntel:
    """Factory for app wiring. ``exposure_view`` should be ``exposure.open_entries``
    (``risk.exposure.ExposureBook``); ``mappings`` (optional) supplies market titles."""
    labels: Callable[[str], str | None] | None = None
    if mappings is not None:
        def labels(ex: str) -> str | None:
            row = mappings.get(ex)
            return getattr(row, "title", None) if row is not None else None
    return FlowIntel(bus=bus, books=books, fair_values=fair_values,
                     exposure_view=exposure_view, storage=storage, clock=clock,
                     config=config, labels=labels)


# --------------------------------------------------------------------------------------
# Offline replay (analysis over stored trades/books; no network)
# --------------------------------------------------------------------------------------


@dataclass
class ReplayResult:
    buckets: BucketMap
    sweeps: list[SweepRecord]
    stats: FlowStats
    marks: VwapMarks
    mark_series: list[tuple[datetime, dict[str, float]]] = field(default_factory=list)


def replay(
    trades: Iterable[Print],
    books: Iterable[OrderBook],
    *,
    config: FlowIntelConfig | None = None,
    fair_at: Callable[[str, datetime], float | None] | None = None,
    mark_times: Sequence[datetime] = (),
    fills: Iterable[Fill] = (),
) -> ReplayResult:
    """Run the detectors over stored prints and book snapshots in time order.

    ``fair_at(exchange_id, ts)`` supplies fair values; prints without ``fair`` get it.
    ``mark_times``: timestamps at which to record a VWAP-mark snapshot (for leader intel).
    """
    cfg = config or FlowIntelConfig()
    bmap, det, stats = BucketMap(cfg), SweepDetector(cfg, fill_keep=100_000), FlowStats(cfg)
    for f in sorted(fills, key=lambda f: f.executed_at):
        det.on_fill(f)
    marks = VwapMarks(cfg.vwap_window_h)
    events: list[tuple[datetime, int, Any]] = [(b.received_at, 0, b) for b in books]
    events += [(p.ts, 1, p) for p in trades]
    events.sort(key=lambda e: (e[0], e[1]))
    cur: dict[str, OrderBook] = {}
    sweeps: list[SweepRecord] = []
    mts = sorted(mark_times)
    mi = 0
    series: list[tuple[datetime, dict[str, float]]] = []
    for ts, kind, obj in events:
        while mi < len(mts) and mts[mi] <= ts:
            series.append((mts[mi], marks.marks()))
            mi += 1
        sweeps.extend(det.flush(ts))
        if kind == 0:
            book: OrderBook = obj
            cur[book.exchange_id] = book
            ref = fair_at(book.exchange_id, ts) if fair_at else None
            bmap.update(book, ref if ref is not None else book.mid, None, ts)
            continue
        p: Print = obj
        if p.fair is None and fair_at is not None:
            p = Print(p.exchange_id, p.market_id, p.price, p.qty, p.ts,
                      fair_at(p.exchange_id, p.ts), p.trade_id)
        marks.add(p.exchange_id, p.price, p.qty, p.ts)
        det.on_print(p, pre_state_from(cur.get(p.exchange_id), None,
                                       bmap.buckets(p.exchange_id)))
    while mi < len(mts):
        series.append((mts[mi], marks.marks()))
        mi += 1
    sweeps.extend(det.flush(datetime.max.replace(tzinfo=UTC), force=True))
    sweeps.sort(key=lambda r: r.started_at)
    for r in sweeps:
        stats.add(r)
    return ReplayResult(bmap, sweeps, stats, marks, series)
