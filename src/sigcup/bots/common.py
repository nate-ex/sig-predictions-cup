"""Reusable, deterministic helpers for trading bots (sniper today; lead-lag/arb later).

Nothing in here talks to SIG's write endpoints. Bots trade only through an
``OrderGateway`` (risk manager + executor).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from sigcup.core.interfaces import BookProvider
from sigcup.core.models import FairValue, Fill, Party, Quote, Side, Source

EPS = 1e-9


# --------------------------------------------------------------------------------------
# Read-side protocol for bulk top-of-book (GET /exchanges/prices)
# --------------------------------------------------------------------------------------


class QuotesBundle(Protocol):
    """Shape of ``sigcup.clients.sig_parse.PricesResult`` (quotes + missing ids)."""

    @property
    def quotes(self) -> Sequence[Quote]: ...


class QuoteReader(Protocol):
    """Narrow read interface the SIG read client satisfies (``SigClient.get_prices``).

    Implementations may return a plain list of quotes or a bundle with ``.quotes``.
    """

    async def get_prices(self, exchange_ids: Sequence[str]) -> Sequence[Quote] | QuotesBundle: ...


def quotes_of(result: Sequence[Quote] | QuotesBundle) -> list[Quote]:
    if isinstance(result, Sequence):
        return list(result)
    return list(result.quotes)


# --------------------------------------------------------------------------------------
# Small pure helpers
# --------------------------------------------------------------------------------------


def chunked[T](items: Sequence[T], size: int) -> Iterator[list[T]]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    for i in range(0, len(items), size):
        yield list(items[i : i + size])


def confidence_factor(confidence: float, lo: float = 0.5, hi: float = 1.0) -> float:
    """Policy: size scales linearly from 0 at confidence ``lo`` to 1 at ``hi``."""
    if hi <= lo:
        raise ValueError("hi must exceed lo")
    return min(1.0, max(0.0, (confidence - lo) / (hi - lo)))


def floor_shares(amount: float, cost_per_share: float) -> int:
    """Whole shares affordable with ``amount`` at ``cost_per_share`` (float-safe)."""
    if cost_per_share <= 0 or amount <= 0:
        return 0
    return max(0, math.floor(amount / cost_per_share + EPS))


def split_order_quantities(
    quantity: int, cost_per_share: float, max_order_cost: float
) -> list[int]:
    """Split ``quantity`` into orders each costing <= ``max_order_cost``."""
    if quantity <= 0:
        return []
    per = floor_shares(max_order_cost, cost_per_share)
    if per <= 0:
        return []
    out = [per] * (quantity // per)
    if quantity % per:
        out.append(quantity % per)
    return out


def d_delta_sign(party: Party, side: Side) -> int:
    """Policy section 3: +1 for YES on a D market or NO on an R market, else -1."""
    pro_d = (party is Party.DEM) == (side is Side.YES)
    return 1 if pro_d else -1


def max_cost_within_d_limit(current: float, sign: int, limit: float) -> float:
    """Largest cost ``c >= 0`` such that ``|current + sign * c| <= limit`` stays true
    (or, if already outside, the trade only moves exposure toward zero)."""
    return max(0.0, limit - sign * current)


@dataclass(frozen=True)
class EdgeTier:
    """min-edge decision for a fair value. ``min_edge is None`` = do not trade."""

    min_edge: float | None
    n_sources: int
    disagreement: float | None
    reason: str


def min_edge_tier(
    fv: FairValue,
    *,
    tight: float = 0.04,
    loose: float = 0.07,
    agree_within: float = 0.05,
    skip_above: float = 0.10,
) -> EdgeTier:
    """Sniper min-edge rule.

    - both Kalshi and Polymarket present and agreeing within ``agree_within`` -> ``tight``
    - only one external source -> ``loose``
    - both present, disagreeing by more than ``skip_above`` -> skip
    - both present, disagreement in (agree_within, skip_above] -> ``loose`` (the spec
      leaves this gap undefined; we treat it like single-source evidence).
    """
    srcs = {s.source for s in fv.sources if s.source in (Source.KALSHI, Source.POLYMARKET)}
    n = len(srcs)
    if n == 0:
        return EdgeTier(None, 0, None, "no external source")
    if n == 1:
        return EdgeTier(loose, 1, None, "one source")
    dis = fv.source_disagreement
    if dis is None:
        by_src: dict[Source, float] = {}
        for s in fv.sources:
            by_src.setdefault(s.source, s.p)
        dis = abs(by_src[Source.KALSHI] - by_src[Source.POLYMARKET])
    if dis > skip_above + EPS:
        return EdgeTier(None, 2, dis, f"sources disagree by {dis:.3f}")
    if dis <= agree_within + EPS:
        return EdgeTier(tight, 2, dis, "two sources agree")
    return EdgeTier(loose, 2, dis, "two sources, moderate disagreement")


# --------------------------------------------------------------------------------------
# Per-key write budget (sliding 60 s window)
# --------------------------------------------------------------------------------------


class KeyWriteWindow:
    """Tracks writes on one API key in a sliding window (each batch request = 1 write).

    The gateway/executor has its own limiter; this lets a bot plan bursts so it never
    asks for more than ``capacity`` writes per window on a key.
    """

    def __init__(self, capacity: int = 24, window_s: float = 60.0) -> None:
        self.capacity = capacity
        self.window = timedelta(seconds=window_s)
        self._events: deque[datetime] = deque()
        self._blocked_until: datetime | None = None

    def _trim(self, now: datetime) -> None:
        while self._events and self._events[0] <= now - self.window:
            self._events.popleft()

    def used(self, now: datetime) -> int:
        self._trim(now)
        return len(self._events)

    def available(self, now: datetime) -> int:
        if self._blocked_until is not None and now < self._blocked_until:
            return 0
        return max(0, self.capacity - self.used(now))

    def record(self, now: datetime, n: int = 1) -> None:
        self._trim(now)
        self._events.extend([now] * n)

    def block_for(self, now: datetime, seconds: float) -> None:
        """E.g. after a 429: no writes on this key for ``seconds``."""
        self._blocked_until = now + timedelta(seconds=seconds)

    def next_free_at(self, now: datetime) -> datetime:
        if self._blocked_until is not None and now < self._blocked_until:
            return self._blocked_until
        self._trim(now)
        if len(self._events) < self.capacity:
            return now
        return self._events[0] + self.window


# --------------------------------------------------------------------------------------
# Markout tracking
# --------------------------------------------------------------------------------------


@dataclass
class TrackedFill:
    fill: Fill
    fair_value: float | None  # YES-terms FV the order was sent with
    markout: float | None = None  # side-relative, measured at horizon
    measured_at: datetime | None = None
    unmeasurable: bool = False
    # SIG mid (YES terms) when the order was decided. If known, markout is the mid's move
    # since then (adverse selection only). Measuring from the fill price instead would
    # count the half-spread we knowingly paid: with SIG's ~0.08-wide quotes that alone is
    # -0.04 and would trip a -0.03 guard even if the price never moved.
    ref_mid: float | None = None

    @property
    def ref_price(self) -> float:
        """YES-terms reference price markouts are measured from."""
        return self.ref_mid if self.ref_mid is not None else self.fill.price

    @property
    def cost_per_share(self) -> float:
        f = self.fill
        return f.price if f.side is Side.YES else 1 - f.price

    @property
    def edge(self) -> float | None:
        if self.fair_value is None:
            return None
        fv_side = self.fair_value if self.fill.side is Side.YES else 1 - self.fair_value
        return fv_side - self.cost_per_share


def side_markout(side: Side, fill_price_yes: float, mid_yes: float) -> float:
    """Positive = price moved in our favor after the fill."""
    return mid_yes - fill_price_yes if side is Side.YES else fill_price_yes - mid_yes


class MarkoutTracker:
    """Measures each fill's markout vs SIG mid ``horizon_s`` after execution."""

    def __init__(self, horizon_s: float = 300.0, give_up_after_s: float = 120.0) -> None:
        self.horizon = timedelta(seconds=horizon_s)
        self.give_up = timedelta(seconds=give_up_after_s)
        self.fills: list[TrackedFill] = []
        self._seen: set[str] = set()

    def add(self, fill: Fill, fair_value: float | None, ref_mid: float | None = None) -> bool:
        key = fill.dedupe_key
        if key in self._seen:
            return False
        self._seen.add(key)
        self.fills.append(TrackedFill(fill=fill, fair_value=fair_value, ref_mid=ref_mid))
        return True

    def update(self, now: datetime, books: BookProvider) -> int:
        """Measure every fill whose horizon has passed. Returns how many were measured."""
        n = 0
        for tf in self.fills:
            if tf.markout is not None or tf.unmeasurable:
                continue
            due = tf.fill.executed_at + self.horizon
            if now < due:
                continue
            book = books.get(tf.fill.exchange_id)
            mid = book.mid if book is not None else None
            if mid is None:
                if now >= due + self.give_up:
                    tf.unmeasurable = True
                continue
            tf.markout = side_markout(tf.fill.side, tf.ref_price, mid)
            tf.measured_at = now
            n += 1
        return n

    def measured(self) -> list[TrackedFill]:
        return [t for t in self.fills if t.markout is not None]

    def mean_markout(self) -> float | None:
        m = [t.markout for t in self.fills if t.markout is not None]
        return sum(m) / len(m) if m else None

    def current_markout(self, tf: TrackedFill, books: BookProvider) -> float | None:
        """Markout vs the mid right now (for 'early markouts' in reports)."""
        book = books.get(tf.fill.exchange_id)
        mid = book.mid if book is not None else None
        if mid is None:
            return None
        return side_markout(tf.fill.side, tf.ref_price, mid)

