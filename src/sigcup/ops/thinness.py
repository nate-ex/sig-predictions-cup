"""Thinness table: where a market buy or sell of a given dollar size moves the price most.

READ-ONLY ANALYTICS. Nothing here creates an ``OrderIntent`` or touches the risk manager,
the executor or the kill switch, and it makes no API calls: every number comes from the
full order books already held in memory (``BookCache``, fed by the realtime feed) and the
fair-value engine's latest values.

All prices are YES-normalized (0-1). For an exchange with fair value ``f``:

- BUY side (a taker buys YES and walks the asks upward):
  - ``depth``: dollars (sum of price x shares) needed to clear every ask priced below
    ``f + 0.05 / 0.10 / 0.20 / 0.40`` (target capped at 0.99), i.e. to lift the best ask to
    that price. ``exhausted`` = no ask is left at or above the target (the book ran out).
  - ``orders``: for a market buy of $1k ... $100k: the last price reached, the vwap, and
    ``move`` = how far that price is from fair. If the money outlasts the book
    (``exhausted``), ``reach`` is the 0.99 cap: nothing is left to stop the price.
- SELL side: the mirror on the bids (floor 0.01). Dollars are the seller's PROCEEDS
  (price x shares) by default; ``sell_basis="no_cost"`` counts them as the cost of buying
  NO instead ((1 - price) x shares), which is how a NO buyer sizes the same sweep.
- ``catcher`` ($10k and $50k per side): the price one tick in front of the level where the
  taker's money runs out, and what resting there earns per dollar of our cash.
  Buy sweep: we sell YES at p (= buy NO at 1 - p): profit/share p - f, cash/share 1 - p.
  Sell sweep: we buy YES at p: profit/share f - p, cash/share p.
  (Our own order would absorb some of the sweep; that second-order effect is ignored.)

Our own resting orders are subtracted from the depth when an order source is given (the
same ``ExposureBook.open_entries`` -> ``flow_intel.our_resting_levels`` path flow intel
uses), so the table shows how thin the book is WITHOUT us.

``ThinnessTracker.run()`` recomputes every ``interval_s`` (default 15 s), keeps the latest
table in memory (``table()`` / ``summary()``) and writes a snapshot to Postgres table
``thinness_snapshots`` (``infra/sql/003_thinness.sql``) every ``persist_every_s``
(default 5 min). The loop never raises.
"""

from __future__ import annotations

import asyncio
import json
import time
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import structlog

from sigcup.core.clock import Clock, SystemClock
from sigcup.core.config import PROJECT_ROOT
from sigcup.core.models import TICK, FairValue, OrderBook
from sigcup.ops.flow_intel import LevelKey, our_resting_levels, pkey

log = structlog.get_logger(__name__)

SCHEMA_PATH = PROJECT_ROOT / "infra" / "sql" / "003_thinness.sql"
SweepSide = Literal["buy", "sell"]
SellBasis = Literal["proceeds", "no_cost"]
Level = tuple[float, float]  # (YES price, shares)

PRICE_CAP = 0.99  # buy-side targets never go above this
PRICE_FLOOR = 0.01  # sell-side targets never go below this
MOVE_STEPS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.40)
ORDER_SIZES: tuple[int, ...] = (1_000, 5_000, 10_000, 25_000, 50_000, 100_000)
CATCHER_SIZES: tuple[int, ...] = (10_000, 50_000)
RANK_SIZE = 10_000  # the table is ranked by the move a $10k order causes
EXTREME_LOW, EXTREME_HIGH = 0.10, 0.90
TOP_N = 10
_EPS = 1e-9


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(x, nd)


# --------------------------------------------------------------------------------------
# Pure functions: book levels + fair value -> metrics
# --------------------------------------------------------------------------------------


def net_levels(levels: Iterable[Level], own: Mapping[float, float] | None = None) -> list[Level]:
    """Drop empty levels and subtract our own resting shares (``own``: price -> shares)."""
    out: list[Level] = []
    for price, qty in levels:
        q = float(qty) - (own.get(pkey(price), 0.0) if own else 0.0)
        if q > _EPS:
            out.append((float(price), q))
    return out


@dataclass(frozen=True)
class Ladder:
    """One side of a book in the order a taker walks it, with running totals."""

    side: SweepSide
    prices: list[float] = field(default_factory=list)
    keys: list[float] = field(default_factory=list)  # ascending walk key (bisect)
    dps: list[float] = field(default_factory=list)  # taker dollars per share, per level
    cum_dollars: list[float] = field(default_factory=list)
    cum_shares: list[float] = field(default_factory=list)
    cum_yes: list[float] = field(default_factory=list)  # running sum of price x shares

    @property
    def total_dollars(self) -> float:
        return self.cum_dollars[-1] if self.cum_dollars else 0.0


def build_ladder(side: SweepSide, levels: Iterable[Level],
                 sell_basis: SellBasis = "proceeds") -> Ladder:
    """``levels``: asks for a buy, bids for a sell (any order; sorted best-first here)."""
    lv = sorted(((p, q) for p, q in levels if q > _EPS), key=lambda x: x[0],
                reverse=side == "sell")
    lad = Ladder(side)
    dollars = shares = yes = 0.0
    for p, q in lv:
        dps = 1.0 - p if side == "sell" and sell_basis == "no_cost" else p
        dollars += dps * q
        shares += q
        yes += p * q
        lad.prices.append(p)
        lad.keys.append(p if side == "buy" else -p)
        lad.dps.append(dps)
        lad.cum_dollars.append(dollars)
        lad.cum_shares.append(shares)
        lad.cum_yes.append(yes)
    return lad


def target_price(side: SweepSide, fair: float, step: float) -> float:
    return min(PRICE_CAP, fair + step) if side == "buy" else max(PRICE_FLOOR, fair - step)


def dollars_to_move(lad: Ladder, target: float) -> dict[str, Any]:
    """Dollars needed to clear every level strictly better than ``target`` (so the best
    remaining price is at ``target`` or beyond). ``exhausted``: nothing remains there."""
    key = target if lad.side == "buy" else -target
    n = bisect_left(lad.keys, key - _EPS)  # levels strictly before the target
    return {
        "target": _r(target),
        "dollars": _r(lad.cum_dollars[n - 1] if n else 0.0, 2),
        "exhausted": n >= len(lad.prices),
    }


def market_order(lad: Ladder, dollars: float, fair: float) -> dict[str, Any]:
    """Walk the ladder with ``dollars``. ``last`` = last price traded (None on an empty
    side); ``exhausted`` = the money outlasted the book; ``reach`` = ``last``, or the
    cap/floor when exhausted; ``move`` = distance of ``reach`` from fair, away from it
    being positive (buy: reach - fair; sell: fair - reach)."""
    buy = lad.side == "buy"
    limit = PRICE_CAP if buy else PRICE_FLOOR
    n = len(lad.prices)
    i = bisect_left(lad.cum_dollars, dollars - _EPS)
    exhausted = i >= n
    if n == 0:
        last, spent, shares, yes = None, 0.0, 0.0, 0.0
    elif exhausted:
        last, spent = lad.prices[-1], lad.cum_dollars[-1]
        shares, yes = lad.cum_shares[-1], lad.cum_yes[-1]
    else:
        prev_d = lad.cum_dollars[i - 1] if i else 0.0
        prev_s = lad.cum_shares[i - 1] if i else 0.0
        prev_y = lad.cum_yes[i - 1] if i else 0.0
        part = (dollars - prev_d) / lad.dps[i] if lad.dps[i] > _EPS else 0.0
        last, spent = lad.prices[i], dollars
        shares, yes = prev_s + part, prev_y + lad.prices[i] * part
    if last is None or exhausted:
        reach = limit if last is None else (max(last, limit) if buy else min(last, limit))
    else:
        reach = last
    return {
        "last": _r(last),
        "vwap": _r(yes / shares) if shares > _EPS else None,
        "dollars": _r(spent, 2),
        "shares": _r(shares, 1),
        "exhausted": exhausted,
        "reach": _r(reach),
        "move": _r(reach - fair if buy else fair - reach),
    }


def catcher_economics(side: SweepSide, order: Mapping[str, Any], fair: float) -> dict[str, Any]:
    """Resting one tick in front of where the taker's money runs out (``order`` is a
    ``market_order`` result). Exhausted book: the cap/floor itself (the sweep gets there)."""
    buy = side == "buy"
    last = order["last"]
    if last is None or order["exhausted"]:
        p = float(order["reach"])
    else:
        p = float(last) - TICK if buy else float(last) + TICK
    p = min(1.0 - TICK, max(TICK, p))
    profit = p - fair if buy else fair - p
    cash = 1.0 - p if buy else p
    return {
        "price": _r(p),
        "profit_per_share": _r(profit),
        "cash_per_share": _r(cash),
        "profit_per_dollar": _r(profit / cash) if cash > _EPS else None,
    }


def side_metrics(side: SweepSide, levels: Iterable[Level], fair: float, *,
                 sell_basis: SellBasis = "proceeds") -> dict[str, Any]:
    lad = build_ladder(side, levels, sell_basis)
    orders = {str(d): market_order(lad, float(d), fair) for d in ORDER_SIZES}
    return {
        "levels": len(lad.prices),
        "best": _r(lad.prices[0]) if lad.prices else None,
        "book_dollars": _r(lad.total_dollars, 2),
        "depth": {f"{s:.2f}": dollars_to_move(lad, target_price(side, fair, s))
                  for s in MOVE_STEPS},
        "orders": orders,
        "catcher": {str(d): catcher_economics(side, orders[str(d)], fair)
                    for d in CATCHER_SIZES},
    }


def thinness_metrics(bids: Iterable[Level], asks: Iterable[Level], fair: float, *,
                     own_bids: Mapping[float, float] | None = None,
                     own_asks: Mapping[float, float] | None = None,
                     sell_basis: SellBasis = "proceeds") -> dict[str, Any]:
    """Both sides for one exchange. ``own_*``: our resting shares by price (excluded)."""
    return {
        "buy": side_metrics("buy", net_levels(asks, own_asks), fair, sell_basis=sell_basis),
        "sell": side_metrics("sell", net_levels(bids, own_bids), fair, sell_basis=sell_basis),
    }


def book_row(book: OrderBook, fv: FairValue, now: datetime, *, verified: bool,
             title: str | None = None, own: Mapping[LevelKey, float] | None = None,
             fresh_s: float = 60.0, sell_basis: SellBasis = "proceeds") -> dict[str, Any]:
    """One table row: metrics plus the flags (verified, fresh/stale, confidence, gap)."""
    fair = float(fv.p)
    own_bids = {p: q for (s, p), q in own.items() if s == "bid"} if own else None
    own_asks = {p: q for (s, p), q in own.items() if s == "ask"} if own else None
    age = fv.age_s(now)
    mid = book.mid
    row: dict[str, Any] = {
        "exchange_id": book.exchange_id,
        "market_id": book.market_id,
        "title": title,
        "fair": _r(fair),
        "fair_age_s": _r(age, 1),
        "fair_fresh": age <= fresh_s,
        "confidence": _r(float(fv.confidence)),
        "verified": verified,
        "best_bid": book.best_bid,
        "best_ask": book.best_ask,
        "mid": _r(mid),
        "mid_gap": _r(mid - fair) if mid is not None else None,
        "own_shares_excluded": _r(sum(own.values()), 1) if own else 0.0,
    }
    row.update(thinness_metrics(
        ((lv.price, lv.quantity) for lv in book.bids),
        ((lv.price, lv.quantity) for lv in book.asks),
        fair, own_bids=own_bids, own_asks=own_asks, sell_basis=sell_basis))
    return row


# --------------------------------------------------------------------------------------
# Ranking / compact summary
# --------------------------------------------------------------------------------------


def side_move(row: Mapping[str, Any], side: SweepSide, size: int = RANK_SIZE) -> float:
    m = row[side]["orders"][str(size)]["move"]
    return float(m) if m is not None else float("-inf")


def compact(row: Mapping[str, Any], side: SweepSide, size: int = RANK_SIZE) -> dict[str, Any]:
    o = row[side]["orders"][str(size)]
    c = row[side]["catcher"].get(str(size), {})
    return {
        "exchange_id": row["exchange_id"],
        "title": row.get("title"),
        "side": side,
        "fair": row["fair"],
        "confidence": row["confidence"],
        "verified": row["verified"],
        "fair_fresh": row["fair_fresh"],
        "mid_gap": row["mid_gap"],
        "best": row[side]["best"],
        "last": o["last"],
        "vwap": o["vwap"],
        "reach": o["reach"],
        "move": o["move"],
        "exhausted": o["exhausted"],
        "dollars_to_move_10pts": row[side]["depth"]["0.10"]["dollars"],
        "catch_price": c.get("price"),
        "catch_profit_per_dollar": c.get("profit_per_dollar"),
    }


def is_extreme(row: Mapping[str, Any]) -> bool:
    return bool(row["fair"] <= EXTREME_LOW + _EPS or row["fair"] >= EXTREME_HIGH - _EPS)


def top_thinnest(rows: Iterable[Mapping[str, Any]], side: SweepSide, *, n: int = TOP_N,
                 size: int = RANK_SIZE,
                 where: Callable[[Mapping[str, Any]], bool] | None = None
                 ) -> list[dict[str, Any]]:
    """Largest price move away from fair first (ties: exchange id, for a stable table)."""
    pool = [r for r in rows if where is None or where(r)]
    pool.sort(key=lambda r: (-side_move(r, side, size), str(r["exchange_id"])))
    return [compact(r, side, size) for r in pool[:n]]


def summarize(rows: Sequence[Mapping[str, Any]], *, n: int = TOP_N,
              size: int = RANK_SIZE) -> dict[str, Any]:
    """Compact ``/status`` summary: top ``n`` per side among verified, fresh-fair exchanges
    with fair <= 0.10 or >= 0.90, plus the top ``n`` overall (any fair, either side; still
    fresh-fair only, since a move measured from a stale fair value means nothing)."""
    def tradable_extreme(r: Mapping[str, Any]) -> bool:
        return bool(r["verified"] and r["fair_fresh"] and is_extreme(r))

    fresh = [r for r in rows if r["fair_fresh"]]
    both = [compact(r, s, size) for r in fresh for s in ("buy", "sell")]
    both.sort(key=lambda c: (-(c["move"] if c["move"] is not None else float("-inf")),
                             str(c["exchange_id"]), c["side"]))
    return {
        "size": size,
        "buy": top_thinnest(rows, "buy", n=n, size=size, where=tradable_extreme),
        "sell": top_thinnest(rows, "sell", n=n, size=size, where=tradable_extreme),
        "overall": both[:n],
    }


# --------------------------------------------------------------------------------------
# Persistence (thinness_snapshots; DDL applied idempotently, like flow_intel)
# --------------------------------------------------------------------------------------

SNAPSHOT_COLS: tuple[tuple[str, str], ...] = (
    ("exchange_id", "text"), ("market_id", "text"), ("fair", "float8"),
    ("confidence", "float8"), ("fair_age_s", "float8"), ("fair_fresh", "bool"),
    ("verified", "bool"), ("mid", "float8"), ("mid_gap", "float8"),
    ("buy_move_10k", "float8"), ("sell_move_10k", "float8"),
    ("buy_catch_ppd_10k", "float8"), ("sell_catch_ppd_10k", "float8"), ("metrics", "text"),
)
# One statement per snapshot: parallel arrays -> rows (metrics travels as text, cast to
# jsonb server-side, so no array-of-jsonb codec is needed).
SNAPSHOT_SQL = (
    "INSERT INTO thinness_snapshots (ts, " + ", ".join(c for c, _ in SNAPSHOT_COLS) + ") "
    "SELECT $1::timestamptz, "
    + ", ".join(f"u.{c}::jsonb" if c == "metrics" else f"u.{c}" for c, _ in SNAPSHOT_COLS)
    + " FROM unnest("
    + ", ".join(f"${i}::{t}[]" for i, (_, t) in enumerate(SNAPSHOT_COLS, start=2))
    + ") AS u(" + ", ".join(c for c, _ in SNAPSHOT_COLS) + ") "
    "ON CONFLICT (ts, exchange_id) DO NOTHING"
)


def ddl_statements(path: Path = SCHEMA_PATH) -> list[str]:
    text = "\n".join(
        line for line in path.read_text().splitlines() if not line.strip().startswith("--")
    )
    return [s.strip() for s in text.split(";") if s.strip()]


def snapshot_args(ts: datetime, rows: Sequence[Mapping[str, Any]]) -> list[Any]:
    """Arguments for ``SNAPSHOT_SQL``: the timestamp, then one array per column."""
    size = str(RANK_SIZE)

    def cell(r: Mapping[str, Any], col: str) -> Any:
        if col == "metrics":
            return json.dumps(r, default=str)
        if col in ("buy_move_10k", "sell_move_10k"):
            return r[col.split("_")[0]]["orders"][size]["move"]
        if col in ("buy_catch_ppd_10k", "sell_catch_ppd_10k"):
            return r[col.split("_")[0]]["catcher"][size]["profit_per_dollar"]
        return r[col]

    return [ts, *([cell(r, c) for r in rows] for c, _ in SNAPSHOT_COLS)]


# --------------------------------------------------------------------------------------
# Tracker
# --------------------------------------------------------------------------------------


class _BookProvider(Protocol):
    def get(self, exchange_id: str) -> OrderBook | None: ...

    def exchange_ids(self) -> list[str]: ...


class _FvProvider(Protocol):
    def get(self, exchange_id: str) -> FairValue | None: ...


class ThinnessTracker:
    """Recomputes the table on a timer. ``run()`` as a supervised task; queries are sync.

    ``our_orders``: callable returning our open order entries (``ExposureBook.open_entries``)
    so our own resting size is excluded from the depth; None = not excluded.
    """

    def __init__(
        self,
        *,
        books: _BookProvider,
        fair_values: _FvProvider,
        mappings: Any | None = None,
        our_orders: Callable[[], Iterable[Any]] | None = None,
        storage: Any | None = None,
        clock: Clock | None = None,
        interval_s: float = 15.0,
        persist_every_s: float = 300.0,
        fresh_s: float = 60.0,
        sell_basis: SellBasis = "proceeds",
        yield_every: int = 25,
        schema_path: Path = SCHEMA_PATH,
    ) -> None:
        self._books = books
        self._fv = fair_values
        self._mappings = mappings
        self._our_orders = our_orders
        self._storage = storage if storage is not None and hasattr(storage, "fetch") else None
        self._clock = clock or SystemClock()
        self.interval_s = interval_s
        self.persist_every_s = persist_every_s
        self.fresh_s = fresh_s
        self.sell_basis: SellBasis = sell_basis
        self._yield_every = max(1, yield_every)
        self._schema_path = schema_path
        self._tables_ok = False
        self._rows: list[dict[str, Any]] = []
        self._summary: dict[str, Any] = summarize([])
        self.computed_at: datetime | None = None
        self.persisted_at: datetime | None = None
        self.compute_ms: float | None = None
        self.counts = {"runs": 0, "errors": 0, "snapshots": 0, "persist_errors": 0,
                       "no_fair": 0, "row_errors": 0}

    # ---- inputs -------------------------------------------------------------------------

    def _own(self, now: datetime) -> dict[str, dict[LevelKey, float]]:
        if self._our_orders is None:
            return {}
        try:
            return our_resting_levels(self._our_orders(), now)
        except Exception as exc:  # unknown = nothing excluded this round
            log.warning("thinness.own_failed", error=type(exc).__name__)
            return {}

    def _flags(self, exchange_id: str) -> tuple[bool, str | None]:
        m = self._mappings
        if m is None:
            return False, None
        try:
            row = m.get(exchange_id)
            return bool(m.is_verified(exchange_id)), getattr(row, "title", None)
        except Exception:
            return False, None

    # ---- compute ------------------------------------------------------------------------

    def _row(self, exchange_id: str, now: datetime,
             own: Mapping[str, Mapping[LevelKey, float]]) -> dict[str, Any] | None:
        book = self._books.get(exchange_id)
        if book is None:
            return None
        fv = self._fv.get(exchange_id)
        if fv is None:
            self.counts["no_fair"] += 1
            return None
        verified, title = self._flags(exchange_id)
        return book_row(book, fv, now, verified=verified, title=title,
                        own=own.get(exchange_id), fresh_s=self.fresh_s,
                        sell_basis=self.sell_basis)

    def _publish(self, rows: list[dict[str, Any]], now: datetime, started: float) -> None:
        rows.sort(key=lambda r: (-max(side_move(r, "buy"), side_move(r, "sell")),
                                 str(r["exchange_id"])))
        self._rows = rows
        self._summary = summarize(rows)
        self.computed_at = now
        self.compute_ms = round((time.perf_counter() - started) * 1000, 2)
        self.counts["runs"] += 1

    def _compute(self, ids: Sequence[str], now: datetime,
                 own: Mapping[str, Mapping[LevelKey, float]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for ex in ids:
            try:
                row = self._row(ex, now, own)
            except Exception as exc:  # one bad book must not blank the table
                self.counts["row_errors"] += 1
                log.warning("thinness.row_failed", exchange_id=ex, error=type(exc).__name__)
                continue
            if row is not None:
                rows.append(row)
        return rows

    def refresh_now(self) -> list[dict[str, Any]]:
        """Synchronous recompute of every book (tests, timing)."""
        started = time.perf_counter()
        now = self._clock.now()
        self.counts["no_fair"] = 0
        rows = self._compute(self._books.exchange_ids(), now, self._own(now))
        self._publish(rows, now, started)
        return rows

    async def refresh(self) -> list[dict[str, Any]]:
        """Recompute in small chunks, yielding to the event loop between them, so the
        trading tasks are never held up by analytics. ``compute_ms`` counts CPU time only."""
        now = self._clock.now()
        self.counts["no_fair"] = 0
        own = self._own(now)
        ids = self._books.exchange_ids()
        rows: list[dict[str, Any]] = []
        cpu = 0.0
        for i in range(0, len(ids), self._yield_every):
            t0 = time.perf_counter()
            rows.extend(self._compute(ids[i:i + self._yield_every], now, own))
            cpu += time.perf_counter() - t0
            await asyncio.sleep(0)
        self._publish(rows, now, time.perf_counter() - cpu)
        return rows

    # ---- persistence --------------------------------------------------------------------

    async def _ensure_tables(self) -> bool:
        if self._tables_ok or self._storage is None:
            return self._tables_ok
        for stmt in ddl_statements(self._schema_path):
            await self._storage.fetch(stmt)
        self._tables_ok = True
        return True

    async def persist(self) -> int:
        """Write the current table as one snapshot. Returns rows written (0 if skipped)."""
        if self._storage is None or not self._rows or self.computed_at is None:
            return 0
        rows, ts = self._rows, self.computed_at
        try:
            await self._ensure_tables()
            await self._storage.fetch(SNAPSHOT_SQL, *snapshot_args(ts, rows))
        except Exception as exc:  # retried at the next persist time
            self.counts["persist_errors"] += 1
            log.warning("thinness.persist_failed", error=type(exc).__name__,
                        detail=str(exc)[:200])
            return 0
        self.persisted_at = ts
        self.counts["snapshots"] += 1
        return len(rows)

    def _persist_due(self, now: datetime) -> bool:
        return self.persisted_at is None or (
            (now - self.persisted_at).total_seconds() >= self.persist_every_s)

    # ---- loop ---------------------------------------------------------------------------

    async def run(self) -> None:
        last_try: datetime | None = None
        while True:
            try:
                await self.refresh()
                now = self._clock.now()
                # A failed write waits a full period too (never hammer a sick database).
                if self._storage is not None and self._rows and self._persist_due(now) and (
                        last_try is None
                        or (now - last_try).total_seconds() >= self.persist_every_s):
                    last_try = now
                    await self.persist()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.counts["errors"] += 1
                log.exception("thinness.loop_error", error=type(exc).__name__)
            await asyncio.sleep(self.interval_s)

    # ---- query API ----------------------------------------------------------------------

    def _meta(self) -> dict[str, Any]:
        return {
            "computed_at": self.computed_at.isoformat() if self.computed_at else None,
            "persisted_at": self.persisted_at.isoformat() if self.persisted_at else None,
            "compute_ms": self.compute_ms,
            "interval_s": self.interval_s,
            "exchanges": len(self._rows),
            "own_orders_excluded": self._our_orders is not None,
            "sell_basis": self.sell_basis,
            "fresh_s": self.fresh_s,
            **self.counts,
        }

    def table(self) -> dict[str, Any]:
        """Full table (``GET /thinness``): every exchange with a book and a fair value,
        thinnest first (larger of the two sides' $10k move)."""
        return {**self._meta(), "move_steps": list(MOVE_STEPS), "order_sizes": list(ORDER_SIZES),
                "rows": self._rows}

    def summary(self) -> dict[str, Any]:
        """Compact summary for ``/status``."""
        return {**self._meta(), **self._summary}
