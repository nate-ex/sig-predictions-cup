"""Read-only data layer shared by the dashboard (``ops.dashboard``) and the Telegram
command bot (``ops.telegram_bot``).

Everything here READS. Nothing writes to Postgres, nothing calls SIG:

- Postgres via ``PgDataSource``: a pool whose sessions are forced read-only
  (``default_transaction_read_only=on``) with a short statement timeout.
- The live trading process's control API: ``GET /status`` and ``GET /thinness`` (read-only).
- Local files written by the trading app: the kill-switch state file, the risk ledger,
  the newest ``logs/live-*.log`` (for numbers that are logged but not stored in Postgres:
  SIG account value, cash from the heartbeat, clock drift), and markdown reports.

Every section of ``Snapshot`` is collected independently: if a table is empty or the
database is down, that section is ``None`` / empty and ``errors`` says why, instead of the
whole page failing.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import re
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import httpx
import structlog

from sigcup.core.clock import ET, OPEN_AT
from sigcup.core.config import PROJECT_ROOT
from sigcup.core.models import Side
from sigcup.risk.exposure import apply_buy
from sigcup.risk.limits import strategy_family
from sigcup.risk.state import KillFile, LedgerFile

log = structlog.get_logger(__name__)

STARTING_BALANCE = 100_000.0
# SIG snapshots (account-snapshot process, every 60 s) younger than this beat estimates.
SIG_FRESH_S = 60.0
"""Every account starts the tournament with 100,000 SUSQies (P&L = value - this)."""

KNOWN_FAMILIES = ("sniper", "probe")
OPEN_STATUSES = ("pending", "sent", "resting", "unknown")
# Our fair value older than this is not used for "P&L at our fair value" (the position
# falls back to SIG's price and is counted as "no fresh fair value").
FV_MAX_AGE_S = 1800.0
EPS = 1e-9

# --------------------------------------------------------------------------------------
# Plain-English explanations
# --------------------------------------------------------------------------------------

REJECT_SENTENCES: dict[str, str] = {
    "kill_switch": "Blocked because the kill switch was on.",
    "bot_disabled": "Blocked because this bot was switched off.",
    "strategy_disabled": "Blocked because this strategy was switched off.",
    "mapping_not_verified": "Blocked: this market's link to Kalshi/Polymarket is not "
    "human-verified yet, so we don't trust our fair value there.",
    "fv_missing": "Blocked: we had no fair value (our price estimate) for this market.",
    "fv_stale": "Blocked: our fair value was too old to trust.",
    "fv_low_confidence": "Blocked: the outside markets disagreed too much, so our "
    "confidence was too low.",
    "off_tick": "Blocked: price was not on SIG's 0.005 price grid.",
    "wrong_side_of_fv": "Blocked: the order would have paid more than our fair value.",
    "edge_below_min": "Blocked: the bargain (edge) was smaller than the strategy's minimum.",
    "max_order_cost": "Blocked: a single order would have cost more than the 1,500 cap.",
    "max_exchange_position": "Blocked: we already hold the maximum (5,000) in that market.",
    "max_capital_at_risk": "Blocked: total money at risk would have exceeded 60,000.",
    "max_d_delta": "Blocked: too much bet on one party winning overall (25,000 cap).",
    "strategy_budget": "Blocked: the strategy's total budget is used up.",
    "strategy_exchange_cap": "Blocked: the strategy's per-market cap is used up.",
    "loss_stop_paused": "Blocked: bots were paused after a loss limit was hit.",
    "rate_limit": "Blocked: we were about to send orders faster than SIG allows.",
    "market_not_open": "Blocked: the market was not open for trading yet.",
    "party_unknown": "Blocked: we did not know which party this market is about.",
    "max_race_exposure": "Blocked: too much already bet on one side of this race (all its "
    "markets together, e.g. 'D wins' YES plus 'R wins' NO) - capped at 20% of the account.",
    "other": "Blocked for another reason (see the logs).",
}


def reject_sentence(code: str) -> str:
    return REJECT_SENTENCES.get(code, f"Blocked: {code.replace('_', ' ')}.")


STATUS_WORDS: dict[str, str] = {
    "pending": "saved, about to send",
    "paper": "paper only (not sent)",
    "sent": "sent, waiting for SIG",
    "resting": "waiting on the order book",
    "filled": "fully filled",
    "partial": "partly filled, rest closed",
    "cancelled": "cancelled",
    "expired": "expired",
    "rejected": "refused by SIG",
    "unknown": "status unknown (being checked)",
}

# --------------------------------------------------------------------------------------
# Data sources
# --------------------------------------------------------------------------------------


class DataSource(Protocol):
    """Runs one named read-only query. ``name`` lets tests answer with canned rows."""

    async def fetch(self, name: str, sql: str, *args: Any) -> list[dict[str, Any]]: ...


class PgDataSource:
    """asyncpg pool, created lazily and re-created after failures. Sessions are forced
    read-only, so even a buggy query cannot write to the live database."""

    def __init__(self, dsn: str, *, connect_timeout_s: float = 2.0,
                 statement_timeout_ms: int = 5000, retry_after_s: float = 5.0,
                 long_queries: Iterable[str] | None = None,
                 long_timeout_ms: int = 60_000) -> None:
        self._dsn = dsn
        self._connect_timeout_s = connect_timeout_s
        self._statement_timeout_ms = statement_timeout_ms
        self._retry_after_s = retry_after_s
        # Background (slow-tier) queries may run longer than the page's 5 s budget: on a
        # cold, I/O-starved server the lifetime counters took 5-19 s (10-20 profile).
        self._long_queries = set(SLOW_QUERIES if long_queries is None else long_queries)
        self._long_timeout_ms = long_timeout_ms
        self._pool: Any = None
        self._failed_at: float | None = None
        self._lock = asyncio.Lock()

    async def _get_pool(self) -> Any:
        if self._pool is not None:
            return self._pool
        async with self._lock:
            if self._pool is not None:
                return self._pool
            if (self._failed_at is not None
                    and time.monotonic() - self._failed_at < self._retry_after_s):
                raise ConnectionError("database unreachable (retrying shortly)")
            import asyncpg

            try:
                self._pool = await asyncpg.create_pool(
                    self._dsn, min_size=1, max_size=3, timeout=self._connect_timeout_s,
                    command_timeout=self._statement_timeout_ms / 1000 + 1,
                    server_settings={
                        "default_transaction_read_only": "on",
                        "statement_timeout": str(self._statement_timeout_ms),
                        "application_name": "sigcup-dashboard",
                    },
                )
            except Exception as exc:
                self._failed_at = time.monotonic()
                raise ConnectionError(f"database unreachable ({type(exc).__name__})") from exc
            self._failed_at = None
            return self._pool

    async def fetch(self, name: str, sql: str, *args: Any) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        try:
            if name in self._long_queries:
                ms = int(self._long_timeout_ms)
                async with pool.acquire() as conn, conn.transaction(readonly=True):
                    # SET LOCAL: only this read-only transaction gets the longer budget.
                    await conn.execute(f"SET LOCAL statement_timeout = {ms}")
                    rows = await conn.fetch(sql, *args, timeout=ms / 1000 + 1)
            else:
                rows = await pool.fetch(sql, *args)
        except (OSError, ConnectionError) as exc:
            await self.aclose()
            raise ConnectionError(f"database connection lost ({type(exc).__name__})") from exc
        return [dict(r) for r in rows]

    async def aclose(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            try:
                await pool.close()
            except Exception:  # pragma: no cover - best effort
                pool.terminate()


StatusFn = Callable[[], Awaitable[dict[str, Any] | None]]


def control_status_fn(base_url: str, *, timeout_s: float = 6.0) -> StatusFn:
    """``GET {base_url}/status`` on the trading app's local control API (None if down)."""

    async def status() -> dict[str, Any] | None:
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as http:
                r = await http.get(f"{base_url.rstrip('/')}/status")
            if r.status_code != 200:
                return None
            body = r.json()
        except (httpx.HTTPError, ValueError):
            return None
        return body if isinstance(body, dict) else None

    # Lets DashboardData find the control API for its other read-only call (/thinness).
    status.base_url = base_url  # type: ignore[attr-defined]
    return status


def control_thinness_fn(base_url: str, *, timeout_s: float = 3.0) -> StatusFn:
    """``GET {base_url}/thinness``: the trading app's full thinness table (None if down).
    A local call: it costs no SIG API requests."""

    async def thinness() -> dict[str, Any] | None:
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as http:
                r = await http.get(f"{base_url.rstrip('/')}/thinness")
            if r.status_code != 200:
                return None
            body = r.json()
        except (httpx.HTTPError, ValueError):
            return None
        return body if isinstance(body, dict) else None

    return thinness


# --------------------------------------------------------------------------------------
# Deep buckets: what we make if someone buys big (an estimate, pure functions)
# --------------------------------------------------------------------------------------

BUCKET_SIZES = (10_000, 25_000, 40_000, 50_000, 100_000)
DEFAULT_BUCKET_SIZE = 40_000.0


def _fnum(x: Any) -> float | None:
    if isinstance(x, bool) or not isinstance(x, int | float):
        return None
    return float(x)


def sweep_curve(block: Mapping[str, Any] | None, start: float | None = None
                ) -> list[tuple[float, float]]:
    """(dollars spent, YES price reached) points from a thinness ``buy``/``sell`` block's
    ``orders``, smallest order first. ``start`` (best ask / best bid) is the price at $0.
    When the money outlasts the book the price jumps to ``reach`` (the cap / floor)."""
    pts: list[tuple[float, float]] = []
    if start is not None:
        pts.append((0.0, start))
    orders = (block or {}).get("orders")
    if not isinstance(orders, Mapping):
        return pts
    sized: list[tuple[float, Mapping[str, Any]]] = []
    for k, o in orders.items():
        try:
            sized.append((float(k), o))
        except (TypeError, ValueError):
            continue
    for size, o in sorted(sized, key=lambda t: t[0]):
        if not isinstance(o, Mapping):
            continue
        last, reach = _fnum(o.get("last")), _fnum(o.get("reach"))
        if o.get("exhausted") or last is None:
            spent = _fnum(o.get("dollars"))
            d = 0.0 if last is None else min(size, spent if spent is not None else size)
            d = max(d, pts[-1][0] if pts else 0.0)
            if last is not None:
                pts.append((d, last))
            if reach is not None:
                pts.append((d, reach))
            break  # nothing is left in the book beyond this point
        pts.append((size, last))
    return pts


def price_after(pts: Sequence[tuple[float, float]], dollars: float) -> float | None:
    """YES price a market order of ``dollars`` pushes to (straight line between points)."""
    if not pts:
        return None
    if dollars <= pts[0][0]:
        return pts[0][1]
    for (d0, p0), (d1, p1) in itertools.pairwise(pts):
        if dollars <= d1:
            return p1 if d1 - d0 < 1e-9 else p0 + (p1 - p0) * (dollars - d0) / (d1 - d0)
    return pts[-1][1]


def dollars_to_reach(pts: Sequence[tuple[float, float]], price: float, *,
                     up: bool = True) -> float | None:
    """Dollars a market order needs before it trades at ``price`` (``up``: a buyer pushing
    the price up; otherwise a seller pushing it down). None = more than the table covers."""
    sgn = 1.0 if up else -1.0
    if not pts:
        return None
    if sgn * pts[0][1] >= sgn * price - 1e-9:
        return pts[0][0]
    for (d0, p0), (d1, p1) in itertools.pairwise(pts):
        if sgn * p1 >= sgn * price - 1e-9:
            if abs(p1 - p0) < 1e-12:
                return d0
            return d0 + (d1 - d0) * (price - p0) / (p1 - p0)
    return None


@dataclass
class BucketRung:
    yes_price: float  # the YES price this rung trades at
    qty: float  # shares it can still trade
    resting: bool
    state: str
    reached: bool = False
    per_share: float | None = None  # profit per share if hit and fair value is right
    shares: float = 0.0  # estimated shares the big order would trade with us here
    profit: float = 0.0
    cash: float = 0.0


@dataclass
class BucketEstimate:
    exchange_id: str
    side: str  # "no": we sell YES to a big buyer; "yes": we buy YES from a big seller
    title: str
    rungs: list[BucketRung]
    fair: float | None = None
    pushed_to: float | None = None  # YES price the big order pushes to
    available: bool = False  # False = no thinness row / fair value for this market
    reached: int = 0
    shares: float = 0.0
    profit: float = 0.0
    cash: float = 0.0

    @property
    def resting(self) -> int:
        return sum(1 for r in self.rungs if r.resting)


def _rung(b: Mapping[str, Any]) -> BucketRung | None:
    price = _fnum(b.get("price"))
    if price is None or not 0.0 < price < 1.0:
        return None
    side = str(b.get("side") or "no").lower()
    state = str(b.get("state") or "")
    resting = _fnum(b.get("resting_qty")) or 0.0
    qty = resting
    if qty <= 0 and not state.startswith("done"):
        qty = _fnum(b.get("qty")) or 0.0
        if qty <= 0:
            cost = _fnum(b.get("cost")) or 0.0
            qty = cost / price
    return BucketRung(yes_price=round(1.0 - price if side == "no" else price, 6),
                      qty=max(0.0, qty), resting=resting > 0, state=state)


def estimate_bucket(exchange_id: str, side: str, buckets: Sequence[Mapping[str, Any]],
                    thin_row: Mapping[str, Any] | None, size: float, *,
                    title: str = "", sell_basis: str = "proceeds") -> BucketEstimate:
    """What our manual deep buckets on one market would make if one market order of
    ``size`` dollars arrived now. APPROXIMATE: straight lines between the thinness table's
    order sizes, the book as it is now (without our orders), fair value assumed right.

    side "no" (we buy NO = sell YES at y = 1 - price) uses the ``buy`` block: walk our
    rungs from the cheapest; the buyer's dollars left at a rung = size - dollars needed
    to reach y - dollars our earlier rungs absorbed; shares = min(rung qty, left / y);
    profit = shares x (y - fair); cash tied up = shares x (1 - y).
    side "yes" (we buy YES at p) mirrors it on the ``sell`` block: profit/share fair - p,
    cash p per share."""
    no = side == "no"
    rungs = [r for r in (_rung(b) for b in buckets) if r is not None]
    rungs.sort(key=lambda r: r.yes_price if no else -r.yes_price)
    row = thin_row or {}
    est = BucketEstimate(exchange_id=exchange_id, side=side, rungs=rungs,
                         title=title or str(row.get("title") or "") or exchange_id,
                         fair=_fnum(row.get("fair")))
    block = row.get("buy" if no else "sell")
    start = _fnum(row.get("best_ask" if no else "best_bid"))
    if start is None and isinstance(block, Mapping):
        start = _fnum(block.get("best"))
    pts = sweep_curve(block if isinstance(block, Mapping) else None, start)
    if est.fair is None or not pts:
        return est
    est.available = True
    est.pushed_to = price_after(pts, size)
    absorbed = 0.0
    for r in rungs:
        r.per_share = r.yes_price - est.fair if no else est.fair - r.yes_price
        need = dollars_to_reach(pts, r.yes_price, up=no)
        if need is None or need > size + 1e-9:
            continue
        r.reached = True
        est.reached += 1
        # Dollars the big order pays per share: a YES buyer pays y; a seller's dollars are
        # counted by the thinness table as proceeds (y) or as the cost of NO (1 - y).
        per = r.yes_price if no or sell_basis != "no_cost" else 1.0 - r.yes_price
        left = max(0.0, size - need - absorbed)
        r.shares = min(r.qty, left / per) if per > 1e-9 else 0.0
        absorbed += r.shares * per
        r.profit = r.shares * r.per_share
        r.cash = r.shares * ((1.0 - r.yes_price) if no else r.yes_price)
        est.shares += r.shares
        est.profit += r.profit
        est.cash += r.cash
    return est


def bucket_estimates(manual: Mapping[str, Any] | None,
                     thin_rows: Mapping[str, Mapping[str, Any]] | None, size: float, *,
                     titles: Mapping[str, str] | None = None,
                     sell_basis: str = "proceeds") -> list[BucketEstimate]:
    """One estimate per market (and side) with manual buckets, biggest profit first;
    markets we cannot estimate go last."""
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for b in (manual or {}).get("buckets") or []:
        if isinstance(b, Mapping) and b.get("exchange_id") is not None:
            key = (str(b["exchange_id"]), str(b.get("side") or "no").lower())
            groups.setdefault(key, []).append(b)
    out = [estimate_bucket(ex, side, bs, (thin_rows or {}).get(ex), size,
                           title=(titles or {}).get(ex, ""), sell_basis=sell_basis)
           for (ex, side), bs in groups.items()]
    out.sort(key=lambda x: (not x.available, -x.profit, x.title))
    return out


# --------------------------------------------------------------------------------------
# Gift capture: are our rungs catching the sweeps? (pure functions)
# --------------------------------------------------------------------------------------

# A fill of ours counts as catching a sweep if it executed this close to the sweep's
# prints (our catch IS one of those prints; the slack covers clock/rounding differences).
CATCH_SLACK_S = 2.0
# ladder_sync runs every 120 s; no good pass for longer than this = it is not working.
LADDER_STALE_S = 600.0
# Sweeps listed in the panel.
GIFT_RECENT_ROWS = 8


@dataclass
class SweepRow:
    ts: datetime
    exchange_id: str
    title: str
    direction: str  # "buy": a big YES buyer (NO rungs catch); "sell": a big YES seller
    ref: float  # YES price just before the sweep
    far_px: float  # furthest YES price it reached
    shares: float
    dollars: float  # what the sweeper paid
    gift: float  # shares x how far each print went past ref (what makers like us earn)
    caught_shares: float = 0.0
    caught_gift: float = 0.0

    @property
    def move(self) -> float:
        return abs(self.far_px - self.ref)


@dataclass
class GiftWindow:
    label: str  # "last 24 h" / "last 7 days"
    sweeps: int = 0
    caught: int = 0  # sweeps where at least one of our rungs filled
    gift: float = 0.0
    gift_caught: float = 0.0

    @property
    def gift_missed(self) -> float:
        return max(0.0, self.gift - self.gift_caught)


@dataclass
class RungSide:
    side: str  # "no" (catches a big YES buyer) / "yes" (catches a big YES seller)
    rungs: int = 0  # orders resting on SIG now
    markets: int = 0
    resting_cost: float = 0.0


@dataclass
class LadderStatus:
    """infra/ladder_sync.py liveness. ``source``: "log" (logs/ladder_sync.log, mounted
    read-only into the dashboard container) or "unknown" (never shown as stale)."""

    source: str = "unknown"
    last_ok: datetime | None = None
    last_line: str = ""
    last_line_ts: datetime | None = None


@dataclass
class GiftCapture:
    app_reachable: bool = False
    bucket_bot: bool = False  # the trading app reports its bucket bot (sweep_buckets)
    rungs: int = 0  # rungs resting on SIG now
    rungs_set: int = 0  # rungs configured (resting or waiting)
    resting_cost: float = 0.0
    sides: list[RungSide] = field(default_factory=list)
    earliest_expiry: datetime | None = None
    # Since the trading app last started (its own counters, from /status).
    app_since: datetime | None = None
    app_sweeps: int | None = None
    app_fills: int | None = None
    app_gift: float | None = None
    # From SIG's trade tape (cached, refreshed every few minutes); None = not loaded.
    windows: list[GiftWindow] | None = None
    recent: list[SweepRow] = field(default_factory=list)
    tape_error: str = ""
    ladder: LadderStatus = field(default_factory=LadderStatus)

    @property
    def zero_rungs(self) -> bool:
        """The alarm: app up but nothing waiting to catch a sweep (10-11..10-20)."""
        return self.app_reachable and self.rungs == 0


def sweep_rows(rows: Sequence[Mapping[str, Any]],
               titles: Mapping[str, str] | None = None) -> list[SweepRow]:
    out: list[SweepRow] = []
    for r in rows:
        ts = _dt(r.get("ts"))
        ref, far = _num(r.get("ref")), _num(r.get("far_px"))
        if ts is None or ref is None or far is None:
            continue
        ex = str(r.get("exchange_id") or "")
        out.append(SweepRow(
            ts=ts, exchange_id=ex, title=(titles or {}).get(ex, f"exchange {ex}"),
            direction="sell" if str(r.get("direction")) == "sell" else "buy", ref=ref,
            far_px=far, shares=_num(r.get("shares")) or 0.0,
            dollars=_num(r.get("dollars")) or 0.0, gift=_num(r.get("gift")) or 0.0))
    out.sort(key=lambda s: s.ts, reverse=True)
    return out


def match_catches(sweeps: Sequence[SweepRow], fills: Sequence[Mapping[str, Any]],
                  slack_s: float = CATCH_SLACK_S) -> None:
    """Credit our fills to the sweeps they caught: same market, within ``slack_s`` of the
    sweep, on the catching side (a buy sweep is caught by us buying NO = selling YES; a
    sell sweep by us buying YES). Caught gift = our shares x how far past ref we filled."""
    by_ex: dict[str, list[tuple[datetime, Side, float, float]]] = {}
    for f in fills:
        ts = _dt(f.get("executed_at"))
        p, q = _num(f.get("price")), _num(f.get("quantity"))
        if ts is None or p is None or q is None or q <= 0:
            continue
        side = canonical_side(f.get("side"), f.get("intent_side"), f.get("intent_action"))
        by_ex.setdefault(str(f.get("exchange_id")), []).append((ts, side, p, q))
    used: set[tuple[str, int]] = set()  # a fill counts for one sweep only
    for s in sweeps:
        want = Side.NO if s.direction == "buy" else Side.YES
        for i, (ts, side, p, q) in enumerate(by_ex.get(s.exchange_id, ())):
            if side is not want or (s.exchange_id, i) in used:
                continue
            if abs((ts - s.ts).total_seconds()) > slack_s:
                continue
            used.add((s.exchange_id, i))
            s.caught_shares += q
            s.caught_gift += q * max(0.0, p - s.ref if s.direction == "buy" else s.ref - p)


def gift_windows(sweeps: Sequence[SweepRow], now: datetime,
                 windows: Sequence[tuple[str, float]] = (("last 24 h", 86_400.0),
                                                         ("last 7 days", 604_800.0)),
                 ) -> list[GiftWindow]:
    out: list[GiftWindow] = []
    for label, secs in windows:
        w = GiftWindow(label)
        for s in sweeps:
            if 0 <= (now - s.ts).total_seconds() <= secs:
                w.sweeps += 1
                w.gift += s.gift
                if s.caught_shares > 0:
                    w.caught += 1
                    w.gift_caught += min(s.caught_gift, s.gift)
        out.append(w)
    return out


def rung_sides(manual: Mapping[str, Any] | None
               ) -> tuple[list[RungSide], int, int, float, datetime | None]:
    """(per catch side, rungs resting, rungs configured, $ resting, earliest expiry) from
    ``sweep_buckets.manual`` in /status."""
    sides = {s: RungSide(s) for s in ("no", "yes")}
    markets: dict[str, set[str]] = {"no": set(), "yes": set()}
    resting = configured = 0
    cost = 0.0
    expiry: datetime | None = None
    for b in (manual or {}).get("buckets") or []:
        if not isinstance(b, Mapping):
            continue
        configured += 1
        side = "yes" if str(b.get("side") or "no").lower() == "yes" else "no"
        exp = _dt(b.get("expires_at"))
        if exp is not None and (expiry is None or exp < expiry):
            expiry = exp
        if (_num(b.get("resting_qty")) or 0.0) <= 0:
            continue
        c = _num(b.get("resting_cost")) or 0.0
        rs = sides[side]
        rs.rungs += 1
        rs.resting_cost += c
        markets[side].add(str(b.get("exchange_id")))
        resting += 1
        cost += c
    for s, rs in sides.items():
        rs.markets = len(markets[s])
    return list(sides.values()), resting, configured, cost, expiry


_LADDER_TS = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\s+(.*)$")


def parse_ladder_log(lines: Iterable[str]) -> LadderStatus:
    """``2026-10-20T16:34:33Z cash=174201 sides=30 kept=0 ...`` lines (oldest first).
    A pass is good when its message starts with ``cash=`` (``skip:``/``error:`` are not)."""
    st = LadderStatus(source="log")
    for line in lines:
        m = _LADDER_TS.match(line.strip())
        if not m:
            continue
        ts = _parse_ts(m.group(1))
        msg = m.group(2).strip()
        st.last_line, st.last_line_ts = msg, ts
        if msg.startswith("cash="):
            st.last_ok = ts
    return st


def build_gift_capture(*, status: Mapping[str, Any] | None,
                       sweeps: Sequence[SweepRow] | None, fills: Sequence[Mapping[str, Any]],
                       now: datetime, ladder: LadderStatus | None = None,
                       tape_error: str = "") -> GiftCapture:
    g = GiftCapture(app_reachable=status is not None, tape_error=tape_error,
                    ladder=ladder or LadderStatus())
    sb = status.get("sweep_buckets") if status else None
    if isinstance(sb, Mapping):
        g.bucket_bot = True
        manual = sb.get("manual") if isinstance(sb.get("manual"), Mapping) else None
        g.sides, g.rungs, g.rungs_set, g.resting_cost, g.earliest_expiry = rung_sides(manual)
        m = sb.get("model")
        model: Mapping[str, Any] = m if isinstance(m, Mapping) else {}
        live = _num(model.get("live_sweeps"))
        g.app_sweeps = int(live) if live is not None else None
        fills_n = _num(sb.get("fills"))
        g.app_fills = int(fills_n) if fills_n is not None else None
        g.app_gift = _num(sb.get("gift_at_fill"))
        g.app_since = _dt(model.get("ready_at"))
    else:
        g.sides = [RungSide("no"), RungSide("yes")]
    if sweeps is not None:
        rows = list(sweeps)
        match_catches(rows, fills)
        g.windows = gift_windows(rows, now)
        g.recent = rows[:GIFT_RECENT_ROWS]
    return g


# --------------------------------------------------------------------------------------
# Local files
# --------------------------------------------------------------------------------------


@dataclass
class LogFacts:
    """Numbers the trading app logs to its console log but not (yet) to Postgres."""

    account_value: float | None = None
    account_value_ts: datetime | None = None
    cash: float | None = None
    cash_ts: datetime | None = None
    clock_drift_ms: float | None = None
    clock_drift_ts: datetime | None = None
    log_file: str | None = None


_CASH_RE = re.compile(r"Cash: ([\d,.\-]+)")


def _parse_ts(v: Any) -> datetime | None:
    if not isinstance(v, str):
        return None
    try:
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int | float):
        return float(v)
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return None


def parse_log_lines(lines: Iterable[str]) -> LogFacts:
    """Scan JSON log lines (oldest first); the newest value of each fact wins."""
    facts = LogFacts()
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        ev = rec.get("event")
        ts = _parse_ts(rec.get("timestamp"))
        if ev == "app.pnl_cross_check":
            v = _num(rec.get("account_value"))
            if v is not None:
                facts.account_value, facts.account_value_ts = v, ts
        elif ev == "clock.drift":
            v = _num(rec.get("drift_ms"))
            if v is not None:
                facts.clock_drift_ms, facts.clock_drift_ts = v, ts
        elif ev == "alert":
            text = str(rec.get("text") or "")
            if text.startswith("Heartbeat"):
                m = _CASH_RE.search(text)
                v = _num(m.group(1)) if m else None
                if v is not None:
                    facts.cash, facts.cash_ts = v, ts
    return facts


class LocalFiles:
    """Read-only access to the files the trading app writes."""

    def __init__(self, root: Path = PROJECT_ROOT, *,
                 kill_state_file: str = "data/kill_switch.json",
                 mapping_csv: str = "data/mappings/race_map.csv",
                 tail_bytes: int = 2_000_000) -> None:
        self.root = root
        self.kill_path = (Path(kill_state_file) if Path(kill_state_file).is_absolute()
                          else root / kill_state_file)
        self.ledger_path = self.kill_path.with_name("risk_ledger.json")
        self.mapping_path = root / mapping_csv
        self.tail_bytes = tail_bytes
        self._titles: dict[str, str] = {}
        self._titles_sig: tuple[int, int] | None = None

    def kill_state(self) -> KillFile | None:
        try:
            return KillFile.model_validate_json(self.kill_path.read_text("utf-8"))
        except FileNotFoundError:
            return KillFile()
        except (OSError, ValueError):
            return None  # unreadable: the trading app itself treats this as KILLED

    def ledger(self) -> LedgerFile | None:
        try:
            return LedgerFile.model_validate_json(self.ledger_path.read_text("utf-8"))
        except (OSError, ValueError):
            return None

    def newest_live_log(self) -> Path | None:
        logs = sorted((self.root / "logs").glob("live-*.log"),
                      key=lambda p: p.stat().st_mtime, reverse=True)
        return logs[0] if logs else None

    def log_facts(self) -> LogFacts:
        path = self.newest_live_log()
        if path is None:
            return LogFacts()
        try:
            with open(path, "rb") as f:
                size = f.seek(0, 2)
                f.seek(max(0, size - self.tail_bytes))
                data = f.read().decode("utf-8", errors="replace")
        except OSError:
            return LogFacts()
        facts = parse_log_lines(data.splitlines())
        facts.log_file = path.name
        return facts

    def titles(self) -> dict[str, str]:
        """exchange_id -> market title from race_map.csv (reloaded when it changes)."""
        try:
            st = self.mapping_path.stat()
        except OSError:
            return self._titles
        sig = (st.st_mtime_ns, st.st_size)
        if sig != self._titles_sig:
            import csv

            titles: dict[str, str] = {}
            try:
                with open(self.mapping_path, newline="", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        ex, title = row.get("sig_exchange_id"), row.get("title")
                        if ex and title:
                            titles[ex.strip()] = title.strip()
            except (OSError, csv.Error):
                return self._titles
            self._titles, self._titles_sig = titles, sig
        return self._titles

    def ladder_status(self, tail_bytes: int = 16_384) -> LadderStatus | None:
        """Last lines of ``logs/ladder_sync.log`` (None = not readable here, e.g. the
        dashboard container does not mount ``logs/``)."""
        path = self.root / "logs" / "ladder_sync.log"
        try:
            with open(path, "rb") as f:
                size = f.seek(0, 2)
                f.seek(max(0, size - tail_bytes))
                data = f.read().decode("utf-8", errors="replace")
        except OSError:
            return None
        return parse_ladder_log(data.splitlines())

    def report(self, name: str) -> str | None:
        """Text of ``reports/<name>`` (name must be a plain file name)."""
        if "/" in name or "\\" in name or name.startswith("."):
            return None
        try:
            return (self.root / "reports" / name).read_text("utf-8")
        except OSError:
            return None


# --------------------------------------------------------------------------------------
# Snapshot model
# --------------------------------------------------------------------------------------


@dataclass
class StrategyMode:
    family: str
    mode: str  # "LIVE" | "PAPER" | "OFF" | "UNKNOWN"


@dataclass
class Header:
    now: datetime
    open_at: datetime
    app_reachable: bool
    mode_label: str | None
    strategies: list[StrategyMode]
    killed: bool | None  # None = unknown
    kill_reason: str
    paused: bool
    pause_reason: str
    state_source: str  # "trading app" | "state file" | "unknown"
    last_activity: datetime | None
    realtime_connected: bool | None
    task_crashes: dict[str, str]
    # Since when (halt banner). From /status, else the kill-switch state file.
    killed_at: datetime | None = None
    paused_at: datetime | None = None
    kill_actor: str = ""
    # Telegram delivery health (``alerts`` in /status); None = app down / not reported.
    alerts: dict[str, Any] | None = None
    # Exchanges reconciliation quarantined instead of killing (``quarantine`` in /status).
    quarantine: list[dict[str, Any]] = field(default_factory=list)

    @property
    def halted_since(self) -> datetime | None:
        times = [t for t in ((self.killed_at if self.killed else None),
                             (self.paused_at if self.paused else None)) if t is not None]
        return min(times) if times else None


@dataclass
class Money:
    cash: float | None = None
    cash_source: str = ""
    portfolio_value: float | None = None
    value_source: str = ""
    value_as_of: datetime | None = None
    pnl_total: float | None = None
    pnl_today: float | None = None
    rank: int | None = None
    rank_total: int | None = None
    rank_as_of: datetime | None = None
    estimated: bool = False
    # SIG marks positions at a slow (~5 h) average price; the score is cash after
    # settlement. These value the same positions at OUR fair value instead.
    unrealized_sig: float | None = None  # sum over positions, SIG's price
    unrealized_fv: float | None = None  # sum over positions, our fair value
    pnl_total_fv: float | None = None  # P&L since start if shares are worth our FV
    expected_settlement: float | None = None  # portfolio value at our FV
    fv_positions: int = 0  # positions valued at our FV
    fv_missing: int = 0  # positions without a fresh FV (valued at SIG's price)


@dataclass
class PnlPoint:
    """One point of the P&L history (from the account snapshot job's events)."""

    ts: datetime
    pnl_sig: float | None  # SIG's P&L since start (their marks)
    pnl_fv: float | None  # P&L since start at our fair value


@dataclass
class PositionRow:
    exchange_id: str
    market_id: str
    title: str
    side: str  # "YES" / "NO"
    shares: float
    avg_cost: float
    price: float | None  # side-relative current SIG price
    price_as_of: datetime | None
    value: float | None
    unrealized: float | None
    strategy: str
    # Our fair value for OUR side (side-relative, 0..1) and the P&L if each share is
    # worth that. None = no fresh fair value (stale > FV_MAX_AGE_S or none at all).
    fair_value: float | None = None
    fv_as_of: datetime | None = None
    fv_stale: bool = False
    value_at_fv: float | None = None
    pnl_at_fv: float | None = None


@dataclass
class StrategyRow:
    family: str
    mode: str
    intents: int = 0
    approved: int = 0
    rejected: int = 0
    orders_sent: int = 0
    orders_filled: int = 0
    sig_refused: int = 0
    cost: float = 0.0
    realized: float = 0.0
    unrealized: float = 0.0
    avg_edge: float | None = None
    rejections: list[tuple[str, str, int]] = field(default_factory=list)  # code,text,n


@dataclass
class OrderRow:
    created_at: datetime | None
    strategy: str
    title: str
    exchange_id: str
    side: str
    action: str
    price: float | None
    quantity: float | None
    remaining: float | None
    filled: float
    status: str
    status_text: str


@dataclass
class FillRow:
    executed_at: datetime
    strategy: str
    title: str
    exchange_id: str
    side: str
    action: str
    price: float  # side-relative price paid
    quantity: float
    cost: float


@dataclass
class SniperSection:
    candidates: int = 0
    chosen: int = 0
    runs: int = 0
    orders: int = 0
    fills: int = 0
    shares: float = 0.0
    cost: float = 0.0
    last_ts: datetime | None = None
    top_chosen: list[dict[str, Any]] = field(default_factory=list)
    report_md: str | None = None


@dataclass
class ProbeRow:
    probe_id: str
    question: str
    status: str  # "done" | "failed" | "skipped" | "not run yet"
    answer: str
    ts: datetime | None


@dataclass
class Health:
    calls_15m: int = 0
    errors_15m: int = 0
    n429_15m: int = 0
    by_service: list[dict[str, Any]] = field(default_factory=list)
    top_errors: list[dict[str, Any]] = field(default_factory=list)
    resyncs_15m: int = 0
    resyncs_1h: int = 0
    clock_drift_ms: float | None = None
    clock_drift_ts: datetime | None = None
    last_recon: dict[str, Any] | None = None
    recon_failures_1h: int = 0
    recent_alerts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Snapshot:
    taken_at: datetime
    header: Header
    money: Money
    positions: list[PositionRow]
    strategies: list[StrategyRow]
    open_orders: list[OrderRow]
    fills: list[FillRow]
    sniper: SniperSection
    probes: list[ProbeRow]
    probe_report_md: str | None
    health: Health
    errors: dict[str, str]
    db_ok: bool
    pnl_history: list[PnlPoint] = field(default_factory=list)
    # Order rows that still say "open" in the database but are not live (left over from
    # an earlier run of the trading app; the startup cancel-all cancelled them).
    orders_hidden: int = 0
    # Compact thinness summary from the trading app's /status (ops/thinness.py); None
    # when the app is down or the tracker has not run yet.
    thinness: dict[str, Any] | None = None
    # Manual deep buckets (``sweep_buckets.manual`` from /status); None = not available.
    manual_buckets: dict[str, Any] | None = None
    # Full thinness rows (GET /thinness) for the markets that have manual buckets, keyed
    # by exchange id; None = the thinness table is not available right now.
    bucket_thin: dict[str, dict[str, Any]] | None = None
    bucket_titles: dict[str, str] = field(default_factory=dict)
    thin_sell_basis: str = "proceeds"
    # Priority book refresh (``realtime.priority_books`` from /status); None = no data.
    priority_books: dict[str, Any] | None = None
    # Time of the SIG positions snapshot the positions list comes from; None = no SIG
    # snapshot yet (positions rebuilt from our fills).
    positions_as_of: datetime | None = None
    # Are our rungs catching the sweeps? (rungs now, ladder_sync, sweeps seen vs caught)
    gift: GiftCapture | None = None
    # Background queries whose first load has not finished yet (their sections are empty).
    loading: list[str] = field(default_factory=list)

    @property
    def open_order_count(self) -> int:
        return len(self.open_orders)


# --------------------------------------------------------------------------------------
# SQL (all SELECT)
# --------------------------------------------------------------------------------------

FAMILY_SQL = "trim(split_part(lower({col}), ':', 1))"

# Speed (10-20: /api/snapshot took 12-21 s on the 4 GB, I/O-starved server). Every query
# the page waits for is bounded by time or by an index (LATERAL ... LIMIT 1 per exchange,
# one index probe per event kind). The lifetime counters and the trade-tape sweep scan are
# in SLOW_QUERIES: refreshed in the background and served from cache, so a cold 5-19 s
# query never blocks the page (see DashboardData._slow_rows).

# Sweep detection from SIG's trade tape (one aggressive order = all prints with the same
# exchange + timestamp). A sweep: >= SWEEP_MIN_LEVELS price levels, >= SWEEP_MIN_SHARES
# shares, and its far price >= SWEEP_MIN_MOVE past the price just before it (our rungs sit
# >= 6 pts through fair, so a smaller move can never reach them).
SWEEP_MIN_MOVE = 0.05
SWEEP_MIN_SHARES = 500
SWEEP_MIN_LEVELS = 2
SWEEP_DAYS = 7

SQL: dict[str, str] = {
    "last_activity": """
        SELECT greatest(
            (SELECT max(ts) FROM api_calls WHERE ts > now() - interval '1 day'),
            (SELECT max(ts) FROM events WHERE ts > now() - interval '1 day'),
            (SELECT max(ts) FROM fair_values WHERE ts > now() - interval '1 day')) AS ts""",
    "intent_counts": f"""
        SELECT {FAMILY_SQL.format(col='i.strategy')} AS family, count(*) AS intents,
               count(*) FILTER (WHERE d.approved) AS approved,
               count(*) FILTER (WHERE d.approved IS FALSE) AS rejected,
               max(d.mode) AS mode
        FROM order_intents i
        LEFT JOIN LATERAL (SELECT approved, mode FROM risk_decisions r
                           WHERE r.intent_id = i.intent_id
                           ORDER BY decided_at DESC LIMIT 1) d ON TRUE
        GROUP BY 1""",
    "rejections": f"""
        SELECT {FAMILY_SQL.format(col='i.strategy')} AS family, x.reason, count(*) AS n
        FROM risk_decisions d
        JOIN order_intents i ON i.intent_id = d.intent_id
        CROSS JOIN LATERAL unnest(d.reasons) AS x(reason)
        WHERE NOT d.approved
        GROUP BY 1, 2 ORDER BY 3 DESC""",
    "orders": """
        SELECT o.idempotency_key, o.exchange_id, o.status, o.order_id, o.side, o.action,
               o.price, o.quantity, o.remaining_quantity, o.quantity_traded, o.total_cost,
               o.error_code, o.created_at, o.sent_at, o.updated_at,
               i.strategy, i.market_id, i.fair_value, i.side AS intent_side,
               i.action AS intent_action, i.price AS intent_price
        FROM orders o LEFT JOIN order_intents i ON i.intent_id = o.intent_id
        ORDER BY o.created_at DESC LIMIT 5000""",
    # The open orders the page lists: fresh every refresh, via the (status, ...) index.
    "open_orders": """
        SELECT o.idempotency_key, o.exchange_id, o.status, o.order_id, o.side, o.action,
               o.price, o.quantity, o.remaining_quantity, o.quantity_traded, o.total_cost,
               o.error_code, o.created_at, o.sent_at, o.updated_at,
               i.strategy, i.market_id, i.fair_value, i.side AS intent_side,
               i.action AS intent_action, i.price AS intent_price
        FROM orders o LEFT JOIN order_intents i ON i.intent_id = o.intent_id
        WHERE o.status = ANY(ARRAY['pending', 'sent', 'resting', 'unknown'])
        ORDER BY o.created_at DESC LIMIT 2000""",
    "fills": """
        SELECT f.dedupe_key, f.order_id, f.exchange_id, f.market_id, f.side, f.price,
               f.quantity, f.executed_at, i.strategy, i.side AS intent_side,
               i.action AS intent_action
        FROM fills f
        LEFT JOIN orders o ON o.order_id = f.order_id
        LEFT JOIN order_intents i ON i.intent_id = o.intent_id
        ORDER BY f.executed_at ASC LIMIT 20000""",
    "book_prices": """
        SELECT x.exchange_id, b.mid, b.best_bid, b.best_ask, b.ts
        FROM unnest($1::text[]) AS x(exchange_id)
        CROSS JOIN LATERAL (
            SELECT mid, best_bid, best_ask, ts FROM book_snapshots bs
            WHERE bs.exchange_id = x.exchange_id AND bs.ts > now() - interval '1 day'
            ORDER BY bs.ts DESC LIMIT 1) b""",
    "trade_prices": """
        SELECT x.exchange_id, t.price, t.ts
        FROM unnest($1::text[]) AS x(exchange_id)
        CROSS JOIN LATERAL (
            SELECT price, ts FROM trades tr
            WHERE tr.exchange_id = x.exchange_id AND tr.ts > now() - interval '30 days'
            ORDER BY tr.ts DESC LIMIT 1) t""",
    "fair_values": """
        SELECT x.exchange_id, f.p, f.confidence, f.ts
        FROM unnest($1::text[]) AS x(exchange_id)
        CROSS JOIN LATERAL (
            SELECT p, confidence, ts FROM fair_values fv
            WHERE fv.exchange_id = x.exchange_id AND fv.ts > now() - interval '2 days'
            ORDER BY fv.ts DESC LIMIT 1) f""",
    "pnl_history": """
        SELECT DISTINCT ON (b) date_bin('5 minutes', ts, TIMESTAMPTZ '2026-10-01') AS b,
               ts, payload
        FROM events WHERE kind = 'account' AND ts > now() - interval '24 hours'
        ORDER BY b, ts DESC""",
    "last_startup": """
        SELECT max(ts) AS ts FROM reconciliation_runs WHERE trigger = 'startup'""",
    # Only the latest SIG batch matters (_positions keeps rows within 5 s of the newest),
    # so read the last 10 minutes before the newest snapshot instead of every row ever.
    "position_snapshots": """
        SELECT DISTINCT ON (p.exchange_id) p.ts, p.source, p.exchange_id, p.market_id,
               p.quantity, p.avg_cost, p.cost_basis, p.current_price, p.unrealized_pnl
        FROM positions_snapshots p
        WHERE p.ts > now() - interval '3 days'
          AND p.ts >= (SELECT max(ts) FROM positions_snapshots
                       WHERE ts > now() - interval '3 days') - interval '10 minutes'
        ORDER BY p.exchange_id, p.ts DESC""",
    "latest_events": """
        SELECT k.kind, e.ts, e.payload
        FROM unnest($1::text[]) AS k(kind)
        CROSS JOIN LATERAL (
            SELECT ts, payload FROM events ev WHERE ev.kind = k.kind
            ORDER BY ev.ts DESC LIMIT 1) e""",
    "recent_alerts": """
        SELECT ts, kind, payload FROM (
            (SELECT ts, kind, payload FROM events WHERE kind = 'alert'
             ORDER BY ts DESC LIMIT 10)
            UNION ALL
            (SELECT ts, kind, payload FROM events WHERE kind = 'kill'
             ORDER BY ts DESC LIMIT 10)
            UNION ALL
            (SELECT ts, kind, payload FROM events WHERE kind = 'pause'
             ORDER BY ts DESC LIMIT 10)) a
        ORDER BY ts DESC LIMIT 10""",
    # Was a count over all 5.4M resync events ever (7-8 s); now the last hour only.
    "resyncs": """
        SELECT count(*) FILTER (WHERE ts > now() - interval '15 minutes') AS recent,
               count(*) AS last_hour
        FROM events WHERE kind = 'resync' AND ts > now() - interval '1 hour'
          AND coalesce(payload->>'reason', '') <> 'book_expiry'""",
    "api_health": """
        SELECT service, count(*) AS calls,
               count(*) FILTER (WHERE status IS NULL OR status >= 400) AS errors,
               count(*) FILTER (WHERE status = 429) AS n429, max(ts) AS last_ts
        FROM api_calls WHERE ts > now() - interval '15 minutes' AND service <> 'internal'
        GROUP BY service ORDER BY service""",
    "api_top_errors": """
        SELECT service, status, coalesce(error_code, '') AS error_code, count(*) AS n,
               max(ts) AS last_ts
        FROM api_calls
        WHERE ts > now() - interval '15 minutes' AND service <> 'internal'
          AND (status IS NULL OR status >= 400)
        GROUP BY 1, 2, 3 ORDER BY n DESC LIMIT 5""",
    "recon": """
        SELECT ts, trigger, ok, positions_checked, orders_checked, max_drift_frac, detail,
               (SELECT count(*) FROM reconciliation_runs
                WHERE NOT ok AND ts > now() - interval '1 hour') AS failures_1h
        FROM reconciliation_runs ORDER BY ts DESC LIMIT 1""",
    "sniper_counts": """
        SELECT count(*) AS candidates, count(*) FILTER (WHERE selected) AS chosen,
               count(DISTINCT run_id) AS runs, max(ts) AS last_ts
        FROM sniper_candidates""",
    "sniper_top": """
        SELECT ts, run_id, exchange_id, side, price, fair_value, edge, size, confidence
        FROM sniper_candidates WHERE selected ORDER BY ts DESC, edge DESC NULLS LAST
        LIMIT 15""",
    "probe_results": """
        SELECT DISTINCT ON (probe_id) probe_id, ts, ok, summary, detail
        FROM probe_results ORDER BY probe_id, ts DESC""",
    # Sweeps on SIG's tape over the last SWEEP_DAYS (~0.35 s warm on 10-20: 200k prints).
    # ref = the price just before (the previous order's top for a buy sweep, its bottom
    # for a sell sweep); gift = shares x how far each print went past ref.
    "gift_sweeps": f"""
        SELECT * FROM (WITH g AS (
            SELECT exchange_id, ts, min(price) AS lo, max(price) AS hi,
                   sum(quantity) AS shares, count(DISTINCT price) AS levels
            FROM trades WHERE ts > now() - interval '{SWEEP_DAYS} days 6 hours'
            GROUP BY exchange_id, ts
        ), r AS (
            SELECT g.*, lag(lo) OVER w AS prev_lo, lag(hi) OVER w AS prev_hi
            FROM g WINDOW w AS (PARTITION BY exchange_id ORDER BY ts)
        ), s AS (
            SELECT exchange_id, ts, shares, levels,
                   CASE WHEN hi - prev_hi >= prev_lo - lo THEN 'buy' ELSE 'sell' END
                       AS direction,
                   CASE WHEN hi - prev_hi >= prev_lo - lo THEN prev_hi ELSE prev_lo END
                       AS ref,
                   CASE WHEN hi - prev_hi >= prev_lo - lo THEN hi ELSE lo END AS far_px
            FROM r
            WHERE ts > now() - interval '{SWEEP_DAYS} days'
              AND levels >= {SWEEP_MIN_LEVELS} AND shares >= {SWEEP_MIN_SHARES}
              AND greatest(hi - prev_hi, prev_lo - lo) >= {SWEEP_MIN_MOVE}
        )
        SELECT s.exchange_id, s.ts, s.direction, s.ref, s.far_px, s.shares, s.levels,
               sum(t.quantity * CASE WHEN s.direction = 'buy' THEN t.price
                                     ELSE 1 - t.price END) AS dollars,
               sum(t.quantity * greatest(CASE WHEN s.direction = 'buy' THEN t.price - s.ref
                                              ELSE s.ref - t.price END, 0)) AS gift
        FROM s JOIN trades t ON t.exchange_id = s.exchange_id AND t.ts = s.ts
        WHERE t.ts > now() - interval '{SWEEP_DAYS} days 6 hours'
        GROUP BY s.exchange_id, s.ts, s.direction, s.ref, s.far_px, s.shares, s.levels
        ) sw ORDER BY ts DESC LIMIT 1000""",
}

# Background tier: query name -> seconds its cached rows stay fresh. Lifetime counters,
# history and the tape scan change slowly; the page never waits for them after the first
# load (stale rows are shown while a refresh runs).
SLOW_QUERIES: dict[str, float] = {
    "intent_counts": 300.0,
    "rejections": 300.0,
    "orders": 60.0,
    "pnl_history": 60.0,
    "recent_alerts": 30.0,
    "sniper_counts": 3600.0,
    "sniper_top": 3600.0,
    "probe_results": 600.0,
    "gift_sweeps": 300.0,
}
SLOW_RETRY_S = 30.0  # a failed background query is retried after this

# --------------------------------------------------------------------------------------
# Pure helpers (unit-tested directly)
# --------------------------------------------------------------------------------------


def parse_mode_label(label: str | None) -> set[str] | None:
    """``"live:probe,sniper"`` -> {"probe", "sniper"}; ``"paper"`` -> set(); None -> None."""
    if label is None:
        return None
    label = label.strip().lower()
    if label.startswith("live:"):
        return {s.strip() for s in label[5:].split(",") if s.strip()}
    return set()


def strategy_modes(families: Iterable[str], label: str | None,
                   kill: KillFile | None) -> list[StrategyMode]:
    live = parse_mode_label(label)
    disabled = set(kill.disabled_strategies) if kill is not None else set()
    out: list[StrategyMode] = []
    for fam in families:
        if fam in disabled:
            mode = "OFF"
        elif live is None:
            mode = "UNKNOWN"
        else:
            mode = "LIVE" if fam in live else "PAPER"
        out.append(StrategyMode(fam, mode))
    return out


def _side(v: Any) -> Side | None:
    try:
        return Side(str(v).lower())
    except ValueError:
        return None


def canonical_side(fill_side: Any, intent_side: Any, intent_action: Any) -> Side:
    """Which side's shares a fill bought (the exposure book's convention: every fill is
    a canonical BUY of the order's side; ``sell X`` == ``buy opposite``)."""
    s = _side(intent_side)
    if s is not None:
        return s.opposite if str(intent_action).lower() == "sell" else s
    return _side(fill_side) or Side.YES


@dataclass
class _Pos:
    exchange_id: str
    market_id: str
    qty: float = 0.0  # +YES / -NO
    cost: float = 0.0  # side-relative cost basis of |qty|
    opener: str = ""


@dataclass
class FillBook:
    positions: dict[str, _Pos]
    realized_by_family: dict[str, float]
    cost_by_family: dict[str, float]
    shares_by_family: dict[str, float]
    fills_by_family: dict[str, int]
    total_cost: float
    netted_pairs: float


def build_fill_book(fills: Sequence[Mapping[str, Any]]) -> FillBook:
    """Replay our fills (oldest first) into positions + realized P&L per strategy."""
    positions: dict[str, _Pos] = {}
    realized: dict[str, float] = {}
    cost_by: dict[str, float] = {}
    shares_by: dict[str, float] = {}
    n_by: dict[str, int] = {}
    total_cost = netted_total = 0.0
    for f in fills:
        ex = str(f["exchange_id"])
        fam = strategy_family(str(f.get("strategy") or "")) or "unknown"
        side = canonical_side(f.get("side"), f.get("intent_side"), f.get("intent_action"))
        yes_p = float(f["price"])
        price = yes_p if side is Side.YES else 1.0 - yes_p
        q = float(f["quantity"])
        st = positions.setdefault(ex, _Pos(ex, str(f.get("market_id") or "")))
        was_flat = abs(st.qty) < EPS
        st.qty, st.cost, r, netted = apply_buy(st.qty, st.cost, side, q, price)
        if was_flat or (netted > EPS and q - netted > EPS):
            st.opener = fam  # a flip opens a new position
        if abs(st.qty) < EPS:
            st.opener = ""
        realized[fam] = realized.get(fam, 0.0) + r
        cost_by[fam] = cost_by.get(fam, 0.0) + q * price
        shares_by[fam] = shares_by.get(fam, 0.0) + q
        n_by[fam] = n_by.get(fam, 0) + 1
        total_cost += q * price
        netted_total += netted
    return FillBook(positions, realized, cost_by, shares_by, n_by, total_cost, netted_total)


def side_price(yes_price: float | None, side: str) -> float | None:
    if yes_price is None:
        return None
    return yes_price if side == "YES" else 1.0 - yes_price


def intent_edge(fair_yes: Any, side: Any, action: Any, price: Any) -> float | None:
    """Side-relative edge at entry: fair value of what we buy minus what we pay."""
    fv, p = _num(fair_yes), _num(price)
    s = _side(side)
    if fv is None or p is None or s is None:
        return None
    if str(action).lower() == "sell":
        s, p = s.opposite, 1.0 - p
    fair_side = fv if s is Side.YES else 1.0 - fv
    return fair_side - p


def _dt(v: Any) -> datetime | None:
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=UTC)
    return _parse_ts(v)


def _payload(v: Any) -> dict[str, Any]:
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        try:
            out = json.loads(v)
        except ValueError:
            return {}
        return out if isinstance(out, dict) else {}
    return {}


def apply_fair_values(positions: Sequence[PositionRow],
                      fvs: Mapping[str, tuple[float, datetime | None]],
                      now: datetime) -> None:
    """Fill each position's fair value (our side) and P&L at that fair value.
    ``fvs``: exchange_id -> (YES fair value, as-of). Older than ``FV_MAX_AGE_S`` is shown
    as stale and not used."""
    for p in positions:
        got = fvs.get(p.exchange_id)
        if got is None:
            continue
        yes_fv, ts = got
        p.fv_as_of = ts
        p.fair_value = side_price(yes_fv, p.side)
        p.fv_stale = ts is None or (now - ts).total_seconds() > FV_MAX_AGE_S
        if not p.fv_stale and p.fair_value is not None:
            p.value_at_fv = p.shares * p.fair_value
            p.pnl_at_fv = p.value_at_fv - p.shares * p.avg_cost


def fv_money(m: Money, positions: Sequence[PositionRow]) -> None:
    """Money at OUR fair value. Consistent with SIG's portfolio value by construction:
    expected settlement = SIG portfolio value + sum(shares x (our FV - SIG price)) =
    cash + sum(shares x our FV). A position without a fresh FV keeps SIG's price."""
    m.unrealized_sig = sum(p.unrealized for p in positions if p.unrealized is not None)
    unreal_fv = 0.0
    gap = 0.0  # value at our FV minus value at SIG's price
    m.fv_positions = m.fv_missing = 0
    for p in positions:
        if p.value_at_fv is not None and p.pnl_at_fv is not None:
            m.fv_positions += 1
            unreal_fv += p.pnl_at_fv
            if p.value is not None:
                gap += p.value_at_fv - p.value
        else:
            m.fv_missing += 1
            if p.unrealized is not None:
                unreal_fv += p.unrealized
    m.unrealized_fv = unreal_fv
    if m.portfolio_value is not None:
        m.expected_settlement = m.portfolio_value + gap
        m.pnl_total_fv = m.expected_settlement - STARTING_BALANCE
    if not positions:
        m.pnl_total_fv = m.pnl_total  # nothing held: both measures agree


def live_open_orders(orders: Sequence[OrderRow],
                     last_startup: datetime | None) -> tuple[list[OrderRow], int]:
    """Only orders that can really be live: rows created before the trading app's last
    start were cancelled by its startup cancel-all, whatever the row still says.
    Returns (live orders, number hidden)."""
    if last_startup is None:
        return list(orders), 0
    live = [o for o in orders if o.created_at is None or o.created_at >= last_startup]
    return live, len(orders) - len(live)


def pnl_history(rows: Sequence[Mapping[str, Any]]) -> list[PnlPoint]:
    out: list[PnlPoint] = []
    for r in rows:
        ts = _dt(r.get("ts"))
        if ts is None:
            continue
        p = _payload(r.get("payload"))
        sig = _num(p.get("pnl_total"))
        if sig is None:
            val = _num(p.get("portfolio_value"))
            sig = None if val is None else val - STARTING_BALANCE
        out.append(PnlPoint(ts, sig, _num(p.get("pnl_total_fv"))))
    out.sort(key=lambda x: x.ts)
    return out


# --------------------------------------------------------------------------------------
# The aggregator
# --------------------------------------------------------------------------------------


class DashboardData:
    """Builds a ``Snapshot``. Cached for ``cache_s`` so several browser tabs plus the
    Telegram bot never multiply database load."""

    def __init__(self, source: DataSource, *, status: StatusFn | None = None,
                 thinness: StatusFn | None = None, thinness_cache_s: float = 5.0,
                 files: LocalFiles | None = None,
                 now: Callable[[], datetime] = lambda: datetime.now(UTC),
                 open_at: datetime = OPEN_AT, cache_s: float = 3.0,
                 slow_ttl_s: Mapping[str, float] | None = None,
                 slow_first_wait_s: float = 4.0) -> None:
        self.source = source
        # Background tier (see SLOW_QUERIES): name -> (monotonic time loaded, rows).
        self.slow_ttl_s = {**SLOW_QUERIES, **(slow_ttl_s or {})}
        self.slow_first_wait_s = slow_first_wait_s
        self._slow: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self._slow_errors: dict[str, str] = {}
        self._slow_task: asyncio.Task[None] | None = None
        self.status = status
        base_url = getattr(status, "base_url", None)
        if thinness is None and isinstance(base_url, str):
            thinness = control_thinness_fn(base_url)
        self.thinness = thinness
        self.thinness_cache_s = thinness_cache_s
        self._thin_cached: tuple[float, dict[str, Any] | None] | None = None
        self.files = files or LocalFiles()
        self.now = now
        self.open_at = open_at
        self.cache_s = cache_s
        self._cached: tuple[float, Snapshot] | None = None
        self._lock = asyncio.Lock()

    async def snapshot(self) -> Snapshot:
        async with self._lock:
            if self._cached is not None and time.monotonic() - self._cached[0] < self.cache_s:
                return self._cached[1]
            snap = await self._build()
            self._cached = (time.monotonic(), snap)
            return snap

    async def _q(self, name: str, *args: Any) -> list[dict[str, Any]]:
        return await self.source.fetch(name, SQL[name], *args)

    def ladder_status(self) -> LadderStatus:
        # Only the log: ladder_sync reads cash from the control API now, so its calls to
        # /api/snapshot are rare fallbacks and say nothing about liveness (reviewer 10-20).
        st = self.files.ladder_status()
        return st if st is not None else LadderStatus()

    async def _refresh_slow(self, names: Sequence[str]) -> None:
        """Background: reload slow-tier queries one at a time (one pooled connection)."""
        for n in names:
            try:
                got = await self._q(n)
            except Exception as exc:
                # Keep the last good rows; retry in ~SLOW_RETRY_S, not on every refresh.
                self._slow_errors[n] = _err(exc)
                old = self._slow.get(n, (0.0, []))[1]
                ttl = self.slow_ttl_s.get(n, 0.0)
                self._slow[n] = (time.monotonic() - max(0.0, ttl - SLOW_RETRY_S), old)
                continue
            self._slow[n] = (time.monotonic(), got)
            self._slow_errors.pop(n, None)

    async def _slow_rows(self) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str],
                                        list[str]]:
        """Rows of every slow-tier query, from cache. Stale entries are refreshed in the
        background (the page shows the previous rows meanwhile); queries never loaded are
        waited for up to ``slow_first_wait_s`` (only right after the dashboard starts)."""
        mono = time.monotonic()
        due = [n for n, ttl in self.slow_ttl_s.items()
               if n not in self._slow or mono - self._slow[n][0] >= ttl]
        if due and (self._slow_task is None or self._slow_task.done()):
            # Never-loaded first, so the first page fills in as early as possible.
            due.sort(key=lambda n: n in self._slow)
            self._slow_task = asyncio.ensure_future(self._refresh_slow(due))
        missing = [n for n in self.slow_ttl_s if n not in self._slow]
        if missing and self._slow_task is not None and not self._slow_task.done():
            await asyncio.wait({self._slow_task}, timeout=self.slow_first_wait_s)
        rows: dict[str, list[dict[str, Any]]] = {}
        loading: list[str] = []
        for n in self.slow_ttl_s:
            got = self._slow.get(n)
            rows[n] = list(got[1]) if got is not None else []
            if got is None:
                loading.append(n)
        return rows, dict(self._slow_errors), loading

    async def aclose(self) -> None:
        t, self._slow_task = self._slow_task, None
        if t is not None and not t.done():
            t.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t

    async def _build(self) -> Snapshot:
        now = self.now()
        errors: dict[str, str] = {}
        rows: dict[str, list[dict[str, Any]]] = {}

        async def grab(name: str, *args: Any) -> None:
            try:
                rows[name] = await self._q(name, *args)
            except Exception as exc:
                errors[name] = _err(exc)
                rows[name] = []

        # Fast tier: each query is bounded by time or an index (see SQL).
        names = ["last_activity", "fills", "open_orders", "position_snapshots", "resyncs",
                 "api_health", "api_top_errors", "recon", "last_startup"]
        status_task = asyncio.ensure_future(self._status())
        thin_task = asyncio.ensure_future(self._thinness_table())
        slow_task = asyncio.ensure_future(self._slow_rows())
        # Sequential: the pool is small and these are cheap; avoids hogging connections.
        for n in names:
            await grab(n)
        await grab("latest_events", ["leaderboard_meta", "heartbeat", "account",
                                     "pnl_cross_check"])
        slow_rows, slow_errors, loading = await slow_task
        rows.update(slow_rows)
        for n, msg in slow_errors.items():
            errors.setdefault(n, msg)
        status = await status_task
        thin_table = await thin_task
        db_ok = not any("unreachable" in e or "lost" in e for e in errors.values())

        kill = self.files.kill_state()
        titles = self.files.titles()
        facts = self.files.log_facts()
        ledger = self.files.ledger()

        fills = rows["fills"]
        book = build_fill_book(fills)
        open_ex = [ex for ex, p in book.positions.items() if abs(p.qty) > EPS]
        snaps = {str(r["exchange_id"]): r for r in rows["position_snapshots"]}
        price_ex = sorted(set(open_ex) | {ex for ex, r in snaps.items()
                                          if abs(float(r.get("quantity") or 0)) > EPS})
        prices: dict[str, tuple[float, datetime | None]] = {}
        if price_ex:
            await grab("trade_prices", price_ex)
            for r in rows["trade_prices"]:
                if r.get("price") is not None:
                    prices[str(r["exchange_id"])] = (float(r["price"]), _dt(r.get("ts")))
            await grab("book_prices", price_ex)
            for r in rows["book_prices"]:  # book mid beats last trade
                if r.get("mid") is not None:
                    prices[str(r["exchange_id"])] = (float(r["mid"]), _dt(r.get("ts")))

        families = list(KNOWN_FAMILIES)
        for r in rows["intent_counts"]:
            fam = str(r.get("family") or "")
            if fam and fam not in families:
                families.append(fam)
        for fam in book.fills_by_family:
            if fam not in families and fam != "unknown":
                families.append(fam)

        header = self._header(now, status, kill, families, rows)
        account_ts = next((_dt(r.get("ts")) for r in rows["latest_events"]
                           if r.get("kind") == "account"), None)
        positions, positions_as_of = self._positions(book, snaps, prices, titles,
                                                     account_ts)
        fvs: dict[str, tuple[float, datetime | None]] = {}
        if positions:
            await grab("fair_values", sorted({p.exchange_id for p in positions}))
            for r in rows["fair_values"]:
                if r.get("p") is not None:
                    fvs[str(r["exchange_id"])] = (float(r["p"]), _dt(r.get("ts")))
        apply_fair_values(positions, fvs, now)
        strategies = self._strategies(families, header, rows, book, positions)
        open_orders, all_orders = self._orders(rows["orders"], titles)
        if "open_orders" not in errors:
            # Fresh every refresh (the 5,000-row history above is cached for a minute).
            open_orders, _ = self._orders(rows["open_orders"], titles)
        live_orders, hidden = live_open_orders(
            open_orders, _dt(rows["last_startup"][0].get("ts"))
            if rows["last_startup"] else None)
        money = self._money(rows, facts, ledger, book, positions, now)
        fv_money(money, positions)
        snap = Snapshot(
            taken_at=now,
            header=header,
            money=money,
            positions=positions,
            strategies=strategies,
            open_orders=live_orders,
            orders_hidden=hidden,
            pnl_history=pnl_history(rows["pnl_history"]),
            fills=self._fills(fills, titles),
            sniper=self._sniper(rows, all_orders, book),
            probes=self._probes(rows["probe_results"]),
            probe_report_md=self.files.report("probe-results-2026-10-01.md"),
            health=self._health(rows, facts),
            errors=errors,
            db_ok=db_ok,
            thinness=_thinness(status),
            positions_as_of=positions_as_of,
        )
        manual = _manual_buckets(status)
        snap.manual_buckets = manual
        snap.priority_books = _priority_books(status)
        snap.loading = loading
        tape_err = errors.get("gift_sweeps", "")
        sweeps = (None if "gift_sweeps" in loading or (tape_err and not rows["gift_sweeps"])
                  else sweep_rows(rows["gift_sweeps"], titles))
        snap.gift = build_gift_capture(status=status, sweeps=sweeps, fills=fills, now=now,
                                       ladder=self.ladder_status(), tape_error=tape_err)
        if manual is not None:
            ids = {str(b.get("exchange_id")) for b in manual.get("buckets") or []
                   if isinstance(b, Mapping)}
            snap.bucket_titles = {ex: titles[ex] for ex in ids if ex in titles}
            trows = thin_table.get("rows") if thin_table is not None else None
            if thin_table is not None and isinstance(trows, list):
                snap.bucket_thin = {str(r.get("exchange_id")): r for r in trows
                                    if isinstance(r, dict) and str(r.get("exchange_id")) in ids}
                snap.thin_sell_basis = str(thin_table.get("sell_basis") or "proceeds")
        return snap

    async def _thinness_table(self) -> dict[str, Any] | None:
        """Full thinness table from the trading app, cached ``thinness_cache_s``."""
        if self.thinness is None:
            return None
        c = self._thin_cached
        if c is not None and time.monotonic() - c[0] < self.thinness_cache_s:
            return c[1]
        try:
            table = await self.thinness()
        except Exception:
            table = None
        self._thin_cached = (time.monotonic(), table)
        return table

    async def _status(self) -> dict[str, Any] | None:
        if self.status is None:
            return None
        try:
            return await self.status()
        except Exception:
            return None

    # ---------------------------------------------------------------- sections

    def _header(self, now: datetime, status: dict[str, Any] | None, kill: KillFile | None,
                families: list[str], rows: dict[str, list[dict[str, Any]]]) -> Header:
        label = str(status["mode"]) if status and status.get("mode") is not None else None
        killed_at = paused_at = None
        actor = ""
        alerts: dict[str, Any] | None = None
        quarantine: list[dict[str, Any]] = []
        if status is not None:
            killed: bool | None = bool(status.get("killed"))
            kill_reason = str(status.get("kill_reason") or "")
            paused = bool(status.get("paused"))
            pause_reason = str(status.get("pause_reason") or "")
            source = "trading app"
            killed_at, paused_at = _dt(status.get("killed_at")), _dt(status.get("paused_at"))
            actor = str(status.get("kill_actor") or "")
            a = status.get("alerts")
            alerts = a if isinstance(a, dict) else None
            q = status.get("quarantine")
            quarantine = [x for x in q if isinstance(x, dict)] if isinstance(q, list) else []
        elif kill is not None:
            killed, kill_reason = kill.killed, kill.kill_reason
            paused, pause_reason = kill.paused, kill.pause_reason
            source = "state file"
            killed_at, paused_at, actor = kill.killed_at, kill.paused_at, kill.kill_actor
        else:
            killed, kill_reason, paused, pause_reason = None, "", False, ""
            source = "unknown"
        if kill is not None and killed and killed_at is None and kill.killed:
            killed_at = kill.killed_at  # older app without killed_at in /status
        if kill is not None and paused and paused_at is None and kill.paused:
            paused_at = kill.paused_at
        if label is None:
            # Fall back to the mode recorded on the latest risk decisions.
            live = [str(r["family"]) for r in rows["intent_counts"]
                    if str(r.get("mode") or "") == "live"]
            label = ("live:" + ",".join(sorted(live))) if live else None
        crashes: dict[str, str] = {}
        tasks = status.get("tasks") if status else None
        if isinstance(tasks, dict):
            for name, t in tasks.items():
                if isinstance(t, dict) and int(t.get("crashes") or 0) > 0:
                    crashes[str(name)] = str(t.get("last_error") or "crashed")
        la = rows["last_activity"]
        last = _dt(la[0].get("ts")) if la else None
        rt = status.get("realtime_connected") if status else None
        return Header(
            now=now, open_at=self.open_at, app_reachable=status is not None,
            mode_label=label, strategies=strategy_modes(families, label, kill),
            killed=killed, kill_reason=kill_reason, paused=paused,
            pause_reason=pause_reason, state_source=source, last_activity=last,
            realtime_connected=bool(rt) if rt is not None else None, task_crashes=crashes,
            killed_at=killed_at, paused_at=paused_at, kill_actor=actor, alerts=alerts,
            quarantine=quarantine,
        )

    def _positions(self, book: FillBook, snaps: Mapping[str, Mapping[str, Any]],
                   prices: Mapping[str, tuple[float, datetime | None]],
                   titles: Mapping[str, str],
                   account_ts: datetime | None = None) -> tuple[list[PositionRow],
                                                                datetime | None]:
        """Positions from the LATEST SIG positions snapshot (account snapshotter), and
        its time. Our fill replay is used only when SIG has never been snapshotted.

        Stale rows fixed 2026-10-03: (1) the snapshotter writes no position rows when
        SIG returns none, so the previous batch used to linger; its ``account`` event
        (same transaction, same ts) proves a newer, EMPTY batch. (2) The fill replay
        (oldest 20,000 fills, no settlement) was preferred whenever SIG's batch was more
        than 60 s older than our last fill, and showed positions SIG had closed."""
        snap_ts = max((_dt(r.get("ts")) for r in snaps.values()), default=None,
                      key=lambda d: d or datetime.min.replace(tzinfo=UTC))
        if snap_ts is not None:
            # Only the latest SIG batch (all rows share one ts): closed positions drop out.
            snaps = {ex: r for ex, r in snaps.items()
                     if (d := _dt(r.get("ts"))) is not None
                     and abs((snap_ts - d).total_seconds()) <= 5}
        if account_ts is not None and (
                snap_ts is None or (account_ts - snap_ts).total_seconds() > 5):
            snaps, snap_ts = {}, account_ts  # newer SIG snapshot with no open positions
        out: list[PositionRow] = []
        if snap_ts is not None:
            # SIG's own position snapshots are newer than our last fill: trust them.
            for ex, r in snaps.items():
                q = float(r.get("quantity") or 0)
                if abs(q) < EPS:
                    continue
                side = "YES" if q > 0 else "NO"
                yes_p = _num(r.get("current_price"))
                ts = _dt(r.get("ts"))
                if yes_p is None and ex in prices:
                    yes_p, ts = prices[ex]
                out.append(self._prow(ex, str(r.get("market_id") or ""), titles, side, abs(q),
                                      _num(r.get("avg_cost")) or 0.0, yes_p, ts,
                                      book.positions[ex].opener if ex in book.positions
                                      else "unknown"))
        else:
            for ex, p in book.positions.items():
                if abs(p.qty) < EPS:
                    continue
                side = "YES" if p.qty > 0 else "NO"
                yes_p, ts = prices.get(ex, (None, None))
                out.append(self._prow(ex, p.market_id, titles, side, abs(p.qty),
                                      p.cost / abs(p.qty), yes_p, ts, p.opener or "unknown"))
        out.sort(key=lambda r: -(r.value if r.value is not None else r.shares * r.avg_cost))
        return out, snap_ts

    @staticmethod
    def _prow(ex: str, market_id: str, titles: Mapping[str, str], side: str, shares: float,
              avg: float, yes_p: float | None, ts: datetime | None,
              strategy: str) -> PositionRow:
        price = side_price(yes_p, side)
        value = shares * price if price is not None else None
        unreal = value - shares * avg if value is not None else None
        return PositionRow(ex, market_id, titles.get(ex, f"exchange {ex}"), side, shares, avg,
                           price, ts, value, unreal, strategy)

    def _strategies(self, families: list[str], header: Header,
                    rows: dict[str, list[dict[str, Any]]], book: FillBook,
                    positions: list[PositionRow]) -> list[StrategyRow]:
        modes = {m.family: m.mode for m in header.strategies}
        out = {f: StrategyRow(f, modes.get(f, "UNKNOWN")) for f in families}
        for r in rows["intent_counts"]:
            s = out.get(str(r.get("family") or ""))
            if s is not None:
                s.intents = int(r.get("intents") or 0)
                s.approved = int(r.get("approved") or 0)
                s.rejected = int(r.get("rejected") or 0)
        for r in rows["rejections"]:
            s = out.get(str(r.get("family") or ""))
            if s is not None:
                code = str(r.get("reason") or "other")
                s.rejections.append((code, reject_sentence(code), int(r.get("n") or 0)))
        edges: dict[str, tuple[float, float]] = {}
        for r in rows["orders"]:
            fam = strategy_family(str(r.get("strategy") or "")) or "unknown"
            s = out.get(fam)
            if s is None:
                continue
            status = str(r.get("status") or "")
            if status not in ("pending", "paper"):
                s.orders_sent += 1
            if status == "rejected":
                s.sig_refused += 1
            traded = float(r.get("quantity_traded") or 0)
            if traded > EPS:
                s.orders_filled += 1
                e = intent_edge(r.get("fair_value"), r.get("intent_side") or r.get("side"),
                                r.get("intent_action") or r.get("action"),
                                r.get("intent_price") if r.get("intent_price") is not None
                                else r.get("price"))
                if e is not None:
                    w, tot = edges.get(fam, (0.0, 0.0))
                    edges[fam] = (w + traded, tot + traded * e)
        for fam, (w, tot) in edges.items():
            if fam in out and w > EPS:
                out[fam].avg_edge = tot / w
        for fam, c in book.cost_by_family.items():
            if fam in out:
                out[fam].cost = c
                out[fam].realized = book.realized_by_family.get(fam, 0.0)
        for p in positions:
            if p.strategy in out and p.unrealized is not None:
                out[p.strategy].unrealized += p.unrealized
        return list(out.values())

    def _orders(self, orders: Sequence[Mapping[str, Any]],
                titles: Mapping[str, str]) -> tuple[list[OrderRow], list[OrderRow]]:
        all_rows: list[OrderRow] = []
        for r in orders:
            ex = str(r.get("exchange_id") or "")
            status = str(r.get("status") or "")
            all_rows.append(OrderRow(
                created_at=_dt(r.get("created_at")),
                strategy=str(r.get("strategy") or "unknown"),
                title=titles.get(ex, f"exchange {ex}"),
                exchange_id=ex,
                side=str(r.get("side") or r.get("intent_side") or "").upper(),
                action=str(r.get("action") or r.get("intent_action") or ""),
                price=_num(r.get("price")),
                quantity=_num(r.get("quantity")),
                remaining=_num(r.get("remaining_quantity")),
                filled=float(r.get("quantity_traded") or 0),
                status=status,
                status_text=STATUS_WORDS.get(status, status),
            ))
        return [o for o in all_rows if o.status in OPEN_STATUSES], all_rows

    def _fills(self, fills: Sequence[Mapping[str, Any]],
               titles: Mapping[str, str]) -> list[FillRow]:
        out: list[FillRow] = []
        for f in list(fills)[-50:][::-1]:
            ex = str(f["exchange_id"])
            side = canonical_side(f.get("side"), f.get("intent_side"), f.get("intent_action"))
            yes_p = float(f["price"])
            price = yes_p if side is Side.YES else 1.0 - yes_p
            q = float(f["quantity"])
            ts = _dt(f.get("executed_at")) or datetime.min.replace(tzinfo=UTC)
            out.append(FillRow(ts, str(f.get("strategy") or "unknown"),
                               titles.get(ex, f"exchange {ex}"), ex, side.value.upper(),
                               str(f.get("intent_action") or "buy"), price, q, q * price))
        return out

    def _money(self, rows: dict[str, list[dict[str, Any]]], facts: LogFacts,
               ledger: LedgerFile | None, book: FillBook, positions: list[PositionRow],
               now: datetime) -> Money:
        m = Money()
        events = {str(r["kind"]): r for r in rows["latest_events"]}
        # 1) Preferred: a structured account event, if the trading app ever logs one.
        for kind in ("account", "heartbeat", "pnl_cross_check"):
            ev = events.get(kind)
            if ev is None:
                continue
            p = _payload(ev.get("payload"))
            bal = _num(p.get("balance") if "balance" in p else p.get("cash"))
            val = _num(p.get("portfolio_value") if "portfolio_value" in p
                       else p.get("account_value"))
            if bal is not None and m.cash is None:
                m.cash, m.cash_source = bal, f"SIG ({kind} event)"
            if val is not None and m.portfolio_value is None:
                m.portfolio_value, m.value_source = val, f"SIG ({kind} event)"
                m.value_as_of = _dt(ev.get("ts"))
        # 2) The trading app's log (SIG's numbers, logged after every reconciliation).
        if m.portfolio_value is None and facts.account_value is not None:
            m.portfolio_value, m.value_as_of = facts.account_value, facts.account_value_ts
            m.value_source = "SIG account value (from the trading app's log)"
        if m.cash is None and facts.cash is not None:
            m.cash, m.cash_source = facts.cash, "SIG cash at the last 30-min heartbeat"
        # 3) Estimate from our own fills (always available once we have fills).
        held_value = sum(p.value if p.value is not None else p.shares * p.avg_cost
                         for p in positions)
        est_cash = STARTING_BALANCE - book.total_cost + book.netted_pairs
        last_fill = max((_dt(f.get("executed_at")) for f in rows["fills"]), default=None,
                        key=lambda d: d or datetime.min.replace(tzinfo=UTC))
        stale_cash = m.cash is not None and last_fill is not None and m.cash_source.startswith(
            "SIG cash at") and (facts.cash_ts is None or facts.cash_ts < last_fill)
        if sig_fresh_cash(m):
            stale_cash = False
        if m.cash is None or stale_cash:
            m.cash, m.cash_source = est_cash, "estimate: 100,000 minus what our fills cost"
            m.estimated = True
        sig_fresh = (m.value_source.startswith("SIG (account") and m.value_as_of is not None
                     and (now - m.value_as_of).total_seconds() <= SIG_FRESH_S)
        stale_val = (not sig_fresh and m.portfolio_value is not None and last_fill is not None
                     and m.value_as_of is not None and m.value_as_of < last_fill)
        if m.portfolio_value is None or stale_val:
            m.portfolio_value = est_cash + held_value
            m.value_source = "estimate: cash + positions at SIG's current price"
            m.value_as_of = now
            m.estimated = True
        m.pnl_total = m.portfolio_value - STARTING_BALANCE
        if not rows["fills"] and m.value_source.startswith("estimate"):
            m.pnl_total = 0.0
        if ledger is not None and ledger.daily_baseline_pnl is not None and (
                ledger.daily_baseline_day == now.astimezone(ET).date().isoformat()):
            m.pnl_today = m.pnl_total - ledger.daily_baseline_pnl
        elif now.astimezone(ET).date() == self.open_at.astimezone(ET).date():
            m.pnl_today = m.pnl_total  # day 1: today is everything
        lb = events.get("leaderboard_meta")
        if lb is not None:
            p = _payload(lb.get("payload"))
            r = p.get("my_rank")
            m.rank = int(r) if isinstance(r, int | float) and not isinstance(r, bool) else None
            t = p.get("total")
            m.rank_total = int(t) if isinstance(t, int | float) and t else None
            m.rank_as_of = _dt(lb.get("ts"))
        return m

    def _sniper(self, rows: dict[str, list[dict[str, Any]]], orders: list[OrderRow],
                book: FillBook) -> SniperSection:
        s = SniperSection()
        c = rows["sniper_counts"]
        if c:
            s.candidates = int(c[0].get("candidates") or 0)
            s.chosen = int(c[0].get("chosen") or 0)
            s.runs = int(c[0].get("runs") or 0)
            s.last_ts = _dt(c[0].get("last_ts"))
        s.top_chosen = list(rows["sniper_top"])
        sn = [o for o in orders if strategy_family(o.strategy) == "sniper"]
        s.orders = sum(1 for o in sn if o.status not in ("pending", "paper"))
        s.fills = book.fills_by_family.get("sniper", 0)
        s.shares = book.shares_by_family.get("sniper", 0.0)
        s.cost = book.cost_by_family.get("sniper", 0.0)
        s.report_md = self.files.report("sniper-report-2026-10-01.md")
        return s

    def _probes(self, results: Sequence[Mapping[str, Any]]) -> list[ProbeRow]:
        from sigcup.bots.probes import DEFAULT_ORDER, QUESTIONS, ProbeId

        by_id = {str(r.get("probe_id")): r for r in results}
        out: list[ProbeRow] = []
        for pid in [ProbeId.P0, *DEFAULT_ORDER]:
            r = by_id.pop(pid.value, None)
            out.append(self._probe_row(pid.value, QUESTIONS.get(pid, ""), r))
        for pid_s, r in sorted(by_id.items()):
            out.append(self._probe_row(pid_s, "", r))
        return out

    @staticmethod
    def _probe_row(pid: str, question: str, r: Mapping[str, Any] | None) -> ProbeRow:
        if r is None:
            return ProbeRow(pid, question, "not run yet", "", None)
        d = _payload(r.get("detail"))
        st = str(d.get("status") or ("ok" if r.get("ok") else "failed"))
        status = {"ok": "done", "failed": "failed", "skipped": "skipped"}.get(st, st)
        answer = str(d.get("answer") or r.get("summary") or "")
        if d.get("paper"):
            answer = "[paper run, not real] " + answer
        return ProbeRow(pid, str(d.get("question") or question), status, answer,
                        _dt(r.get("ts")))

    def _health(self, rows: dict[str, list[dict[str, Any]]], facts: LogFacts) -> Health:
        h = Health()
        for r in rows["api_health"]:
            h.calls_15m += int(r.get("calls") or 0)
            h.errors_15m += int(r.get("errors") or 0)
            h.n429_15m += int(r.get("n429") or 0)
        h.by_service = list(rows["api_health"])
        h.top_errors = list(rows["api_top_errors"])
        if rows["resyncs"]:
            h.resyncs_15m = int(rows["resyncs"][0].get("recent") or 0)
            h.resyncs_1h = int(rows["resyncs"][0].get("last_hour") or 0)
        h.clock_drift_ms, h.clock_drift_ts = facts.clock_drift_ms, facts.clock_drift_ts
        if rows["recon"]:
            h.last_recon = dict(rows["recon"][0])
            h.recon_failures_1h = int(h.last_recon.get("failures_1h") or 0)
        for r in rows["recent_alerts"]:
            p = _payload(r.get("payload"))
            kind = str(r.get("kind"))
            if kind == "alert":
                text = str(p.get("title") or "")
                body = str(p.get("body") or "")
                level = str(p.get("level") or "info")
            elif kind == "kill":
                text = "Kill switch " + ("ENGAGED" if p.get("active") else "released")
                body = f"{p.get('reason', '')} ({p.get('actor', '')})"
                level = "critical" if p.get("active") else "warn"
            else:
                text = "Bots " + ("PAUSED" if p.get("active") else "resumed")
                body = str(p.get("reason") or "")
                level = "warn"
            h.recent_alerts.append({"ts": _dt(r.get("ts")), "level": level, "title": text,
                                    "body": body})
        return h


def _thinness(status: Mapping[str, Any] | None) -> dict[str, Any] | None:
    t = status.get("thinness") if status else None
    return t if isinstance(t, dict) else None


def _manual_buckets(status: Mapping[str, Any] | None) -> dict[str, Any] | None:
    sb = status.get("sweep_buckets") if status else None
    m = sb.get("manual") if isinstance(sb, dict) else None
    return m if isinstance(m, dict) else None


def _priority_books(status: Mapping[str, Any] | None) -> dict[str, Any] | None:
    rt = status.get("realtime") if status else None
    p = rt.get("priority_books") if isinstance(rt, dict) else None
    return p if isinstance(p, dict) else None


def _err(exc: BaseException) -> str:
    """Short, secret-free description of a query failure."""
    msg = str(exc).splitlines()[0][:160] if str(exc) else ""
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


# --------------------------------------------------------------------------------------
# Formatting helpers (shared by HTML and Telegram)
# --------------------------------------------------------------------------------------


def fmt_money(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:+,.0f}" if signed else f"{x:,.0f}"


def fmt_cents(p: float | None) -> str:
    """0.415 -> '41.5¢' (a share pays 1 SUSQie if it wins, so price = cents per dollar)."""
    return "n/a" if p is None else f"{p * 100:.1f}¢"


def fmt_et(ts: datetime | None, with_date: bool = False) -> str:
    if ts is None:
        return "n/a"
    t = ts.astimezone(ET)
    return t.strftime("%b %d %H:%M:%S ET" if with_date else "%H:%M:%S ET")


def fmt_age(ts: datetime | None, now: datetime) -> str:
    if ts is None:
        return "never"
    s = max(0, int((now - ts).total_seconds()))
    if s < 60:
        return f"{s} s ago"
    if s < 3600:
        return f"{s // 60} min ago"
    return f"{s // 3600} h {s % 3600 // 60} min ago"


def open_clock(now: datetime, open_at: datetime) -> str:
    delta = int((open_at - now).total_seconds())
    if delta > 0:
        h, rem = divmod(delta, 3600)
        return f"Trading opens in {h} h {rem // 60:02d} min" if h else (
            f"Trading opens in {rem // 60} min {rem % 60:02d} s")
    h, rem = divmod(-delta, 3600)
    return f"Market open for {h} h {rem // 60:02d} min"


def kill_word(h: Header) -> str:
    if h.killed is None:
        return "UNKNOWN"
    if h.killed:
        return "STOPPED"
    if h.paused:
        return "PAUSED"
    return "TRADING ON"


__all__ = [
    "REJECT_SENTENCES",
    "SQL",
    "STARTING_BALANCE",
    "DashboardData",
    "DataSource",
    "LocalFiles",
    "LogFacts",
    "PgDataSource",
    "Snapshot",
    "bucket_estimates",
    "build_fill_book",
    "control_status_fn",
    "control_thinness_fn",
    "estimate_bucket",
    "fmt_age",
    "fmt_cents",
    "fmt_et",
    "fmt_money",
    "intent_edge",
    "kill_word",
    "open_clock",
    "parse_log_lines",
    "parse_mode_label",
    "reject_sentence",
    "strategy_modes",
]


def sig_fresh_cash(m: Money) -> bool:
    """Cash came from a SIG account event that is still fresh."""
    return m.cash_source.startswith("SIG (account") and m.value_as_of is not None and (
        datetime.now(UTC) - m.value_as_of).total_seconds() <= SIG_FRESH_S
