"""Leader inference: what are the top players holding, and how do they make money?

Inputs (all read-only):
- leaderboard snapshots every ~2 min (rank, profileId, username, pnl, tradesCount, volume)
- per-exchange SIG VWAP marks at each snapshot time (``flow_intel.VwapMarks``; SIG values
  positions at a VWAP of tournament trades, plan-new-strategies 2.1)
- sweeps (``flow_intel.SweepRecord``)

Per top-N leader:
1. **Holdings regression.** On intervals where the leader did NOT trade (Δtrades == 0),
   any P&L change is re-marking: ΔP&L ≈ Σ_ex shares_ex × Δmark_ex, where ``shares_ex`` is
   the net YES-equivalent position (+ = long YES, − = long NO). We fit it by forward
   stepwise least squares (at most ``max_regressors`` exchanges, pure Python, no numpy)
   and report coefficients with standard errors. Signs are free (a NO holder is simply
   negative); "non-negative where sensible" = we only report holdings whose sign is
   significant (|t| >= ``min_t``) as confident.
2. **Sweep attribution.** On intervals where the leader traded and their P&L jumped,
   attribute the jump to the sweeps in that interval (weighted by sweep gift). A "buy"
   sweep (taker bought YES) is caught by YES sellers, so the leader likely got NO.
3. **Trading vs re-marking split** of the leader's P&L change.
4. **Flags** (for Nate only; never acted on): sweeps flagged by flow_intel as
   "just-placed bucket hit by a balance-sized sweep", with the leaders whose P&L jumped
   by a similar amount in the same interval.

Outputs: ``LeaderIntel.as_dict()`` and a plain-English markdown report
``reports/leader-intel-YYYY-MM-DD.md``.

Offline analysis (read-only; CSV exported from Postgres)::

    python -m sigcup.ops.leader_intel --csv-dir /tmp/flow --out reports/leader-intel-2026-10-01.md
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import itertools
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import structlog
from pydantic import BaseModel, ConfigDict

from sigcup.core.clock import ET, Clock, SystemClock
from sigcup.core.config import PROJECT_ROOT
from sigcup.core.models import BookLevel, Fill, OrderBook, Side
from sigcup.ops.flow_intel import (
    Bucket,
    FlowIntelConfig,
    Print,
    ReplayResult,
    SweepRecord,
    replay,
)

log = structlog.get_logger(__name__)


class LeaderIntelConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    top_n: int = 20
    max_regressors: int = 4
    min_r2_gain: float = 0.05
    min_intervals: int = 6
    # Candidate exchanges: total |Δmark| over quiet intervals >= this, moving in at least
    # ``min_moving_intervals`` of them (tiny, rare moves give absurd share coefficients).
    min_mark_move: float = 0.02
    min_moving_intervals: int = 3
    max_shares: float = 1_000_000  # coefficients larger than this are dropped as implausible
    min_t: float = 2.0  # |t| for a "confident" holding
    jump_min_pnl: float = 1_000.0  # P&L jump (in a trading interval) worth attributing
    flag_match_frac: float = 0.5  # leader jump within ±50% of the flagged sweep's gift
    report_every_s: float = 1800.0
    poll_s: float = 30.0
    max_snapshots: int = 2_000


@dataclass(frozen=True)
class LeaderRow:
    profile_id: str
    username: str | None
    rank: int
    pnl: float
    trades: int
    volume: float


@dataclass(frozen=True)
class Snapshot:
    ts: datetime
    rows: Mapping[str, LeaderRow]
    marks: Mapping[str, float]


@dataclass(frozen=True)
class Interval:
    t0: datetime
    t1: datetime
    d_pnl: float
    d_trades: int
    d_volume: float
    d_marks: Mapping[str, float]


@dataclass(frozen=True)
class Holding:
    exchange_id: str
    shares: float  # YES-equivalent: + long YES, − long NO
    se: float | None
    contribution: float  # Σ shares × Δmark over the fitted intervals

    @property
    def t(self) -> float | None:
        if self.se is None or self.se <= 0:
            return None
        return self.shares / self.se

    @property
    def side(self) -> str:
        return "YES" if self.shares > 0 else "NO"


@dataclass(frozen=True)
class HoldingsFit:
    holdings: tuple[Holding, ...]
    r2: float
    n: int  # intervals used
    remark_pnl: float  # Σ ΔP&L over no-trade intervals


@dataclass
class Catch:
    exchange_id: str
    side: str  # side the leader likely ended up holding (YES/NO)
    pnl: float = 0.0
    sweeps: int = 0


@dataclass
class LeaderProfile:
    profile_id: str
    username: str | None
    rank: int
    pnl: float
    trades: int
    volume: float
    d_pnl_window: float
    trading_pnl: float  # Σ ΔP&L over intervals with Δtrades > 0
    remark_pnl: float  # Σ ΔP&L over intervals with Δtrades == 0
    fit: HoldingsFit | None
    catches: list[Catch] = field(default_factory=list)
    sweep_corr: float | None = None  # corr(ΔP&L, total sweep gift) across intervals

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "username": self.username,
            "rank": self.rank,
            "pnl": self.pnl,
            "trades": self.trades,
            "volume": self.volume,
            "d_pnl_window": self.d_pnl_window,
            "trading_pnl": self.trading_pnl,
            "remark_pnl": self.remark_pnl,
            "sweep_corr": self.sweep_corr,
            "holdings": [
                {"exchange_id": h.exchange_id, "shares": round(h.shares), "side": h.side,
                 "t": None if h.t is None else round(h.t, 2),
                 "contribution": round(h.contribution)}
                for h in (self.fit.holdings if self.fit else ())
            ],
            "holdings_r2": self.fit.r2 if self.fit else None,
            "catches": [
                {"exchange_id": c.exchange_id, "side": c.side, "pnl": round(c.pnl),
                 "sweeps": c.sweeps}
                for c in self.catches
            ],
        }


@dataclass(frozen=True)
class Flag:
    ts: datetime
    exchange_id: str
    text: str
    gift: float
    suspects: tuple[str, ...]  # usernames whose P&L jumped ~gift in the same interval


# --------------------------------------------------------------------------------------
# Small linear algebra (k <= ~6), pure Python
# --------------------------------------------------------------------------------------


def _solve_inv(a: list[list[float]]) -> list[list[float]] | None:
    """Gauss-Jordan inverse with partial pivoting; None if singular."""
    n = len(a)
    m = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-12:
            return None
        m[c], m[piv] = m[piv], m[c]
        d = m[c][c]
        m[c] = [v / d for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0.0:
                f = m[r][c]
                m[r] = [vr - f * vc for vr, vc in zip(m[r], m[c], strict=True)]
    return [row[n:] for row in m]


def ols(x_cols: Sequence[Sequence[float]], y: Sequence[float]
        ) -> tuple[list[float], list[float | None], float] | None:
    """No-intercept OLS. Returns (coefs, standard errors, R² vs zero) or None."""
    k, n = len(x_cols), len(y)
    if k == 0 or n <= k:
        return None
    xtx = [[sum(a * b for a, b in zip(x_cols[i], x_cols[j], strict=True)) for j in range(k)]
           for i in range(k)]
    inv = _solve_inv(xtx)
    if inv is None:
        return None
    xty = [sum(a * b for a, b in zip(x_cols[i], y, strict=True)) for i in range(k)]
    beta = [sum(inv[i][j] * xty[j] for j in range(k)) for i in range(k)]
    resid = [y[t] - sum(beta[i] * x_cols[i][t] for i in range(k)) for t in range(n)]
    rss = sum(r * r for r in resid)
    tss = sum(v * v for v in y)
    r2 = 1 - rss / tss if tss > 0 else 0.0
    sigma2 = rss / (n - k) if n > k else 0.0
    se: list[float | None] = [
        math.sqrt(sigma2 * inv[i][i]) if inv[i][i] > 0 else None for i in range(k)
    ]
    return beta, se, r2


def fit_holdings(intervals: Sequence[Interval], cfg: LeaderIntelConfig | None = None
                 ) -> HoldingsFit | None:
    """Forward-stepwise regression of ΔP&L on Δmarks over no-trade intervals."""
    cfg = cfg or LeaderIntelConfig()
    use = [iv for iv in intervals if iv.d_trades == 0]
    remark = sum(iv.d_pnl for iv in use)
    if len(use) < cfg.min_intervals:
        return HoldingsFit((), 0.0, len(use), remark) if use else None
    y = [iv.d_pnl for iv in use]
    moves: dict[str, float] = {}
    counts: dict[str, int] = {}
    for iv in use:
        for ex, d in iv.d_marks.items():
            moves[ex] = moves.get(ex, 0.0) + abs(d)
            if abs(d) > 1e-6:
                counts[ex] = counts.get(ex, 0) + 1
    cands = [ex for ex, m in moves.items()
             if m >= cfg.min_mark_move and counts.get(ex, 0) >= cfg.min_moving_intervals]
    cols = {ex: [iv.d_marks.get(ex, 0.0) for iv in use] for ex in cands}
    chosen: list[str] = []
    best_r2 = 0.0
    best: tuple[list[float], list[float | None], float] | None = None
    max_k = min(cfg.max_regressors, len(use) - 2)
    while len(chosen) < max_k:
        step: tuple[float, str, tuple[list[float], list[float | None], float]] | None = None
        for ex in cands:
            if ex in chosen:
                continue
            res = ols([cols[c] for c in [*chosen, ex]], y)
            if res is None or any(abs(b) > cfg.max_shares for b in res[0]):
                continue
            if step is None or res[2] > step[0]:
                step = (res[2], ex, res)
        if step is None or step[0] - best_r2 < cfg.min_r2_gain:
            break
        best_r2 = step[0]
        chosen.append(step[1])
        best = step[2]
    if best is None:
        return HoldingsFit((), 0.0, len(use), remark)
    beta, se, r2 = best
    holdings = tuple(
        Holding(ex, beta[i], se[i], sum(beta[i] * v for v in cols[ex]))
        for i, ex in enumerate(chosen)
    )
    return HoldingsFit(holdings, r2, len(use), remark)


def _corr(a: Sequence[float], b: Sequence[float]) -> float | None:
    n = len(a)
    if n < 3:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((x - mb) ** 2 for x in b)
    if va <= 0 or vb <= 0:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True)) / math.sqrt(va * vb)


def attribute_sweeps(intervals: Sequence[Interval], sweeps: Sequence[SweepRecord],
                     cfg: LeaderIntelConfig | None = None) -> tuple[list[Catch], float | None]:
    """Attribute trading-interval P&L jumps to the sweeps inside them (by gift)."""
    cfg = cfg or LeaderIntelConfig()
    catches: dict[tuple[str, str], Catch] = {}
    gifts: list[float] = []
    pnls: list[float] = []
    for iv in intervals:
        inside = [s for s in sweeps if iv.t0 < s.started_at <= iv.t1]
        gifts.append(sum(s.gift for s in inside))
        pnls.append(iv.d_pnl)
        if iv.d_trades <= 0 or iv.d_pnl < cfg.jump_min_pnl or not inside:
            continue
        total_gift = sum(s.gift for s in inside) or float(len(inside))
        for s in inside:
            w = (s.gift / total_gift) if sum(x.gift for x in inside) > 0 else 1 / len(inside)
            side = "NO" if s.direction == "buy" else "YES"
            c = catches.setdefault((s.exchange_id, side), Catch(s.exchange_id, side))
            c.pnl += iv.d_pnl * w
            c.sweeps += 1
    out = sorted(catches.values(), key=lambda c: -c.pnl)
    return out, _corr(pnls, gifts)


def intervals_for(snaps: Sequence[Snapshot], profile_id: str) -> list[Interval]:
    out: list[Interval] = []
    prev: Snapshot | None = None
    for s in snaps:
        row = s.rows.get(profile_id)
        if row is None:
            continue
        if prev is not None:
            p = prev.rows[profile_id]
            d_marks = {ex: m - prev.marks[ex] for ex, m in s.marks.items()
                       if ex in prev.marks and abs(m - prev.marks[ex]) > 1e-9}
            out.append(Interval(prev.ts, s.ts, row.pnl - p.pnl, row.trades - p.trades,
                                row.volume - p.volume, d_marks))
        prev = s
    return out


def flag_suspects(sweeps: Sequence[SweepRecord], snaps: Sequence[Snapshot],
                  cfg: LeaderIntelConfig | None = None) -> list[Flag]:
    cfg = cfg or LeaderIntelConfig()
    out: list[Flag] = []
    for s in sweeps:
        if not s.flags:
            continue
        suspects: list[str] = []
        for a, b in itertools.pairwise(snaps):
            if not (a.ts < s.started_at <= b.ts):
                continue
            for pid, row in b.rows.items():
                prev = a.rows.get(pid)
                if prev is None or row.trades <= prev.trades:
                    continue
                jump = row.pnl - prev.pnl
                if s.gift > 0 and abs(jump - s.gift) <= cfg.flag_match_frac * s.gift:
                    suspects.append(row.username or pid)
        out.append(Flag(s.started_at, s.exchange_id, "; ".join(s.flags), s.gift,
                        tuple(suspects)))
    return out


# --------------------------------------------------------------------------------------
# Runtime + report
# --------------------------------------------------------------------------------------


class LeaderIntel:
    def __init__(
        self,
        *,
        snapshot_source: Callable[[], Any] | None = None,
        flow: Any | None = None,  # flow_intel.FlowIntel (marks + sweeps)
        clock: Clock | None = None,
        config: LeaderIntelConfig | None = None,
        labels: Callable[[str], str | None] | None = None,
        report_dir: Path | None = None,
    ) -> None:
        self.cfg = config or LeaderIntelConfig()
        self._src = snapshot_source
        self._flow = flow
        self._clock = clock or SystemClock()
        self._labels = labels
        self._report_dir = report_dir or (PROJECT_ROOT / "reports")
        self.snaps: list[Snapshot] = []
        self.sweeps: list[SweepRecord] = []
        self._last_report: datetime | None = None
        self.last_report_path: Path | None = None

    # ---- inputs -------------------------------------------------------------------------

    def observe(self, ts: datetime, entries: Iterable[Any], marks: Mapping[str, float],
                sweeps: Iterable[SweepRecord] = ()) -> bool:
        """Add one leaderboard snapshot (rows: LeaderboardEntry or dicts). Returns False
        if it is not newer than the last one."""
        if self.snaps and ts <= self.snaps[-1].ts:
            return False
        rows: dict[str, LeaderRow] = {}
        for e in entries:
            r = row_from(e)
            if r is not None:
                rows[r.profile_id] = r
        self.snaps.append(Snapshot(ts, rows, dict(marks)))
        if len(self.snaps) > self.cfg.max_snapshots:
            del self.snaps[: len(self.snaps) - self.cfg.max_snapshots]
        known = {s.sweep_id for s in self.sweeps[-5000:]}
        self.sweeps.extend(s for s in sweeps if s.sweep_id not in known)
        return True

    def leaders(self) -> list[LeaderRow]:
        if not self.snaps:
            return []
        rows = sorted(self.snaps[-1].rows.values(), key=lambda r: r.rank)
        return rows[: self.cfg.top_n]

    def profile(self, pid: str, window: timedelta = timedelta(hours=1)) -> LeaderProfile | None:
        if not self.snaps or pid not in self.snaps[-1].rows:
            return None
        cur = self.snaps[-1].rows[pid]
        ivs = intervals_for(self.snaps, pid)
        cutoff = self.snaps[-1].ts - window
        d_win = sum(iv.d_pnl for iv in ivs if iv.t1 > cutoff)
        fit = fit_holdings(ivs, self.cfg)
        catches, corr = attribute_sweeps(ivs, self.sweeps, self.cfg)
        return LeaderProfile(
            profile_id=pid, username=cur.username, rank=cur.rank, pnl=cur.pnl,
            trades=cur.trades, volume=cur.volume, d_pnl_window=d_win,
            trading_pnl=sum(iv.d_pnl for iv in ivs if iv.d_trades > 0),
            remark_pnl=sum(iv.d_pnl for iv in ivs if iv.d_trades == 0),
            fit=fit, catches=catches, sweep_corr=corr,
        )

    def profiles(self) -> list[LeaderProfile]:
        out = [self.profile(r.profile_id) for r in self.leaders()]
        return [p for p in out if p is not None]

    def flags(self) -> list[Flag]:
        return flag_suspects(self.sweeps, self.snaps, self.cfg)

    def as_dict(self) -> dict[str, Any]:
        return {
            "as_of": self.snaps[-1].ts.isoformat() if self.snaps else None,
            "snapshots": len(self.snaps),
            "sweeps": len(self.sweeps),
            "leaders": [p.as_dict() for p in self.profiles()],
            "flags": [
                {"ts": f.ts.isoformat(), "exchange_id": f.exchange_id, "text": f.text,
                 "gift": round(f.gift), "suspects": list(f.suspects)}
                for f in self.flags()
            ],
        }

    def label(self, ex: str) -> str:
        if self._labels is not None:
            with contextlib.suppress(Exception):
                lab = self._labels(ex)
                if lab:
                    return f"{lab} ({ex})"
        return f"exchange {ex}"

    def render_report(self, *, hot: Sequence[tuple[str, Any]] = (),
                      buckets: Sequence[Bucket] = (), extra: str = "") -> str:
        now = self._clock.now()
        lines = [
            f"# Leader Intel, {now.astimezone(ET).date().isoformat()}",
            "",
            f"*Generated {now.astimezone(ET).strftime('%H:%M')} ET by "
            "`sigcup.ops.leader_intel`. Read-only analysis; nothing here trades.*",
            "",
            "## Plain English",
            "",
            "- **How to read holdings:** when a leader does not trade between two leaderboard "
            "snapshots, their P&L only moves because SIG re-marks what they already hold. "
            "Matching those moves to market price moves tells us roughly what they hold. "
            "+ shares = they hold YES, − = they hold NO. Low confidence unless |t| ≥ 2.",
            "- **How to read catches:** when a leader trades and their P&L jumps in the same "
            "2 minutes as a big sweep, they probably caught it with a resting bucket.",
            "",
        ]
        profs = self.profiles()
        if not profs:
            lines += ["No leaderboard data yet.", ""]
        lines += ["## Leaders", ""]
        for p in profs:
            name = p.username or p.profile_id
            split = (f"trading {p.trading_pnl:+,.0f} vs re-marking {p.remark_pnl:+,.0f}")
            lines.append(f"### #{p.rank} {name}: P&L {p.pnl:,.0f} "
                         f"(last hour {p.d_pnl_window:+,.0f}; {split})")
            if p.fit and p.fit.holdings:
                hs = ", ".join(
                    f"{self.label(h.exchange_id)} {h.side} ~{abs(h.shares):,.0f} sh"
                    + (f" (t={h.t:.1f}{'' if abs(h.t) >= self.cfg.min_t else ', weak'})"
                       if h.t is not None else "")
                    for h in p.fit.holdings
                )
                lines.append(f"- Likely holdings (R² {p.fit.r2:.2f}, {p.fit.n} quiet "
                             f"intervals): {hs}")
            else:
                lines.append("- Likely holdings: not enough quiet intervals to tell.")
            if p.catches:
                cs = ", ".join(f"{self.label(c.exchange_id)} {c.side} "
                               f"(+{c.pnl:,.0f}, {c.sweeps} sweeps)" for c in p.catches[:4])
                lines.append(f"- Sweep catches: {cs}")
            if p.sweep_corr is not None:
                lines.append(f"- Correlation of their P&L changes with sweep gift: "
                             f"{p.sweep_corr:+.2f}")
            lines.append("")
        if hot:
            lines += ["## Where the sweep money is (hot exchanges)", "",
                      "| Exchange | Sweeps | Shares | Gift | Ours |", "|---|---|---|---|---|"]
            for ex, st in hot:
                lines.append(f"| {self.label(ex)} | {st.count} | {st.shares:,.0f} | "
                             f"{st.gift:,.0f} | {st.ours_gift:,.0f} |")
            lines.append("")
        if buckets:
            lines += ["## Biggest competitor buckets resting now", "",
                      "| Exchange | Side | Price | Shares (theirs) | Fair | Age |",
                      "|---|---|---|---|---|---|"]
            for b in buckets:
                age = (now - b.first_seen).total_seconds() / 60
                lines.append(f"| {self.label(b.exchange_id)} | {b.side} | {b.price:.3f} | "
                             f"{b.competitor:,.0f} | {b.ref_price:.3f} | {age:.0f} min |")
            lines.append("")
        flags = self.flags()
        lines += ["## Possible rule-breaking patterns (Nate decides; no action taken)", ""]
        if not flags:
            lines.append("- None seen.")
        for f in flags:
            who = ", ".join(f.suspects) if f.suspects else "no leader matched"
            lines.append(f"- {f.ts.astimezone(ET).strftime('%H:%M:%S')} ET "
                         f"{self.label(f.exchange_id)}: {f.text}; gift {f.gift:,.0f}; "
                         f"P&L jump match: {who}")
        lines.append("")
        if extra:
            lines += [extra, ""]
        return "\n".join(lines)

    def write_report(self, **kw: Any) -> Path:
        now = self._clock.now()
        path = self._report_dir / f"leader-intel-{now.astimezone(ET).date().isoformat()}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render_report(**kw))
        self.last_report_path = path
        self._last_report = now
        return path

    def poll_once(self) -> bool:
        """Pull the latest leaderboard snapshot (``LeaderboardSnapshotter.latest``) and
        observe it with the flow tracker's current marks and new sweeps."""
        if self._src is None:
            return False
        snap = self._src()
        if snap is None:
            return False
        ts = getattr(snap, "ts", None)
        if ts is None or (self.snaps and ts <= self.snaps[-1].ts):
            return False
        marks: Mapping[str, float] = {}
        sweeps: list[SweepRecord] = []
        if self._flow is not None:
            marks = self._flow.marks.marks()
            t0 = self.snaps[-1].ts if self.snaps else ts - timedelta(days=1)
            sweeps = list(self._flow.sweeps_between(t0, ts + timedelta(seconds=5)))
        return self.observe(ts, getattr(snap, "entries", ()), marks, sweeps)

    def report_due(self) -> bool:
        return self._last_report is None or (
            (self._clock.now() - self._last_report).total_seconds() >= self.cfg.report_every_s
        )

    def _report_kwargs(self) -> dict[str, Any]:
        if self._flow is None:
            return {}
        hot = self._flow.hot_exchanges(10)
        bks = sorted((b for b in self._flow.buckets.buckets() if b.competitor >= 1),
                     key=lambda b: -b.competitor)[:15]
        return {"hot": hot, "buckets": bks}

    async def run(self) -> None:
        while True:
            try:
                self.poll_once()
                if self.snaps and self.report_due():
                    path = await asyncio.to_thread(self.write_report, **self._report_kwargs())
                    log.info("leader_intel.report", path=str(path))
            except Exception as exc:
                log.exception("leader_intel.error", error=type(exc).__name__)
            await asyncio.sleep(self.cfg.poll_s)


    def status(self) -> dict[str, Any]:
        """Small summary for the app's /status (``as_dict`` is the full picture)."""
        top = self.leaders()[:3]
        return {
            "snapshots": len(self.snaps),
            "sweeps": len(self.sweeps),
            "as_of": self.snaps[-1].ts.isoformat() if self.snaps else None,
            "top": [{"rank": r.rank, "username": r.username, "pnl": round(r.pnl)}
                    for r in top],
            "flags": len(self.flags()) if self.snaps else 0,
            "last_report": str(self.last_report_path) if self.last_report_path else None,
        }


# --------------------------------------------------------------------------------------
# Hot-hours sizing for the deep catcher (``Catcher(size_multiplier=...)``)
# --------------------------------------------------------------------------------------


class HotHoursConfig(BaseModel):
    """Scale deep catcher levels up when sweeps (the leaders' income) are running hot.

    multiplier = clamp(hour_mult x exchange_mult, floor, cap) where
      hour_mult     = 1 + hour_slope x (gift this ET hour-of-day / mean gift per observed
                      hour - 1), only once ``min_sweeps`` sweeps were seen in total and
                      ``min_hour_sweeps`` in this hour (else 1.0);
      exchange_mult = ``hot_exchange_mult`` if the exchange is in the top ``hot_top_n``
                      by sweep gift over the last ``hot_window_h`` hours, else 1.0.
    The catcher additionally clamps to its own ``deep_size_multiplier_max`` and every
    order stays under the risk manager's per-order / per-exchange caps.
    """

    model_config = ConfigDict(frozen=True)

    floor: float = 1.0  # never shrink below the configured size
    cap: float = 2.0
    hour_slope: float = 1.0
    min_sweeps: int = 20
    min_hour_sweeps: int = 3
    hot_top_n: int = 10
    hot_window_h: float = 3.0
    hot_exchange_mult: float = 1.5
    cache_s: float = 30.0  # recompute the hour/hot tables at most this often


class HotHoursSizer:
    """Callable ``(exchange_id, now) -> multiplier`` fed by ``flow_intel.FlowIntel``."""

    def __init__(self, flow: Any, config: HotHoursConfig | None = None) -> None:
        self._flow = flow
        self.cfg = config or HotHoursConfig()
        self._cached_at: datetime | None = None
        self._hour_mult: dict[int, float] = {}
        self._hot: frozenset[str] = frozenset()
        self.calls = 0

    def _refresh(self, now: datetime) -> None:
        if self._cached_at is not None and (
            0 <= (now - self._cached_at).total_seconds() < self.cfg.cache_s
        ):
            return
        self._cached_at = now
        stats = self._flow.stats
        by_hour = stats.by_hour_of_day()
        total = sum(s.count for s in by_hour.values())
        self._hour_mult = {}
        if total >= self.cfg.min_sweeps and by_hour:
            mean = sum(s.gift for s in by_hour.values()) / len(by_hour)
            if mean > 0:
                for h, s in by_hour.items():
                    if s.count < self.cfg.min_hour_sweeps:
                        continue
                    self._hour_mult[h] = 1.0 + self.cfg.hour_slope * (s.gift / mean - 1.0)
        hot = stats.hot_exchanges(self.cfg.hot_top_n, now=now, hours=self.cfg.hot_window_h)
        self._hot = frozenset(ex for ex, s in hot if s.gift > 0)

    def __call__(self, exchange_id: str, now: datetime) -> float:
        self.calls += 1
        self._refresh(now)
        m = self._hour_mult.get(now.astimezone(ET).hour, 1.0)
        if exchange_id in self._hot:
            m *= self.cfg.hot_exchange_mult
        if not math.isfinite(m):
            return 1.0
        return min(max(m, self.cfg.floor), self.cfg.cap)

    def status(self) -> dict[str, Any]:
        return {
            "cap": self.cfg.cap,
            "hour_mult": {h: round(m, 2) for h, m in sorted(self._hour_mult.items())},
            "hot_exchanges": sorted(self._hot),
            "calls": self.calls,
        }


def row_from(e: Any) -> LeaderRow | None:
    def g(*names: str) -> Any:
        for n in names:
            v = e.get(n) if isinstance(e, Mapping) else getattr(e, n, None)
            if v is not None and v != "":
                return v
        return None

    pid = g("profile_id", "profileId")
    rank = g("rank")
    if pid is None or rank is None:
        return None
    return LeaderRow(str(pid), g("username"), int(rank), float(g("pnl") or 0.0),
                     int(float(g("trades_count", "tradesCount") or 0)),
                     float(g("volume") or 0.0))


def build_leader_intel(*, leaderboard: Any | None, flow: Any | None, clock: Clock | None,
                       config: LeaderIntelConfig | None = None, mappings: Any | None = None,
                       report_dir: Path | None = None) -> LeaderIntel:
    """``leaderboard``: ``ops.leaderboard.LeaderboardSnapshotter`` (uses ``.latest``)."""
    labels: Callable[[str], str | None] | None = None
    if mappings is not None:
        def labels(ex: str) -> str | None:
            row = mappings.get(ex)
            return getattr(row, "title", None) if row is not None else None
    src = (lambda: leaderboard.latest) if leaderboard is not None else None
    return LeaderIntel(snapshot_source=src, flow=flow, clock=clock, config=config,
                       labels=labels, report_dir=report_dir)


# --------------------------------------------------------------------------------------
# Offline analysis from CSV exports (read-only)
# --------------------------------------------------------------------------------------


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def _levels(js: str) -> list[BookLevel]:
    out = []
    for pq in json.loads(js or "[]"):
        if isinstance(pq, Mapping):
            out.append(BookLevel(price=float(pq["price"]), quantity=float(pq["quantity"])))
        else:
            out.append(BookLevel(price=float(pq[0]), quantity=float(pq[1])))
    return out


def load_csv_dir(d: Path) -> dict[str, Any]:
    """trades.csv(ts,trade_id,exchange_id,market_id,price,quantity),
    books.csv(ts,exchange_id,market_id,bids,asks), fvs.csv(ts,exchange_id,p),
    leaderboard.csv(ts,rank,profile_id,username,pnl,trades_count,volume), optional
    fills.csv(order_id,exchange_id,market_id,side,price,quantity,executed_at) = OUR fills."""
    def rd(name: str) -> list[dict[str, str]]:
        p = d / name
        if not p.exists():
            return []
        with p.open() as fh:
            return list(csv.DictReader(fh))

    trades = [Print(r["exchange_id"], r["market_id"], float(r["price"]), float(r["quantity"]),
                    _ts(r["ts"]), None, r.get("trade_id") or None) for r in rd("trades.csv")]
    books = [OrderBook(exchange_id=r["exchange_id"], market_id=r["market_id"],
                       bids=_levels(r["bids"]), asks=_levels(r["asks"]),
                       received_at=_ts(r["ts"])) for r in rd("books.csv")]
    fv: dict[str, list[tuple[datetime, float]]] = {}
    for r in rd("fvs.csv"):
        fv.setdefault(r["exchange_id"], []).append((_ts(r["ts"]), float(r["p"])))
    for v in fv.values():
        v.sort()
    lb: dict[datetime, list[dict[str, str]]] = {}
    for r in rd("leaderboard.csv"):
        lb.setdefault(_ts(r["ts"]), []).append(r)
    fills = [Fill(fill_id=None, order_id=r.get("order_id") or None,
                  exchange_id=r["exchange_id"], market_id=r["market_id"],
                  side=Side(r["side"]), price=float(r["price"]),
                  quantity=float(r["quantity"]), executed_at=_ts(r["executed_at"]))
             for r in rd("fills.csv")]
    return {"trades": trades, "books": books, "fv": fv, "leaderboard": lb, "fills": fills}


def fair_lookup(fv: Mapping[str, Sequence[tuple[datetime, float]]]
                ) -> Callable[[str, datetime], float | None]:
    import bisect

    keys = {ex: [t for t, _ in v] for ex, v in fv.items()}

    def at(ex: str, ts: datetime) -> float | None:
        v = fv.get(ex)
        if not v:
            return None
        i = bisect.bisect_right(keys[ex], ts) - 1
        if i < 0 or (ts - v[i][0]) > timedelta(minutes=15):
            return None
        return v[i][1]

    return at


def analyze(data: Mapping[str, Any], *, config: FlowIntelConfig | None = None,
            lcfg: LeaderIntelConfig | None = None, labels: Callable[[str], str | None] | None
            = None, clock: Clock | None = None) -> tuple[ReplayResult, LeaderIntel]:
    lb: Mapping[datetime, list[dict[str, str]]] = data["leaderboard"]
    times = sorted(lb)
    res = replay(data["trades"], data["books"], config=config,
                 fair_at=fair_lookup(data["fv"]), mark_times=times,
                 fills=data.get("fills", ()))
    li = LeaderIntel(config=lcfg, labels=labels, clock=clock)
    li.sweeps = list(res.sweeps)
    for (ts, marks) in res.mark_series:
        li.observe(ts, lb[ts], marks)
    return res, li


def _mapping_labels() -> Callable[[str], str | None]:
    path = PROJECT_ROOT / "data" / "mappings" / "race_map.csv"
    titles: dict[str, str] = {}
    if path.exists():
        with path.open() as fh:
            for r in csv.DictReader(fh):
                if r.get("sig_exchange_id"):
                    titles[r["sig_exchange_id"]] = r.get("title") or ""
    return lambda ex: titles.get(ex)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Offline flow + leader intel over CSV exports")
    ap.add_argument("--csv-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    data = load_csv_dir(a.csv_dir)
    labels = _mapping_labels()

    class _At:
        def __init__(self, t: datetime) -> None:
            self.t = t

        def now(self) -> datetime:
            return self.t

        async def sleep_until(self, when: datetime) -> None:  # pragma: no cover
            return None

    end = max((p.ts for p in data["trades"]), default=datetime.now().astimezone())
    res, li = analyze(data, labels=labels, clock=_At(end))
    hot = res.stats.hot_exchanges(10, now=end, hours=48)
    bks = sorted((b for b in res.buckets.buckets() if b.competitor >= 1),
                 key=lambda b: -b.competitor)[:20]
    hours = res.stats.hourly_series()
    extra = ["## Sweeps by hour (ET)", "", "| Hour | Sweeps | Shares | Gift |", "|---|---|---|---|"]
    for h, st in hours.items():
        extra.append(f"| {h.strftime('%H:00')} | {st.count} | {st.shares:,.0f} | "
                     f"{st.gift:,.0f} |")
    text = li.render_report(hot=hot, buckets=bks, extra="\n".join(extra))
    if a.out:
        a.out.write_text(text)
    else:
        print(text)
    if a.json:
        payload = li.as_dict()
        payload["sweeps_by_hour"] = {h.isoformat(): s.as_dict() for h, s in hours.items()}
        payload["hot"] = [(ex, s.as_dict()) for ex, s in hot]
        payload["sweep_count"] = len(res.sweeps)
        a.json.write_text(json.dumps(payload, indent=1, default=str))


if __name__ == "__main__":  # pragma: no cover
    main()
