"""Plain-English post-run report for the opening sniper.

Written to ``reports/sniper-report-2026-10-01.md`` at 12:15 ET (or when the sniper
stops), for a non-engineer reader.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from sigcup.core.clock import ET


@dataclass(frozen=True)
class OrderLine:
    exchange_id: str
    title: str
    side: str  # "YES" / "NO"
    price: float  # side-relative cost per share
    quantity: int
    key: str
    status: str
    fair_value: float | None  # YES terms
    edge: float | None  # side-relative
    error_code: str | None = None


@dataclass(frozen=True)
class FillLine:
    exchange_id: str
    title: str
    side: str
    price: float  # side-relative cost per share
    quantity: float
    cost: float
    edge: float | None
    markout_5m: float | None
    markout_now: float | None


@dataclass
class SniperSummary:
    started_at: datetime
    ended_at: datetime
    mode_note: str = ""
    stop_reason: str = "window ended"
    opened_at: datetime | None = None  # first time SIG accepted an order
    not_open_attempts: int = 0
    orders: list[OrderLine] = field(default_factory=list)
    fills: list[FillLine] = field(default_factory=list)
    rejections: Counter[str] = field(default_factory=Counter)
    alerts: list[str] = field(default_factory=list)
    budget: float = 0.0
    committed: float = 0.0
    candidates_at_open: int = 0

    @property
    def filled_cost(self) -> float:
        return sum(f.cost for f in self.fills)

    @property
    def filled_shares(self) -> float:
        return sum(f.quantity for f in self.fills)

    @property
    def avg_edge(self) -> float | None:
        num = sum(f.edge * f.quantity for f in self.fills if f.edge is not None)
        den = sum(f.quantity for f in self.fills if f.edge is not None)
        return num / den if den else None

    @property
    def expected_profit(self) -> float:
        return sum(f.edge * f.quantity for f in self.fills if f.edge is not None)

    @property
    def mean_markout_5m(self) -> float | None:
        m = [f.markout_5m for f in self.fills if f.markout_5m is not None]
        return sum(m) / len(m) if m else None

    @property
    def mean_markout_now(self) -> float | None:
        m = [f.markout_now for f in self.fills if f.markout_now is not None]
        return sum(m) / len(m) if m else None


def _c(p: float | None) -> str:
    """Price as cents, e.g. 0.415 -> '41.5¢'."""
    if p is None:
        return "n/a"
    return f"{p * 100:.1f}¢"


def _pts(x: float | None) -> str:
    """Probability difference in points, signed, e.g. +0.052 -> '+5.2 pts'."""
    if x is None:
        return "n/a"
    return f"{x * 100:+.1f} pts"


def _t(ts: datetime | None) -> str:
    return ts.astimezone(ET).strftime("%H:%M:%S ET") if ts else "n/a"


def _cell(s: str) -> str:
    return s.replace("|", "/")


def render_report(s: SniperSummary) -> str:
    sent = [o for o in s.orders if o.status not in ("rejected", "risk_rejected")]
    lines: list[str] = []
    lines.append("# Opening sniper report, 2026-10-01")
    lines.append("")
    lines.append(
        f"Window: {_t(s.started_at)} to {_t(s.ended_at)}. Stopped because: {s.stop_reason}."
    )
    if s.mode_note:
        lines.append(f"Mode: {s.mode_note}.")
    lines.append("")
    lines.append("## The short version")
    lines.append("")
    if s.opened_at:
        lines.append(f"- SIG started accepting our orders at {_t(s.opened_at)}.")
    else:
        lines.append("- SIG never accepted an order from the sniper.")
    if s.not_open_attempts:
        lines.append(
            f"- Before that, {s.not_open_attempts} attempt(s) were refused as "
            "\"market not open yet\" and retried."
        )
    lines.append(
        f"- We sent {len(sent)} order(s) and {len(s.orders) - len(sent)} more were turned "
        f"down. {len(s.fills)} fill(s) for {s.filled_shares:,.0f} shares, costing "
        f"{s.filled_cost:,.0f} SUSQies (budget {s.budget:,.0f})."
    )
    lines.append(
        f"- Average edge on what filled: {_pts(s.avg_edge)} (how much cheaper we bought "
        "than our fair value). Expected profit if our fair values are right: "
        f"{s.expected_profit:,.0f} SUSQies."
    )
    lines.append(
        f"- Early markouts (did SIG's price move our way after we bought?): 5-minute "
        f"average {_pts(s.mean_markout_5m)}, latest {_pts(s.mean_markout_now)}. Positive "
        "is good; below -3 pts across 10+ fills would mean someone smarter is on the other "
        "side, and the sniper stops itself."
    )
    lines.append("")
    lines.append("## Rejections by reason")
    lines.append("")
    if s.rejections:
        for reason, n in s.rejections.most_common():
            lines.append(f"- {reason}: {n}")
    else:
        lines.append("- none")
    lines.append("")
    lines.append("## Top 10 fills (by size of expected profit)")
    lines.append("")
    if s.fills:
        lines.append(
            "| # | Market | Bought | Price | Shares | Cost | Edge | 5-min markout |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        top = sorted(s.fills, key=lambda f: (f.edge or 0.0) * f.quantity, reverse=True)[:10]
        for i, f in enumerate(top, 1):
            lines.append(
                f"| {i} | {_cell(f.title)} | {f.side} | {_c(f.price)} | {f.quantity:,.0f} | "
                f"{f.cost:,.0f} | {_pts(f.edge)} | {_pts(f.markout_5m)} |"
            )
    else:
        lines.append("No fills.")
    lines.append("")
    if s.alerts:
        lines.append("## Alerts raised")
        lines.append("")
        for a in s.alerts:
            lines.append(f"- {a}")
        lines.append("")
    lines.append("## Glossary")
    lines.append("")
    lines.append("- **Edge:** our fair value minus the price we paid, in probability points.")
    lines.append(
        "- **Markout:** how SIG's mid price moved from when we decided to buy, from our "
        "point of view (the spread we paid on purpose is not counted)."
    )
    lines.append("- **Fill:** an order (or part of one) that actually traded.")
    lines.append("")
    return "\n".join(lines)


def write_report(s: SniperSummary, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(s), encoding="utf-8")
    return path
