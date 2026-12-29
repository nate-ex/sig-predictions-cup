"""Probe results model and the plain-English report writer.

``ProbeResult`` lives here (not in ``probes.py``) so the report renderer can be used
without importing the bot. ``probes.py`` re-exports it.

The report is written for Nate, a non-engineer: per probe it says what we asked, what we
did, what happened, and what it means for strategy.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sigcup.core.clock import ET
from sigcup.core.config import PROJECT_ROOT

REPORT_PATH = PROJECT_ROOT / "reports" / "probe-results-2026-10-01.md"
PAPER_MARK = "paper — not real"


class ProbeStatus(StrEnum):
    OK = "ok"
    SKIPPED = "skipped"
    FAILED = "failed"


class ProbeResult(BaseModel):
    """Structured outcome of one probe. Saved via the injected storage callback."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str  # "P0".."P8"
    question: str
    method: str
    observations: dict[str, Any] = Field(default_factory=dict)
    answer: str = ""
    implication_for_strategy: str = ""
    cost: float = 0.0  # SUSQies actually spent on fills (excludes nothing; P1 should be 0)
    status: ProbeStatus
    notes: list[str] = Field(default_factory=list)
    paper: bool = False  # True: run in paper mode, observations are not real
    incident: bool = False  # True: this probe triggered the incident procedure
    started_at: datetime | None = None
    finished_at: datetime | None = None


_STATUS_WORDS = {
    ProbeStatus.OK: "Done",
    ProbeStatus.SKIPPED: "Skipped",
    ProbeStatus.FAILED: "FAILED",
}


def _fmt_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:,.4f}".rstrip("0").rstrip(".") if value != int(value) else f"{value:,.0f}"
    if isinstance(value, datetime):
        return value.astimezone(ET).strftime("%H:%M:%S ET")
    if isinstance(value, dict | list):
        return "`" + json.dumps(value, default=str, sort_keys=True) + "`"
    return str(value)


def _fmt_time(ts: datetime | None) -> str:
    return ts.astimezone(ET).strftime("%H:%M:%S ET") if ts else "n/a"


def render_report(
    results: Sequence[ProbeResult],
    *,
    generated_at: datetime,
    budget: float,
) -> str:
    """Render the plain-English markdown report."""
    paper = any(r.paper for r in results)
    total_cost = sum(r.cost for r in results)
    lines: list[str] = [
        "# Probe Results, 2026-10-01",
        "",
        f"*Generated {_fmt_time(generated_at)}. Mode: "
        f"{'PAPER (' + PAPER_MARK + ')' if paper else 'LIVE'}.*",
        "",
        "Probes are tiny, careful experiments we ran right after the open to learn how the "
        "SIG platform really behaves. Each one asks a single question. Every order was a "
        "limit order with a short expiry and went through the risk manager.",
        "",
        "## Summary",
        "",
        "| Probe | Question | Result | Cost (SUSQies) |",
        "|---|---|---|---|",
    ]
    for r in results:
        status = _STATUS_WORDS[r.status] + (" (paper)" if r.paper else "")
        if r.incident:
            status += ", incident raised"
        lines.append(f"| {r.id} | {r.question} | {status} | {r.cost:,.2f} |")
    lines += [
        "",
        f"Total spent: **{total_cost:,.2f}** of the {budget:,.0f} SUSQie probe budget "
        "(the P1 reservation test is a separate approved exception, D2, and is designed "
        "to cost nothing).",
        "",
    ]
    if any(r.incident for r in results):
        lines += [
            "> **Incident:** at least one probe saw something unexpected. All probe orders "
            "were cancelled, the remaining probes were stopped, and a critical alert was "
            "sent. Nothing resumes until we understand the cause.",
            "",
        ]
    for r in results:
        lines += [
            f"## {r.id}: {r.question}",
            "",
            f"**Status:** {_STATUS_WORDS[r.status]}"
            + (f" ({PAPER_MARK})" if r.paper else "")
            + f". Ran {_fmt_time(r.started_at)} to {_fmt_time(r.finished_at)}. "
            f"Cost: {r.cost:,.2f} SUSQies.",
            "",
            f"**What we did:** {r.method}",
            "",
            f"**What happened:** {r.answer or 'No answer (see notes).'}",
            "",
            f"**What it means for strategy:** {r.implication_for_strategy or 'n/a'}",
            "",
        ]
        if r.observations:
            lines.append("<details><summary>Raw observations</summary>")
            lines.append("")
            for key in sorted(r.observations):
                lines.append(f"- {key}: {_fmt_value(r.observations[key])}")
            lines.append("")
            lines.append("</details>")
            lines.append("")
        if r.notes:
            lines.append("**Notes:**")
            lines.append("")
            lines += [f"- {n}" for n in r.notes]
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_report(
    results: Sequence[ProbeResult],
    *,
    generated_at: datetime,
    budget: float,
    path: Path = REPORT_PATH,
) -> Path:
    """Write the report to ``path`` (default ``reports/probe-results-2026-10-01.md``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(results, generated_at=generated_at, budget=budget))
    return path
