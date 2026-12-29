"""Output sinks: append-only markdown report per agent per day, a JSONL record of every
run, a daily file of risk-increasing proposals for Nate, and plain-text Telegram
summaries for anything actionable. Agents write FILES only (never the live database)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from sigcup.agents.models import (
    ActionOutcome,
    AgentOutput,
    AnalystOutput,
    IntelOutput,
    PositionReviewOutput,
    Proposal,
    ProposalKind,
    ScoutOutput,
)
from sigcup.core.clock import ET


@dataclass
class RunRecord:
    agent: str
    started_at: datetime
    model: str
    dry_run: bool
    context_chars: int
    output: AgentOutput | None = None
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    skipped: str | None = None
    error: str | None = None
    actions: list[ActionOutcome] = field(default_factory=list)
    budget_left_usd: float | None = None


def _day(ts: datetime) -> str:
    return ts.astimezone(ET).strftime("%Y-%m-%d")


def _et(ts: datetime) -> str:
    return ts.astimezone(ET).strftime("%H:%M ET")


def _md(s: str) -> str:
    return s.replace("|", "/").replace("\n", " ")


def format_proposal_md(p: Proposal) -> str:
    lines = [
        f"- **[{p.kind.value}] {p.title}** (confidence {p.confidence:.2f}, urgency {p.urgency}"
        + (f", action `{p.action.value}:{p.action_target}`" if p.action.value != "none" else "")
        + ")",
        f"  - Why: {p.rationale}",
    ]
    for e in p.evidence:
        lines.append(f"  - Evidence: {e}")
    lines += [
        f"  - Impact on P(1st): {p.expected_impact_p_first}",
        f"  - Worst case: {p.worst_case_loss}",
        f"  - Undo: {p.how_to_undo}",
    ]
    return "\n".join(lines)


def _specific_md(out: AgentOutput) -> list[str]:
    lines: list[str] = []
    if isinstance(out, ScoutOutput) and out.opportunities:
        lines += ["", "| # | kind | exchanges | edge (c) | size | strategy | conf | note |",
                  "|---|---|---|---|---|---|---|---|"]
        for o in sorted(out.opportunities, key=lambda o: o.rank):
            lines.append(f"| {o.rank} | {o.kind} | {', '.join(o.exchange_ids)} | "
                         f"{o.est_edge_cents:.1f} | {o.est_size_shares} | "
                         f"{_md(o.capturing_strategy)} | {o.confidence:.2f} | "
                         f"{_md(o.description)} ({_md(o.caveats)}) |")
    if isinstance(out, PositionReviewOutput) and out.positions:
        lines += ["", "| exchange | position | verdict | conf | reason |", "|---|---|---|---|---|"]
        for v in out.positions:
            lines.append(f"| {v.exchange_id} | {_md(v.title)} | **{v.verdict}** | "
                         f"{v.confidence:.2f} | {_md(v.reason)} |")
    if isinstance(out, AnalystOutput):
        for f in out.strategy_findings:
            lines.append(f"- [{f.severity}] **{f.strategy}**: {f.finding}")
        for n in out.market_maker_notes:
            lines.append(f"- Market maker: {n}")
        for g in out.data_gaps:
            lines.append(f"- Data gap: {g}")
    if isinstance(out, IntelOutput):
        lines.append(f"- Field: {out.field_summary}")
        for c in out.notable_competitors:
            lines.append(f"- #{c.rank} {c.username}: {c.observation}")
    return lines


def format_run_md(rec: RunRecord) -> str:
    head = (f"\n## {_et(rec.started_at)} · {rec.agent}"
            + (" · DRY RUN" if rec.dry_run else "")
            + f"\n\n_model {rec.model} · context {rec.context_chars:,} chars · "
            f"tokens in {rec.input_tokens:,} (cache read {rec.cache_read_tokens:,}, "
            f"write {rec.cache_write_tokens:,}) out {rec.output_tokens:,} · "
            f"cost ${rec.cost_usd:.4f}"
            + (f" · budget left ${rec.budget_left_usd:.2f}" if rec.budget_left_usd is not None
               else "") + "_\n")
    lines = [head]
    if rec.skipped:
        lines.append(f"Skipped: {rec.skipped}")
    if rec.error:
        lines.append(f"ERROR: {rec.error}")
    out = rec.output
    if out is not None:
        lines.append(f"**Summary:** {out.summary}")
        lines += _specific_md(out)
        if out.proposals:
            lines.append("\n**Proposals**")
            lines += [format_proposal_md(p) for p in out.proposals]
    for a in rec.actions:
        lines.append(f"- Gateway: `{a.action.value}:{a.target}` -> "
                     f"{'EXECUTED' if a.executed else 'not executed'} ({a.detail})")
    return "\n".join(lines) + "\n"


def _jsonable(rec: RunRecord) -> dict[str, Any]:
    return {
        "agent": rec.agent, "started_at": rec.started_at.isoformat(), "model": rec.model,
        "dry_run": rec.dry_run, "context_chars": rec.context_chars,
        "cost_usd": rec.cost_usd, "input_tokens": rec.input_tokens,
        "output_tokens": rec.output_tokens, "cache_read_tokens": rec.cache_read_tokens,
        "cache_write_tokens": rec.cache_write_tokens, "skipped": rec.skipped,
        "error": rec.error,
        "output": rec.output.model_dump(mode="json") if rec.output is not None else None,
        "actions": [a.model_dump(mode="json") for a in rec.actions],
    }


class ReportSink:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def md_path(self, agent: str, ts: datetime) -> Path:
        return self.directory / f"{agent}-{_day(ts)}.md"

    def write(self, rec: RunRecord) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        p = self.md_path(rec.agent, rec.started_at)
        new = not p.exists()
        with open(p, "a", encoding="utf-8") as f:
            if new:
                f.write(f"# Agent log: {rec.agent}, {_day(rec.started_at)}\n\n"
                        "_Append-only. Written by the AI intelligence agents; proposals "
                        "only, nothing here was traded by an LLM._\n")
            f.write(format_run_md(rec))
        with open(self.directory / f"{rec.agent}-{_day(rec.started_at)}.jsonl", "a",
                  encoding="utf-8") as f:
            f.write(json.dumps(_jsonable(rec), default=str) + "\n")
        risky = [x for x in (rec.output.proposals if rec.output else [])
                 if x.kind is ProposalKind.RISK_INCREASING]
        if risky and not rec.dry_run:
            pp = self.directory / f"proposals-for-nate-{_day(rec.started_at)}.md"
            newp = not pp.exists()
            with open(pp, "a", encoding="utf-8") as f:
                if newp:
                    f.write(f"# Risk-increasing proposals for Nate, {_day(rec.started_at)}\n\n"
                            "_Nothing here is active. Each needs Nate's explicit approval._\n")
                f.write(f"\n## {_et(rec.started_at)} · from {rec.agent}\n\n")
                f.write("\n".join(format_proposal_md(x) for x in risky) + "\n")
        return p


# --------------------------------------------------------------------------------------
# Telegram
# --------------------------------------------------------------------------------------


def is_alertworthy(p: Proposal, min_confidence: float) -> bool:
    if p.kind is ProposalKind.INFO:
        return p.urgency == "high" and p.confidence >= min_confidence
    return p.confidence >= min_confidence or p.urgency == "high"


def format_telegram(rec: RunRecord, proposals: Sequence[Proposal],
                    actions: Sequence[ActionOutcome]) -> str:
    out = rec.output
    lines = [f"[AI agent: {rec.agent}] {_et(rec.started_at)}"]
    if out is not None:
        lines.append(out.summary.strip())
    for a in actions:
        if a.executed:
            lines.append(f"\nAUTO ACTION (risk-reducing): {a.action.value} {a.target}. "
                         f"{a.detail}")
    for i, p in enumerate(proposals, 1):
        tag = {"risk_reducing": "REDUCE RISK", "risk_increasing": "NEEDS YOUR APPROVAL",
               "info": "FYI"}[p.kind.value]
        lines += [
            "",
            f"{i}. {tag}: {p.title} (confidence {p.confidence:.0%})",
            f"Why: {p.rationale}",
            f"Impact on P(1st): {p.expected_impact_p_first}",
            f"Worst case: {p.worst_case_loss}",
            f"Undo: {p.how_to_undo}",
        ]
    lines.append(f"\nFull log: reports/agents/{rec.agent}-{_day(rec.started_at)}.md")
    return "\n".join(lines)


def proposal_key(agent: str, p: Proposal) -> str:
    norm = " ".join(p.title.lower().split())
    return hashlib.sha1(f"{agent}|{p.kind.value}|{norm}".encode()).hexdigest()[:16]


class TelegramSink:
    """Sends actionable summaries; mutes identical proposal titles for ``dedupe``."""

    def __init__(self, send: Callable[[str], Awaitable[None]] | None, *,
                 min_confidence: float = 0.6, dedupe: timedelta = timedelta(hours=6),
                 now: Callable[[], datetime] | None = None) -> None:
        self._send = send
        self._min_conf = min_confidence
        self._dedupe = dedupe
        self._now = now or (lambda: datetime.now(ET))
        self._sent: dict[str, datetime] = {}

    def select(self, rec: RunRecord) -> tuple[list[Proposal], list[ActionOutcome]]:
        now = self._now()
        props: list[Proposal] = []
        for p in rec.output.proposals if rec.output else []:
            if not is_alertworthy(p, self._min_conf):
                continue
            k = proposal_key(rec.agent, p)
            last = self._sent.get(k)
            if last is not None and now - last < self._dedupe:
                continue
            props.append(p)
        acts = [a for a in rec.actions if a.executed]
        return props, acts

    async def maybe_send(self, rec: RunRecord) -> str | None:
        """Returns the message text if one was (or, in dry run, would be) sent."""
        props, acts = self.select(rec)
        if not props and not acts:
            return None
        text = format_telegram(rec, props, acts)
        if rec.dry_run or self._send is None:
            return text
        await self._send(text)
        now = self._now()
        for p in props:
            self._sent[proposal_key(rec.agent, p)] = now
        return text
