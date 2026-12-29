"""Agent base class and the single-run pipeline.

One run = build a data snapshot from read-only Postgres -> (skip if there is nothing to
analyse) -> reserve worst-case cost against the daily budget -> one structured Claude call
-> hand any machine-executable proposal to the ActionGateway -> write the report files ->
Telegram for anything actionable. A failure anywhere is recorded and never propagates
beyond the run.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, ClassVar

import structlog

from sigcup.agents.analytics import MarketMeta
from sigcup.agents.budget import BudgetExceeded, BudgetLedger, worst_case_cost
from sigcup.agents.config import AgentsConfig, Tier
from sigcup.agents.datasource import AgentDataSource
from sigcup.agents.gateway import ActionGateway
from sigcup.agents.llm import LLMBilledError, LLMClient, LLMError, LLMRequest
from sigcup.agents.models import AgentOutput
from sigcup.agents.sinks import ReportSink, RunRecord, TelegramSink
from sigcup.core.clock import ET

log = structlog.get_logger(__name__)


@dataclass
class Snapshot:
    sections: dict[str, Any] = field(default_factory=dict)
    skip_reason: str | None = None

    def render(self, max_chars: int) -> str:
        parts = []
        for name, value in self.sections.items():
            body = value if isinstance(value, str) else json.dumps(
                value, default=str, separators=(",", ":"))
            parts.append(f"### {name}\n{body}")
        text = "\n\n".join(parts)
        if len(text) > max_chars:
            cut = len(text) - max_chars
            text = (text[:max_chars]
                    + f"\n\n[SNAPSHOT TRUNCATED: {cut:,} characters omitted by the per-run "
                    "context cap; conclusions about omitted rows are not possible]")
        return text


@dataclass
class AgentDeps:
    config: AgentsConfig
    ds: AgentDataSource
    llm: LLMClient | None
    budget: BudgetLedger
    gateway: ActionGateway
    reports: ReportSink
    telegram: TelegramSink
    static_context: str
    meta: dict[str, MarketMeta]
    now: Callable[[], datetime] = field(default=lambda: datetime.now(ET))


@dataclass
class RunResult:
    record: RunRecord
    prompt_chars: int
    telegram_text: str | None
    report_path: str | None


class Agent(ABC):
    name: ClassVar[str]
    output_type: ClassVar[type[AgentOutput]]
    instructions: ClassVar[str]

    @abstractmethod
    async def build_snapshot(self, deps: AgentDeps, now: datetime) -> Snapshot: ...


async def run_agent(agent: Agent, deps: AgentDeps, *, dry_run: bool = False,
                    tier: Tier | None = None) -> RunResult:
    cfg = deps.config
    spec = cfg.spec(agent.name)
    use_tier: Tier = tier or spec.tier
    model = cfg.model_for(use_tier)
    effort = "high" if use_tier == "deep" else spec.effort
    max_tokens = max(spec.max_tokens, 24_000) if use_tier == "deep" else spec.max_tokens
    now = deps.now()
    rec = RunRecord(agent=agent.name, started_at=now, model=model, dry_run=dry_run,
                    context_chars=0)
    prompt_chars = 0
    try:
        snap = await agent.build_snapshot(deps, now)
        user = (f"Snapshot time: {now.astimezone(ET).strftime('%Y-%m-%d %H:%M:%S ET')}\n"
                f"Agent: {agent.name}\n\n" + snap.render(spec.max_context_chars))
        rec.context_chars = len(user)
        prompt_chars = len(deps.static_context) + len(agent.instructions) + len(user)
        if snap.skip_reason:
            rec.skipped = snap.skip_reason
        elif deps.llm is None:
            rec.skipped = "no LLM client configured"
        else:
            worst = worst_case_cost(model, prompt_chars, max_tokens)
            deps.budget.reserve(worst)
            try:
                res = await deps.llm.complete(LLMRequest(
                    model=model, static_system=deps.static_context,
                    agent_system=agent.instructions, user=user,
                    output_type=agent.output_type, max_tokens=max_tokens, effort=effort))
            except LLMBilledError as exc:
                rec.cost_usd = deps.budget.record(agent.name, exc.model, exc.usage, worst)
                raise
            except BaseException:
                deps.budget.release(worst)
                raise
            rec.model = res.model
            rec.cost_usd = deps.budget.record(agent.name, res.model, res.usage, worst)
            rec.input_tokens = res.usage.input_tokens
            rec.output_tokens = res.usage.output_tokens
            rec.cache_read_tokens = res.usage.cache_read_input_tokens
            rec.cache_write_tokens = res.usage.cache_creation_input_tokens
            assert isinstance(res.parsed, AgentOutput)
            rec.output = res.parsed
            may_act = cfg.agent_may_act(agent.name)
            for p in res.parsed.proposals:
                outcome = deps.gateway.handle(agent.name, p, may_act=may_act, dry_run=dry_run)
                if outcome is not None:
                    rec.actions.append(outcome)
    except BudgetExceeded as exc:
        rec.error = str(exc)
    except LLMError as exc:
        rec.error = f"Claude call failed: {exc}"
    except Exception as exc:  # an agent bug must never take down the runner
        rec.error = f"{type(exc).__name__}: {exc}"[:500]
        log.exception("agents.run_failed", agent=agent.name)
    try:
        rec.budget_left_usd = deps.budget.remaining()
    except OSError:
        rec.budget_left_usd = None

    report_path: str | None = None
    telegram_text: str | None = None
    try:
        report_path = str(deps.reports.write(rec))
    except OSError as exc:
        log.error("agents.report_write_failed", agent=agent.name, error=str(exc))
    try:
        telegram_text = await deps.telegram.maybe_send(rec)
    except Exception as exc:
        log.error("agents.telegram_failed", agent=agent.name, error=type(exc).__name__)
    log.info("agents.run", agent=agent.name, model=rec.model, dry_run=dry_run,
             skipped=rec.skipped, error=rec.error, cost_usd=round(rec.cost_usd, 4),
             proposals=len(rec.output.proposals) if rec.output else 0)
    return RunResult(record=rec, prompt_chars=prompt_chars, telegram_text=telegram_text,
                     report_path=report_path)
