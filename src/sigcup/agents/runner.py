"""Agent registry, dependency wiring, and the scheduler.

``sigcup agents run`` -> ``AgentRunner.run_forever``: one process, independent of the
trading app, agents run one at a time on their intervals (staggered start), plus the daily
deep review (strategy_analyst on the deep model) at ``deep_review_time_et``. A failing
agent is logged and rescheduled; it never stops the runner.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

import structlog

from sigcup.agents.analytics import meta_from_mapping
from sigcup.agents.base import Agent, AgentDeps, RunResult, run_agent
from sigcup.agents.budget import BudgetLedger
from sigcup.agents.competitor_intel import CompetitorIntel
from sigcup.agents.config import AgentsConfig
from sigcup.agents.context import load_static_context
from sigcup.agents.datasource import PgDataSource
from sigcup.agents.gateway import ActionGateway, RiskStateControl
from sigcup.agents.llm import AnthropicLLM
from sigcup.agents.opportunity_scout import OpportunityScout
from sigcup.agents.position_reviewer import PositionReviewer
from sigcup.agents.sinks import ReportSink, TelegramSink
from sigcup.agents.strategy_analyst import StrategyAnalyst
from sigcup.core.clock import ET

log = structlog.get_logger(__name__)

AGENTS: dict[str, Callable[[], Agent]] = {
    "position_reviewer": PositionReviewer,
    "opportunity_scout": OpportunityScout,
    "strategy_analyst": StrategyAnalyst,
    "competitor_intel": CompetitorIntel,
}
STAGGER_S = {"opportunity_scout": 0, "strategy_analyst": 120, "position_reviewer": 240,
             "competitor_intel": 360}


@dataclass
class Wiring:
    deps: AgentDeps
    pg: PgDataSource
    telegram_close: Callable[[], object] | None

    async def aclose(self) -> None:
        await self.pg.close()
        if self.telegram_close is not None:
            res = self.telegram_close()
            if asyncio.iscoroutine(res):
                await res


def build_wiring(cfg: AgentsConfig, *, with_telegram: bool = True) -> Wiring:
    from sigcup.core.config import load_settings
    from sigcup.data.mapping import MappingTable
    from sigcup.ops.telegram import TelegramClient

    settings = load_settings()
    key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
    llm = AnthropicLLM(key, use_fallbacks=cfg.use_fallbacks) if key else None
    pg = PgDataSource(cfg.database_url, cfg.db_statement_timeout_ms)
    send = None
    close = None
    if with_telegram and cfg.telegram_enabled:
        tg = TelegramClient(settings.telegram_bot_token, settings.telegram_chat_id)
        if tg.configured:
            send = tg.send_message
            close = tg.aclose
    gateway = ActionGateway(RiskStateControl(settings.kill_switch_state_file),
                            min_confidence=cfg.action_min_confidence,
                            max_actions_per_day=cfg.max_actions_per_day)
    deps = AgentDeps(
        config=cfg, ds=pg, llm=llm,
        budget=BudgetLedger(cfg.reports_dir, cfg.daily_budget_usd),
        gateway=gateway, reports=ReportSink(cfg.reports_dir),
        telegram=TelegramSink(send, min_confidence=cfg.telegram_min_confidence,
                              dedupe=timedelta(hours=cfg.telegram_dedupe_hours)),
        static_context=load_static_context(),
        meta=meta_from_mapping(MappingTable.load(cfg.mapping_path).rows()),
    )
    return Wiring(deps=deps, pg=pg, telegram_close=close)


def _deep_due(now: datetime, hhmm: str, last_day: str | None) -> bool:
    h, m = (int(x) for x in hhmm.split(":"))
    local = now.astimezone(ET)
    day = local.strftime("%Y-%m-%d")
    return last_day != day and (local.hour, local.minute) >= (h, m)


class AgentRunner:
    def __init__(self, deps: AgentDeps, names: list[str] | None = None,
                 tick_s: float = 5.0) -> None:
        self.deps = deps
        self.agents = {n: AGENTS[n]() for n in (names or list(AGENTS))}
        self.tick_s = tick_s
        now = deps.now()
        self.next_due = {n: now + timedelta(seconds=STAGGER_S.get(n, 0)) for n in self.agents}
        # Don't fire the deep review immediately if the runner starts after the cutoff.
        self.deep_done_day: str | None = (
            now.astimezone(ET).strftime("%Y-%m-%d")
            if _deep_due(now, deps.config.deep_review_time_et, None) else None)

    async def tick(self) -> list[RunResult]:
        results: list[RunResult] = []
        now = self.deps.now()
        if "strategy_analyst" in self.agents and _deep_due(
                now, self.deps.config.deep_review_time_et, self.deep_done_day):
            self.deep_done_day = now.astimezone(ET).strftime("%Y-%m-%d")
            results.append(await self._run("strategy_analyst", deep=True))
        for name in sorted(self.agents, key=lambda n: self.next_due[n]):
            if self.deps.now() < self.next_due[name]:
                continue
            interval = self.deps.config.spec(name).interval_s
            self.next_due[name] = self.deps.now() + timedelta(seconds=interval)
            results.append(await self._run(name))
        return results

    async def _run(self, name: str, deep: bool = False) -> RunResult:
        return await run_agent(self.agents[name], self.deps, dry_run=False,
                               tier="deep" if deep else None)

    async def run_forever(self, stop: asyncio.Event | None = None) -> None:
        stop = stop or asyncio.Event()
        log.info("agents.runner_start", agents=list(self.agents),
                 budget_usd=self.deps.config.daily_budget_usd)
        while not stop.is_set():
            try:
                await self.tick()
            except Exception:  # pragma: no cover - run_agent already contains errors
                log.exception("agents.tick_failed")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=self.tick_s)
        log.info("agents.runner_stop")
