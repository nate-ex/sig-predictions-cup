"""Settings for the LLM intelligence agents (env prefix ``SIGCUP_AGENTS_``, read from .env).

Agents ANALYSE and PROPOSE. They never sit in the order path. The only thing an agent may
do on its own is a risk-reducing action from ``ActionGateway``'s allow-list, and only if
that agent's auto-action flag is on (all OFF by default).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from sigcup.core.config import PROJECT_ROOT

Tier = Literal["fast", "deep"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]

AGENT_NAMES = ("position_reviewer", "opportunity_scout", "strategy_analyst", "competitor_intel")


class AgentSpec(BaseModel):
    """Per-agent schedule and per-run caps."""

    model_config = ConfigDict(frozen=True)

    interval_s: float
    tier: Tier = "fast"
    effort: Effort = "medium"
    max_tokens: int = 12_000  # per-run output cap (thinking + JSON)
    max_context_chars: int = 60_000  # per-run input cap for the data snapshot
    auto_actions: bool = False  # may this agent trigger allow-listed risk-reducing actions?


def _default_specs() -> dict[str, AgentSpec]:
    return {
        "position_reviewer": AgentSpec(interval_s=30 * 60),
        "opportunity_scout": AgentSpec(interval_s=15 * 60),
        "strategy_analyst": AgentSpec(interval_s=60 * 60, max_context_chars=70_000),
        "competitor_intel": AgentSpec(interval_s=60 * 60, effort="low", max_tokens=8_000),
    }


class AgentsConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"), env_file_encoding="utf-8", extra="ignore",
        env_prefix="SIGCUP_AGENTS_",
    )

    # Models: fast tier for the frequent runs, deep tier for the daily deep review.
    fast_model: str = "claude-sonnet-5-5"
    deep_model: str = "claude-opus-5-5"
    # Server-side refusal fallback (beta). Turn off if the API rejects it.
    use_fallbacks: bool = True

    # Cost control. The ledger is per ET calendar day and survives restarts.
    daily_budget_usd: float = 15.0
    # A run is refused if spent + this run's worst case would exceed the daily budget.

    # Read-only Postgres (the live app's database; agents never write to it).
    database_url: str = "postgresql://sigcup:sigcup@127.0.0.1:5433/sigcup"
    db_statement_timeout_ms: int = 15_000

    reports_dir: Path = PROJECT_ROOT / "reports" / "agents"
    mapping_path: Path = PROJECT_ROOT / "data" / "mappings" / "race_map.csv"

    # Telegram: send only actionable items; identical titles are muted for this long.
    telegram_enabled: bool = True
    telegram_dedupe_hours: float = 6.0
    telegram_min_confidence: float = 0.6

    # Risk-reducing auto-actions. Global switch AND per-agent flag must both be on.
    auto_actions_enabled: bool = True
    # Comma list of agents allowed to act (overrides AgentSpec.auto_actions when set).
    auto_action_agents: str = ""
    auto_reduce: bool = False  # position_reviewer's flag (spec: default OFF)
    action_min_confidence: float = 0.8
    max_actions_per_day: int = 3

    # Daily deep review (strategy_analyst on the deep model), ET wall-clock time.
    deep_review_time_et: str = "23:30"

    # Scout thresholds (YES-price units, 0.01 = 1 cent).
    min_edge: float = 0.02
    dr_buffer: float = 0.01
    venue_disagreement: float = 0.03
    lead_lag_min_move: float = 0.01

    specs: dict[str, AgentSpec] = Field(default_factory=_default_specs)

    def spec(self, name: str) -> AgentSpec:
        return self.specs[name]

    def model_for(self, tier: Tier) -> str:
        return self.deep_model if tier == "deep" else self.fast_model

    def agent_may_act(self, name: str) -> bool:
        if not self.auto_actions_enabled:
            return False
        if name == "position_reviewer":
            return self.auto_reduce
        listed = {a.strip() for a in self.auto_action_agents.split(",") if a.strip()}
        if listed:
            return name in listed
        return self.spec(name).auto_actions


def load_agents_config() -> AgentsConfig:
    return AgentsConfig()
