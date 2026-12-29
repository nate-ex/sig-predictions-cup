"""Structured outputs of the intelligence agents.

These pydantic models are sent to Claude as JSON schemas (structured outputs), so every
field is REQUIRED and has no default, and numeric ranges are enforced by validators on
our side (clamping) rather than by schema constraints.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator


class ProposalKind(StrEnum):
    RISK_REDUCING = "risk_reducing"
    RISK_INCREASING = "risk_increasing"
    INFO = "info"


class ActionType(StrEnum):
    """Machine-executable actions. Only risk-reducing ones exist; there is deliberately
    no 'enable', 'resize' or 'raise limit' action. Anything else is a written proposal."""

    NONE = "none"
    DISABLE_STRATEGY = "disable_strategy"
    DISABLE_BOT = "disable_bot"


def _clamp01(v: float) -> float:
    if v != v:  # NaN
        return 0.0
    return max(0.0, min(1.0, float(v)))


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: ProposalKind
    title: str
    rationale: str
    evidence: list[str]
    expected_impact_p_first: str
    worst_case_loss: str
    how_to_undo: str
    confidence: float
    urgency: Literal["low", "medium", "high"]
    action: ActionType
    action_target: str

    @field_validator("confidence")
    @classmethod
    def _clamp_confidence(cls, v: float) -> float:
        return _clamp01(v)


class PositionVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exchange_id: str
    title: str
    verdict: Literal["cut", "hold", "add"]
    reason: str
    confidence: float

    @field_validator("confidence")
    @classmethod
    def _clamp_confidence(cls, v: float) -> float:
        return _clamp01(v)


class Opportunity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rank: int
    kind: Literal["fv_edge", "dr_consistency", "lead_lag", "venue_disagreement", "other"]
    exchange_ids: list[str]
    description: str
    est_edge_cents: float
    est_size_shares: int
    capturing_strategy: str
    confidence: float
    caveats: str

    @field_validator("confidence")
    @classmethod
    def _clamp_confidence(cls, v: float) -> float:
        return _clamp01(v)


class StrategyFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: str
    finding: str
    severity: Literal["info", "watch", "problem"]


class CompetitorNote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str
    rank: int
    observation: str


class AgentOutput(BaseModel):
    """Fields every agent returns."""

    model_config = ConfigDict(extra="forbid")

    summary: str
    actionable: bool
    proposals: list[Proposal]


class PositionReviewOutput(AgentOutput):
    positions: list[PositionVerdict]


class ScoutOutput(AgentOutput):
    opportunities: list[Opportunity]


class AnalystOutput(AgentOutput):
    strategy_findings: list[StrategyFinding]
    market_maker_notes: list[str]
    data_gaps: list[str]


class IntelOutput(AgentOutput):
    field_summary: str
    notable_competitors: list[CompetitorNote]


class ActionOutcome(BaseModel):
    agent: str
    proposal_title: str
    action: ActionType
    target: str
    executed: bool
    detail: str
