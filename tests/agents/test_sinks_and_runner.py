from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from sigcup.agents.base import AgentDeps
from sigcup.agents.models import ActionOutcome, ActionType, ProposalKind, ScoutOutput
from sigcup.agents.runner import AgentRunner, _deep_due
from sigcup.agents.sinks import (
    RunRecord,
    format_proposal_md,
    format_telegram,
    is_alertworthy,
    proposal_key,
)
from sigcup.ops.telegram import split_message
from tests.agents.fakes import NOW, FakeDataSource, FakeLLM, make_deps, proposal


def _rec(**kw: object) -> RunRecord:
    return RunRecord(agent="opportunity_scout", started_at=NOW, model="m", dry_run=False,
                     context_chars=10, **kw)  # type: ignore[arg-type]


def test_telegram_format_plain_english() -> None:
    p = proposal(ProposalKind.RISK_INCREASING, title="Enable lead-lag")
    out = ScoutOutput(summary="One idea.", actionable=True, proposals=[p], opportunities=[])
    act = ActionOutcome(agent="a", proposal_title="t", action=ActionType.DISABLE_BOT,
                        target="sniper", executed=True, detail="executed")
    text = format_telegram(_rec(output=out), [p], [act])
    assert text.startswith("[AI agent: opportunity_scout] 13:00 ET")
    for s in ("One idea.", "NEEDS YOUR APPROVAL: Enable lead-lag (confidence 90%)",
              "Impact on P(1st): +0.1pp", "Worst case: 0 SUSQies", "Undo: sigcup enable",
              "AUTO ACTION (risk-reducing): disable_bot sniper",
              "reports/agents/opportunity_scout-2026-10-01.md"):
        assert s in text
    assert all(len(c) <= 4096 for c in split_message(text * 50))


def test_alertworthy_rules() -> None:
    assert not is_alertworthy(proposal(ProposalKind.INFO, confidence=0.99), 0.6)
    assert is_alertworthy(proposal(ProposalKind.INFO, confidence=0.9, urgency="high"), 0.6)
    assert not is_alertworthy(proposal(ProposalKind.RISK_REDUCING, confidence=0.3), 0.6)
    assert is_alertworthy(proposal(ProposalKind.RISK_REDUCING, confidence=0.3,
                                   urgency="high"), 0.6)
    assert is_alertworthy(proposal(ProposalKind.RISK_INCREASING, confidence=0.7), 0.6)


def test_proposal_md_has_four_required_elements() -> None:
    md = format_proposal_md(proposal(ProposalKind.RISK_INCREASING))
    for s in ("Why:", "Impact on P(1st):", "Worst case:", "Undo:"):
        assert s in md


def test_proposal_key_normalises_title() -> None:
    a = proposal(title="Build  Lead-lag bot")
    b = proposal(title="build lead-lag BOT")
    assert proposal_key("x", a) == proposal_key("x", b)


@pytest.mark.parametrize(("hour", "last", "due"), [
    (23, None, True), (22, None, False), (23, "2026-10-01", False), (23, "2026-09-30", True)])
def test_deep_due(hour: int, last: str | None, due: bool) -> None:
    from sigcup.core.clock import ET
    now = datetime(2026, 10, 1, hour, 45, tzinfo=ET)
    assert _deep_due(now, "23:30", last) is due


async def test_runner_schedules_staggers_and_survives_errors(tmp_path: Path) -> None:
    clock = [NOW]
    deps: AgentDeps = make_deps(tmp_path, FakeDataSource(), FakeLLM())
    deps.now = lambda: clock[0]
    runner = AgentRunner(deps)
    # 13:00 ET start: only the scout is due immediately (others staggered).
    r = await runner.tick()
    assert [x.record.agent for x in r] == ["opportunity_scout"]
    assert r[0].record.skipped  # no data -> skipped, no LLM call
    clock[0] = NOW + timedelta(minutes=7)
    names = sorted(x.record.agent for x in await runner.tick())
    assert names == ["competitor_intel", "position_reviewer", "strategy_analyst"]
    # strategy_analyst ran against empty data but FakeLLM has no output -> error recorded,
    # runner keeps going.
    clock[0] = NOW + timedelta(minutes=16)
    assert [x.record.agent for x in await runner.tick()] == ["opportunity_scout"]
    assert await runner.tick() == []
