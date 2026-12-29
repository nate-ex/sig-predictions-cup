"""run_agent end to end with fakes: snapshot -> budget -> (fake) Claude -> gateway ->
report files -> Telegram. Plus AnthropicLLM request shape against a fake SDK client."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sigcup.agents.base import Snapshot, run_agent
from sigcup.agents.budget import Usage
from sigcup.agents.competitor_intel import CompetitorIntel
from sigcup.agents.config import AgentsConfig
from sigcup.agents.llm import AnthropicLLM, LLMError, LLMNoOutput, LLMRefusal, LLMRequest
from sigcup.agents.models import (
    ActionType,
    AnalystOutput,
    Opportunity,
    ProposalKind,
    ScoutOutput,
)
from sigcup.agents.opportunity_scout import OpportunityScout
from sigcup.agents.position_reviewer import PositionReviewer
from sigcup.agents.strategy_analyst import StrategyAnalyst
from tests.agents.fakes import (
    NOW,
    FakeControl,
    FakeDataSource,
    FakeLLM,
    Sent,
    book,
    fv,
    make_deps,
    meta,
    proposal,
)


def _scout_ds() -> FakeDataSource:
    return FakeDataSource(
        books=[book("1", 0.40, 0.48), book("2", 0.55, 0.63)],
        fvs=[fv("1", 0.52), fv("2", 0.47)],
        book_series=[book("1", 0.40, 0.48, ts=NOW - timedelta(minutes=5))],
        ext_series=[],
    )


def _scout_out(*proposals: Any) -> ScoutOutput:
    return ScoutOutput(
        summary="Two edges.", actionable=True, proposals=list(proposals),
        opportunities=[Opportunity(rank=1, kind="fv_edge", exchange_ids=["1"],
                                   description="buy yes", est_edge_cents=4.0,
                                   est_size_shares=100, capturing_strategy="sniper",
                                   confidence=0.7, caveats="none")])


async def test_scout_run_writes_report_and_sends_telegram(tmp_path: Path) -> None:
    sent = Sent()
    llm = FakeLLM(output=_scout_out(proposal(ProposalKind.RISK_INCREASING,
                                             title="Build lead-lag bot")))
    deps = make_deps(tmp_path, _scout_ds(), llm, sent=sent,
                     metas={"1": meta("1", "D"), "2": meta("2", "R")})
    res = await run_agent(OpportunityScout(), deps)
    rec = res.record
    assert rec.error is None and rec.skipped is None
    assert isinstance(rec.output, ScoutOutput)
    req = llm.requests[0]
    assert req.model == "claude-sonnet-5-5" and req.output_type is ScoutOutput
    assert req.static_system == "STATIC CONTEXT"
    assert "fv_edges" in req.user and '"exchange_id":"1"' in req.user
    assert rec.cost_usd == pytest.approx(Usage(1000, 500, 0, 4000).cost("claude-sonnet-5-5"))
    md = (tmp_path / "opportunity_scout-2026-10-01.md").read_text()
    assert "Two edges." in md and "Build lead-lag bot" in md
    assert (tmp_path / "proposals-for-nate-2026-10-01.md").exists()
    line = json.loads((tmp_path / "opportunity_scout-2026-10-01.jsonl").read_text())
    assert line["output"]["opportunities"][0]["est_edge_cents"] == 4.0
    assert len(sent.messages) == 1 and "NEEDS YOUR APPROVAL" in sent.messages[0]
    # Same proposal again inside the dedupe window: no second message.
    await run_agent(OpportunityScout(), deps)
    assert len(sent.messages) == 1


async def test_dry_run_sends_nothing_and_never_acts(tmp_path: Path) -> None:
    sent, control = Sent(), FakeControl()
    cfg = AgentsConfig(_env_file=None, reports_dir=tmp_path,  # type: ignore[call-arg]
                       auto_action_agents="opportunity_scout")
    p = proposal(ProposalKind.RISK_REDUCING, ActionType.DISABLE_STRATEGY, "sniper",
                 urgency="high")
    deps = make_deps(tmp_path, _scout_ds(), FakeLLM(output=_scout_out(p)), sent=sent,
                     control=control, cfg=cfg)
    res = await run_agent(OpportunityScout(), deps, dry_run=True)
    assert sent.messages == [] and control.disabled_strategies == []
    assert res.telegram_text is not None  # shown on the console instead
    assert res.record.actions[0].detail.startswith("dry run")
    assert not (tmp_path / "proposals-for-nate-2026-10-01.md").exists()


async def test_auto_action_executes_only_when_enabled(tmp_path: Path) -> None:
    p = proposal(ProposalKind.RISK_REDUCING, ActionType.DISABLE_STRATEGY, "sniper")
    control = FakeControl()
    deps = make_deps(tmp_path, _scout_ds(), FakeLLM(output=_scout_out(p)), control=control)
    res = await run_agent(OpportunityScout(), deps)  # default: auto-actions off
    assert control.disabled_strategies == [] and not res.record.actions[0].executed
    cfg = AgentsConfig(_env_file=None, reports_dir=tmp_path,  # type: ignore[call-arg]
                       auto_action_agents="opportunity_scout")
    sent = Sent()
    deps = make_deps(tmp_path, _scout_ds(), FakeLLM(output=_scout_out(p)), control=control,
                     cfg=cfg, sent=sent)
    res = await run_agent(OpportunityScout(), deps)
    assert control.disabled_strategies == ["sniper"] and res.record.actions[0].executed
    assert "AUTO ACTION" in sent.messages[0]


def test_position_reviewer_auto_reduce_default_off() -> None:
    cfg = AgentsConfig(_env_file=None, auto_action_agents="position_reviewer")  # type: ignore[call-arg]
    assert cfg.agent_may_act("position_reviewer") is False
    cfg2 = AgentsConfig(_env_file=None, auto_reduce=True)  # type: ignore[call-arg]
    assert cfg2.agent_may_act("position_reviewer") is True
    assert AgentsConfig(_env_file=None).agent_may_act("strategy_analyst") is False  # type: ignore[call-arg]


async def test_skip_without_data_makes_no_llm_call(tmp_path: Path) -> None:
    llm = FakeLLM()
    deps = make_deps(tmp_path, FakeDataSource(), llm)
    for agent in (PositionReviewer(), CompetitorIntel(), OpportunityScout()):
        res = await run_agent(agent, deps)
        assert res.record.skipped and res.record.cost_usd == 0
    assert llm.requests == []


async def test_budget_exhausted_blocks_call(tmp_path: Path) -> None:
    llm = FakeLLM(output=_scout_out())
    deps = make_deps(tmp_path, _scout_ds(), llm, cap=0.001)
    res = await run_agent(OpportunityScout(), deps)
    assert llm.requests == [] and res.record.error is not None
    assert "budget" in res.record.error


async def test_llm_errors_are_recorded_not_raised(tmp_path: Path) -> None:
    deps = make_deps(tmp_path, _scout_ds(), FakeLLM(error=LLMError("boom")))
    res = await run_agent(OpportunityScout(), deps)
    assert res.record.error == "Claude call failed: boom"
    assert deps.budget.summary()["spent_usd"] == 0  # reservation released
    billed = LLMRefusal(Usage(100, 10), "claude-sonnet-5-5", "refused")
    deps = make_deps(tmp_path, _scout_ds(), FakeLLM(error=billed))
    res = await run_agent(OpportunityScout(), deps)
    assert res.record.cost_usd > 0 and "refused" in (res.record.error or "")


async def test_agent_bug_is_contained(tmp_path: Path) -> None:
    class Broken(OpportunityScout):
        async def build_snapshot(self, deps: Any, now: Any) -> Snapshot:
            raise ZeroDivisionError("bug")

    res = await run_agent(Broken(), make_deps(tmp_path, _scout_ds(), FakeLLM()))
    assert res.record.error is not None and "ZeroDivisionError" in res.record.error
    assert res.report_path is not None


async def test_strategy_analyst_snapshot_and_deep_tier(tmp_path: Path) -> None:
    ds = FakeDataSource(
        fills=[{"executed_at": NOW - timedelta(minutes=10), "exchange_id": "1", "side": "yes",
                "price": 0.5, "quantity": 10, "action": "buy", "strategy": "sniper"}],
        book_series=[book("1", 0.50, 0.58, ts=NOW - timedelta(minutes=11))],
        events=[{"ts": NOW, "kind": "alert", "payload": {"title": "t", "body": "b"}}])
    out = AnalystOutput(summary="ok", actionable=False, proposals=[], strategy_findings=[],
                        market_maker_notes=[], data_gaps=[])
    llm = FakeLLM(output=out, model="claude-opus-5-5")
    res = await run_agent(StrategyAnalyst(), make_deps(tmp_path, ds, llm), tier="deep")
    assert res.record.error is None
    req = llm.requests[0]
    assert req.model == "claude-opus-5-5" and req.effort == "high"
    assert req.max_tokens >= 24_000
    assert "markouts_by_strategy" in req.user and '"sniper"' in req.user


def test_snapshot_render_truncates_with_marker() -> None:
    s = Snapshot(sections={"big": "x" * 500})
    text = s.render(100)
    assert len(text) < 300 and "SNAPSHOT TRUNCATED" in text


# ------------------------------------------------------------- AnthropicLLM request shape


class _FakeBetaMessages:
    def __init__(self, resp: Any) -> None:
        self.resp = resp
        self.kwargs: dict[str, Any] = {}

    async def parse(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.resp


def _client(resp: Any) -> tuple[Any, _FakeBetaMessages]:
    m = _FakeBetaMessages(resp)
    return SimpleNamespace(beta=SimpleNamespace(messages=m)), m


def _req() -> LLMRequest:
    return LLMRequest(model="claude-sonnet-5-5", static_system="S", agent_system="A",
                      user="U", output_type=ScoutOutput, max_tokens=1000, effort="medium")


async def test_anthropic_llm_request_shape_and_parsing() -> None:
    parsed = _scout_out()
    usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_creation_input_tokens=0,
                            cache_read_input_tokens=7)
    client, m = _client(SimpleNamespace(parsed_output=parsed, usage=usage,
                                        model="claude-sonnet-5-5", stop_reason="end_turn"))
    res = await AnthropicLLM(client=client).complete(_req())
    assert res.parsed is parsed and res.usage.cache_read_input_tokens == 7
    k = m.kwargs
    assert k["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in k["system"][1]
    assert k["output_format"] is ScoutOutput
    assert k["output_config"] == {"effort": "medium"}
    assert k["fallbacks"] == "default" and k["betas"] == ["server-side-fallback-2026-07-01"]
    assert k["messages"] == [{"role": "user", "content": "U"}]
    client2, m2 = _client(SimpleNamespace(parsed_output=parsed, usage=usage,
                                          model="x", stop_reason="end_turn"))
    await AnthropicLLM(client=client2, use_fallbacks=False).complete(_req())
    assert "fallbacks" not in m2.kwargs and "betas" not in m2.kwargs


async def test_anthropic_llm_refusal_and_missing_output() -> None:
    usage = SimpleNamespace(input_tokens=10, output_tokens=5)
    client, _ = _client(SimpleNamespace(parsed_output=None, usage=usage, model="m",
                                        stop_reason="refusal"))
    with pytest.raises(LLMRefusal):
        await AnthropicLLM(client=client).complete(_req())
    client, _ = _client(SimpleNamespace(parsed_output=None, usage=usage, model="m",
                                        stop_reason="max_tokens"))
    with pytest.raises(LLMNoOutput) as ei:
        await AnthropicLLM(client=client).complete(_req())
    assert ei.value.usage.input_tokens == 10


def test_output_schemas_have_no_optional_fields() -> None:
    """Structured outputs: every property must be required."""
    for model in (ScoutOutput, AnalystOutput):
        schema = model.model_json_schema()
        assert set(schema["required"]) == set(schema["properties"])
        for d in schema.get("$defs", {}).values():
            if "properties" in d:
                assert set(d.get("required", [])) == set(d["properties"]), d.get("title")
