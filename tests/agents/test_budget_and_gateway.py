from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from sigcup.agents.budget import (
    UNKNOWN_PRICE,
    BudgetExceeded,
    BudgetLedger,
    Usage,
    price_for,
    worst_case_cost,
)
from sigcup.agents.gateway import ActionGateway, RiskStateControl
from sigcup.agents.models import ActionType, ProposalKind
from sigcup.risk.state import RiskState
from tests.agents.fakes import NOW, FakeControl, proposal

# ------------------------------------------------------------------------------ budget


def test_usage_cost_sonnet() -> None:
    u = Usage(input_tokens=1_000_000, output_tokens=100_000, cache_read_input_tokens=1_000_000)
    assert u.cost("claude-sonnet-5-5") == pytest.approx(2.0 + 1.0 + 0.2)


def test_unknown_model_priced_as_most_expensive() -> None:
    assert price_for("claude-something-new") == UNKNOWN_PRICE
    assert worst_case_cost("claude-something-new", 3000, 1000) > worst_case_cost(
        "claude-opus-5-5", 3000, 1000)


def test_budget_cap_enforced(tmp_path: Path) -> None:
    b = BudgetLedger(tmp_path, 1.0, now=lambda: NOW)
    b.reserve(0.6)
    with pytest.raises(BudgetExceeded):
        b.reserve(0.6)  # 0.6 in flight + 0.6 > 1.0
    b.record("a", "claude-sonnet-5-5", Usage(100_000, 10_000), reserved_usd=0.6)
    assert b.spent_today() == pytest.approx(0.3)
    b.check(0.7)  # 0.3 + 0.7 == cap: allowed
    with pytest.raises(BudgetExceeded):
        b.check(0.71)
    s = b.summary()
    assert s["calls"] == 1 and s["refused"] == 2 and s["by_agent"] == {"a": 0.3}


def test_budget_release_and_new_day(tmp_path: Path) -> None:
    now = [NOW]
    b = BudgetLedger(tmp_path, 1.0, now=lambda: now[0])
    b.reserve(0.9)
    b.release(0.9)
    b.reserve(0.9)
    now[0] = NOW + timedelta(days=1)
    b.reserve(0.9)  # fresh day, fresh cap
    assert b.path().name.endswith("2026-10-02.json")


def test_corrupt_ledger_fails_closed(tmp_path: Path) -> None:
    b = BudgetLedger(tmp_path, 100.0, now=lambda: NOW)
    b.path().parent.mkdir(parents=True, exist_ok=True)
    b.path().write_text("{not json")
    with pytest.raises(BudgetExceeded):
        b.reserve(0.01)


# ----------------------------------------------------------------------------- gateway


def _gw(control: FakeControl | None, **kw: object) -> ActionGateway:
    return ActionGateway(control, now=lambda: NOW, **kw)  # type: ignore[arg-type]


def test_gateway_ignores_no_action() -> None:
    assert _gw(FakeControl()).handle("a", proposal(), may_act=True, dry_run=False) is None


@pytest.mark.parametrize("kind", [ProposalKind.RISK_INCREASING, ProposalKind.INFO])
def test_gateway_refuses_non_risk_reducing(kind: ProposalKind) -> None:
    c = FakeControl()
    out = _gw(c).handle("a", proposal(kind, ActionType.DISABLE_STRATEGY, "sniper"),
                        may_act=True, dry_run=False)
    assert out is not None and not out.executed and "refused" in out.detail
    assert c.disabled_strategies == []


def test_gateway_refuses_action_not_on_allow_list() -> None:
    c = FakeControl()
    gw = _gw(c, allowed=[ActionType.DISABLE_BOT])
    out = gw.handle("a", proposal(ProposalKind.RISK_REDUCING, ActionType.DISABLE_STRATEGY,
                                  "sniper"), may_act=True, dry_run=False)
    assert out is not None and not out.executed and "allow-list" in out.detail
    assert c.disabled_strategies == []


def test_gateway_allow_list_cannot_be_widened() -> None:
    gw = _gw(FakeControl(), allowed=[ActionType.DISABLE_BOT, ActionType.NONE])
    assert gw._allowed == frozenset({ActionType.DISABLE_BOT})


@pytest.mark.parametrize(("action", "target"), [
    (ActionType.DISABLE_STRATEGY, "everything"),
    (ActionType.DISABLE_BOT, "kill_switch"),
])
def test_gateway_refuses_unknown_targets(action: ActionType, target: str) -> None:
    c = FakeControl()
    out = _gw(c).handle("a", proposal(ProposalKind.RISK_REDUCING, action, target),
                        may_act=True, dry_run=False)
    assert out is not None and not out.executed and "unknown" in out.detail


def test_gateway_requires_confidence_permission_and_not_dry_run() -> None:
    c = FakeControl()
    gw = _gw(c, min_confidence=0.8)
    p_low = proposal(ProposalKind.RISK_REDUCING, ActionType.DISABLE_BOT, "sniper",
                     confidence=0.5)
    p = proposal(ProposalKind.RISK_REDUCING, ActionType.DISABLE_BOT, "sniper")
    assert not gw.handle("a", p_low, may_act=True, dry_run=False).executed  # type: ignore[union-attr]
    assert not gw.handle("a", p, may_act=False, dry_run=False).executed  # type: ignore[union-attr]
    dry = gw.handle("a", p, may_act=True, dry_run=True)
    assert dry is not None and not dry.executed and dry.detail.startswith("dry run")
    assert c.disabled_bots == []
    ok = gw.handle("a", p, may_act=True, dry_run=False)
    assert ok is not None and ok.executed and c.disabled_bots == ["sniper"]


def test_gateway_daily_cap_and_noop() -> None:
    c = FakeControl()
    gw = _gw(c, max_actions_per_day=1)
    p1 = proposal(ProposalKind.RISK_REDUCING, ActionType.DISABLE_STRATEGY, "sniper")
    p2 = proposal(ProposalKind.RISK_REDUCING, ActionType.DISABLE_STRATEGY, "probe")
    assert gw.handle("a", p1, may_act=True, dry_run=False).executed  # type: ignore[union-attr]
    again = gw.handle("a", p2, may_act=True, dry_run=False)
    assert again is not None and not again.executed and "cap" in again.detail
    assert c.disabled_strategies == ["sniper"]


def test_gateway_writes_real_risk_state_file(tmp_path: Path) -> None:
    f = tmp_path / "kill_switch.json"
    gw = ActionGateway(RiskStateControl(str(f)), now=lambda: NOW)
    out = gw.handle("strategy_analyst",
                    proposal(ProposalKind.RISK_REDUCING, ActionType.DISABLE_STRATEGY, "Sniper"),
                    may_act=True, dry_run=False)
    assert out is not None and out.executed
    st = RiskState(f)
    assert not st.is_strategy_enabled("sniper")
    assert not st.killed  # disabling never engages or clears the kill switch
    assert st.as_dict()["history"][-1]["actor"] == "agent:strategy_analyst"
    # Second time is a no-op, not a duplicate entry.
    out2 = gw.handle("strategy_analyst",
                     proposal(ProposalKind.RISK_REDUCING, ActionType.DISABLE_STRATEGY,
                              "sniper"), may_act=True, dry_run=False)
    assert out2 is not None and not out2.executed and "already" in out2.detail


def test_risk_control_adapter_has_no_enable_or_kill() -> None:
    names = {n for n in dir(RiskStateControl) if not n.startswith("_")}
    assert names == {"disable_strategy", "disable_bot", "is_strategy_enabled",
                     "is_bot_enabled"}
