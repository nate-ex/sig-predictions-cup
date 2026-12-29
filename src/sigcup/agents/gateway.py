"""ActionGateway: the ONLY way an agent can change anything in the trading system.

It executes a proposal only if ALL of these hold:
1. kind == risk_reducing;
2. the action is on the allow-list (``disable_strategy`` / ``disable_bot``: both only
   BLOCK new order intents in the risk manager; neither can create or enlarge exposure);
3. the target is a known strategy family / bot name;
4. confidence >= the configured minimum;
5. the per-day action cap is not exhausted;
6. not a dry run, and this agent is allowed to act.

It talks to the risk layer through ``RiskControl``, a narrow adapter over ``RiskState``
that exposes ONLY the disable methods (no enable, no kill/un-kill), and writes to the same
kill-switch state file the running app re-reads within ~1 s. Every decision (executed or
refused) is returned as an ``ActionOutcome`` for the report and alerts.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Protocol

import structlog

from sigcup.agents.models import ActionOutcome, ActionType, Proposal, ProposalKind
from sigcup.core.clock import ET
from sigcup.core.models import KeyName

log = structlog.get_logger(__name__)

ALLOWED_ACTIONS: frozenset[ActionType] = frozenset(
    {ActionType.DISABLE_STRATEGY, ActionType.DISABLE_BOT})
KNOWN_BOTS: frozenset[str] = frozenset(k.value for k in KeyName)
KNOWN_STRATEGIES: frozenset[str] = frozenset(
    {"sniper", "probe", "leadlag", "arb", "mm", "tail", "election_night"})


class RiskControl(Protocol):
    def disable_strategy(self, family: str, reason: str, actor: str) -> None: ...
    def disable_bot(self, bot: str, reason: str, actor: str) -> None: ...
    def is_strategy_enabled(self, family: str) -> bool: ...
    def is_bot_enabled(self, bot: str) -> bool: ...


class RiskStateControl:
    """Adapter over ``sigcup.risk.state.RiskState`` exposing only risk-reducing calls."""

    def __init__(self, state_file: str) -> None:
        from sigcup.risk.state import RiskState

        self._state = RiskState(state_file)

    def disable_strategy(self, family: str, reason: str, actor: str) -> None:
        self._state.refresh()
        self._state.disable_strategy(family, reason, actor)

    def disable_bot(self, bot: str, reason: str, actor: str) -> None:
        self._state.refresh()
        self._state.disable_bot(bot, reason, actor)

    def is_strategy_enabled(self, family: str) -> bool:
        self._state.refresh()
        return self._state.is_strategy_enabled(family)

    def is_bot_enabled(self, bot: str) -> bool:
        self._state.refresh()
        return self._state.is_bot_enabled(bot)


class ActionGateway:
    def __init__(
        self,
        control: RiskControl | None,
        *,
        allowed: Iterable[ActionType] = ALLOWED_ACTIONS,
        known_strategies: Iterable[str] = KNOWN_STRATEGIES,
        known_bots: Iterable[str] = KNOWN_BOTS,
        min_confidence: float = 0.8,
        max_actions_per_day: int = 3,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        # The allow-list can only be narrowed, never widened beyond ALLOWED_ACTIONS.
        self._allowed = frozenset(allowed) & ALLOWED_ACTIONS
        self._control = control
        self._strategies = frozenset(known_strategies)
        self._bots = frozenset(known_bots)
        self._min_conf = min_confidence
        self._max_per_day = max_actions_per_day
        self._now = now or (lambda: datetime.now(ET))
        self._done: dict[str, int] = {}

    def _today(self) -> str:
        return self._now().astimezone(ET).strftime("%Y-%m-%d")

    def actions_today(self) -> int:
        return self._done.get(self._today(), 0)

    def handle(self, agent: str, p: Proposal, *, may_act: bool, dry_run: bool
               ) -> ActionOutcome | None:
        """Returns None for proposals that request no action; otherwise the outcome."""
        if p.action is ActionType.NONE:
            return None
        target = p.action_target.strip().lower()

        def out(executed: bool, detail: str) -> ActionOutcome:
            o = ActionOutcome(agent=agent, proposal_title=p.title, action=p.action,
                              target=target, executed=executed, detail=detail)
            log.info("agents.action", agent=agent, action=p.action.value, target=target,
                     executed=executed, detail=detail)
            return o

        if p.kind is not ProposalKind.RISK_REDUCING:
            return out(False, f"refused: kind is {p.kind.value}, only risk_reducing "
                              "actions can execute (sent to Nate as a proposal)")
        if p.action not in self._allowed:
            return out(False, f"refused: action {p.action.value} is not on the allow-list")
        if p.action is ActionType.DISABLE_STRATEGY and target not in self._strategies:
            return out(False, f"refused: unknown strategy family {target!r}")
        if p.action is ActionType.DISABLE_BOT and target not in self._bots:
            return out(False, f"refused: unknown bot {target!r}")
        if p.confidence < self._min_conf:
            return out(False, f"not executed: confidence {p.confidence:.2f} < "
                              f"{self._min_conf:.2f} (proposal only)")
        if not may_act:
            return out(False, "not executed: auto-actions are off for this agent "
                              "(proposal only)")
        if dry_run:
            return out(False, f"dry run: would {p.action.value} {target}")
        if self._control is None:
            return out(False, "not executed: no risk control configured")
        if self.actions_today() >= self._max_per_day:
            return out(False, f"not executed: daily cap of {self._max_per_day} agent "
                              "actions reached")
        reason = f"AI agent {agent}: {p.title}"[:300]
        actor = f"agent:{agent}"
        if p.action is ActionType.DISABLE_STRATEGY:
            if not self._control.is_strategy_enabled(target):
                return out(False, f"no-op: strategy {target} already disabled")
            self._control.disable_strategy(target, reason, actor)
        else:
            if not self._control.is_bot_enabled(target):
                return out(False, f"no-op: bot {target} already disabled")
            self._control.disable_bot(target, reason, actor)
        day = self._today()
        self._done[day] = self._done.get(day, 0) + 1
        return out(True, f"executed: {p.action.value} {target}. Nate re-enables with "
                         "`sigcup enable --reason ...`")
