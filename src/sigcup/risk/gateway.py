"""RiskGatedExecutor: the ONLY object bots receive (implements ``OrderGateway``).

submit -> RiskManager.evaluate (check + reserve + log) -> Executor (persist key -> paper
or send). Each bot gets its own instance bound to its key, so a bot can never send an
intent under another bot's key; cancel-all goes out on the bound key.

Cancel-all is risk-reducing, so it is allowed even when the kill switch is active or a
loss-stop pause is in force. Note: SIG's cancel-all cancels ALL of the account's open
orders in scope (it is user-level, not key-level), including other bots' orders.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Sequence

import structlog

from sigcup.core.models import (
    ExecMode,
    KeyName,
    MultiLegIntent,
    OrderIntent,
    OrderRecord,
    RejectReason,
    RiskDecision,
    Side,
)
from sigcup.execution.executor import MAX_BATCH, Executor
from sigcup.risk.manager import RiskManager

log = structlog.get_logger(__name__)


class RiskGatedExecutor:
    def __init__(self, manager: RiskManager, executor: Executor, bot: KeyName) -> None:
        self._manager = manager
        self._executor = executor
        self.bot = bot
        # Kill re-check right before any send, independent of how the app wired the
        # executor's blocker (log/persist awaits sit between approval and send).
        executor.add_blocker(manager.kill_blocked)

    def _wrong_key(self, intent: OrderIntent) -> RiskDecision | None:
        if intent.bot is self.bot:
            return None
        return self._manager.reject(
            intent, RejectReason.BOT_DISABLED,
            f"intent for key {intent.bot.value} submitted through the {self.bot.value} gateway",
        )

    def _draining(self, intent: OrderIntent) -> RiskDecision | None:
        """Graceful shutdown: no NEW orders once the executor drains (the executor
        re-checks after persisting, so a race cannot slip one through)."""
        if not getattr(self._executor, "draining", False):
            return None
        return self._manager.reject(intent, RejectReason.OTHER, "shutting_down")

    async def submit(self, intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        wrong = self._wrong_key(intent) or self._draining(intent)
        if wrong is not None:
            await self._manager.log_decision(intent, wrong)
            return wrong, None
        decision = await self._manager.evaluate(intent)
        if not decision.approved:
            return decision, None
        record = await self._executor.execute(intent, decision)
        return decision, record

    async def submit_batch(
        self, intents: Sequence[OrderIntent]
    ) -> list[tuple[RiskDecision, OrderRecord | None]]:
        """Each intent is risk-checked in order (reservations accumulate, so the batch as
        a whole respects every limit). Approved intents are sent in chunks of <= 50 per
        execution mode. Output is aligned with the input."""
        decisions: list[RiskDecision] = []
        for intent in intents:
            d = (self._wrong_key(intent) or self._draining(intent)
                 or self._manager.decide(intent))
            decisions.append(d)
        for intent, d in zip(intents, decisions, strict=True):
            await self._manager.log_decision(intent, d)
        out: list[tuple[RiskDecision, OrderRecord | None]] = [(d, None) for d in decisions]
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, d in enumerate(decisions):
            if d.approved:
                groups[d.mode.value].append(idx)
        chunks = [idxs[i:i + MAX_BATCH] for idxs in groups.values()
                  for i in range(0, len(idxs), MAX_BATCH)]
        results = await asyncio.gather(*[
            self._executor.execute_batch([(intents[i], decisions[i]) for i in chunk])
            for chunk in chunks
        ])
        for chunk, records in zip(chunks, results, strict=True):
            for i, rec in zip(chunk, records, strict=True):
                out[i] = (decisions[i], rec)
        return out

    async def submit_multi_leg(
        self, group: MultiLegIntent
    ) -> tuple[list[RiskDecision], list[OrderRecord]]:
        wrong = [w for leg in group.legs
                 if (w := self._wrong_key(leg) or self._draining(leg)) is not None]
        if wrong:
            decisions = [
                self._wrong_key(leg) or self._draining(leg) or self._manager.reject(
                    leg, RejectReason.OTHER, "another leg of the group was rejected")
                for leg in group.legs
            ]
        else:
            decisions = self._manager.decide_group(group.legs)
        for leg, d in zip(group.legs, decisions, strict=True):
            await self._manager.log_decision(leg, d)
        if not all(d.approved for d in decisions):
            return decisions, []
        records = await self._executor.execute_multi_leg(group, decisions)
        return decisions, records

    def _paper(self) -> bool:
        """In global PAPER mode bots have no real orders, and SIG's cancel-all is
        account-wide: a paper dry run must never cancel real orders. (The kill switch
        uses its own clients and always cancels for real.)"""
        return self._manager.config.global_mode is not ExecMode.LIVE

    async def cancel_all(self, *, exchange_id: str | None = None,
                         market_id: str | None = None, reason: str) -> int:
        if self._paper():
            log.info("gateway.paper_cancel_all_skipped", bot=self.bot.value,
                     exchange_id=exchange_id, market_id=market_id, reason=reason)
            return 0
        return await self._executor.cancel_all(
            self.bot.value, exchange_id=exchange_id, market_id=market_id, reason=reason
        )

    async def cancel_order(self, order_id: str, *, reason: str) -> bool:
        if self._paper():
            log.info("gateway.paper_cancel_order_skipped", bot=self.bot.value,
                     order_id=order_id, reason=reason)
            return False
        return await self._executor.cancel_order(self.bot.value, order_id, reason=reason)

    def order_side_lookup(self, order_id: str) -> Side | None:
        """Side of one of our orders (from OrderRecords) for realtime fill attribution."""
        return self._executor.order_side_lookup(order_id)
