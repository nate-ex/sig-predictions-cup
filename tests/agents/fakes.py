"""In-memory fakes for agent tests: no network, no database."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sigcup.agents.analytics import MarketMeta
from sigcup.agents.base import AgentDeps
from sigcup.agents.budget import BudgetLedger, Usage
from sigcup.agents.config import AgentsConfig
from sigcup.agents.gateway import ActionGateway
from sigcup.agents.llm import LLMRequest, LLMResult
from sigcup.agents.models import (
    ActionType,
    AgentOutput,
    Proposal,
    ProposalKind,
)
from sigcup.agents.sinks import ReportSink, TelegramSink

NOW = datetime(2026, 10, 1, 17, 0, tzinfo=UTC)  # 13:00 ET

Row = dict[str, Any]


def meta(ex: str, party: str | None, state: str = "PA", office: str = "senate",
         third: bool = False, kalshi: str | None = None, poly: str | None = None,
         verified: bool = True, district: int | None = None) -> MarketMeta:
    return MarketMeta(exchange_id=ex, market_id=f"m{ex}", title=f"{state} {office} {party}",
                      party=party, office=office, state=state, district=district,
                      verified=verified, third_party=third, rcv=False,
                      kalshi_id=kalshi, kalshi_sign=1, poly_id=poly, poly_sign=1)


def book(ex: str, bid: float | None, ask: float | None, ts: datetime = NOW,
         depth: float = 1000.0, origin: str = "realtime") -> Row:
    mid = (bid + ask) / 2 if bid is not None and ask is not None else None
    return {"ts": ts, "exchange_id": ex, "market_id": f"m{ex}", "best_bid": bid,
            "best_ask": ask, "mid": mid, "spread": (ask - bid) if mid is not None else None,
            "bid_depth5": depth if bid is not None else 0.0,
            "ask_depth5": depth if ask is not None else 0.0, "origin": origin}


def fv(ex: str, p: float, conf: float = 0.9, ts: datetime = NOW,
       sources: list[Row] | None = None) -> Row:
    return {"ts": ts, "exchange_id": ex, "p": p, "confidence": conf, "input_ts": ts,
            "source_disagreement": 0.0, "sources": sources or []}


class FakeDataSource:
    def __init__(self, **tables: list[Row]) -> None:
        self.t: dict[str, list[Row]] = {k: list(v) for k, v in tables.items()}
        self.calls: list[str] = []

    def _get(self, name: str) -> list[Row]:
        self.calls.append(name)
        return list(self.t.get(name, []))

    async def latest_books(self, since: datetime) -> list[Row]:
        return [r for r in self._get("books") if r["ts"] >= since]

    async def latest_fair_values(self, since: datetime) -> list[Row]:
        return [r for r in self._get("fvs") if r["ts"] >= since]

    async def latest_positions(self, since: datetime) -> list[Row]:
        return self._get("positions")

    async def fills(self, since: datetime) -> list[Row]:
        return [r for r in self._get("fills") if r["executed_at"] >= since]

    async def orders(self, since: datetime) -> list[Row]:
        return self._get("orders")

    async def risk_decisions(self, since: datetime) -> list[Row]:
        return self._get("decisions")

    async def book_series(self, since: datetime, until: datetime,
                          exchange_ids: Sequence[str] | None = None) -> list[Row]:
        return [r for r in self._get("book_series") if since <= r["ts"] <= until
                and (exchange_ids is None or r["exchange_id"] in exchange_ids)]

    async def external_series(self, since: datetime, until: datetime) -> list[Row]:
        return [r for r in self._get("ext_series") if since <= r["ts"] <= until]

    async def external_at(self, at: datetime) -> list[Row]:
        latest: dict[tuple[str, str], Row] = {}
        for r in self._get("ext_series"):
            if r["ts"] <= at:
                latest[(r["source"], r["external_id"])] = r
        return list(latest.values())

    async def fair_values_at(self, at: datetime) -> list[Row]:
        return self._get("fvs_then")

    async def leaderboard(self, since: datetime) -> list[Row]:
        return [r for r in self._get("leaderboard") if r["ts"] >= since]

    async def events(self, since: datetime, kinds: Sequence[str] | None = None) -> list[Row]:
        return [e for e in self._get("events") if kinds is None or e["kind"] in kinds]

    async def table_counts(self, since: datetime) -> dict[str, int]:
        return {"book_snapshots": len(self.t.get("book_series", []))}


@dataclass
class FakeLLM:
    output: AgentOutput | None = None
    usage: Usage = field(default_factory=lambda: Usage(1000, 500, 0, 4000))
    model: str = "claude-sonnet-5-5"
    error: Exception | None = None
    requests: list[LLMRequest] = field(default_factory=list)

    async def complete(self, req: LLMRequest) -> LLMResult:
        self.requests.append(req)
        if self.error is not None:
            raise self.error
        assert self.output is not None
        parsed = req.output_type.model_validate(self.output.model_dump())
        return LLMResult(parsed=parsed, usage=self.usage, model=self.model,
                         stop_reason="end_turn")


class FakeControl:
    def __init__(self) -> None:
        self.disabled_strategies: list[str] = []
        self.disabled_bots: list[str] = []

    def disable_strategy(self, family: str, reason: str, actor: str) -> None:
        self.disabled_strategies.append(family)

    def disable_bot(self, bot: str, reason: str, actor: str) -> None:
        self.disabled_bots.append(bot)

    def is_strategy_enabled(self, family: str) -> bool:
        return family not in self.disabled_strategies

    def is_bot_enabled(self, bot: str) -> bool:
        return bot not in self.disabled_bots


def proposal(kind: ProposalKind = ProposalKind.INFO, action: ActionType = ActionType.NONE,
             target: str = "", confidence: float = 0.9, title: str = "Do a thing",
             urgency: str = "medium") -> Proposal:
    return Proposal(kind=kind, title=title, rationale="because", evidence=["x=1"],
                    expected_impact_p_first="+0.1pp", worst_case_loss="0 SUSQies",
                    how_to_undo="sigcup enable", confidence=confidence,
                    urgency=urgency,  # type: ignore[arg-type]
                    action=action, action_target=target)


class Sent:
    def __init__(self) -> None:
        self.messages: list[str] = []

    async def __call__(self, text: str) -> None:
        self.messages.append(text)


def make_deps(tmp: Path, ds: FakeDataSource, llm: FakeLLM | None,
              *, control: FakeControl | None = None, cap: float = 15.0,
              sent: Sent | None = None, metas: dict[str, MarketMeta] | None = None,
              cfg: AgentsConfig | None = None, now: datetime = NOW) -> AgentDeps:
    cfg = cfg or AgentsConfig(_env_file=None, reports_dir=tmp)  # type: ignore[call-arg]
    def clock() -> datetime:
        return now

    return AgentDeps(
        config=cfg, ds=ds, llm=llm,
        budget=BudgetLedger(tmp, cap, now=clock),
        gateway=ActionGateway(control, now=clock),
        reports=ReportSink(tmp),
        telegram=TelegramSink(sent, now=clock, dedupe=timedelta(hours=6)),
        static_context="STATIC CONTEXT",
        meta=metas or {},
        now=clock,
    )
