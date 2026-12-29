"""Claude API cost accounting with a hard daily cap.

Before every call the agent asks ``BudgetLedger.can_afford(worst_case)``; the worst case
assumes no cache hits and the full ``max_tokens`` of output. After the call the actual
cost (from ``usage``) is recorded. The ledger is one JSON file per ET calendar day under
``reports/agents/`` and is updated read-modify-write under an ``fcntl`` lock, so the
scheduled runner and an ad-hoc ``sigcup agents once`` share the same cap.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from sigcup.core.clock import ET


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens."""

    input: float
    output: float
    cache_write: float  # priced at the 1-hour TTL rate (2x input): conservative
    cache_read: float


PRICES: dict[str, Price] = {
    "claude-sonnet-5-5": Price(2.0, 10.0, 4.0, 0.20),
    "claude-opus-5-5": Price(4.0, 20.0, 8.0, 0.40),
    "claude-haiku-4-5": Price(1.0, 5.0, 2.0, 0.10),
}
# Unknown model (e.g. a server-side fallback served the request): assume the most
# expensive current tier so the cap errs on the safe side.
UNKNOWN_PRICE = Price(10.0, 50.0, 20.0, 1.0)


def price_for(model: str) -> Price:
    for name, p in PRICES.items():
        if model.startswith(name):
            return p
    return UNKNOWN_PRICE


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    def cost(self, model: str) -> float:
        p = price_for(model)
        return (
            self.input_tokens * p.input
            + self.output_tokens * p.output
            + self.cache_creation_input_tokens * p.cache_write
            + self.cache_read_input_tokens * p.cache_read
        ) / 1_000_000


def estimate_tokens(chars: int) -> int:
    """Conservative chars->tokens estimate (~3 chars/token for JSON-heavy text)."""
    return chars // 3 + 1


def worst_case_cost(model: str, input_chars: int, max_tokens: int) -> float:
    p = price_for(model)
    return (estimate_tokens(input_chars) * p.input + max_tokens * p.output) / 1_000_000


class BudgetCall(BaseModel):
    ts: datetime
    agent: str
    model: str
    cost_usd: float
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int


class BudgetDay(BaseModel):
    day: str
    spent_usd: float = 0.0
    reserved_usd: float = 0.0  # worst cases of calls in flight (leaks conservatively)
    refused: int = 0
    calls: list[BudgetCall] = Field(default_factory=list)


class BudgetExceeded(RuntimeError):
    pass


class BudgetLedger:
    def __init__(self, directory: Path, daily_cap_usd: float,
                 now: Any = None) -> None:
        self.directory = directory
        self.daily_cap_usd = daily_cap_usd
        self._now = now or (lambda: datetime.now(ET))

    def _day(self) -> str:
        now: datetime = self._now()
        return now.astimezone(ET).strftime("%Y-%m-%d")

    def path(self, day: str | None = None) -> Path:
        return self.directory / f"agents-budget-{day or self._day()}.json"

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self.directory.mkdir(parents=True, exist_ok=True)
        with open(self.directory / ".agents-budget.lock", "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _read(self, day: str) -> BudgetDay:
        p = self.path(day)
        if not p.exists():
            return BudgetDay(day=day)
        try:
            return BudgetDay.model_validate_json(p.read_text("utf-8"))
        except ValueError:
            # A corrupt ledger must not reset the cap: treat today as fully spent.
            return BudgetDay(day=day, spent_usd=float("inf"))

    def _write(self, d: BudgetDay) -> None:
        p = self.path(d.day)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
        tmp.write_text(d.model_dump_json(indent=1), "utf-8")
        os.replace(tmp, p)

    def spent_today(self) -> float:
        with self._locked():
            return self._read(self._day()).spent_usd

    def remaining(self) -> float:
        return max(0.0, self.daily_cap_usd - self.spent_today())

    def check(self, worst_case_usd: float) -> None:
        """Reserve-and-release: raises ``BudgetExceeded`` exactly when ``reserve`` would."""
        self.reserve(worst_case_usd)
        self.release(worst_case_usd)

    def reserve(self, worst_case_usd: float) -> None:
        """Reserve this call's worst case, or raise ``BudgetExceeded`` if spent + in-flight
        reservations + this worst case would exceed the daily cap."""
        with self._locked():
            day = self._day()
            d = self._read(day)
            if d.spent_usd + d.reserved_usd + worst_case_usd > self.daily_cap_usd:
                d.refused += 1
                if d.spent_usd != float("inf"):
                    self._write(d)
                raise BudgetExceeded(
                    f"daily agent budget: spent ${d.spent_usd:.2f} (+${d.reserved_usd:.2f} "
                    f"in flight) + worst case ${worst_case_usd:.2f} > cap "
                    f"${self.daily_cap_usd:.2f}")
            d.reserved_usd += worst_case_usd
            self._write(d)

    def release(self, reserved_usd: float) -> None:
        """Drop a reservation without recording spend (the call never reached the API)."""
        with self._locked():
            d = self._read(self._day())
            if d.spent_usd == float("inf"):
                return
            d.reserved_usd = max(0.0, d.reserved_usd - reserved_usd)
            self._write(d)

    def record(self, agent: str, model: str, usage: Usage, reserved_usd: float = 0.0) -> float:
        cost = usage.cost(model)
        with self._locked():
            day = self._day()
            d = self._read(day)
            if d.spent_usd == float("inf"):
                return cost
            d.spent_usd += cost
            d.reserved_usd = max(0.0, d.reserved_usd - reserved_usd)
            d.calls.append(BudgetCall(
                ts=self._now(), agent=agent, model=model, cost_usd=round(cost, 6),
                input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                cache_read_input_tokens=usage.cache_read_input_tokens,
                cache_creation_input_tokens=usage.cache_creation_input_tokens))
            self._write(d)
        return cost

    def summary(self) -> dict[str, Any]:
        with self._locked():
            d = self._read(self._day())
        by_agent: dict[str, float] = {}
        for c in d.calls:
            by_agent[c.agent] = by_agent.get(c.agent, 0.0) + c.cost_usd
        return {"day": d.day, "spent_usd": round(d.spent_usd, 4), "cap_usd": self.daily_cap_usd,
                "calls": len(d.calls), "refused": d.refused,
                "by_agent": {k: round(v, 4) for k, v in sorted(by_agent.items())}}


def dumps(obj: Any) -> str:
    return json.dumps(obj, default=str)
