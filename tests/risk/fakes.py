"""Shared fakes for risk / execution / ops tests. No network, no real keys."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from sigcup.clients._sig_write import BatchResult, CancelResult, OrderPayload
from sigcup.clients.sig_parse import OrderAck, OrderInfo
from sigcup.core.bus import EventBus
from sigcup.core.clock import ET, FakeClock
from sigcup.core.config import RiskLimits
from sigcup.core.models import (
    Action,
    ExecMode,
    FairValue,
    KeyName,
    MappingRow,
    MappingStatus,
    Office,
    OrderIntent,
    OrderRecord,
    Party,
    Position,
    Side,
    Speed,
)
from sigcup.core.ratelimit import KeyRateLimiter
from sigcup.data.storage import MemoryStorage
from sigcup.execution.executor import Executor
from sigcup.ops.kill_switch import ConsecutiveUnknownMonitor, KillSwitch
from sigcup.risk.exposure import ExposureBook
from sigcup.risk.gateway import RiskGatedExecutor
from sigcup.risk.limits import RiskConfig
from sigcup.risk.manager import RiskManager
from sigcup.risk.state import Ledger, RiskState

T0 = datetime(2026, 10, 1, 12, 0, 30, tzinfo=ET)

BASELINE_LIMITS = RiskLimits(
    max_order_cost=1_500, max_capital_at_risk=60_000, max_abs_d_delta=25_000,
    max_exchange_position_cost=5_000, sniper_budget=35_000, sniper_exchange_cap=3_000,
    d_delta_mode="cost", car_mode="full", cash_floor=0.0, loss_mark_basis="sig",
    deep_order_cost_cap=0.0, hourly_loss_stop=-4_000, daily_loss_stop=-10_000,
    bankroll_mode=False,
    # Per-race cap off (FakeMapping puts every exchange in ONE race, "TX senate"); the
    # race cap has its own tests (tests/risk/test_race_cap.py).
    max_race_cost=10_000_000, bankroll_race_frac=1_000.0,
)
"""Day-1 policy numbers with pre-reform semantics (what most risk tests target)."""

REFORM_LIMITS = BASELINE_LIMITS.model_copy(update={
    **{f: RiskLimits.model_fields[f].default
       for f in ("d_delta_mode", "car_mode", "loss_mark_basis")},
    # Pinned (not the default): the AGGRESSIVE profile (Nate ~17:45 ET 10-01) turned the
    # default floor off; the mechanism and its rollback value stay covered at 25k.
    "cash_floor": 25_000.0,
    "deep_order_cost_cap": 3_000.0,  # the 15:35 stage value (80% package: 5,000)
    "car_resting_weight": 1.0,  # pinned: resting buys at full weight (Nate 10-01 default 0.25)
})
"""Baseline numbers + the 15:35 risk-reform rules (swing D-delta, expected capital at
risk, 25k cash floor, FV-marked loss stops, 3k deep order cap)."""


class FakeMapping:
    def __init__(self) -> None:
        self._rows: dict[str, MappingRow] = {}

    def add(self, ex: str, party: Party | None = Party.DEM, *, verified: bool = True,
            office: Office = Office.SENATE, market_id: str | None = None,
            state: str = "TX", district: int | None = None) -> None:
        self._rows[ex] = MappingRow(
            sig_market_id=market_id or f"m{ex}", sig_exchange_id=ex, title=f"race {ex}",
            party=party, office=office, state=state, district=district,
            status=MappingStatus.VERIFIED if verified else MappingStatus.AUTO,
        )

    def get(self, exchange_id: str) -> MappingRow | None:
        return self._rows.get(exchange_id)

    def is_verified(self, exchange_id: str) -> bool:
        r = self._rows.get(exchange_id)
        return r is not None and r.tradable

    def party(self, exchange_id: str) -> Party | None:
        r = self._rows.get(exchange_id)
        return r.party if r is not None else None

    def rows(self) -> Sequence[MappingRow]:
        return list(self._rows.values())


class FakeFV:
    def __init__(self, clock: FakeClock) -> None:
        self._clock = clock
        self.values: dict[str, FairValue] = {}

    def set(self, ex: str, p: float, *, confidence: float = 0.9, age_s: float = 1.0) -> None:
        ts = self._clock.now() - timedelta(seconds=age_s)
        self.values[ex] = FairValue(exchange_id=ex, p=p, confidence=confidence, ts=ts,
                                    input_ts=ts)

    def get(self, exchange_id: str) -> FairValue | None:
        return self.values.get(exchange_id)


class EventLog:
    def __init__(self) -> None:
        self.items: list[tuple[str, Any]] = []

    def add(self, kind: str, data: Any = None) -> None:
        self.items.append((kind, data))

    def kinds(self) -> list[str]:
        return [k for k, _ in self.items]


class LoggingStorage(MemoryStorage):
    def __init__(self, log: EventLog) -> None:
        super().__init__()
        self.elog = log

    async def persist_order_now(self, record: OrderRecord) -> None:
        self.elog.add("persist", str(record.idempotency_key))
        await super().persist_order_now(record)


def ack(ex: str = "100", *, order_id: str | None = "9001", open_: bool = True, qty: int = 10,
        traded: float = 0.0, side: Side = Side.YES, action: Action = Action.BUY,
        price: float = 0.40, trc: str | None = None, remaining: float | None = None) -> OrderAck:
    return OrderAck(
        order_id=order_id, exchange_id=ex, open=open_,
        remaining_quantity=remaining if remaining is not None else (qty - traded if open_ else 0),
        action=action, side=side, price=price, quantity=qty, terminal_reason_code=trc,
        quantity_traded=traded, total_cost=traded * price,
        fill_price=price if traded else None,
    )


Script = Callable[..., Any] | BaseException | Any


class FakeWriteClient:
    """Each method pops the next scripted outcome: an exception instance is raised, a
    callable is called with the args, anything else is returned."""

    def __init__(self, log: EventLog | None = None, name: str = "sniper") -> None:
        self.log = log or EventLog()
        self.name = name
        self.scripts: dict[str, list[Script]] = {
            "place_order": [], "place_batch": [], "place_multi_leg": [],
            "cancel_all": [], "cancel_order": [],
        }
        self.calls: dict[str, list[dict[str, Any]]] = {k: [] for k in self.scripts}

    def script(self, method: str, *outcomes: Script) -> None:
        self.scripts[method].extend(outcomes)

    def _next(self, method: str, default: Any, **kw: Any) -> Any:
        self.calls[method].append(kw)
        self.log.add(f"send:{method}", kw)
        if not self.scripts[method]:
            return default(**kw) if callable(default) else default
        out = self.scripts[method].pop(0)
        if isinstance(out, BaseException):
            raise out
        if callable(out):
            return out(**kw)
        return out

    async def place_order(self, order: OrderPayload, idempotency_key: uuid.UUID) -> OrderAck:
        res: OrderAck = self._next(
            "place_order",
            lambda **kw: ack(order.exchange_id, qty=order.quantity, side=order.side,
                             price=order.price),
            order=order, key=idempotency_key,
        )
        return res

    async def place_batch(self, items: Sequence[OrderPayload],
                          idempotency_key: uuid.UUID) -> BatchResult:
        res: BatchResult = self._next("place_batch", None, items=list(items), key=idempotency_key)
        return res

    async def place_multi_leg(self, legs: Sequence[OrderPayload], idempotency_key: uuid.UUID,
                              relationship_constraint: uuid.UUID | None = None) -> list[OrderAck]:
        res: list[OrderAck] = self._next(
            "place_multi_leg",
            lambda **kw: [ack(leg.exchange_id, order_id=f"8{i}", qty=leg.quantity,
                              side=leg.side, price=leg.price) for i, leg in enumerate(legs)],
            legs=list(legs), key=idempotency_key, constraint=relationship_constraint,
        )
        return res

    async def cancel_all(self, tournament_id: str | None = None, *,
                         exchange_id: str | None = None, market_id: str | None = None,
                         max_total_s: float = 120.0) -> int:
        res: int = self._next("cancel_all", 0, tournament_id=tournament_id,
                              exchange_id=exchange_id, market_id=market_id)
        return res

    async def cancel_order(self, order_id: str) -> CancelResult:
        res: CancelResult = self._next(
            "cancel_order",
            CancelResult(order_id=order_id, cancelled=True, already_closed=False),
            order_id=order_id,
        )
        return res


async def no_sleep(_s: float) -> None:
    return None


@dataclass
class Env:
    clock: FakeClock
    mapping: FakeMapping
    fv: FakeFV
    state: RiskState
    ledger: Ledger
    book: ExposureBook
    config: RiskConfig
    manager: RiskManager
    storage: LoggingStorage
    client: FakeWriteClient
    executor: Executor
    gateway: RiskGatedExecutor
    kill: KillSwitch
    unknown: ConsecutiveUnknownMonitor
    bus: EventBus
    log: EventLog
    limiters: dict[str, KeyRateLimiter]
    sleeps: list[float] = field(default_factory=list)


def make_env(tmp_path: Path, *, mode: ExecMode = ExecMode.LIVE,
             limits: RiskLimits | None = None, **config_kw: Any) -> Env:
    clock = FakeClock(T0)
    mapping = FakeMapping()
    for ex in ("100", "101", "102", "103"):
        mapping.add(ex, Party.DEM)
    for ex in ("200", "201"):
        mapping.add(ex, Party.REP)
    fv = FakeFV(clock)
    state = RiskState(tmp_path / "kill.json", clock)
    ledger = Ledger(tmp_path / "ledger.json")
    book = ExposureBook(mapping, clock, ledger, fair_values=fv)
    # Tests pin the policy-baseline limits (production defaults may be raised by Nate).
    # Pre-reform semantics too (risk reform tests opt in via REFORM_LIMITS / limits=...):
    # cost-based D-delta, both-sides capital at risk, no cash floor, SIG-marked loss
    # stops, no deep order cost cap.
    base = BASELINE_LIMITS
    if "strategies" not in config_kw:
        from sigcup.risk.limits import DEFAULT_STRATEGIES

        strategies = dict(DEFAULT_STRATEGIES)
        strategies["sniper"] = strategies["sniper"].model_copy(
            update={"budget": 35_000, "exchange_cap": 3_000})
        config_kw["strategies"] = strategies
    cfg = RiskConfig(limits=limits or base, global_mode=mode, **config_kw)
    mono = [0.0]
    limiters = {k.value: KeyRateLimiter(k.value, clock=lambda: mono[0]) for k in KeyName}
    bus = EventBus()
    elog = EventLog()
    storage = LoggingStorage(elog)
    manager = RiskManager(config=cfg, state=state, book=book, fair_values=fv, mapping=mapping,
                          clock=clock, limiters=limiters, storage=storage, bus=bus)
    client = FakeWriteClient(elog)
    sleeps: list[float] = []

    async def rec_sleep(s: float) -> None:
        sleeps.append(s)

    executor = Executor(clients={"sniper": client, "probes": client, "ops": client,
                                 "logger": client},
                        storage=storage, book=book, clock=clock, tournament_id="t-1", bus=bus,
                        sleep=rec_sleep)
    kill = KillSwitch(state=state, clients={"sniper": client}, tournament_id="t-1",
                      clock=clock, bus=bus, storage=storage, sleep=rec_sleep,
                      in_flight=lambda: executor.in_flight,
                      on_cancelled=lambda: None, snapshot=lambda: {"x": 1})
    unknown = ConsecutiveUnknownMonitor(kill, threshold=cfg.limits.max_consecutive_unknown)
    executor.set_unknown_sink(unknown)
    executor.set_blocker(kill.is_blocked)
    gateway = RiskGatedExecutor(manager, executor, KeyName.SNIPER)
    return Env(clock, mapping, fv, state, ledger, book, cfg, manager, storage, client,
               executor, gateway, kill, unknown, bus, elog, limiters, sleeps)


def intent(ex: str = "100", *, side: Side = Side.YES, action: Action = Action.BUY,
           qty: int = 10, price: float = 0.40, bot: KeyName = KeyName.SNIPER,
           strategy: str = "sniper", min_edge: float = 0.0, speed: Speed = Speed.FAST,
           risk_reducing: bool = False, expiration: datetime | None = None,
           exception_tag: str | None = None, market_id: str | None = None) -> OrderIntent:
    return OrderIntent(
        bot=bot, strategy=strategy, speed=speed, exchange_id=ex, market_id=market_id or f"m{ex}",
        side=side, action=action, quantity=qty, price=price, min_edge=min_edge,
        risk_reducing=risk_reducing, expiration=expiration, exception_tag=exception_tag,
    )


def position(ex: str, qty: float, cost: float, market_id: str | None = None) -> Position:
    return Position(exchange_id=ex, market_id=market_id or f"m{ex}", quantity=qty,
                    avg_cost=cost / abs(qty) if qty else 0.0, cost_basis=cost)


def order_info(order_id: str, ex: str, *, side: Side = Side.YES, action: Action = Action.BUY,
               qty: float = 10, price: float = 0.40) -> OrderInfo:
    return OrderInfo(id=order_id, exchange_id=ex, side=side, action=action, quantity=qty,
                     price_limit=price, open=True, created_at=T0)
