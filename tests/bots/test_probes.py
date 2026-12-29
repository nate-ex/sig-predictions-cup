"""Tests for the probes bot (workstream H) against a tiny in-memory SIG fake."""

from __future__ import annotations

import itertools
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pytest

from sigcup.bots.probe_report import PAPER_MARK, ProbeResult, ProbeStatus, render_report
from sigcup.bots.probes import (
    P1_TAG,
    STP_CODE,
    CollateralView,
    ProbeConfig,
    ProbeId,
    ProbeOrderView,
    ProbesBot,
    RelationshipView,
    compliant_buy_price,
)
from sigcup.core.bus import EventBus
from sigcup.core.clock import ET, FakeClock
from sigcup.core.models import (
    Action,
    AlertEvent,
    AlertLevel,
    BookLevel,
    ExecMode,
    FairValue,
    Fill,
    FillEvent,
    MappingRow,
    MappingStatus,
    MultiLegIntent,
    Office,
    OrderBook,
    OrderIntent,
    OrderRecord,
    OrderStatus,
    Party,
    PauseEvent,
    Position,
    RejectReason,
    RiskDecision,
    Side,
)

START = datetime(2026, 10, 1, 12, 1, 0, tzinfo=ET)
P0_TIME = datetime(2026, 10, 1, 12, 16, 0, tzinfo=ET)

# exchange -> (market, party, office, state, fv, best_bid, best_ask, verified)
UNIVERSE: dict[str, tuple[str, Party | None, Office, str, float, float, float, bool]] = {
    "101": ("m101", Party.DEM, Office.SENATE, "CA", 0.972, 0.95, 0.98, True),
    "102": ("m102", Party.REP, Office.SENATE, "CA", 0.028, 0.02, 0.05, True),
    "201": ("m201", Party.DEM, Office.GOVERNOR, "OH", 0.402, 0.38, 0.43, True),
    "202": ("m202", Party.REP, Office.GOVERNOR, "OH", 0.598, 0.57, 0.62, True),
    "301": ("m301", Party.DEM, Office.HOUSE, "AZ", 0.500, 0.45, 0.55, True),
    "401": ("m401", Party.REP, Office.HOUSE, "NV", 0.018, 0.01, 0.03, True),  # near-cert NO
    "501": ("m501", Party.DEM, Office.GOVERNOR, "NY", 0.961, 0.94, 0.97, True),
    "601": ("m601", Party.DEM, Office.GOVERNOR, "IL", 0.990, 0.98, 0.995, False),  # unverified
    "701": ("m701", Party.REP, Office.GOVERNOR, "TX", 0.940, 0.92, 0.95, True),  # just below
}


# --------------------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------------------


@dataclass
class FakeOrder:
    order_id: str
    exchange_id: str
    market_id: str
    side: Side  # canonical
    price: float  # canonical side-relative
    quantity: int
    expiration: datetime | None
    open: bool = True
    filled: float = 0.0


@dataclass
class FakeSig:
    """A toy SIG engine: canonicalization, static books + our resting orders, STP,
    expiry, netting payouts, optional balance reservation and ALL savings."""

    clock: FakeClock
    balance: float = 100_000.0
    reserve_resting: bool = False
    honor_expiry: bool = True
    canonicalize: bool = True
    fill_everything: bool = False  # adversarial: every order fills immediately
    auto_fill_passive: bool = False  # a passive order fills when its fills are polled
    all_savings: float = 0.0  # cash saved on a NO fill when NO on the linked pair is held
    orders: dict[str, FakeOrder] = field(default_factory=dict)
    fills: dict[str, list[Fill]] = field(default_factory=dict)
    positions: dict[str, float] = field(default_factory=dict)
    cancel_calls: list[str | None] = field(default_factory=list)
    _ids: Any = field(default_factory=lambda: itertools.count(1000))

    def market(self, ex: str) -> str:
        return UNIVERSE[ex][0]

    def is_open(self, o: FakeOrder) -> bool:
        if not o.open:
            return False
        return not (self.honor_expiry and o.expiration and self.clock.now() >= o.expiration)

    def static_book(self, ex: str) -> tuple[float, float]:
        u = UNIVERSE[ex]
        return u[5], u[6]

    def book(self, ex: str) -> OrderBook:
        bb, ba = self.static_book(ex)
        bids = {bb: 500.0}
        asks = {ba: 500.0}
        for o in self.orders.values():
            if o.exchange_id != ex or not self.is_open(o):
                continue
            rem = o.quantity - o.filled
            if o.side is Side.YES:
                bids[o.price] = bids.get(o.price, 0.0) + rem
            else:
                yp = round(1 - o.price, 3)
                asks[yp] = asks.get(yp, 0.0) + rem
        return OrderBook(
            exchange_id=ex,
            market_id=self.market(ex),
            bids=[BookLevel(price=p, quantity=q) for p, q in sorted(bids.items(), reverse=True)],
            asks=[BookLevel(price=p, quantity=q) for p, q in sorted(asks.items())],
        )

    def _apply_fill(self, o: FakeOrder, qty: float) -> Fill:
        yes_price = o.price if o.side is Side.YES else round(1 - o.price, 3)
        f = Fill(
            fill_id=str(next(self._ids)),
            order_id=o.order_id,
            exchange_id=o.exchange_id,
            market_id=o.market_id,
            side=o.side,
            price=yes_price,
            quantity=qty,
            executed_at=self.clock.now(),
        )
        cost = f.cost
        if o.side is Side.NO and self.all_savings:
            partner = {"101": "102", "102": "101", "201": "202", "202": "201"}.get(o.exchange_id)
            if partner and self.positions.get(partner, 0.0) < 0:
                cost -= self.all_savings
        self.balance -= cost
        signed = qty if o.side is Side.YES else -qty
        held = self.positions.get(o.exchange_id, 0.0)
        if held and (held > 0) != (signed > 0):
            pairs = min(abs(held), abs(signed))
            self.balance += pairs  # netting payout
        self.positions[o.exchange_id] = held + signed
        o.filled += qty
        if o.filled >= o.quantity:
            o.open = False
        self.fills.setdefault(o.order_id, []).append(f)
        return f

    def submit(self, intent: OrderIntent) -> OrderRecord:
        side, price = intent.canonical() if self.canonicalize else (intent.side, intent.price)
        action = Action.BUY if self.canonicalize else intent.action
        oid = str(next(self._ids))
        o = FakeOrder(oid, intent.exchange_id, intent.market_id, side, price,
                      intent.quantity, intent.expiration)
        self.orders[oid] = o
        bb, ba = self.static_book(intent.exchange_id)
        terminal: str | None = None
        cost_before = self.balance
        if self.fill_everything:
            self._apply_fill(o, intent.quantity)
        elif side is Side.YES:
            own_asks = [round(1 - x.price, 3) for x in self.orders.values()
                        if x is not o and x.exchange_id == o.exchange_id and x.side is Side.NO
                        and self.is_open(x) and round(1 - x.price, 3) <= price]
            if ba <= price + 1e-9:
                self._apply_fill(o, intent.quantity)
            elif own_asks:
                o.open, terminal = False, STP_CODE
        else:
            yes_eq = round(1 - price, 3)
            own_bids = [x.price for x in self.orders.values()
                        if x is not o and x.exchange_id == o.exchange_id and x.side is Side.YES
                        and self.is_open(x) and x.price >= yes_eq]
            if bb >= yes_eq - 1e-9:
                self._apply_fill(o, intent.quantity)
            elif own_bids:
                o.open, terminal = False, STP_CODE
        if self.reserve_resting and o.open:
            self.balance -= price * (o.quantity - o.filled)
        return OrderRecord(
            idempotency_key=uuid.uuid4(),
            intent_id=intent.intent_id,
            key_name=intent.bot,
            exchange_id=intent.exchange_id,
            status=OrderStatus.RESTING if o.open else (
                OrderStatus.FILLED if o.filled else OrderStatus.CANCELLED),
            order_id=oid,
            side=side,
            action=action,
            price=price,
            quantity=intent.quantity,
            remaining_quantity=o.quantity - o.filled,
            quantity_traded=o.filled,
            total_cost=round(cost_before - self.balance, 6) if o.filled else 0.0,
            terminal_reason_code=terminal,
            sent_at=self.clock.now(),
            updated_at=self.clock.now() + timedelta(milliseconds=40),
        )

    def cancel(self, exchange_id: str | None) -> int:
        n = 0
        self.cancel_calls.append(exchange_id)
        for o in self.orders.values():
            if o.open and (exchange_id is None or o.exchange_id == exchange_id):
                o.open = False
                n += 1
                if self.reserve_resting:
                    self.balance += o.price * (o.quantity - o.filled)
        return n


class FakeGateway:
    def __init__(self, sig: FakeSig, *, mode: ExecMode = ExecMode.LIVE,
                 reject: set[str] | None = None) -> None:
        self.sig = sig
        self.mode = mode
        self.reject = reject or set()
        self.intents: list[OrderIntent] = []
        self.order_cancels: list[str] = []

    async def submit(self, intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        self.intents.append(intent)
        if intent.exchange_id in self.reject:
            return RiskDecision(intent_id=intent.intent_id, approved=False,
                                reasons=[RejectReason.WRONG_SIDE_OF_FV], mode=self.mode), None
        dec = RiskDecision(intent_id=intent.intent_id, approved=True,
                           idempotency_key=uuid.uuid4(), mode=self.mode)
        if self.mode is ExecMode.PAPER:
            return dec, OrderRecord(idempotency_key=dec.idempotency_key or uuid.uuid4(),
                                    intent_id=intent.intent_id, key_name=intent.bot,
                                    exchange_id=intent.exchange_id, status=OrderStatus.PAPER)
        return dec, self.sig.submit(intent)

    async def submit_batch(
        self, intents: Sequence[OrderIntent]
    ) -> list[tuple[RiskDecision, OrderRecord | None]]:
        return [await self.submit(i) for i in intents]

    async def submit_multi_leg(
        self, group: MultiLegIntent
    ) -> tuple[list[RiskDecision], list[OrderRecord]]:
        raise NotImplementedError

    async def cancel_all(self, *, exchange_id: str | None = None,
                         market_id: str | None = None, reason: str) -> int:
        return self.sig.cancel(exchange_id)

    async def cancel_order(self, order_id: str, *, reason: str) -> bool:
        self.order_cancels.append(order_id)
        o = self.sig.orders.get(order_id)
        if o is None or not self.sig.is_open(o):
            return False
        o.open = False
        if self.sig.reserve_resting:
            self.sig.balance += o.price * (o.quantity - o.filled)
        return True


class FakeReader:
    def __init__(self, sig: FakeSig) -> None:
        self.sig = sig
        self.reads = 0
        self.extra_open: list[ProbeOrderView] = []
        self.relationships: dict[str, list[RelationshipView]] = {
            "m201": [RelationshipView(relationship_id="r1", type="complementary",
                                      status="active", exchange_ids=["201", "202"],
                                      is_exhaustive=True)],
        }

    def _view(self, o: FakeOrder) -> ProbeOrderView:
        return ProbeOrderView(order_id=o.order_id, exchange_id=o.exchange_id, side=o.side,
                              action=Action.BUY, quantity=o.quantity, price_limit=o.price,
                              open=self.sig.is_open(o), expiration=o.expiration)

    async def get_tournament_balance(self) -> float:
        self.reads += 1
        return self.sig.balance

    async def list_open_orders(self) -> Sequence[ProbeOrderView]:
        self.reads += 1
        mine = [self._view(o) for o in self.sig.orders.values() if self.sig.is_open(o)]
        return mine + self.extra_open

    async def get_order(self, order_id: str) -> ProbeOrderView | None:
        self.reads += 1
        o = self.sig.orders.get(order_id)
        return self._view(o) if o else None

    async def get_order_fills(self, order_id: str) -> Sequence[Fill]:
        self.reads += 1
        o = self.sig.orders.get(order_id)
        if o and self.sig.auto_fill_passive and self.sig.is_open(o) and o.filled < o.quantity:
            self.sig._apply_fill(o, o.quantity - o.filled)
        return list(self.sig.fills.get(order_id, []))

    async def get_positions(self) -> Sequence[Position]:
        self.reads += 1
        return [Position(exchange_id=ex, market_id=self.sig.market(ex), quantity=q,
                         avg_cost=0.5, cost_basis=abs(q) * 0.5)
                for ex, q in self.sig.positions.items() if q]

    async def get_collateral(self) -> Sequence[CollateralView]:
        self.reads += 1
        if self.sig.positions.get("201", 0) < 0 and self.sig.positions.get("202", 0) < 0:
            return [CollateralView(component_id="201-202", outstanding_advance=3.0,
                                   covered_exchange_ids=["201", "202"],
                                   guaranteed_payout_floor=10.0)]
        return []

    async def list_relationships(self, market_id: str) -> Sequence[RelationshipView]:
        self.reads += 1
        return self.relationships.get(market_id, [])

    async def get_orderbook(self, exchange_id: str) -> OrderBook | None:
        self.reads += 1
        return self.sig.book(exchange_id)


class FakeFV:
    def __init__(self, clock: FakeClock, overrides: dict[str, float] | None = None) -> None:
        self.clock = clock
        self.overrides = overrides or {}

    def get(self, exchange_id: str) -> FairValue | None:
        if exchange_id not in UNIVERSE:
            return None
        p = self.overrides.get(exchange_id, UNIVERSE[exchange_id][4])
        return FairValue(exchange_id=exchange_id, p=p, confidence=0.9,
                         input_ts=self.clock.now(), ts=self.clock.now())


class FakeMappings:
    def __init__(self, only: set[str] | None = None) -> None:
        self._rows = [
            MappingRow(sig_market_id=u[0], sig_exchange_id=ex, title=f"{u[3]} {u[2]} {u[1]}",
                       party=u[1], office=u[2], state=u[3],
                       status=MappingStatus.VERIFIED if u[7] else MappingStatus.AUTO)
            for ex, u in UNIVERSE.items() if only is None or ex in only
        ]

    def get(self, exchange_id: str) -> MappingRow | None:
        return next((r for r in self._rows if r.sig_exchange_id == exchange_id), None)

    def is_verified(self, exchange_id: str) -> bool:
        r = self.get(exchange_id)
        return bool(r and r.tradable)

    def party(self, exchange_id: str) -> Party | None:
        r = self.get(exchange_id)
        return r.party if r else None

    def rows(self) -> Sequence[MappingRow]:
        return self._rows


class FakeBooks:
    def __init__(self, sig: FakeSig) -> None:
        self.sig = sig

    def get(self, exchange_id: str) -> OrderBook | None:
        return self.sig.book(exchange_id) if exchange_id in UNIVERSE else None


class FakeRaw:
    def __init__(self, status: int = 400, code: str = "VALIDATION_ERROR") -> None:
        self.status, self.code = status, code
        self.calls: list[tuple[str, str]] = []

    async def send_invalid_order(
        self, kind: Literal["off_tick", "oversize"], exchange_id: str
    ) -> tuple[int, str | None, str | None]:
        self.calls.append((kind, exchange_id))
        return self.status, self.code, "bad order"


class FakeKill:
    def __init__(self, sig: FakeSig) -> None:
        self.sig = sig
        self.active = False
        self.engaged: list[tuple[str, str]] = []

    async def engage(self, reason: str, actor: str) -> None:
        self.engaged.append((reason, actor))
        self.active = True
        self.sig.cancel(None)

    def is_active(self) -> bool:
        return self.active


@dataclass
class Rig:
    clock: FakeClock
    sig: FakeSig
    gateway: FakeGateway
    reader: FakeReader
    bus: EventBus
    kill: FakeKill
    raw: FakeRaw | None
    saved: list[ProbeResult]
    console: list[str]
    bot: ProbesBot


def make_rig(
    *,
    start: datetime = START,
    mode: ExecMode = ExecMode.LIVE,
    reject: set[str] | None = None,
    only: set[str] | None = None,
    raw: FakeRaw | None = None,
    fv: dict[str, float] | None = None,
    **cfg: Any,
) -> Rig:
    clock = FakeClock(start)
    sig = FakeSig(clock=clock)
    gateway = FakeGateway(sig, mode=mode, reject=reject)
    reader = FakeReader(sig)
    bus = EventBus()
    kill = FakeKill(sig)
    saved: list[ProbeResult] = []
    console: list[str] = []

    async def save(r: ProbeResult) -> None:
        saved.append(r)

    ticks = itertools.count()
    bot = ProbesBot(
        gateway=gateway, reader=reader, fair_values=FakeFV(clock, fv), mappings=FakeMappings(only),
        books=FakeBooks(sig), clock=clock, save_result=save,
        config=ProbeConfig(write_report=False, **cfg), bus=bus, raw_orders=raw,
        kill_switch=kill, timer=lambda: next(ticks) * 0.05, console=console.append,
    )
    return Rig(clock, sig, gateway, reader, bus, kill, raw, saved, console, bot)


# --------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------


def _book(bid: float | None, ask: float | None) -> OrderBook:
    return OrderBook(
        exchange_id="1", market_id="1",
        bids=[BookLevel(price=bid, quantity=1)] if bid is not None else [],
        asks=[BookLevel(price=ask, quantity=1)] if ask is not None else [],
    )


def test_compliant_price_never_above_fair_value() -> None:
    assert compliant_buy_price(Side.YES, 0.402, _book(0.38, 0.43)) == (0.4, False)
    assert compliant_buy_price(Side.YES, 0.45, _book(0.38, 0.43)) == (0.43, True)
    assert compliant_buy_price(Side.NO, 0.402, _book(0.38, 0.43)) == (0.595, False)
    assert compliant_buy_price(Side.NO, 0.35, _book(0.38, 0.43)) == (0.62, True)
    assert compliant_buy_price(Side.YES, 0.003, _book(None, None)) is None
    assert compliant_buy_price(Side.NO, 0.998, _book(None, None)) is None


# --------------------------------------------------------------------------------------
# P1
# --------------------------------------------------------------------------------------


async def test_p1_reservation_none_and_selection_rules() -> None:
    rig = make_rig()
    res = await rig.bot.run_probe(ProbeId.P1)
    assert res.status is ProbeStatus.OK, res.notes
    assert res.observations["verdict"] == "none"
    p1 = rig.gateway.intents
    assert p1, "P1 sent no intents"
    for i in p1:
        assert i.exchange_id in {"101", "501"}  # never 401 (NO-certain), 601 (unverified), 701
        assert i.side is Side.YES and i.action is Action.BUY and i.price == 0.005
        assert i.exception_tag == P1_TAG
        assert i.expiration is not None
        assert (i.expiration - i.created_at) <= timedelta(seconds=60) or (
            i.expiration - START) <= timedelta(seconds=60)
    assert sum(i.max_cost for i in p1) <= 600 + 1e-9
    assert not any(rig.sig.is_open(o) for o in rig.sig.orders.values())
    assert res.cost == 0
    assert rig.bot.spent == 0  # the P1 exception does not touch the probe budget


async def test_p1_reservation_full() -> None:
    rig = make_rig()
    rig.sig.reserve_resting = True
    res = await rig.bot.run_probe(ProbeId.P1)
    assert res.status is ProbeStatus.OK, res.notes
    assert res.observations["verdict"] == "full"
    assert "L7" in res.implication_for_strategy
    assert rig.sig.balance == pytest.approx(100_000.0)


async def test_p1_skips_without_near_certain_yes() -> None:
    rig = make_rig(only={"201", "202", "401", "701"})
    res = await rig.bot.run_probe(ProbeId.P1)
    assert res.status is ProbeStatus.SKIPPED
    assert rig.gateway.intents == []


async def test_p1_avoids_exchanges_with_foreign_orders() -> None:
    rig = make_rig()
    rig.reader.extra_open.append(ProbeOrderView(
        order_id="sniper-1", exchange_id="101", side=Side.YES, action=Action.BUY,
        quantity=5, price_limit=0.9, open=True))
    res = await rig.bot.run_probe(ProbeId.P1)
    assert res.status is ProbeStatus.OK
    assert {i.exchange_id for i in rig.gateway.intents} == {"501"}


# --------------------------------------------------------------------------------------
# P2
# --------------------------------------------------------------------------------------


async def test_p2_skips_without_raw_capability() -> None:
    rig = make_rig()
    res = await rig.bot.run_probe(ProbeId.P2)
    assert res.status is ProbeStatus.SKIPPED
    assert "RawOrderProbe" in res.notes[0]


async def test_p2_records_codes_oversize_gated() -> None:
    rig = make_rig(raw=FakeRaw())
    res = await rig.bot.run_probe(ProbeId.P2)
    assert res.status is ProbeStatus.OK
    assert res.observations["codes"]["off_tick"]["code"] == "VALIDATION_ERROR"
    assert rig.raw is not None and [k for k, _ in rig.raw.calls] == ["off_tick"]
    rig2 = make_rig(raw=FakeRaw(), p2_oversize_approved=True)
    await rig2.bot.run_probe(ProbeId.P2)
    assert rig2.raw is not None and [k for k, _ in rig2.raw.calls] == ["off_tick", "oversize"]


async def test_p2_acceptance_is_incident() -> None:
    rig = make_rig(raw=FakeRaw(status=201, code="OK"))
    sub = rig.bus.subscribe(AlertEvent)
    res = await rig.bot.run_probe(ProbeId.P2)
    assert res.status is ProbeStatus.FAILED and res.incident
    alert = sub.get_nowait()
    assert isinstance(alert, AlertEvent) and alert.level is AlertLevel.CRITICAL


# --------------------------------------------------------------------------------------
# P5
# --------------------------------------------------------------------------------------


async def test_p5_canonicalization() -> None:
    rig = make_rig()
    res = await rig.bot.run_probe(ProbeId.P5)
    assert res.status is ProbeStatus.OK, res.notes
    sent = rig.gateway.intents[0]
    assert sent.action is Action.SELL and sent.side is Side.YES
    assert sent.price >= 0.972  # at or above fair value
    assert sent.price >= 0.98  # never crosses the bid; joins the ask
    assert res.observations["sig_reported"] == "buy no 10 @ 0.02"


async def test_p5_docs_mismatch_is_incident_and_halts() -> None:
    rig = make_rig()
    rig.sig.canonicalize = False
    sub = rig.bus.subscribe(AlertEvent, PauseEvent)
    res = await rig.bot.run_probe(ProbeId.P5)
    assert res.status is ProbeStatus.FAILED and res.incident
    events = [sub.get_nowait(), sub.get_nowait()]
    assert any(isinstance(e, PauseEvent) for e in events)
    assert any(isinstance(e, AlertEvent) and e.level is AlertLevel.CRITICAL for e in events)
    assert not any(rig.sig.is_open(o) for o in rig.sig.orders.values())
    nxt = await rig.bot.run_probe(ProbeId.P6)
    assert nxt.status is ProbeStatus.SKIPPED and "halted" in nxt.notes[0]


async def test_risk_rejection_skips_without_retry() -> None:
    rig = make_rig(reject={"101"})
    res = await rig.bot.run_probe(ProbeId.P5)
    assert res.status is ProbeStatus.SKIPPED
    assert "risk manager rejected" in res.notes[0]
    assert len(rig.gateway.intents) == 1


# --------------------------------------------------------------------------------------
# P6
# --------------------------------------------------------------------------------------


async def test_p6_expiry() -> None:
    rig = make_rig()
    res = await rig.bot.run_probe(ProbeId.P6)
    assert res.status is ProbeStatus.OK, res.notes
    assert res.observations["open_after_placement"] is True
    assert res.observations["seconds_after_expiry_gone_from_open_orders"] is not None
    assert rig.gateway.intents[0].exchange_id == "101"


async def test_p6_not_expiring_is_incident() -> None:
    rig = make_rig()
    rig.sig.honor_expiry = False
    res = await rig.bot.run_probe(ProbeId.P6)
    assert res.status is ProbeStatus.FAILED and res.incident
    assert not any(o.open for o in rig.sig.orders.values())  # cancelled in cleanup


async def test_unexpected_fill_is_incident() -> None:
    rig = make_rig()
    rig.sig.fill_everything = True
    sub = rig.bus.subscribe(AlertEvent)
    res = await rig.bot.run_probe(ProbeId.P6)
    assert res.status is ProbeStatus.FAILED and res.incident
    assert "unexpected fill" in res.notes[0]
    assert isinstance(sub.get_nowait(), AlertEvent)
    assert rig.bot.halted_by is ProbeId.P6


# --------------------------------------------------------------------------------------
# P7
# --------------------------------------------------------------------------------------


async def test_p7_stp_happy_path() -> None:
    rig = make_rig()
    res = await rig.bot.run_probe(ProbeId.P7)
    assert res.status is ProbeStatus.OK, res.notes
    bid, sell = rig.gateway.intents
    assert bid.exchange_id == sell.exchange_id == "301"
    assert bid.price == sell.price == 0.5  # crossing sell at exactly our bid
    assert res.observations["sell_terminal_reason_code"] == STP_CODE


async def test_p7_third_party_hitting_bid_is_not_incident() -> None:
    rig = make_rig()
    rig.sig.auto_fill_passive = True
    res = await rig.bot.run_probe(ProbeId.P7)
    assert res.status is ProbeStatus.OK and not res.incident, res.notes
    assert res.cost == pytest.approx(5.0)


async def test_p7_self_match_is_incident() -> None:
    rig = make_rig()
    orig = rig.sig.submit

    def leaky(intent: OrderIntent) -> OrderRecord:
        rec = orig(intent)
        if intent.action is Action.SELL:
            return rec.model_copy(update={"quantity_traded": 10.0, "terminal_reason_code": None})
        return rec

    rig.sig.submit = leaky  # type: ignore[method-assign]
    res = await rig.bot.run_probe(ProbeId.P7)
    assert res.status is ProbeStatus.FAILED and res.incident
    assert "self-trade" in res.notes[0]


async def test_p7_only_when_our_bid_strictly_best() -> None:
    rig = make_rig(only={"301"}, fv={"301": 0.45})  # fair value sits ON the best bid
    res = await rig.bot.run_probe(ProbeId.P7)
    assert res.status is ProbeStatus.SKIPPED
    assert rig.gateway.intents == []


async def test_p7_skips_when_fv_not_on_tick() -> None:
    rig = make_rig(only={"101", "201"})
    res = await rig.bot.run_probe(ProbeId.P7)
    assert res.status is ProbeStatus.SKIPPED
    assert "needs Nate approval" in res.notes[0]
    assert rig.gateway.intents == []


# --------------------------------------------------------------------------------------
# P3 / P4
# --------------------------------------------------------------------------------------


async def test_p3_all_collateral() -> None:
    rig = make_rig()
    rig.sig.auto_fill_passive = True
    rig.sig.all_savings = 3.0
    res = await rig.bot.run_probe(ProbeId.P3)
    assert res.status is ProbeStatus.OK, res.notes
    assert res.observations["d_exchange"] == "201" and res.observations["r_exchange"] == "202"
    assert res.observations["no_on_r_savings_from_balance"] == pytest.approx(3.0)
    assert res.answer.startswith("Yes")
    for i in rig.gateway.intents:  # never above fair value
        assert i.side is Side.NO and i.edge() is not None and i.edge() >= -1e-9  # type: ignore[operator]
    assert res.cost == pytest.approx(10 * 0.595 + 10 * 0.4)


async def test_p4_netting_happy_path() -> None:
    rig = make_rig()
    rig.sig.auto_fill_passive = True
    res = await rig.bot.run_probe(ProbeId.P4)
    assert res.status is ProbeStatus.OK, res.notes
    ex = res.observations["exchange"]
    assert res.observations["position_after_no"] == 0
    assert res.observations["payout_observed"] == pytest.approx(10.0)
    yes, no = rig.gateway.intents
    assert yes.exchange_id == no.exchange_id == ex
    assert (yes.edge() or 0) >= 0 and (no.edge() or 0) >= 0


async def test_p4_skips_when_legs_do_not_fill() -> None:
    rig = make_rig(leg_wait_s=30)
    res = await rig.bot.run_probe(ProbeId.P4)
    assert res.status is ProbeStatus.SKIPPED
    assert "needs Nate approval to cross the spread" in res.notes[0]
    assert not any(rig.sig.is_open(o) for o in rig.sig.orders.values())
    assert rig.bot.spent == 0


async def test_p4_skips_when_no_compliant_exchange() -> None:
    rig = make_rig(only={"301"})  # FV exactly on tick: YES bid would touch our NO bid
    res = await rig.bot.run_probe(ProbeId.P4)
    assert res.status is ProbeStatus.SKIPPED
    assert "needs Nate approval" in res.notes[0]
    assert rig.gateway.intents == []


# --------------------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------------------


async def test_budget_enforced() -> None:
    rig = make_rig(budget=0.1)
    res = await rig.bot.run_probe(ProbeId.P5)  # worst case 10 x 0.02 = 0.2 > 0.1
    assert res.status is ProbeStatus.SKIPPED and "budget" in res.notes[0]
    assert rig.gateway.intents == []
    rig.sig.auto_fill_passive = True
    res3 = await rig.bot.run_probe(ProbeId.P3)
    assert res3.status is ProbeStatus.SKIPPED and "budget" in res3.notes[0]


# --------------------------------------------------------------------------------------
# P8
# --------------------------------------------------------------------------------------


async def test_p8_latency_and_realtime() -> None:
    rig = make_rig(start_at=None)
    rig.bot._sub = rig.bus.subscribe(FillEvent, name="probes")
    await rig.bot.run_probe(ProbeId.P5)
    oid = next(iter(rig.sig.orders))
    rig.bot._rest_seen[oid] = rig.clock.now() + timedelta(seconds=2)
    await rig.bus.publish(FillEvent(
        ts=rig.clock.now() + timedelta(seconds=1),
        fill=Fill(order_id=oid, exchange_id="101", market_id="m101", side=Side.NO,
                  price=0.98, quantity=10, executed_at=rig.clock.now())))
    t0 = rig.clock.now()
    res = await rig.bot.run_probe(ProbeId.P8)
    assert res.status is ProbeStatus.OK
    assert res.observations["read_balance"]["n"] == 20
    assert res.observations["realtime_fill_delay_after_execution"]["p50_ms"] == 1000
    assert res.observations["rest_saw_fill_after_realtime"]["p50_ms"] == 1000
    assert isinstance(res.observations["write_sent_to_response"], dict)
    assert (rig.clock.now() - t0).total_seconds() >= 19  # reads spaced out


# --------------------------------------------------------------------------------------
# P0 gating
# --------------------------------------------------------------------------------------


async def test_p0_refuses_before_1216() -> None:
    rig = make_rig()
    res = await rig.bot.run_p0()
    assert res.status is ProbeStatus.SKIPPED
    assert rig.kill.engaged == []
    assert rig.gateway.intents == []


async def test_run_all_never_runs_p0_implicitly() -> None:
    rig = make_rig()
    results = await rig.bot.run_all()
    assert [r.id for r in results] == ["P1", "P2", "P5", "P6", "P7", "P3", "P4", "P8"]
    assert rig.kill.engaged == []
    assert len(rig.saved) == 8


async def test_p0_live_after_1216() -> None:
    rig = make_rig(start=P0_TIME + timedelta(minutes=1))
    res = await rig.bot.run_p0()
    assert res.status is ProbeStatus.OK, res.notes
    assert rig.kill.engaged and rig.kill.engaged[0][1] == "probe:P0"
    assert res.observations["account_open_orders_after_kill"] == 0
    assert any("sigcup enable" in m for m in rig.console)


async def test_run_all_with_p0_waits_until_1216() -> None:
    rig = make_rig()
    results = await rig.bot.run_all(run_p0=True)
    assert results[-1].id == "P0"
    assert results[-1].status is ProbeStatus.OK, results[-1].notes
    assert results[-1].started_at is not None and results[-1].started_at >= P0_TIME


async def test_p0_skipped_after_incident() -> None:
    rig = make_rig(start=P0_TIME + timedelta(minutes=1))
    rig.sig.canonicalize = False
    await rig.bot.run_probe(ProbeId.P5)
    res = await rig.bot.run_p0()
    assert res.status is ProbeStatus.SKIPPED and rig.kill.engaged == []


# --------------------------------------------------------------------------------------
# Paper mode and report
# --------------------------------------------------------------------------------------


async def test_paper_mode_marks_results() -> None:
    rig = make_rig(mode=ExecMode.PAPER)
    res = await rig.bot.run_probe(ProbeId.P5)
    assert res.status is ProbeStatus.OK and res.paper
    assert PAPER_MARK in res.answer
    assert rig.sig.orders == {}  # nothing reached SIG
    p0 = make_rig(mode=ExecMode.PAPER, start=P0_TIME)
    r0 = await p0.bot.run_p0()
    assert r0.paper and p0.kill.engaged == []


async def test_report_rendering(tmp_path: Path) -> None:
    from sigcup.bots.probe_report import write_report

    rig = make_rig()
    rig.sig.auto_fill_passive = True
    await rig.bot.run_probe(ProbeId.P1)
    await rig.bot.run_probe(ProbeId.P2)
    text = render_report(rig.bot.results, generated_at=rig.clock.now(), budget=300)
    assert "# Probe Results, 2026-10-01" in text
    assert "## P1: Do resting buy orders reserve" in text
    assert "**What it means for strategy:**" in text
    assert "| P2 |" in text and "Skipped" in text
    path = write_report(rig.bot.results, generated_at=rig.clock.now(), budget=300,
                        path=tmp_path / "r.md")
    assert path.read_text() == text
    paper = render_report(
        [ProbeResult(id="P5", question="q", method="m", status=ProbeStatus.OK, paper=True)],
        generated_at=rig.clock.now(), budget=300,
    )
    assert PAPER_MARK in paper


# --------------------------------------------------------------------------------------
# Cleanup must not touch other bots' orders (review fix)
# --------------------------------------------------------------------------------------


class _SniperRacingGateway(FakeGateway):
    """After the probe's first submit, 'the sniper' rests an order on the same exchange
    (after the probe's foreign-order check already ran)."""

    def __init__(self, sig: FakeSig) -> None:
        super().__init__(sig)
        self.foreign_id: str | None = None

    async def submit(self, intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        out = await super().submit(intent)
        if self.foreign_id is None:
            self.foreign_id = "sniper-77"
            self.sig.orders[self.foreign_id] = FakeOrder(
                self.foreign_id, intent.exchange_id, intent.market_id, Side.YES, 0.3, 50, None
            )
        return out


@pytest.mark.parametrize("pid", [ProbeId.P1, ProbeId.P5, ProbeId.P6])
async def test_cleanup_never_cancels_other_bots_orders(pid: ProbeId) -> None:
    rig = make_rig()
    gw = _SniperRacingGateway(rig.sig)
    rig.bot.gateway = gw
    res = await rig.bot.run_probe(pid)
    assert res.status is ProbeStatus.OK, res.notes
    assert gw.foreign_id is not None
    assert rig.sig.orders[gw.foreign_id].open, "probe cleanup cancelled the sniper's order"
    assert rig.sig.cancel_calls == []  # no account-wide cancel-all was needed
    probe_ids = {o for o in rig.sig.orders if o != gw.foreign_id}
    assert not any(rig.sig.is_open(rig.sig.orders[o]) for o in probe_ids)


class _UnknownIdGateway(FakeGateway):
    async def submit(self, intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        dec, rec = await super().submit(intent)
        assert rec is not None
        return dec, rec.model_copy(update={"order_id": None, "status": OrderStatus.UNKNOWN})


async def test_unknown_order_id_falls_back_to_cancel_all_on_that_exchange() -> None:
    rig = make_rig()
    rig.bot.gateway = _UnknownIdGateway(rig.sig)
    res = await rig.bot.run_probe(ProbeId.P5)
    assert res.status is ProbeStatus.FAILED and res.incident
    sent = {i.exchange_id for i in rig.bot.gateway.intents}
    assert set(rig.sig.cancel_calls) == sent
    assert not any(rig.sig.is_open(o) for o in rig.sig.orders.values())


class _RaisingGateway(FakeGateway):
    async def submit(self, intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        self.sig.submit(intent)  # the order reached SIG ...
        raise RuntimeError("connection dropped")  # ... but we never got the answer


async def test_submit_exception_cancels_exchange_via_fallback() -> None:
    rig = make_rig()
    rig.bot.gateway = _RaisingGateway(rig.sig)
    res = await rig.bot.run_probe(ProbeId.P6)
    assert res.incident
    assert rig.sig.cancel_calls == ["101"]
    assert not any(rig.sig.is_open(o) for o in rig.sig.orders.values())


def test_probe_config_only_filters_the_run_order() -> None:
    """Nate 10-06: ``--probes-only P3`` runs just P3, in the usual order."""
    from sigcup.bots.probes import DEFAULT_ORDER, ProbeConfig

    cfg = ProbeConfig(start_at=None, write_report=False, only=("P3",))
    assert [p for p in DEFAULT_ORDER if not cfg.only or p.value in cfg.only] == [
        p for p in DEFAULT_ORDER if p.value == "P3"]
    assert ProbeConfig().only == ()
