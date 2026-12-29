"""Opening sniper tests: FakeClock + fake gateway/providers, no network."""

from __future__ import annotations

import ast
import functools
import itertools
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.bots.common import (
    KeyWriteWindow,
    MarkoutTracker,
    confidence_factor,
    d_delta_sign,
    min_edge_tier,
    split_order_quantities,
)
from sigcup.bots.sniper import (
    Candidate,
    CandidateEngine,
    ExposureView,
    OpeningSniper,
    format_preview_table,
    main_preview,
    make_not_open_predicate,
    preview,
)
from sigcup.bots.sniper import SniperConfig as LiveSniperConfig
from sigcup.bots.sniper_report import FillLine, SniperSummary, render_report
from sigcup.core.bus import EventBus
from sigcup.core.clock import OPEN_AT, FakeClock
from sigcup.core.config import RiskLimits
from sigcup.core.models import (
    Action,
    AlertLevel,
    BookLevel,
    BookUpdate,
    BookVersion,
    FairValue,
    FairValueSource,
    Fill,
    FillEvent,
    KeyName,
    KillEvent,
    MappingRow,
    MappingStatus,
    MultiLegIntent,
    OrderBook,
    OrderIntent,
    OrderRecord,
    OrderStatus,
    OrderUpdateEvent,
    Party,
    PauseEvent,
    Quote,
    RejectReason,
    RiskDecision,
    Side,
    Source,
    Speed,
)

T_PRE = OPEN_AT - timedelta(minutes=5, seconds=1)  # 11:54:59
# Tests pin the original (pre-13:00) sizing limits; production defaults may be raised.
LIMITS = RiskLimits(sniper_budget=35_000, sniper_exchange_cap=3_000, max_order_cost=1_500,
                    max_abs_d_delta=25_000, max_capital_at_risk=60_000)


class SniperConfig(LiveSniperConfig):
    """These tests predate the 15 pt edge (Nate ~19:30 ET): they pin the original 4 / 7 pt
    tiers with the sweep exception off. The new rule is covered by test_sniper_sweep.py."""

    edge_tight: float = 0.04
    edge_loose: float = 0.07
    sweep_enabled: bool = False


@pytest.fixture(autouse=True)
def _pin_default_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    import sigcup.bots.sniper as sniper_mod

    monkeypatch.setattr(sniper_mod, "RiskLimits", lambda: LIMITS)


# --------------------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------------------


class ScriptedClock(FakeClock):
    """FakeClock that runs callbacks once time reaches given instants."""

    def __init__(self, start: datetime) -> None:
        super().__init__(start)
        self.actions: list[tuple[datetime, Callable[[], None]]] = []

    def at(self, when: datetime, fn: Callable[[], None]) -> None:
        self.actions.append((when, fn))

    async def sleep_until(self, when: datetime) -> None:
        await super().sleep_until(when)
        due = [a for a in self.actions if a[0] <= self.now()]
        self.actions = [a for a in self.actions if a[0] > self.now()]
        for _, fn in due:
            fn()


@dataclass
class FVSpec:
    p: float
    conf: float = 0.9
    kalshi: float | None = None
    poly: float | None = None
    stale_s: float = 0.0


class FakeFV:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.specs: dict[str, FVSpec] = {}

    def set(self, ex: str, p: float, *, conf: float = 0.9, kalshi: float | None = None,
            poly: float | None = None, stale_s: float = 0.0, both: bool = True) -> None:
        if kalshi is None and poly is None:
            kalshi = p
            poly = p if both else None
        self.specs[ex] = FVSpec(p, conf, kalshi, poly, stale_s)

    def get(self, exchange_id: str) -> FairValue | None:
        s = self.specs.get(exchange_id)
        if s is None:
            return None
        srcs = []
        if s.kalshi is not None:
            srcs.append(FairValueSource(source=Source.KALSHI, external_id="K", p=s.kalshi,
                                        weight=0.5, spread=0.01, age_s=1))
        if s.poly is not None:
            srcs.append(FairValueSource(source=Source.POLYMARKET, external_id="P", p=s.poly,
                                        weight=0.5, spread=0.01, age_s=1))
        dis = abs(s.kalshi - s.poly) if s.kalshi is not None and s.poly is not None else None
        ts = self.clock.now() - timedelta(seconds=s.stale_s)
        return FairValue(exchange_id=exchange_id, p=s.p, confidence=s.conf, sources=srcs,
                         source_disagreement=dis, ts=ts, input_ts=ts)


class FakeMappings:
    def __init__(self) -> None:
        self._rows: dict[str, MappingRow] = {}

    def add(self, ex: str, party: Party | None = Party.DEM, verified: bool = True,
            title: str | None = None) -> None:
        self._rows[ex] = MappingRow(
            sig_market_id=f"m{ex}", sig_exchange_id=ex, title=title or f"Race {ex} ({party})",
            party=party, office=None, state=None,
            status=MappingStatus.VERIFIED if verified else MappingStatus.AUTO,
        )

    def get(self, exchange_id: str) -> MappingRow | None:
        return self._rows.get(exchange_id)

    def is_verified(self, exchange_id: str) -> bool:
        r = self._rows.get(exchange_id)
        return r is not None and r.tradable

    def party(self, exchange_id: str) -> Party | None:
        r = self._rows.get(exchange_id)
        return r.party if r else None

    def rows(self) -> Sequence[MappingRow]:
        return list(self._rows.values())


class FakeBooks:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.books: dict[str, OrderBook] = {}

    def set(self, ex: str, bid: float | None, ask: float | None, qty: float = 1000,
            at: datetime | None = None) -> None:
        self.books[ex] = OrderBook(
            exchange_id=ex, market_id=f"m{ex}",
            bids=[BookLevel(price=bid, quantity=qty)] if bid is not None else [],
            asks=[BookLevel(price=ask, quantity=qty)] if ask is not None else [],
            received_at=at or self.clock.now(),
        )

    def get(self, exchange_id: str) -> OrderBook | None:
        return self.books.get(exchange_id)


Responder = Callable[[OrderIntent, datetime], tuple[RiskDecision, OrderRecord | None]]


def accept(intent: OrderIntent, now: datetime,
           status: OrderStatus = OrderStatus.RESTING) -> tuple[RiskDecision, OrderRecord]:
    key = uuid.uuid4()
    dec = RiskDecision(intent_id=intent.intent_id, approved=True, idempotency_key=key)
    rec = OrderRecord(
        idempotency_key=key, intent_id=intent.intent_id, key_name=intent.bot,
        exchange_id=intent.exchange_id, status=status, order_id=f"o{uuid.uuid4().hex[:8]}",
        side=intent.side, action=intent.action, price=intent.price, quantity=intent.quantity,
        remaining_quantity=float(intent.quantity), sent_at=now,
    )
    return dec, rec


def sig_reject(intent: OrderIntent, http: int, code: str,
               msg: str = "") -> tuple[RiskDecision, OrderRecord]:
    key = uuid.uuid4()
    dec = RiskDecision(intent_id=intent.intent_id, approved=True, idempotency_key=key)
    rec = OrderRecord(
        idempotency_key=key, intent_id=intent.intent_id, key_name=intent.bot,
        exchange_id=intent.exchange_id, status=OrderStatus.REJECTED, http_status=http,
        error_code=code, error_message=msg,
    )
    return dec, rec


def not_open(intent: OrderIntent, _now: datetime) -> tuple[RiskDecision, OrderRecord]:
    return sig_reject(intent, 403, "FORBIDDEN", "Trading has not started")


@dataclass
class Call:
    at: datetime
    intents: list[OrderIntent]


@dataclass
class FakeGateway:
    clock: FakeClock
    responder: Responder = accept
    calls: list[Call] = field(default_factory=list)
    cancels: list[dict[str, Any]] = field(default_factory=list)

    async def submit(self, intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        return (await self.submit_batch([intent]))[0]

    async def submit_batch(
        self, intents: Sequence[OrderIntent]
    ) -> list[tuple[RiskDecision, OrderRecord | None]]:
        now = self.clock.now()
        self.calls.append(Call(now, list(intents)))
        return [self.responder(i, now) for i in intents]

    async def submit_multi_leg(
        self, group: MultiLegIntent
    ) -> tuple[list[RiskDecision], list[OrderRecord]]:
        raise NotImplementedError

    async def cancel_all(self, *, exchange_id: str | None = None,
                         market_id: str | None = None, reason: str) -> int:
        self.cancels.append({"exchange_id": exchange_id, "market_id": market_id, "reason": reason})
        return 1

    async def cancel_order(self, order_id: str, *, reason: str) -> bool:
        self.cancels.append({"order_id": order_id, "reason": reason})
        return True

    def intents(self) -> list[OrderIntent]:
        return [i for c in self.calls for i in c.intents]


@dataclass
class World:
    clock: ScriptedClock
    fv: FakeFV
    maps: FakeMappings
    books: FakeBooks
    gw: FakeGateway
    bus: EventBus

    def add(self, ex: str, fair: float, bid: float | None, ask: float | None, *,
            party: Party | None = Party.DEM, qty: float = 1000, conf: float = 1.0,
            title: str | None = None, **fvkw: Any) -> None:
        self.maps.add(ex, party, title=title)
        self.fv.set(ex, fair, conf=conf, **fvkw)
        self.books.set(ex, bid, ask, qty)

    def sniper(self, tmp_path: Path | None = None, **kw: Any) -> OpeningSniper:
        cfg_kw = kw.pop("cfg", {})
        cfg = SniperConfig(**{"tail_s": 0.0, **cfg_kw})
        return OpeningSniper(
            gateway=self.gw, fair_values=self.fv, mappings=self.maps, books=self.books,
            clock=self.clock, config=cfg, bus=self.bus,
            report_path=(tmp_path / "report.md") if tmp_path else None, **kw,
        )


@pytest.fixture
def world() -> World:
    clock = ScriptedClock(T_PRE)
    return World(clock, FakeFV(clock), FakeMappings(), FakeBooks(clock), FakeGateway(clock),
                 EventBus())


def engine(w: World, **cfg: Any) -> CandidateEngine:
    return CandidateEngine(fair_values=w.fv, mappings=w.maps, books=w.books, limits=LIMITS,
                           config=SniperConfig(**cfg))


def cands(w: World, exposure: ExposureView | None = None) -> dict[str, Candidate]:
    out = engine(w).candidates(now=w.clock.now(), quotes={}, exposure=exposure or ExposureView())
    return {c.exchange_id: c for c in out}


# --------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------


def test_confidence_factor_linear() -> None:
    assert confidence_factor(0.5) == 0
    assert confidence_factor(0.75) == pytest.approx(0.5)
    assert confidence_factor(1.0) == 1
    assert confidence_factor(0.3) == 0


def test_d_delta_sign() -> None:
    assert d_delta_sign(Party.DEM, Side.YES) == 1
    assert d_delta_sign(Party.REP, Side.NO) == 1
    assert d_delta_sign(Party.DEM, Side.NO) == -1
    assert d_delta_sign(Party.REP, Side.YES) == -1


def test_split_order_quantities() -> None:
    assert split_order_quantities(6000, 0.5, 1500) == [3000, 3000]
    assert split_order_quantities(100, 0.5, 1500) == [100]
    assert split_order_quantities(3500, 0.5, 1500) == [3000, 500]
    assert all(q * 0.995 <= 1500 for q in split_order_quantities(3015, 0.995, 1500))


def test_key_write_window() -> None:
    w = KeyWriteWindow(capacity=2, window_s=60)
    t = OPEN_AT
    w.record(t)
    w.record(t + timedelta(seconds=1))
    assert w.available(t + timedelta(seconds=2)) == 0
    assert w.next_free_at(t + timedelta(seconds=2)) == t + timedelta(seconds=60)
    assert w.available(t + timedelta(seconds=60.5)) == 1
    w.block_for(t + timedelta(seconds=61), 60)
    assert w.available(t + timedelta(seconds=100)) == 0


@pytest.mark.parametrize(
    ("kalshi", "poly", "expected"),
    [(0.60, 0.62, 0.04), (0.60, 0.65, 0.04), (0.60, 0.68, 0.07), (0.60, 0.71, None),
     (0.60, None, 0.07)],
)
def test_min_edge_tiers(world: World, kalshi: float, poly: float | None,
                        expected: float | None) -> None:
    world.fv.set("1", 0.6, kalshi=kalshi, poly=poly)
    fv = world.fv.get("1")
    assert fv is not None
    assert min_edge_tier(fv).min_edge == expected


# --------------------------------------------------------------------------------------
# Candidate selection
# --------------------------------------------------------------------------------------


def test_buy_yes_candidate(world: World) -> None:
    world.add("1", 0.60, 0.50, 0.55)
    c = cands(world)["1"]
    assert c.decision == "selected"
    assert c.side is Side.YES and c.price == 0.55
    assert c.edge == pytest.approx(0.05)
    assert c.min_edge == 0.04


def test_buy_no_candidate_is_explicit_buy_no(world: World) -> None:
    world.add("1", 0.40, 0.46, 0.50)
    c = cands(world)["1"]
    assert c.selected and c.side is Side.NO
    assert c.price == pytest.approx(0.54)
    assert c.edge == pytest.approx(0.06)


def test_single_source_needs_seven_points(world: World) -> None:
    world.add("1", 0.60, 0.50, 0.55, both=False)
    world.add("2", 0.60, 0.50, 0.53, both=False)
    out = cands(world)
    assert out["1"].decision == "skip:no_edge"
    assert out["2"].selected and out["2"].min_edge == 0.07


def test_disagreement_skip_and_moderate_tier(world: World) -> None:
    world.add("1", 0.60, 0.40, 0.45, kalshi=0.55, poly=0.66)  # 0.11 apart -> skip
    world.add("2", 0.60, 0.40, 0.55, kalshi=0.57, poly=0.64)  # 0.07 apart -> 0.07 needed
    world.add("3", 0.60, 0.40, 0.53, kalshi=0.57, poly=0.64)
    out = cands(world)
    assert out["1"].decision == "skip:sources_disagree"
    assert out["2"].decision == "skip:no_edge"
    assert out["3"].selected and out["3"].min_edge == 0.07


def test_filters(world: World) -> None:
    world.add("lowconf", 0.60, 0.50, 0.55, conf=0.69)
    world.add("stale", 0.60, 0.50, 0.55, stale_s=61)
    world.add("noparty", 0.60, 0.50, 0.55, party=None)
    world.maps.add("unverified", Party.DEM, verified=False)
    world.fv.set("unverified", 0.6)
    world.books.set("unverified", 0.5, 0.55)
    world.add("onesided", 0.10, None, 0.05)  # no bid, ask 0.05: buy YES works
    world.add("empty", 0.50, None, None)
    world.maps.add("nobook", Party.DEM)
    world.fv.set("nobook", 0.6)
    out = cands(world)
    assert out["lowconf"].decision == "skip:low_confidence"
    assert out["stale"].decision == "skip:fv_stale"
    assert out["noparty"].decision == "skip:party_unknown"
    assert "unverified" not in out  # never even evaluated
    ev = engine(world).evaluate("unverified", now=world.clock.now(), quote=None,
                                exposure=ExposureView())
    assert ev.decision == "skip:not_verified"
    assert out["onesided"].selected and out["onesided"].side is Side.YES
    assert out["empty"].decision == "skip:no_edge"
    assert out["nobook"].decision == "skip:no_book"


# --------------------------------------------------------------------------------------
# Sizing
# --------------------------------------------------------------------------------------


def test_size_displayed_cap_and_confidence(world: World) -> None:
    world.add("disp", 0.60, 0.40, 0.50, qty=1000)  # displayed binds
    world.add("cap", 0.60, 0.40, 0.50, qty=100_000)  # 3000/0.5 = 6000 binds
    world.add("conf", 0.60, 0.40, 0.50, qty=100_000, conf=0.75)  # x0.5 -> 3000
    out = cands(world)
    assert out["disp"].qty == 1000
    assert out["cap"].qty == 6000 and out["cap"].cost == pytest.approx(3000)
    assert out["conf"].qty == 3000


def test_per_order_split_respects_1500(world: World, tmp_path: Path) -> None:
    world.add("cap", 0.60, 0.40, 0.50, qty=100_000)
    s = world.sniper()
    specs = s._order_specs(cands(world).values())
    assert [q for _, q in specs] == [3000, 3000]
    assert all(q * 0.5 <= LIMITS.max_order_cost for _, q in specs)


def test_greedy_budget_by_expected_value(world: World) -> None:
    # 14 exchanges x 3,000 cost = 42,000 > 35,000 budget
    for i in range(14):
        world.add(f"e{i}", 0.60 + i * 0.005, 0.40, 0.50, qty=100_000,
                  party=Party.DEM if i % 2 else Party.REP)  # keep D-delta neutral
    out = list(cands(world).values())
    sel = [c for c in out if c.selected]
    assert sum(c.cost for c in sel) <= LIMITS.sniper_budget + 1e-6
    assert sum(c.cost for c in sel) == pytest.approx(35_000)
    skipped = {c.exchange_id for c in out if c.decision == "skip:budget"}
    assert skipped == {"e0", "e1"}  # lowest EV dropped
    trimmed = [c for c in sel if c.note.startswith("trimmed")]
    assert [c.exchange_id for c in trimmed] == ["e2"]


class _FakeRoom:
    """Cost-based DRoom stand-in: charge = price x qty in one measure."""

    def __init__(self, remaining: float) -> None:
        self.remaining = remaining

    def fits(self, exchange_id: str, side: Side, price: float, qty: float) -> bool:
        return price * qty <= self.remaining + 1e-9

    def take(self, exchange_id: str, side: Side, price: float, qty: float) -> bool:
        if not self.fits(exchange_id, side, price, qty):
            return False
        self.remaining -= price * qty
        return True


class _FakeAccount:
    def __init__(self, pro_d: float, pro_r: float) -> None:
        self.rooms = {1: pro_d, -1: pro_r}
        self.calls = 0

    def d_room(self, direction: int, share: float = 1.0) -> _FakeRoom:
        self.calls += 1
        return _FakeRoom(self.rooms[direction] * share)


def test_d_prefilter_uses_account_d_room(world: World) -> None:
    world.add("dyes", 0.60, 0.40, 0.50, qty=100_000, party=Party.DEM)  # pro-D
    world.add("dyes2", 0.60, 0.40, 0.50, qty=100_000, party=Party.DEM)  # pro-D
    world.add("ryes", 0.60, 0.40, 0.50, qty=100_000, party=Party.REP)  # pro-R
    acct = _FakeAccount(pro_d=1_500, pro_r=0)
    eng = CandidateEngine(fair_values=world.fv, mappings=world.maps, books=world.books,
                          limits=LIMITS, config=SniperConfig(), account_view=lambda: acct)
    # A huge legacy d_delta would block everything; the account view is used instead.
    out = {c.exchange_id: c for c in eng.candidates(
        now=world.clock.now(), quotes={}, exposure=ExposureView(d_delta=1e9))}
    assert acct.calls == 2  # one view read per allocation, both directions
    pro_d = sorted((out["dyes"].cost, out["dyes2"].cost))
    assert pro_d == [pytest.approx(0.0), pytest.approx(1_500)]  # room shared, deducted
    assert out["ryes"].decision == "skip:d_delta"  # no pro-R room


def test_d_prefilter_matches_risk_layer_room(world: World, tmp_path: Path) -> None:
    """Real ExposureBook (swing D-delta): the sniper takes exactly the largest size the
    risk layer's d_room allows."""
    from sigcup.core.models import Office
    from tests.risk.fakes import REFORM_LIMITS, make_env, position

    env = make_env(tmp_path, limits=REFORM_LIMITS)
    env.book.configure(REFORM_LIMITS)
    env.mapping.add("100", Party.DEM, office=Office.SENATE)
    env.fv.set("100", 0.6)
    env.fv.set("101", 0.5)
    env.book.load_positions([position("101", 85_000, 42_500)], env.clock.now())
    world.add("100", 0.60, 0.40, 0.50, qty=100_000, party=Party.DEM)
    lim = LIMITS.model_copy(update={"sniper_exchange_cap": 50_000})
    eng = CandidateEngine(fair_values=world.fv, mappings=world.maps, books=world.books,
                          limits=lim, config=SniperConfig(normal_exchange_cap=None),
                          account_view=env.book.view)
    c = eng.candidates(now=world.clock.now(), quotes={}, exposure=ExposureView())[0]
    room = env.book.view().d_room(1)
    assert c.decision == "selected" and c.side is Side.YES
    assert c.qty < 100_000  # trimmed by the D room
    assert room.fits("100", Side.YES, 0.5, c.qty)
    assert not room.fits("100", Side.YES, 0.5, c.qty + 1)


def test_race_prefilter_trims_and_skips_capped_race(world: World, tmp_path: Path) -> None:
    """Per-race cap (Nate ~21:00 ET 10-01): 1077 NO already near the RI cap -> the
    sniper trims a pro-D RI leg to the room left, skips a second one (room taken), and
    leaves other races alone."""
    from tests.risk.fakes import BASELINE_LIMITS, make_env, position

    lim_r = BASELINE_LIMITS.model_copy(update={"max_race_cost": 25_000.0,
                                               "max_abs_d_delta": 1e9})
    env = make_env(tmp_path, limits=lim_r)
    env.mapping.add("1076", Party.DEM, state="RI")
    env.mapping.add("1077", Party.REP, state="RI")
    env.mapping.add("1080", Party.DEM, state="RI")  # third RI exchange (pro-D YES)
    env.mapping.add("me", Party.DEM, state="ME")
    env.book.load_positions([position("1077", -60_000, 24_500)], env.clock.now())
    for ex, party in (("1076", Party.DEM), ("1080", Party.DEM), ("me", Party.DEM)):
        world.add(ex, 0.60, 0.40, 0.50, qty=100_000, party=party)
    eng = CandidateEngine(fair_values=world.fv, mappings=world.maps, books=world.books,
                          limits=LIMITS.model_copy(update={"max_abs_d_delta": 1e9}),
                          config=SniperConfig(), account_view=env.book.view)
    out = {c.exchange_id: c for c in eng.candidates(now=world.clock.now(), quotes={},
                                                     exposure=ExposureView())}
    ri = sorted((out["1076"], out["1080"]), key=lambda c: c.qty)
    assert ri[0].decision == "skip:race_cap" and ri[0].qty == 0
    assert ri[1].decision == "selected" and ri[1].cost <= 500 + 1e-6
    assert ri[1].qty == 1_000 and "race_cap" in ri[1].note  # 500 room / 0.50
    assert out["me"].decision == "selected" and out["me"].qty > 1_000
    # Over the cap: nothing on RI pro-D at all.
    env.book.load_positions([position("1077", -80_000, 30_000)], env.clock.now())
    out = {c.exchange_id: c for c in eng.candidates(now=world.clock.now(), quotes={},
                                                     exposure=ExposureView())}
    assert out["1076"].decision == out["1080"].decision == "skip:race_cap"


def test_d_delta_constraint(world: World) -> None:
    world.add("dyes", 0.60, 0.40, 0.50, qty=100_000, party=Party.DEM)  # +1
    world.add("ryes", 0.60, 0.40, 0.50, qty=100_000, party=Party.REP)  # -1
    out = cands(world, ExposureView(d_delta=24_000))
    assert out["dyes"].cost == pytest.approx(1000)  # only 1,000 of room
    assert out["ryes"].cost == pytest.approx(3000)
    out = cands(world, ExposureView(d_delta=25_000))
    assert out["dyes"].decision == "skip:d_delta"


# --------------------------------------------------------------------------------------
# Full run: timeline, firing, keys
# --------------------------------------------------------------------------------------


async def test_fires_exactly_at_open_with_correct_intents(world: World, tmp_path: Path) -> None:
    world.add("1", 0.60, 0.50, 0.55)
    world.add("2", 0.40, 0.46, 0.50, party=Party.REP)
    rows: list[dict[str, Any]] = []

    async def sink(row: dict[str, Any]) -> None:
        rows.append(row)

    s = world.sniper(tmp_path, record_sniper_candidate=sink)
    summary = await s.run()
    first = world.gw.calls[0]
    assert first.at == OPEN_AT
    for i in first.intents:
        assert i.strategy == "sniper" and i.speed is Speed.FAST and i.action is Action.BUY
        assert i.expiration == OPEN_AT + timedelta(minutes=3)
        assert i.fair_value is not None and i.min_edge == 0.04
        assert i.edge() is not None and i.edge() >= 0.04 - 1e-9  # type: ignore[operator]
        assert i.reason.startswith("sniper:")
    sides = {i.exchange_id: (i.side, i.price) for i in first.intents}
    assert sides["1"] == (Side.YES, 0.55)
    assert sides["2"] == (Side.NO, 0.54)
    assert summary.opened_at == OPEN_AT
    assert {r["phase"] for r in rows} >= {"precompute", "refresh", "open", "rescan"}
    assert (tmp_path / "report.md").exists()


async def test_batches_of_50_alternate_keys(world: World) -> None:
    for i in range(120):
        world.add(f"e{i:03d}", 0.10, None, 0.05, qty=100)
    s = world.sniper(cfg={"rescan_window_s": 1})
    await s.run()
    open_calls = [c for c in world.gw.calls if c.at == OPEN_AT]
    assert [len(c.intents) for c in open_calls] == [50, 50, 20]
    keys = [{i.bot for i in c.intents} for c in open_calls]
    assert keys == [{KeyName.SNIPER}, {KeyName.OPS}, {KeyName.SNIPER}]


async def test_refresh_at_115950_drops_vanished_edge(world: World) -> None:
    world.add("1", 0.60, 0.50, 0.55)
    world.add("2", 0.60, 0.50, 0.54)

    class QR:
        calls: list[list[str]] = []  # noqa: RUF012

        async def get_prices(self, ids: Sequence[str]) -> Any:
            self.calls.append(list(ids))
            now = world.clock.now()

            @dataclass
            class Bundle:
                quotes: list[Quote]

            return Bundle([Quote(exchange_id="1", market_id="m1", latest_price=None,
                                 best_bid=0.55, best_ask=0.59, spread=0.04, ts=now)])

    qr = QR()
    s = world.sniper(quote_reader=qr, cfg={"rescan_window_s": 1, "refresh_on_rescan": False})
    await s.run()
    assert qr.calls and sorted(qr.calls[0]) == ["1", "2"]
    fired = {i.exchange_id for i in world.gw.calls[0].intents}
    assert fired == {"2"}


async def test_book_seeder_fills_missing_books(world: World) -> None:
    world.maps.add("1", Party.DEM)
    world.fv.set("1", 0.6)
    seeded: list[list[str]] = []

    async def seeder(ids: Sequence[str]) -> list[OrderBook]:
        seeded.append(list(ids))
        return [OrderBook(exchange_id="1", market_id="m1",
                          asks=[BookLevel(price=0.5, quantity=100)],
                          received_at=world.clock.now())]

    s = world.sniper(book_seeder=seeder, cfg={"rescan_window_s": 1})
    await s.run()
    assert seeded == [["1"]]
    assert [i.exchange_id for i in world.gw.calls[0].intents] == ["1"]


# --------------------------------------------------------------------------------------
# Not-open handling
# --------------------------------------------------------------------------------------


def test_not_open_predicate() -> None:
    pred = make_not_open_predicate(SniperConfig())
    i = OrderIntent(bot=KeyName.SNIPER, strategy="sniper", exchange_id="1", market_id="1",
                    side=Side.YES, action=Action.BUY, quantity=1, price=0.5)
    assert pred(*not_open(i, OPEN_AT))
    assert pred(*sig_reject(i, 400, "MARKET_CLOSED"))
    assert pred(*sig_reject(i, 400, "VALIDATION_ERROR", "Market is not open yet"))
    assert not pred(*sig_reject(i, 403, "TERMS_NOT_ACKNOWLEDGED"))
    assert not pred(*sig_reject(i, 403, "INSUFFICIENT_SCOPES"))
    assert not pred(*sig_reject(i, 400, "VALIDATION_ERROR", "price off tick"))
    risk = RiskDecision(intent_id=i.intent_id, approved=False,
                        reasons=[RejectReason.MARKET_NOT_OPEN])
    assert pred(risk, None)
    assert not pred(*accept(i, OPEN_AT))


async def test_not_open_retry_then_open(world: World) -> None:
    for i in range(60):  # 60 orders -> retry probe batch of 50, then the rest
        world.add(f"e{i:02d}", 0.10, None, 0.05, qty=100)
    opens = OPEN_AT + timedelta(seconds=5)

    def responder(intent: OrderIntent, now: datetime) -> tuple[RiskDecision, OrderRecord | None]:
        return not_open(intent, now) if now < opens else accept(intent, now)

    world.gw.responder = responder
    s = world.sniper(cfg={"rescan_window_s": 20})
    summary = await s.run()
    retry_calls = [c for c in world.gw.calls if OPEN_AT < c.at <= opens]
    gaps = [(b.at - a.at).total_seconds() for a, b in zip(world.gw.calls, world.gw.calls[1:],
                                                          strict=False) if b.at <= opens]
    assert all(g >= 1.0 - 1e-9 for g in gaps if g > 0)
    assert all(len(c.intents) <= 50 for c in retry_calls)
    retry_keys = [c.intents[0].bot for c in retry_calls if len(c.intents) == 50]
    assert KeyName.SNIPER in retry_keys and KeyName.OPS in retry_keys
    # fresh intents on every attempt
    ids = [i.intent_id for i in world.gw.intents()]
    assert len(ids) == len(set(ids))
    assert summary.opened_at == opens
    accepted = [i for c in world.gw.calls if c.at >= opens for i in c.intents]
    assert {i.exchange_id for i in accepted} == {f"e{i:02d}" for i in range(60)}
    assert summary.not_open_attempts >= 3


async def test_not_open_until_1202_then_stop(world: World) -> None:
    world.add("1", 0.60, 0.50, 0.55)
    world.gw.responder = not_open
    s = world.sniper()
    await s.run()
    deadline = OPEN_AT + timedelta(minutes=2)
    assert world.gw.calls[-1].at < deadline
    assert s.stopped and "never opened" in s.stop_reason
    assert any(a.level is AlertLevel.CRITICAL and "12:02" in a.title for a in s.alerts)
    # per-key write budget: <= 24 writes in any 60 s window
    for key in (KeyName.SNIPER, KeyName.OPS):
        times = [c.at for c in world.gw.calls if c.intents[0].bot is key]
        for t in times:
            n = sum(1 for u in times if t <= u < t + timedelta(seconds=60))
            assert n <= 24
    # cadence ~1 s with alternation
    total = len(world.gw.calls)
    assert 80 <= total <= 121
    bots = [c.intents[0].bot for c in world.gw.calls[1:6]]
    assert bots[0] != bots[1]


async def test_no_retry_on_other_rejection(world: World) -> None:
    world.add("1", 0.60, 0.50, 0.55)
    world.gw.responder = lambda i, n: sig_reject(i, 400, "VALIDATION_ERROR", "bad quantity")
    s = world.sniper()
    await s.run()
    assert len(world.gw.calls) == 1  # exchange is blocked; rescans do not re-send
    assert any(a.level is AlertLevel.CRITICAL for a in s.alerts)
    assert s.last_candidates[0].decision == "skip:blocked_exchange"


async def test_fatal_key_code_disables_keys(world: World) -> None:
    world.add("1", 0.60, 0.50, 0.55)
    world.gw.responder = lambda i, n: sig_reject(i, 403, "TERMS_NOT_ACKNOWLEDGED")
    s = world.sniper()
    await s.run()
    # open on the sniper key -> key disabled; first rescan on ops -> disabled too -> stop
    assert [c.intents[0].bot for c in world.gw.calls] == [KeyName.SNIPER, KeyName.OPS]
    assert s.stopped and s.stop_reason == "no usable API key left"


# --------------------------------------------------------------------------------------
# Re-scans and budget accounting
# --------------------------------------------------------------------------------------


async def test_rescan_respects_budget_and_open_orders(world: World) -> None:
    for i in range(10):  # 10 x 3,000 = 30,000 resting at the open
        world.add(f"a{i}", 0.60, 0.40, 0.50, qty=100_000,
                  party=Party.DEM if i % 2 else Party.REP)
    s = world.sniper(cfg={"rescan_window_s": 31})

    def add_new() -> None:
        world.add("new1", 0.70, 0.40, 0.50, qty=100_000)
        world.add("new2", 0.70, 0.40, 0.50, qty=100_000)

    world.clock.at(OPEN_AT + timedelta(seconds=10), add_new)
    await s.run()
    open_cost = sum(i.max_cost for c in world.gw.calls if c.at == OPEN_AT for i in c.intents)
    assert open_cost == pytest.approx(30_000)
    rescan = [i for c in world.gw.calls if c.at > OPEN_AT for i in c.intents]
    assert sum(i.max_cost for i in rescan) == pytest.approx(5_000)
    assert {i.exchange_id for i in rescan} <= {"new1", "new2"}


async def test_expired_orders_release_budget(world: World) -> None:
    world.add("1", 0.60, 0.40, 0.50, qty=100_000)
    s = world.sniper(cfg={"rescan_window_s": 240})
    await s.run()
    times = [c.at for c in world.gw.calls]
    # fired at open; re-fired only after the 3-min expiry (+5 s grace) released the cap
    assert times[0] == OPEN_AT
    assert times[1] >= OPEN_AT + timedelta(seconds=185)


async def test_order_update_closing_order_releases_cap(world: World) -> None:
    world.add("1", 0.60, 0.40, 0.50, qty=100_000)
    s = world.sniper(cfg={"rescan_window_s": 31})

    def cancel_first() -> None:
        for o in s.orders:
            assert o.record is not None and o.record.order_id is not None
            world.bus.publish_nowait(OrderUpdateEvent(
                order_id=o.record.order_id, exchange_id="1", market_id="m1", open=False,
                quantity_traded=0, total_cost=0))

    world.clock.at(OPEN_AT + timedelta(seconds=10), cancel_first)
    await s.run()
    assert [c.at for c in world.gw.calls] == [OPEN_AT, OPEN_AT + timedelta(seconds=30)]


# --------------------------------------------------------------------------------------
# Markout guard, kill, pause
# --------------------------------------------------------------------------------------


async def test_markout_guard_stops_and_cancels(world: World) -> None:
    for i in range(10):
        world.add(f"e{i}", 0.60, 0.40, 0.50, qty=100)

    def fill_all() -> None:
        for o in s.orders:
            assert o.record is not None
            world.bus.publish_nowait(FillEvent(fill=Fill(
                order_id=o.record.order_id, exchange_id=o.intent.exchange_id,
                market_id=o.intent.market_id, side=Side.YES, price=0.50, quantity=10,
                executed_at=world.clock.now())))

    def crash_books() -> None:
        for i in range(10):
            # mid 0.45 at decision -> 0.38: the price moved 0.07 against us
            world.books.set(f"e{i}", 0.37, 0.39, qty=100)

    s = world.sniper(cfg={"rescan_window_s": 600, "order_ttl_s": 900})
    world.clock.at(OPEN_AT + timedelta(seconds=1), fill_all)
    world.clock.at(OPEN_AT + timedelta(seconds=60), crash_books)
    summary = await s.run()
    assert s.stopped and "markout" in s.stop_reason
    assert world.clock.now() <= OPEN_AT + timedelta(seconds=303)
    assert {c["exchange_id"] for c in world.gw.cancels} == {f"e{i}" for i in range(10)}
    assert any(a.level is AlertLevel.CRITICAL and "markout" in a.title for a in s.alerts)
    assert summary.mean_markout_5m == pytest.approx(-0.07)


async def test_fill_before_record_is_matched_later(world: World) -> None:
    world.add("1", 0.60, 0.40, 0.50, qty=100)
    s = world.sniper(cfg={"rescan_window_s": 1})
    fill = Fill(order_id="late", exchange_id="1", market_id="m1", side=Side.YES, price=0.5,
                quantity=5, executed_at=OPEN_AT)
    s.handle_event(FillEvent(fill=fill))
    assert not s.markouts.fills
    i = OrderIntent(bot=KeyName.SNIPER, strategy="sniper", exchange_id="1", market_id="m1",
                    side=Side.YES, action=Action.BUY, quantity=100, price=0.5, fair_value=0.6)
    from sigcup.bots.sniper import TrackedOrder

    dec, rec = accept(i, OPEN_AT)
    t = TrackedOrder(i, Candidate(exchange_id="1", market_id="m1", title="t",
                                  decision="selected"), "open", OPEN_AT, decision=dec)
    s._track(t)
    s._set_record(t, rec.model_copy(update={"order_id": "late"}))
    assert len(s.markouts.fills) == 1
    assert s.markouts.fills[0].edge == pytest.approx(0.1)


async def test_kill_event_stops_immediately(world: World) -> None:
    world.add("1", 0.60, 0.40, 0.50, qty=100_000)
    world.clock.at(OPEN_AT + timedelta(seconds=10), lambda: world.bus.publish_nowait(
        KillEvent(active=True, reason="manual", actor="manual:cli")))
    world.clock.at(OPEN_AT + timedelta(seconds=11), lambda: world.add(
        "2", 0.70, 0.40, 0.50, qty=100_000))
    s = world.sniper()
    await s.run()
    assert s.stopped and "kill" in s.stop_reason
    assert all(c.at == OPEN_AT for c in world.gw.calls)
    assert world.clock.now() < OPEN_AT + timedelta(seconds=12)


async def test_pause_before_open_prevents_firing(world: World) -> None:
    world.add("1", 0.60, 0.40, 0.50)
    world.clock.at(OPEN_AT - timedelta(seconds=30), lambda: world.bus.publish_nowait(
        PauseEvent(active=True, scope="sniper", reason="hourly loss")))
    s = world.sniper()
    await s.run()
    assert s.stopped and not world.gw.calls


async def test_pause_ops_key_uses_sniper_key_only(world: World) -> None:
    for i in range(120):
        world.add(f"e{i:03d}", 0.10, None, 0.05, qty=100)
    s = world.sniper(cfg={"rescan_window_s": 1})
    world.bus.publish_nowait(PauseEvent(active=True, scope="ops", reason="test"))
    await s.run()
    assert {i.bot for i in world.gw.intents()} == {KeyName.SNIPER}


# --------------------------------------------------------------------------------------
# Reporting and preview
# --------------------------------------------------------------------------------------


def test_report_rendering() -> None:
    s = SniperSummary(started_at=OPEN_AT, ended_at=OPEN_AT + timedelta(minutes=15),
                      opened_at=OPEN_AT, budget=35_000)
    s.fills = [FillLine(exchange_id="1", title="TX senate (D)", side="YES", price=0.5,
                        quantity=100, cost=50, edge=0.06, markout_5m=0.01, markout_now=0.02)]
    s.rejections = Counter({"risk:fv_stale": 2})
    text = render_report(s)
    assert "# Opening sniper report" in text
    assert "TX senate (D)" in text and "+6.0 pts" in text
    assert "risk:fv_stale: 2" in text
    assert "12:00:00 ET" in text


async def test_run_writes_report_with_fills(world: World, tmp_path: Path) -> None:
    world.add("1", 0.60, 0.40, 0.50, qty=100, title=None)

    def fill() -> None:
        o = s.orders[0]
        assert o.record is not None
        world.bus.publish_nowait(FillEvent(fill=Fill(
            order_id=o.record.order_id, exchange_id="1", market_id="m1", side=Side.YES,
            price=0.5, quantity=100, executed_at=world.clock.now())))

    s = world.sniper(tmp_path, cfg={"rescan_window_s": 60})
    world.clock.at(OPEN_AT + timedelta(seconds=2), fill)
    summary = await s.run()
    assert summary.filled_cost == pytest.approx(50)
    assert summary.avg_edge == pytest.approx(0.1)
    text = (tmp_path / "report.md").read_text()
    assert "Race 1" in text and "+10.0 pts" in text


async def test_preview_and_table(world: World) -> None:
    world.add("1", 0.60, 0.50, 0.55, title=None)
    world.add("2", 0.40, 0.46, 0.50)
    world.add("3", 0.50, 0.49, 0.51)
    out = await preview(fair_values=world.fv, mappings=world.maps, books=world.books,
                        clock=world.clock, config=SniperConfig())
    assert [c.exchange_id for c in out if c.selected] == ["2", "1"]  # best edge first
    table = format_preview_table(out)
    assert "| 1 | Race 2" in table
    assert "no_edge 1" in table
    text = await main_preview(fair_values=world.fv, mappings=world.maps, books=world.books,
                              clock=world.clock)
    assert text.startswith("Generated 11:54:59 ET")
    assert not world.gw.calls


def test_markout_tracker_dedupes() -> None:
    m = MarkoutTracker()
    f = Fill(fill_id="x", order_id="o", exchange_id="1", market_id="m", side=Side.NO,
             price=0.6, quantity=1, executed_at=OPEN_AT)
    assert m.add(f, 0.5) and not m.add(f, 0.5)
    assert m.fills[0].edge == pytest.approx(0.1)  # NO at 0.40 vs fair NO 0.50


def test_bots_never_import_sig_write_code() -> None:
    root = Path(__file__).resolve().parents[2] / "src" / "sigcup" / "bots"
    for name in ("sniper.py", "sniper_report.py", "common.py"):
        tree = ast.parse((root / name).read_text())
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                assert not m.startswith(("sigcup.clients", "sigcup.execution", "sigcup.risk")), (
                    name, m)


# --------------------------------------------------------------------------------------
# Reviewer regression tests
# --------------------------------------------------------------------------------------


async def test_markout_ignores_spread_paid_on_purpose(world: World) -> None:
    """Buying at the ask of a 0.10-wide quote is -0.05 vs mid on its own; if the mid does
    not move, nobody picked us off and the guard must not trip."""
    for i in range(10):
        world.add(f"e{i}", 0.70, 0.40, 0.50, qty=100)

    def fill_all() -> None:
        for o in s.orders:
            assert o.record is not None
            world.bus.publish_nowait(FillEvent(fill=Fill(
                order_id=o.record.order_id, exchange_id=o.intent.exchange_id,
                market_id=o.intent.market_id, side=Side.YES, price=0.50, quantity=10,
                executed_at=world.clock.now())))

    s = world.sniper(cfg={"rescan_window_s": 400, "order_ttl_s": 900})
    world.clock.at(OPEN_AT + timedelta(seconds=1), fill_all)
    summary = await s.run()
    assert "markout" not in s.stop_reason
    assert summary.mean_markout_5m == pytest.approx(0.0)


def test_markout_no_fill_uses_reference_mid() -> None:
    m = MarkoutTracker(horizon_s=0)
    f = Fill(fill_id="x", order_id="o", exchange_id="1", market_id="m", side=Side.NO,
             price=0.60, quantity=1, executed_at=OPEN_AT)  # paid 0.40 per NO share
    m.add(f, 0.5, ref_mid=0.62)

    class B:
        def get(self, _ex: str) -> OrderBook:
            return OrderBook(exchange_id="1", market_id="m",
                             bids=[BookLevel(price=0.66, quantity=1)],
                             asks=[BookLevel(price=0.70, quantity=1)])

    m.update(OPEN_AT, B())
    # YES mid rose 0.62 -> 0.68: bad for a NO holder
    assert m.fills[0].markout == pytest.approx(-0.06)


@dataclass
class BoundGateway(FakeGateway):
    """Mimics RiskGatedExecutor: bound to one key, rejects intents for other keys."""

    bot: KeyName = KeyName.SNIPER

    async def submit_batch(
        self, intents: Sequence[OrderIntent]
    ) -> list[tuple[RiskDecision, OrderRecord | None]]:
        now = self.clock.now()
        self.calls.append(Call(now, list(intents)))
        out: list[tuple[RiskDecision, OrderRecord | None]] = []
        for i in intents:
            if i.bot is not self.bot:
                out.append((RiskDecision(intent_id=i.intent_id, approved=False,
                                         reasons=[RejectReason.BOT_DISABLED]), None))
            else:
                out.append(self.responder(i, now))
        return out


async def test_per_key_gateways_route_each_key(world: World) -> None:
    for i in range(120):
        world.add(f"e{i:03d}", 0.10, None, 0.05, qty=100)
    gws = {k: BoundGateway(world.clock, bot=k) for k in (KeyName.SNIPER, KeyName.OPS)}
    s = OpeningSniper(gateways=gws, fair_values=world.fv, mappings=world.maps,
                      books=world.books, clock=world.clock, bus=world.bus, report_path=None,
                      config=SniperConfig(tail_s=0, rescan_window_s=1))
    await s.run()
    for k, gw in gws.items():
        assert gw.calls and {i.bot for i in gw.intents()} == {k}
    assert not s.rejections
    assert not s.stopped


async def test_single_bound_gateway_only_uses_its_key(world: World) -> None:
    for i in range(120):
        world.add(f"e{i:03d}", 0.10, None, 0.05, qty=100)
    gw = BoundGateway(world.clock, bot=KeyName.SNIPER)
    s = OpeningSniper(gateway=gw, fair_values=world.fv, mappings=world.maps,
                      books=world.books, clock=world.clock, bus=world.bus, report_path=None,
                      config=SniperConfig(tail_s=0, rescan_window_s=1))
    await s.run()
    assert {i.bot for i in gw.intents()} == {KeyName.SNIPER}
    assert not s.rejections


async def test_not_open_retry_with_bound_gateways_keeps_retrying(world: World) -> None:
    world.add("1", 0.60, 0.50, 0.55)
    opens = OPEN_AT + timedelta(seconds=4)

    def responder(intent: OrderIntent, now: datetime) -> tuple[RiskDecision, OrderRecord | None]:
        return not_open(intent, now) if now < opens else accept(intent, now)

    gws = {k: BoundGateway(world.clock, responder=responder, bot=k)
           for k in (KeyName.SNIPER, KeyName.OPS)}
    s = OpeningSniper(gateways=gws, fair_values=world.fv, mappings=world.maps,
                      books=world.books, clock=world.clock, bus=world.bus, report_path=None,
                      config=SniperConfig(tail_s=0, rescan_window_s=10))
    summary = await s.run()
    assert summary.opened_at == opens


async def test_open_clock_skew_retries_refused_batch(world: World) -> None:
    """Batch 1 (best edges) lands a few ms before SIG opens, batch 2 just after: batch 1's
    exchanges must be re-fired within seconds, not skipped for the whole run."""
    for i in range(60):
        world.add(f"e{i:02d}", 0.10 + (60 - i) * 0.001, None, 0.05, qty=100)
    calls = {"n": 0}

    def responder(intent: OrderIntent, now: datetime) -> tuple[RiskDecision, OrderRecord | None]:
        return accept(intent, now)

    async def submit_batch(intents: Sequence[OrderIntent]) -> list[Any]:
        calls["n"] += 1
        now = world.clock.now()
        world.gw.calls.append(Call(now, list(intents)))
        if calls["n"] == 1:
            return [not_open(i, now) for i in intents]
        return [responder(i, now) for i in intents]

    world.gw.submit_batch = submit_batch  # type: ignore[method-assign]
    s = world.sniper(cfg={"rescan_window_s": 1})
    await s.run()
    first = {i.exchange_id for i in world.gw.calls[0].intents}
    assert len(first) == 50
    resent = {i.exchange_id for c in world.gw.calls[2:] for i in c.intents}
    assert first <= resent
    assert world.gw.calls[2].at <= OPEN_AT + timedelta(seconds=2)
    assert not (first & s.closed_exchanges)


def test_unknown_403_code_counts_as_not_open() -> None:
    pred = make_not_open_predicate(SniperConfig())
    i = OrderIntent(bot=KeyName.SNIPER, strategy="sniper", exchange_id="1", market_id="1",
                    side=Side.YES, action=Action.BUY, quantity=1, price=0.5)
    assert pred(*sig_reject(i, 403, "TRADING_STATE_CLOSED", "Admission denied"))
    assert not pred(*sig_reject(i, 403, "TERMS_NOT_ACKNOWLEDGED"))


async def test_risk_limit_rejection_blocks_exchange_for_run(world: World) -> None:
    world.add("1", 0.60, 0.40, 0.50, qty=100_000)

    def responder(intent: OrderIntent, _now: datetime) -> tuple[RiskDecision, None]:
        return RiskDecision(intent_id=intent.intent_id, approved=False,
                            reasons=[RejectReason.MAX_D_DELTA]), None

    world.gw.responder = responder
    s = world.sniper(cfg={"rescan_window_s": 120})
    await s.run()
    assert len({c.at for c in world.gw.calls}) == 1  # not re-sent inside the 5-min cooldown
    assert "1" not in s.closed_exchanges  # not blacklisted for the day
    assert s.limit_cooldown_until["1"] == OPEN_AT + timedelta(minutes=5)


async def test_risk_limit_rejection_retried_after_cooldown(world: World) -> None:
    world.add("1", 0.60, 0.40, 0.50, qty=100_000)
    n = {"calls": 0}

    def responder(intent: OrderIntent, _now: datetime) -> tuple[RiskDecision, None]:
        n["calls"] += 1
        return RiskDecision(intent_id=intent.intent_id, approved=False,
                            reasons=[RejectReason.MAX_D_DELTA]), None

    world.gw.responder = responder
    s = world.sniper(cfg={"rescan_window_s": 120, "rescan_interval_s": 30,
                          "limit_reject_cooldown_s": 45, "event_driven": False})
    await s.run()
    times = sorted({c.at for c in world.gw.calls})
    assert len(times) >= 2  # re-evaluated once the cooldown passed
    assert all(b - a >= timedelta(seconds=45) for a, b in itertools.pairwise(times))
    assert "1" not in s.closed_exchanges


async def test_sig_rejection_still_blocks_exchange_for_run(world: World) -> None:
    world.add("1", 0.60, 0.40, 0.50, qty=100_000)
    world.gw.responder = lambda i, n: sig_reject(i, 400, "VALIDATION_ERROR", "bad quantity")
    s = world.sniper(cfg={"rescan_window_s": 900, "limit_reject_cooldown_s": 1})
    await s.run()
    assert len(world.gw.calls) == 1
    assert "1" in s.closed_exchanges


async def test_kill_switch_rejection_stops_sniper(world: World) -> None:
    world.add("1", 0.60, 0.40, 0.50, qty=100_000)

    def responder(intent: OrderIntent, _now: datetime) -> tuple[RiskDecision, None]:
        return RiskDecision(intent_id=intent.intent_id, approved=False,
                            reasons=[RejectReason.KILL_SWITCH]), None

    world.gw.responder = responder
    s = world.sniper(cfg={"rescan_window_s": 120})
    await s.run()
    assert s.stopped and "risk manager" in s.stop_reason
    assert len(world.gw.calls) == 1


# --------------------------------------------------------------------------------------
# Event-driven sniping (BookUpdate pushes)
# --------------------------------------------------------------------------------------

T_EV = OPEN_AT + timedelta(seconds=5)  # on the 0.5 s tick grid of the re-scan loop
_SEQ = {"n": 0}


def push(w: World, ex: str, bid: float | None, ask: float | None, qty: float = 100,
         *, cache: bool = True) -> None:
    """Simulate the realtime client: apply the book to the cache, then publish it."""
    _SEQ["n"] += 1
    now = w.clock.now()
    book = OrderBook(
        exchange_id=ex, market_id=f"m{ex}",
        bids=[BookLevel(price=bid, quantity=qty)] if bid is not None else [],
        asks=[BookLevel(price=ask, quantity=qty)] if ask is not None else [],
        as_of=BookVersion(sequence=_SEQ["n"], at=now - timedelta(milliseconds=40)),
        received_at=now, origin="realtime",
    )
    if cache:
        w.books.books[ex] = book
    w.bus.publish_nowait(BookUpdate(book=book))


def ev_calls(w: World) -> list[Call]:
    return [c for c in w.gw.calls if c.at > OPEN_AT]


def ev_cfg(**kw: Any) -> dict[str, Any]:
    # re-scan backstop effectively off so only the event path can fire
    return {"rescan_window_s": 20, "rescan_interval_s": 600, **kw}


async def test_event_mispriced_bid_fires_within_coalescing_window(world: World) -> None:
    world.add("1", 0.40, 0.35, 0.45)  # no edge at the open
    world.clock.at(T_EV, lambda: push(world, "1", 0.47, 0.49))  # fat-finger bid
    s = world.sniper(cfg=ev_cfg())
    summary = await s.run()
    calls = ev_calls(world)
    assert len(calls) == 1
    assert T_EV <= calls[0].at <= T_EV + timedelta(seconds=0.15 + 1e-6)
    (i,) = calls[0].intents
    assert i.side is Side.NO and i.price == pytest.approx(0.53)
    assert i.strategy == "sniper" and i.min_edge == 0.04
    assert s.event_stats.fires == 1 and s.event_stats.triggers == 1
    assert s.event_stats.latencies_ms[0] == pytest.approx(150, abs=1)
    assert "event-driven: 1 triggers" in summary.mode_note
    assert any(o.phase == "event" for o in s.orders)


async def test_event_skips_unverified_lowconf_stale_closed(world: World) -> None:
    world.add("lowconf", 0.40, 0.35, 0.45, conf=0.69)
    world.add("stale", 0.40, 0.35, 0.45, stale_s=61)
    world.add("closed", 0.40, 0.35, 0.45)
    world.maps.add("unverified", Party.DEM, verified=False)
    world.fv.set("unverified", 0.4)
    world.books.set("unverified", 0.35, 0.45)

    def burst() -> None:
        for ex in ("lowconf", "stale", "closed", "unverified"):
            push(world, ex, 0.50, 0.52)

    world.clock.at(T_EV, burst)
    s = world.sniper(cfg=ev_cfg())
    s.closed_exchanges.add("closed")
    await s.run()
    assert not ev_calls(world)
    assert s.event_stats.triggers == 0 and s.event_stats.updates == 4


async def test_event_per_exchange_throttle(world: World) -> None:
    world.add("1", 0.40, 0.35, 0.45)
    world.gw.responder = lambda i, n: accept(i, n, OrderStatus.CANCELLED)  # IOC-like
    for k in range(20):  # a fresh mispriced bid every 0.1 s for 2 s
        world.clock.at(T_EV + timedelta(seconds=0.1 * k),
                       functools.partial(push, world, "1", 0.47 + 0.001 * (k % 3), 0.49))
    s = world.sniper(cfg=ev_cfg(tick_s=0.05))
    await s.run()
    times = [c.at for c in ev_calls(world)]
    assert len(times) >= 2
    gaps = [(b - a).total_seconds() for a, b in itertools.pairwise(times)]
    assert all(g >= 1.0 - 1e-9 for g in gaps)


async def test_event_burst_respects_global_rate_and_key_windows(world: World) -> None:
    n_ex = 50
    for e in range(n_ex):
        world.add(f"b{e:02d}", 0.40, 0.35, 0.45, party=Party.DEM if e % 2 else Party.REP)
    world.gw.responder = lambda i, n: accept(i, n, OrderStatus.CANCELLED)
    # 50 updates in a burst (one per exchange, 20 ms apart), repeated every second for 90 s
    for rep_ in range(90):
        for e in range(n_ex):
            world.clock.at(
                T_EV + timedelta(seconds=rep_, milliseconds=20 * e),
                functools.partial(push, world, f"b{e:02d}", 0.47 + 0.001 * (rep_ % 2), 0.49),
            )
    s = world.sniper(cfg={"rescan_window_s": 100, "rescan_interval_s": 10, "tick_s": 0.05})
    await s.run()
    ev = [c for c in world.gw.calls if c.at > OPEN_AT]
    assert ev
    ev_times = sorted({o.sent_at for o in s.orders if o.phase == "event"})
    assert ev_times
    ev_writes = [c.at for c in world.gw.calls if c.at in set(ev_times)]
    for t in ev_writes:  # strict: <= 2 event writes in any 1 s window
        assert sum(1 for u in ev_writes if t <= u < t + timedelta(seconds=1)) <= 2
    # every key, all phases: never more than 24 writes in any 60 s window
    for key in (KeyName.SNIPER, KeyName.OPS):
        times = [c.at for c in world.gw.calls if c.intents[0].bot is key]
        for t in times:
            assert sum(1 for u in times if t <= u < t + timedelta(seconds=60)) <= 24
    # batches are <= 50 orders and coalesced (far fewer writes than updates)
    assert all(len(c.intents) <= 50 for c in world.gw.calls)
    assert len(ev) < 90 * n_ex / 10
    assert s.event_stats.deferred_budget > 0  # the window, not luck, bounded us


async def test_event_global_rate_strict(world: World) -> None:
    for e in range(10):
        world.add(f"r{e}", 0.40, 0.35, 0.45)
    world.gw.responder = lambda i, n: accept(i, n, OrderStatus.CANCELLED)
    # one exchange every 0.2 s: without the cap this would be 5 writes/s
    for k in range(40):
        world.clock.at(T_EV + timedelta(seconds=0.2 * k),
                       functools.partial(push, world, f"r{k % 10}", 0.47 + 0.001 * (k % 2), 0.49))
    s = world.sniper(cfg=ev_cfg(tick_s=0.05, event_global_max_per_s=1.0,
                                writes_per_key_per_min=100))
    await s.run()
    times = sorted(c.at for c in ev_calls(world))
    assert len(times) >= 4
    gaps = [(b - a).total_seconds() for a, b in itertools.pairwise(times)]
    assert all(g >= 1.0 - 1e-6 for g in gaps)


async def test_event_coalesces_into_one_batch(world: World) -> None:
    for ex in ("a", "b", "c"):
        world.add(ex, 0.40, 0.35, 0.45)
    world.clock.at(T_EV, lambda: push(world, "a", 0.47, 0.49))
    world.clock.at(T_EV + timedelta(milliseconds=50), lambda: push(world, "b", 0.48, 0.49))
    world.clock.at(T_EV + timedelta(milliseconds=100), lambda: push(world, "c", 0.49, 0.50))
    s = world.sniper(cfg=ev_cfg(tick_s=0.05))
    await s.run()
    calls = ev_calls(world)
    assert len(calls) == 1
    assert calls[0].at == T_EV + timedelta(milliseconds=150)
    assert {i.exchange_id for i in calls[0].intents} == {"a", "b", "c"}
    assert len({i.bot for i in calls[0].intents}) == 1
    # best edge first, same as the re-scan path
    assert [i.exchange_id for i in calls[0].intents] == ["c", "b", "a"]


async def test_event_no_double_fire_while_resting(world: World) -> None:
    world.add("1", 0.40, 0.35, 0.45)
    for k in range(8):  # the same mispriced bid keeps being pushed
        world.clock.at(T_EV + timedelta(seconds=0.5 * k), lambda: push(world, "1", 0.47, 0.49))

    def cancel_ours() -> None:
        for o in s.orders:
            assert o.record is not None and o.record.order_id is not None
            world.bus.publish_nowait(OrderUpdateEvent(
                order_id=o.record.order_id, exchange_id="1", market_id="m1", open=False,
                quantity_traded=0, total_cost=0))

    world.clock.at(T_EV + timedelta(seconds=6), cancel_ours)
    world.clock.at(T_EV + timedelta(seconds=7), lambda: push(world, "1", 0.47, 0.49))
    s = world.sniper(cfg=ev_cfg())
    await s.run()
    times = [c.at for c in ev_calls(world)]
    assert times[0] <= T_EV + timedelta(seconds=0.15)
    assert len(times) == 2  # once while resting, again only after it was cancelled
    assert times[1] >= T_EV + timedelta(seconds=7)


async def test_event_ignored_before_open(world: World) -> None:
    world.add("1", 0.40, 0.35, 0.45)
    # a mispriced push 10 s before the open that is NOT in the cache by the open
    world.clock.at(OPEN_AT - timedelta(seconds=10),
                   lambda: push(world, "1", 0.47, 0.49, cache=False))
    s = world.sniper(cfg=ev_cfg())
    await s.run()
    assert not world.gw.calls
    assert s.event_stats.triggers == 0 and s.event_stats.updates == 0


@pytest.mark.parametrize("stopper", ["kill", "pause"])
async def test_event_stops_on_kill_or_pause(world: World, stopper: str) -> None:
    world.add("1", 0.40, 0.35, 0.45)
    ev: Any = (KillEvent(active=True, reason="manual", actor="manual:cli") if stopper == "kill"
               else PauseEvent(active=True, scope="sniper", reason="loss"))
    world.clock.at(T_EV, lambda: world.bus.publish_nowait(ev))
    world.clock.at(T_EV + timedelta(seconds=1), lambda: push(world, "1", 0.47, 0.49))
    s = world.sniper(cfg=ev_cfg())
    await s.run()
    assert s.stopped and not world.gw.calls
    assert s.event_stats.triggers == 0


async def test_event_kill_between_trigger_and_fire(world: World) -> None:
    world.add("1", 0.40, 0.35, 0.45)
    world.clock.at(T_EV, lambda: push(world, "1", 0.47, 0.49))
    world.clock.at(T_EV + timedelta(milliseconds=100), lambda: world.bus.publish_nowait(
        KillEvent(active=True, reason="manual", actor="manual:cli")))
    s = world.sniper(cfg=ev_cfg(tick_s=0.05))
    await s.run()
    assert s.stopped and not world.gw.calls


async def test_event_prefers_pushed_book_over_bulk_quote(world: World) -> None:
    world.add("1", 0.40, 0.35, 0.45)
    s = world.sniper(cfg=ev_cfg())

    def stale_quote_then_push() -> None:
        # a bulk quote stamped "newer" than the push says there is no edge
        s.quotes["1"] = Quote(exchange_id="1", market_id="m1", latest_price=None,
                              best_bid=0.36, best_ask=0.44, spread=0.08,
                              ts=world.clock.now() + timedelta(seconds=5))
        push(world, "1", 0.47, 0.49)

    world.clock.at(T_EV, stale_quote_then_push)
    await s.run()
    calls = ev_calls(world)
    assert len(calls) == 1 and calls[0].intents[0].price == pytest.approx(0.53)


async def test_event_respects_budget_and_cap(world: World) -> None:
    # exchange cap 3000: qty 100,000 displayed -> 6000 shares at 0.5 split into 2 orders
    world.add("1", 0.60, 0.40, 0.70)
    world.clock.at(T_EV, lambda: push(world, "1", 0.40, 0.50, qty=100_000))
    world.clock.at(T_EV + timedelta(seconds=2), lambda: push(world, "1", 0.40, 0.49,
                                                             qty=100_000))
    s = world.sniper(cfg=ev_cfg())
    await s.run()
    calls = ev_calls(world)
    assert len(calls) == 1  # second push: cap fully committed by the resting orders
    assert sum(i.max_cost for i in calls[0].intents) == pytest.approx(3000)
    assert all(i.max_cost <= LIMITS.max_order_cost + 1e-9 for i in calls[0].intents)


async def test_event_disabled_by_config(world: World) -> None:
    world.add("1", 0.40, 0.35, 0.45)
    world.clock.at(T_EV, lambda: push(world, "1", 0.47, 0.49))
    s = world.sniper(cfg=ev_cfg(event_driven=False))
    await s.run()
    assert not world.gw.calls
