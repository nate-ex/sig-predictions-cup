"""Arb bot: payoff tables, opportunity selection, sizing, multi-leg shape, triggers,
data gates, chamber band + alert, and one pass through the REAL risk stack."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.bots.arb import (
    DEM,
    IND,
    OTHER,
    REP,
    ArbBot,
    ArbConfig,
    ChamberSpec,
    Race,
    RaceLegRef,
    RaceType,
    build_arb_bot,
    build_races,
    chamber_band,
    evaluate_race,
    min_payout,
    outcomes_for,
    payoff_table,
    prob_at_least_comonotonic,
    prob_at_least_independent,
)
from sigcup.core.bus import EventBus
from sigcup.core.clock import ET, FakeClock
from sigcup.core.models import (
    AlertEvent,
    AlertLevel,
    BookLevel,
    BookUpdate,
    ExecMode,
    FairValue,
    KeyName,
    KillEvent,
    MappingRow,
    MappingStatus,
    MultiLegIntent,
    Office,
    OrderBook,
    OrderRecord,
    OrderStatus,
    OrderUpdateEvent,
    Party,
    PauseEvent,
    RaceKey,
    RejectReason,
    RiskDecision,
    Side,
    Speed,
)

T0 = datetime(2026, 10, 1, 16, 0, 0, tzinfo=ET)
YES, NO = Side.YES, Side.NO


# --------------------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------------------


def row(ex: str, party: Party | None, *, state: str = "TX", office: Office = Office.SENATE,
        title: str | None = None, verified: bool = True, third: bool = False,
        fusion: bool = False, district: int | None = None) -> MappingRow:
    return MappingRow(
        sig_market_id=f"m{ex}", sig_exchange_id=ex,
        title=title or f"Will the {party.value if party else 'Independent'} Party win?",
        party=party, office=office, state=state, district=district,
        third_party_flag=third, fusion_flag=fusion,
        status=MappingStatus.VERIFIED if verified else MappingStatus.AUTO,
    )


class Mapping:
    def __init__(self, rows: Sequence[MappingRow]) -> None:
        self._rows = {r.sig_exchange_id: r for r in rows}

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


class FVs:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.values: dict[str, FairValue] = {}

    def set(self, ex: str, p: float, *, conf: float = 0.9, age_s: float = 1.0) -> None:
        ts = self.clock.now() - timedelta(seconds=age_s)
        self.values[ex] = FairValue(exchange_id=ex, p=p, confidence=conf, ts=ts, input_ts=ts)

    def get(self, exchange_id: str) -> FairValue | None:
        return self.values.get(exchange_id)


class Books:
    def __init__(self) -> None:
        self.books: dict[str, OrderBook] = {}

    def get(self, exchange_id: str) -> OrderBook | None:
        return self.books.get(exchange_id)


def book(ex: str, bid: float | None, ask: float | None, *, bq: float = 1_000,
         aq: float = 1_000, at: datetime = T0) -> OrderBook:
    return OrderBook(
        exchange_id=ex, market_id=f"m{ex}",
        bids=[BookLevel(price=bid, quantity=bq)] if bid is not None else [],
        asks=[BookLevel(price=ask, quantity=aq)] if ask is not None else [],
        received_at=at,
    )


class Gateway:
    bot = KeyName.EXTRA3

    def __init__(self, *, approve: bool = True, traded: Sequence[float] | None = None) -> None:
        self.calls: list[MultiLegIntent] = []
        self.approve = approve
        self.traded = traded

    async def submit_multi_leg(
        self, group: MultiLegIntent
    ) -> tuple[list[RiskDecision], list[OrderRecord]]:
        self.calls.append(group)
        if not self.approve:
            return [RiskDecision(intent_id=leg.intent_id, approved=False,
                                 reasons=[RejectReason.WRONG_SIDE_OF_FV], detail="x")
                    for leg in group.legs], []
        decisions = [RiskDecision(intent_id=leg.intent_id, approved=True,
                                  idempotency_key=uuid.uuid4(), mode=ExecMode.LIVE)
                     for leg in group.legs]
        records = [OrderRecord(idempotency_key=d.idempotency_key or uuid.uuid4(),
                               intent_id=leg.intent_id, key_name=leg.bot,
                               exchange_id=leg.exchange_id, status=OrderStatus.RESTING,
                               order_id=f"o{i}", quantity=leg.quantity,
                               quantity_traded=(self.traded[i] if self.traded else 0.0))
                   for i, (leg, d) in enumerate(zip(group.legs, decisions, strict=True))]
        return decisions, records

    async def submit(self, intent: Any) -> Any:  # pragma: no cover - protocol filler
        raise AssertionError("arb must use submit_multi_leg")

    async def submit_batch(self, intents: Any) -> Any:  # pragma: no cover
        raise AssertionError("arb must use submit_multi_leg")

    async def cancel_all(self, **kw: Any) -> int:  # pragma: no cover
        return 0

    async def cancel_order(self, order_id: str, *, reason: str) -> bool:  # pragma: no cover
        return False


class H:
    """Harness: one normal race (TX: D=1, R=2) unless rows are given."""

    def __init__(self, rows: Sequence[MappingRow] | None = None, *,
                 gateway: Gateway | None = None, **cfg: Any) -> None:
        self.clock = FakeClock(T0)
        self.mapping = Mapping(rows if rows is not None else [row("1", Party.DEM),
                                                              row("2", Party.REP)])
        self.fv = FVs(self.clock)
        self.books = Books()
        self.bus = EventBus()
        self.alerts = self.bus.subscribe(AlertEvent, name="test-alerts")
        self.gw = gateway or Gateway()
        cfg.setdefault("chamber_specs", ())
        self.bot = build_arb_bot(gateway=self.gw, fair_values=self.fv, mappings=self.mapping,
                                 books=self.books, clock=self.clock, bus=self.bus,
                                 config=ArbConfig(**cfg))

    def quote(self, ex: str, bid: float | None, ask: float | None, *, fv: float | None = None,
              publish: bool = True, **kw: Any) -> None:
        b = book(ex, bid, ask, at=self.clock.now(), **kw)
        self.books.books[ex] = b
        if fv is not None:
            self.fv.set(ex, fv)
        if publish:
            self.bus.publish_nowait(BookUpdate(book=b))

    def alert_titles(self) -> list[str]:
        out = []
        while (ev := self.alerts.get_nowait()) is not None:
            assert isinstance(ev, AlertEvent)
            out.append(ev.title)
        return out


def race(rt: RaceType, *labels: str) -> Race:
    return Race(RaceKey(office=Office.SENATE, state="TX"), rt,
                tuple(RaceLegRef(lbl, str(i + 1), f"m{i + 1}") for i, lbl in enumerate(labels)))


# --------------------------------------------------------------------------------------
# Payoff tables
# --------------------------------------------------------------------------------------


def test_payoff_table_normal() -> None:
    assert payoff_table(RaceType.NORMAL, [(DEM, YES), (REP, YES)]) == {"D": 1, "R": 1}
    assert payoff_table(RaceType.NORMAL, [(DEM, NO), (REP, NO)]) == {"D": 1, "R": 1}
    assert payoff_table(RaceType.NORMAL, [(DEM, YES), (REP, NO)]) == {"D": 2, "R": 0}


def test_payoff_table_third_party() -> None:
    assert payoff_table(RaceType.THIRD_PARTY, [(DEM, YES), (REP, YES)]) == {
        "D": 1, "R": 1, "O": 0}
    assert payoff_table(RaceType.THIRD_PARTY, [(DEM, NO), (REP, NO)]) == {
        "D": 1, "R": 1, "O": 2}


def test_payoff_table_fusion() -> None:
    assert payoff_table(RaceType.FUSION, [(DEM, YES), (REP, YES)]) == {
        "D": 1, "R": 1, "D+R": 2}
    assert payoff_table(RaceType.FUSION, [(DEM, NO), (REP, NO)]) == {"D": 1, "R": 1, "D+R": 0}
    t = payoff_table(RaceType.FUSION_THIRD_PARTY, [(DEM, YES), (REP, YES)])
    assert t["O"] == 0 and min(t.values()) == 0


def test_payoff_table_independent_leg() -> None:
    no3 = [(DEM, NO), (REP, NO), (IND, NO)]
    assert payoff_table(RaceType.THIRD_PARTY, no3) == {"D": 2, "R": 2, "I": 2, "O": 3}
    yes3 = [(DEM, YES), (REP, YES), (IND, YES)]
    # Not exhaustive: "someone else" wins -> all three YES lose.
    assert payoff_table(RaceType.THIRD_PARTY, yes3)["O"] == 0
    outs = outcomes_for(RaceType.THIRD_PARTY, [DEM, REP, IND])
    assert frozenset({OTHER}) in outs and frozenset({IND}) in outs
    assert min_payout(no3, outs) == 2


# --------------------------------------------------------------------------------------
# Opportunity selection (pure)
# --------------------------------------------------------------------------------------


def _eval(r: Race, quotes: dict[str, tuple[float | None, float | None]],
          fairs: dict[str, float] | None = None, **cfg: Any) -> Any:
    books = {ex: book(ex, b, a) for ex, (b, a) in quotes.items()}
    if fairs is None:  # fair = mid (each leg priced at/below fair on the cheap side)
        fairs = {ex: 0.5 for ex in quotes}
    cfg.setdefault("respect_leg_fv", False)
    return evaluate_race(r, books, fairs, ArbConfig(**cfg))


def test_normal_yes_yes_when_asks_below_one() -> None:
    res = _eval(race(RaceType.NORMAL, DEM, REP), {"1": (0.55, 0.57), "2": (0.38, 0.40)})
    opp = res.best
    assert opp is not None
    assert [(q.ref.label, q.side, q.price) for q in opp.legs] == [
        (DEM, YES, 0.57), (REP, YES, 0.40)]
    assert opp.min_payout == 1 and opp.margin == pytest.approx(0.03)


def test_buffer_respected() -> None:
    r = race(RaceType.NORMAL, DEM, REP)
    assert _eval(r, {"1": (0.50, 0.595), "2": (0.30, 0.40)}).best is None  # 0.995: 0.5c
    at_buffer = _eval(r, {"1": (0.50, 0.59), "2": (0.30, 0.40)}).best  # 0.99: exactly 1c
    assert at_buffer is not None and at_buffer.margin == pytest.approx(0.01)
    assert _eval(r, {"1": (0.50, 0.59), "2": (0.30, 0.40)}, fee_per_share=0.001).best is None


def test_normal_no_no_when_bids_above_one() -> None:
    opp = _eval(race(RaceType.NORMAL, DEM, REP), {"1": (0.62, 0.64), "2": (0.41, 0.43)}).best
    assert opp is not None
    assert [(q.side, q.price) for q in opp.legs] == [(NO, 0.38), (NO, 0.59)]
    assert opp.cost == pytest.approx(0.97) and opp.min_payout == 1


def test_third_party_never_yes_yes_but_no_no_ok() -> None:
    r = race(RaceType.THIRD_PARTY, DEM, REP)
    assert _eval(r, {"1": (0.40, 0.45), "2": (0.40, 0.45)}).best is None  # asks 0.90
    opp = _eval(r, {"1": (0.55, 0.60), "2": (0.50, 0.55)}).best  # bids 1.05
    assert opp is not None and {q.side for q in opp.legs} == {NO}


def test_fusion_never_no_no_but_yes_yes_ok() -> None:
    r = race(RaceType.FUSION, DEM, REP)
    assert _eval(r, {"1": (0.55, 0.60), "2": (0.50, 0.55)}).best is None  # bids 1.05
    opp = _eval(r, {"1": (0.40, 0.45), "2": (0.45, 0.50)}).best  # asks 0.95
    assert opp is not None and {q.side for q in opp.legs} == {YES}
    r3 = race(RaceType.FUSION_THIRD_PARTY, DEM, REP)
    assert _eval(r3, {"1": (0.40, 0.45), "2": (0.45, 0.50)}).best is None
    assert _eval(r3, {"1": (0.55, 0.60), "2": (0.50, 0.55)}).best is None


def test_independent_three_leg_no() -> None:
    r = race(RaceType.THIRD_PARTY, DEM, REP, IND)
    # D+R bids 0.75 (no 2-leg arb); D+R+I bids 1.05 -> NO on all three, payout >= 2.
    opp = _eval(r, {"1": (0.30, 0.32), "2": (0.45, 0.47), "3": (0.30, 0.32)}).best
    assert opp is not None and len(opp.legs) == 3
    assert {q.side for q in opp.legs} == {NO}
    assert opp.min_payout == 2 and opp.cost == pytest.approx(1.95)
    # YES on all three never trades even if asks sum far below 1 (not exhaustive).
    assert _eval(r, {"1": (0.1, 0.2), "2": (0.1, 0.2), "3": (0.1, 0.2)}).best is None


def test_sizing_visible_and_caps() -> None:
    r = race(RaceType.NORMAL, DEM, REP)
    books = {"1": book("1", 0.5, 0.57, aq=300), "2": book("2", 0.3, 0.40, aq=900)}
    fairs = {"1": 0.6, "2": 0.45}
    opp = evaluate_race(r, books, fairs, ArbConfig()).best
    assert opp is not None and opp.quantity == 300  # min visible
    books = {"1": book("1", 0.5, 0.57, aq=100_000), "2": book("2", 0.3, 0.40, aq=100_000)}
    opp = evaluate_race(r, books, fairs, ArbConfig(max_leg_cost=1e9)).best
    assert opp is not None and opp.quantity == 5_154  # floor(5000 / 0.97)
    assert opp.notional <= 5_000
    opp = evaluate_race(r, books, fairs, ArbConfig()).best
    assert opp is not None and opp.quantity == 3_508  # leg cap: floor(2000 / 0.57)
    opp = evaluate_race(r, books, fairs, ArbConfig(visible_fraction=0.5, max_leg_cost=1e9,
                                                   max_arb_notional=1e9)).best
    assert opp is not None and opp.quantity == 50_000


def test_too_small_skipped() -> None:
    r = race(RaceType.NORMAL, DEM, REP)
    res = evaluate_race(r, {"1": book("1", 0.5, 0.57, aq=5), "2": book("2", 0.3, 0.40)},
                        {"1": 0.6, "2": 0.45}, ArbConfig())
    assert res.best is None and res.skips["too_small"] == 1


def test_respect_leg_fv() -> None:
    r = race(RaceType.NORMAL, DEM, REP)
    books = {"1": book("1", 0.5, 0.57), "2": book("2", 0.3, 0.40)}
    res = evaluate_race(r, books, {"1": 0.55, "2": 0.45}, ArbConfig())  # D ask > fair
    assert res.best is None and res.skips["blocked_leg_fv"] == 1
    assert evaluate_race(r, books, {"1": 0.55, "2": 0.45},
                         ArbConfig(respect_leg_fv=False)).best is not None


# --------------------------------------------------------------------------------------
# Race building
# --------------------------------------------------------------------------------------


def test_build_races_types_and_independent_leg() -> None:
    rows = [
        row("1", Party.DEM, state="TX"), row("2", Party.REP, state="TX"),
        row("3", Party.DEM, state="NE"), row("4", Party.REP, state="NE"),
        row("5", None, state="NE", title="Will the Independent Party win the Nebraska Senate?",
            verified=False),
        row("6", Party.DEM, state="NY", office=Office.GOVERNOR),
        row("7", Party.REP, state="NY", office=Office.GOVERNOR),
        row("8", Party.DEM, state="US-SENATE", office=Office.CHAMBER),
        row("9", Party.REP, state="US-SENATE", office=Office.CHAMBER),
    ]
    races = {r.key.state: r for r in build_races(rows)}
    assert set(races) == {"TX", "NE", "NY"}  # chamber excluded
    assert races["TX"].race_type is RaceType.NORMAL
    assert races["NE"].race_type is RaceType.THIRD_PARTY  # from curated race_flags
    assert [leg.label for leg in races["NE"].legs] == [DEM, REP, IND]
    assert races["NY"].race_type is RaceType.FUSION
    no_i = {r.key.state: r for r in build_races(rows, include_independent=False)}
    assert len(no_i["NE"].legs) == 2


def test_build_races_from_real_map() -> None:
    from sigcup.data.mapping import MappingTable

    map_path = Path(__file__).parents[2] / "data/mappings/race_map.csv"
    if not map_path.exists():
        pytest.skip("race map not included in this repo")
    table = MappingTable.load(map_path)
    races = build_races(table.rows())
    by = {(r.key.office, r.key.state): r for r in races}
    assert len([leg for leg in by[(Office.SENATE, "MT")].legs if leg.label == IND]) == 1
    assert by[(Office.SENATE, "MT")].race_type is RaceType.THIRD_PARTY
    assert by[(Office.GOVERNOR, "RI")].race_type is RaceType.THIRD_PARTY
    assert all(r.key.office is not Office.CHAMBER for r in races)


# --------------------------------------------------------------------------------------
# Bot: triggers, call shape, gates
# --------------------------------------------------------------------------------------


async def test_multi_leg_call_shape_and_trigger_on_either_leg() -> None:
    h = H()
    h.quote("1", 0.55, 0.57, fv=0.59, publish=False)
    h.quote("2", 0.38, 0.40, fv=0.41, publish=False)
    await h.bot.step()
    assert h.gw.calls == []  # no book event yet -> nothing evaluated
    h.bus.publish_nowait(BookUpdate(book=h.books.books["2"]))  # R leg only
    await h.bot.step()
    assert len(h.gw.calls) == 1
    group = h.gw.calls[0]
    assert len(group.legs) == 2
    for leg in group.legs:
        assert leg.strategy == "arb" and leg.speed is Speed.FAST
        assert leg.bot is KeyName.EXTRA3 and not leg.risk_reducing
        assert leg.action.value == "buy" and leg.quantity == group.legs[0].quantity
        assert leg.expiration == T0 + timedelta(seconds=30)
        assert leg.min_edge == 0.0 and "margin 0.030" in leg.reason
    assert [(leg.exchange_id, leg.side, leg.price) for leg in group.legs] == [
        ("1", YES, 0.57), ("2", YES, 0.40)]
    assert [leg.fair_value for leg in group.legs] == [0.59, 0.41]
    assert "Arb sent" in h.alert_titles()


async def test_trigger_on_d_leg_and_min_edge_option() -> None:
    h = H(min_edge_is_margin=True)
    h.quote("2", 0.38, 0.40, fv=0.41, publish=False)
    h.quote("1", 0.55, 0.57, fv=0.59)  # D leg event
    await h.bot.step()
    assert len(h.gw.calls) == 1
    assert all(leg.min_edge == pytest.approx(0.03) for leg in h.gw.calls[0].legs)


@pytest.mark.parametrize("problem", ["stale", "unverified", "low_conf", "missing"])
async def test_no_trade_on_stale_or_unverified(problem: str) -> None:
    rows = [row("1", Party.DEM), row("2", Party.REP, verified=problem != "unverified")]
    h = H(rows)
    h.quote("1", 0.55, 0.57, fv=0.59)
    h.quote("2", 0.38, 0.40, fv=0.41)
    if problem == "stale":
        h.fv.set("2", 0.41, age_s=61)
    elif problem == "low_conf":
        h.fv.set("2", 0.41, conf=0.4)
    elif problem == "missing":
        del h.fv.values["2"]
    await h.bot.step()
    assert h.gw.calls == []
    expected = {"stale": "fv_stale", "unverified": "mapping_not_verified",
                "low_conf": "low_confidence", "missing": "fv_missing"}[problem]
    assert h.bot.skips[expected] >= 1


async def test_stale_book_blocks() -> None:
    h = H()
    h.quote("2", 0.38, 0.40, fv=0.41)
    h.clock.advance(700)
    h.fv.set("1", 0.59)
    h.fv.set("2", 0.41)
    h.quote("1", 0.55, 0.57)
    await h.bot.step()
    assert h.gw.calls == [] and h.bot.skips["book_stale"] >= 1


async def test_cooldown_and_rejection() -> None:
    h = H(gateway=Gateway(approve=False))
    h.quote("1", 0.55, 0.57, fv=0.59)
    h.quote("2", 0.38, 0.40, fv=0.41)
    await h.bot.step()
    assert len(h.gw.calls) == 1 and h.bot.rejections["wrong_side_of_fv"] == 2
    h.clock.advance(60)
    h.quote("1", 0.55, 0.57, fv=0.59)
    h.fv.set("2", 0.41)
    await h.bot.step()
    assert len(h.gw.calls) == 1  # reject cooldown 120 s
    h.clock.advance(61)
    h.quote("1", 0.55, 0.57, fv=0.59)
    h.fv.set("2", 0.41)
    h.books.books["2"] = book("2", 0.38, 0.40, at=h.clock.now())
    await h.bot.step()
    assert len(h.gw.calls) == 2


async def test_one_open_group_per_race_and_write_pacing() -> None:
    h = H(writes_per_min=1, leg_ttl_s=30)
    h.quote("1", 0.55, 0.57, fv=0.59)
    h.quote("2", 0.38, 0.40, fv=0.41)
    await h.bot.step()
    h.clock.advance(20)  # past race cooldown, group still open
    h.quote("1", 0.55, 0.57, fv=0.59)
    h.fv.set("2", 0.41)
    await h.bot.step()
    assert len(h.gw.calls) == 1


async def test_imbalance_alert() -> None:
    h = H(gateway=Gateway(traded=[100.0, 0.0]))
    h.quote("1", 0.55, 0.57, fv=0.59)
    h.quote("2", 0.38, 0.40, fv=0.41)
    await h.bot.step()
    h.alert_titles()
    h.bus.publish_nowait(OrderUpdateEvent(order_id="o0", exchange_id="1", market_id="m1",
                                          open=False, quantity_traded=100, total_cost=57))
    h.clock.advance(36)
    await h.bot.step()
    assert h.bot.imbalances == 1
    assert "Arb legged (unbalanced fills)" in h.alert_titles()


async def test_balanced_fills_no_alert() -> None:
    h = H(gateway=Gateway(traded=[50.0, 50.0]))
    h.quote("1", 0.55, 0.57, fv=0.59)
    h.quote("2", 0.38, 0.40, fv=0.41)
    await h.bot.step()
    h.clock.advance(36)
    await h.bot.step()
    assert h.bot.imbalances == 0


async def test_kill_and_pause() -> None:
    h = H()
    h.bus.publish_nowait(PauseEvent(active=True, scope="arb", reason="t"))
    h.quote("1", 0.55, 0.57, fv=0.59)
    h.quote("2", 0.38, 0.40, fv=0.41)
    await h.bot.step()
    assert h.gw.calls == []
    h.bus.publish_nowait(PauseEvent(active=False, scope="arb", reason="t"))
    h.bus.publish_nowait(KillEvent(active=True, reason="t", actor="manual:cli"))
    await h.bot.step()
    assert h.gw.calls == [] and h.bot.stopped


def test_gateway_key_mismatch() -> None:
    with pytest.raises(ValueError):
        H(key=KeyName.SNIPER)


# --------------------------------------------------------------------------------------
# Chamber band
# --------------------------------------------------------------------------------------


def test_band_math() -> None:
    assert prob_at_least_independent([0.5, 0.5], 1) == pytest.approx(0.75)
    assert prob_at_least_independent([0.5, 0.5], 2) == pytest.approx(0.25)
    assert prob_at_least_independent([0.9, 0.8, 0.3], 0) == 1.0
    assert prob_at_least_independent([0.9], 2) == 0.0
    assert prob_at_least_comonotonic([0.5, 0.5], 1) == pytest.approx(0.5)
    assert prob_at_least_comonotonic([0.9, 0.2, 0.6], 2) == pytest.approx(0.6)
    b = chamber_band("X", "D", [0.5, 0.5], 0, 1, 0.9)
    assert b.low == pytest.approx(0.5) and b.high == pytest.approx(0.75)
    assert b.gap == pytest.approx(0.15)
    # A missing race counts as lost (low) / won (high).
    w = chamber_band("X", "D", [0.5, 0.5], 1, 2, 0.5)
    assert w.low == pytest.approx(0.25) and w.high == pytest.approx(0.75)
    assert w.gap == 0.0


async def test_chamber_alert_outside_band_and_throttle() -> None:
    states = ["AA", "BB", "CC", "DD"]
    rows = [row(f"d{s}", Party.DEM, state=s) for s in states]
    rows += [row("cd", Party.DEM, state="US-X", office=Office.CHAMBER)]
    spec = ChamberSpec(chamber_state="US-X", race_office=Office.SENATE,
                       held={DEM: 0, REP: 0}, needs={DEM: 2, REP: 3}, expected_races=4)
    h = H(rows, chamber_specs=(spec,))
    for s in states:
        h.quote(f"d{s}", 0.59, 0.61, publish=False)  # p = 0.6 each
    h.quote("cd", 0.09, 0.11, publish=False)  # SIG chamber D = 0.10
    await h.bot.step()
    band = h.bot.chamber_bands[0]
    assert band.party == "D" and band.seats_needed == 2
    assert band.p_independent == pytest.approx(0.8208)
    assert band.p_correlated == pytest.approx(0.6)
    assert band.low == pytest.approx(0.6) and band.gap == pytest.approx(0.5)
    assert "Chamber price outside race-implied band" in h.alert_titles()
    h.clock.advance(61)
    await h.bot.step()
    assert "Chamber price outside race-implied band" not in h.alert_titles()  # throttled
    assert h.gw.calls == []  # monitor only


async def test_chamber_inside_band_no_alert() -> None:
    rows = [row(f"d{s}", Party.DEM, state=s) for s in ("AA", "BB")]
    rows += [row("cd", Party.DEM, state="US-X", office=Office.CHAMBER)]
    spec = ChamberSpec(chamber_state="US-X", race_office=Office.SENATE,
                       held={DEM: 0, REP: 0}, needs={DEM: 1, REP: 2}, expected_races=2)
    h = H(rows, chamber_specs=(spec,))
    for s in ("AA", "BB"):
        h.quote(f"d{s}", 0.49, 0.51, publish=False)
    h.quote("cd", 0.64, 0.66, publish=False)  # inside [0.5, 0.75]
    await h.bot.step()
    assert h.bot.chamber_bands[0].gap == 0.0
    assert all(t != "Chamber price outside race-implied band" for t in h.alert_titles())
    assert h.bot.summary()["chamber"]


# --------------------------------------------------------------------------------------
# Real risk stack (RiskManager + ExposureBook + Executor, paper mode)
# --------------------------------------------------------------------------------------


def _real_env(tmp_path: Path) -> Any:
    from sigcup.risk.limits import DEFAULT_STRATEGIES, StrategyConfig
    from tests.risk.fakes import make_env

    strategies = dict(DEFAULT_STRATEGIES)
    strategies["arb"] = StrategyConfig(name="arb", min_edge=0.0, speed=Speed.FAST,
                                       budget=20_000, exchange_cap=5_000)
    env = make_env(tmp_path, mode=ExecMode.PAPER, strategies=strategies,
                   live_strategies=frozenset({"sniper", "probe", "arb"}))
    env.mapping._rows = {"100": row("100", Party.DEM), "200": row("200", Party.REP)}
    env.book.set_cash_balance(100_000, env.clock.now())
    return env


async def test_real_risk_stack_accepts_arb(tmp_path: Path) -> None:
    env = _real_env(tmp_path)
    books = Books()
    bot = ArbBot(gateway=env.gateway, fair_values=env.fv, mappings=env.mapping, books=books,
                 clock=env.clock, bus=env.bus,
                 config=ArbConfig(key=KeyName.SNIPER, max_leg_cost=1_500, chamber_specs=()))
    env.fv.set("100", 0.59, age_s=1)
    env.fv.set("200", 0.41, age_s=1)
    for ex, b, a in (("100", 0.55, 0.57), ("200", 0.38, 0.40)):
        ob = book(ex, b, a, at=env.clock.now())
        books.books[ex] = ob
        env.bus.publish_nowait(BookUpdate(book=ob))
    await bot.step()
    assert bot.arbs_sent == 1, bot.summary()
    g = bot.groups[0]
    assert all(d.approved for d in g.decisions)
    assert [r.status for r in g.records] == [OrderStatus.PAPER, OrderStatus.PAPER]


async def test_real_risk_stack_rejects_leg_above_fv(tmp_path: Path) -> None:
    """Documents the per-leg FV rule: an arb with one leg priced above its own fair value
    is rejected as a whole by the current risk manager."""
    env = _real_env(tmp_path)
    books = Books()
    bot = ArbBot(gateway=env.gateway, fair_values=env.fv, mappings=env.mapping, books=books,
                 clock=env.clock, bus=env.bus,
                 config=ArbConfig(key=KeyName.SNIPER, max_leg_cost=1_500, chamber_specs=(),
                                  respect_leg_fv=False))
    env.fv.set("100", 0.55, age_s=1)  # D ask 0.57 > fair 0.55
    env.fv.set("200", 0.45, age_s=1)
    for ex, b, a in (("100", 0.55, 0.57), ("200", 0.38, 0.40)):
        ob = book(ex, b, a, at=env.clock.now())
        books.books[ex] = ob
        env.bus.publish_nowait(BookUpdate(book=ob))
    await bot.step()
    assert bot.arbs_sent == 0
    assert bot.rejections["wrong_side_of_fv"] == 1
    assert any(isinstance(a, AlertEvent) and a.level is AlertLevel.INFO for a in bot.alerts) \
        is False
