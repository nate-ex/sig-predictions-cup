"""News guard: shock detection (Kalshi move, poll margin), protective cancel selection,
cooldown/re-allow, directional edge/size, alerts."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest

from sigcup.bots.news_guard import (
    NewsGuard,
    NewsGuardConfig,
    OpenOrder,
    adverse_side,
    build_news_guard,
    implied_margin,
    open_orders_from_exposure_book,
)
from sigcup.clients.polls_client import PollReleased
from sigcup.core.bus import EventBus
from sigcup.core.clock import FakeClock
from sigcup.core.models import (
    AlertEvent,
    AlertLevel,
    BookLevel,
    ExternalQuote,
    ExternalQuoteEvent,
    FairValue,
    KeyName,
    KillEvent,
    MappingRow,
    MappingStatus,
    Office,
    OrderBook,
    OrderIntent,
    OrderRecord,
    Party,
    RaceKey,
    RiskDecision,
    Semantics,
    Side,
    Source,
)
from sigcup.data.mapping import MappingTable

T0 = datetime(2026, 10, 1, 20, 0, tzinfo=UTC)
TX = RaceKey(office=Office.SENATE, state="TX")
D_EX, R_EX = "101", "102"
OTHER_EX = "201"  # OH governor D, untouched by TX news


def row(ex: str, party: Party, ticker: str, state: str = "TX",
        office: Office = Office.SENATE, sign: int = 1) -> MappingRow:
    return MappingRow(sig_market_id=f"m{ex}", sig_exchange_id=ex, title=f"{state} {party}",
                      party=party, office=office, state=state, kalshi_ticker=ticker,
                      kalshi_sign=sign, kalshi_semantics=Semantics.PARTY,
                      status=MappingStatus.VERIFIED)  # type: ignore[arg-type]


class FVs:
    def __init__(self) -> None:
        self.v: dict[str, FairValue] = {}

    def set(self, ex: str, p: float, at: datetime, conf: float = 0.9) -> None:
        self.v[ex] = FairValue(exchange_id=ex, p=p, confidence=conf, ts=at, input_ts=at)

    def get(self, exchange_id: str) -> FairValue | None:
        return self.v.get(exchange_id)


class Books:
    def __init__(self) -> None:
        self.b: dict[str, OrderBook] = {}

    def get(self, exchange_id: str) -> OrderBook | None:
        return self.b.get(exchange_id)


class Gateway:
    def __init__(self, key: KeyName, clock: FakeClock) -> None:
        self.bot = key
        self.clock = clock
        self.cancels: list[str] = []
        self.submits: list[OrderIntent] = []
        self.fail_cancel = False
        self.approve = True

    async def submit(self, intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        self.submits.append(intent)
        if self.approve:
            return RiskDecision(intent_id=intent.intent_id, approved=True,
                                idempotency_key=uuid.uuid4()), None
        from sigcup.core.models import RejectReason
        return RiskDecision(intent_id=intent.intent_id, approved=False,
                            reasons=[RejectReason.STRATEGY_DISABLED]), None

    async def submit_batch(self, intents: Sequence[OrderIntent]) -> Any:
        raise AssertionError("not used")

    async def submit_multi_leg(self, group: Any) -> Any:
        raise AssertionError("not used")

    async def cancel_all(self, **kw: Any) -> int:
        raise AssertionError("news guard must never cancel_all")

    async def cancel_order(self, order_id: str, *, reason: str) -> bool:
        if self.fail_cancel:
            raise RuntimeError("boom")
        self.cancels.append(order_id)
        return True


@dataclass
class Env:
    clock: FakeClock
    bus: EventBus
    fvs: FVs
    books: Books
    gws: dict[KeyName, Gateway]
    orders: dict[str, list[OpenOrder]] = field(default_factory=dict)
    guard: NewsGuard | None = None

    @property
    def g(self) -> NewsGuard:
        assert self.guard is not None
        return self.guard

    @property
    def cancels(self) -> list[str]:
        return [c for gw in self.gws.values() for c in gw.cancels]

    def provider(self, ex: str) -> list[OpenOrder]:
        return [o for o in self.orders.get(ex, []) if o.order_id not in self.cancels]

    def order(self, oid: str, ex: str, side: Side, price: float,
              created: datetime | None = None) -> None:
        self.orders.setdefault(ex, []).append(
            OpenOrder(order_id=oid, exchange_id=ex, buy_side=side, price=price,
                      remaining=100, created_at=created or T0 - timedelta(minutes=5)))

    def kalshi(self, ticker: str, mid: float, spread: float = 0.01) -> None:
        q = ExternalQuote(source=Source.KALSHI, external_id=ticker, bid=mid - spread / 2,
                          ask=mid + spread / 2, last=mid, ts=self.clock.now())
        self.g.handle_event(ExternalQuoteEvent(quote=q, ts=self.clock.now()))


def make_env(cfg: NewsGuardConfig | None = None, rows: list[MappingRow] | None = None) -> Env:
    clock = FakeClock(T0)
    env = Env(clock=clock, bus=EventBus(), fvs=FVs(), books=Books(),
              gws={KeyName.OPS: Gateway(KeyName.OPS, clock),
                   KeyName.SNIPER: Gateway(KeyName.SNIPER, clock)})
    table = MappingTable(rows or [
        row(D_EX, Party.DEM, "SENATETX-26-D"), row(R_EX, Party.REP, "SENATETX-26-R"),
        row(OTHER_EX, Party.DEM, "GOVPARTYOH-26-D", state="OH", office=Office.GOVERNOR),
    ])
    before = T0 - timedelta(seconds=30)  # FV inputs older than any test shock
    env.fvs.set(D_EX, 0.50, before)
    env.fvs.set(R_EX, 0.50, before)
    env.fvs.set(OTHER_EX, 0.50, before)
    env.guard = build_news_guard(bus=env.bus, gateways=env.gws, fair_values=env.fvs,
                                 mappings=table, books=env.books,
                                 open_orders_provider=env.provider, polls_client=None,
                                 clock=clock, config=cfg)
    return env


def standard_orders(env: Env) -> None:
    env.order("d_yes", D_EX, Side.YES, 0.40)
    env.order("d_no", D_EX, Side.NO, 0.40)  # = offer D YES at 0.60: adverse on D-ward news
    env.order("r_yes", R_EX, Side.YES, 0.40)  # adverse on D-ward news
    env.order("r_no", R_EX, Side.NO, 0.40)
    env.order("oh_no", OTHER_EX, Side.NO, 0.40)


# --------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------


def test_adverse_side_table() -> None:
    d, r = row(D_EX, Party.DEM, "x"), row(R_EX, Party.REP, "y")
    assert adverse_side(d, +1) is Side.NO and adverse_side(r, +1) is Side.YES
    assert adverse_side(d, -1) is Side.YES and adverse_side(r, -1) is Side.NO
    assert adverse_side(d, 0) is None


def test_implied_margin() -> None:
    assert implied_margin(0.5, 6.0, 0.98) == pytest.approx(0.0)
    assert implied_margin(0.8413, 6.0, 0.98) == pytest.approx(6.0, abs=0.01)
    assert implied_margin(0.9999, 6.0, 0.98) == pytest.approx(implied_margin(0.98, 6.0, 0.98))


# --------------------------------------------------------------------------------------
# Kalshi shocks
# --------------------------------------------------------------------------------------


def test_kalshi_move_within_window_is_shock_toward_d() -> None:
    env = make_env()
    env.kalshi("SENATETX-26-D", 0.50)
    env.clock.advance(40)
    env.kalshi("SENATETX-26-D", 0.53)
    assert not env.g.blocks
    env.clock.advance(15)
    env.kalshi("SENATETX-26-D", 0.555)
    assert TX in env.g.blocks and env.g.blocks[TX].direction == 1
    assert env.g.shocks[-1].source == "kalshi"


def test_kalshi_slow_move_small_move_and_wide_spread_ignored() -> None:
    env = make_env()
    env.kalshi("SENATETX-26-D", 0.50)
    env.clock.advance(61)
    env.kalshi("SENATETX-26-D", 0.56)  # move took > 60 s
    env.clock.advance(10)
    env.kalshi("SENATETX-26-D", 0.60)  # only +0.04 inside the window
    env.clock.advance(5)
    env.kalshi("SENATETX-26-D", 0.30, spread=0.30)  # pulled book, not news
    assert not env.g.blocks


def test_kalshi_r_ticker_and_inverted_sign() -> None:
    env = make_env()
    env.kalshi("SENATETX-26-R", 0.50)
    env.kalshi("SENATETX-26-R", 0.56)
    assert env.g.blocks[TX].direction == -1
    # inverted mapping: Kalshi "R wins" contract mapped onto the D exchange with sign -1
    env2 = make_env(rows=[row(D_EX, Party.DEM, "KXR", sign=-1)])
    env2.kalshi("KXR", 0.40)
    env2.kalshi("KXR", 0.30)  # R less likely -> toward D
    assert env2.g.blocks[TX].direction == 1


def test_one_move_fires_once() -> None:
    env = make_env()
    env.kalshi("SENATETX-26-D", 0.50)
    env.kalshi("SENATETX-26-D", 0.56)
    env.clock.advance(1)
    env.kalshi("SENATETX-26-D", 0.56)
    assert len(env.g.shocks) == 1


# --------------------------------------------------------------------------------------
# Poll shocks
# --------------------------------------------------------------------------------------


def poll(margin: float | None, race: RaceKey | None = TX, **kw: Any) -> PollReleased:
    d = 50 + (margin or 0) / 2
    base: dict[str, Any] = dict(
        poll_id="p1", poll_type="us-senator", subject="2026 Texas", race=race,
        pollster="UT Tyler", sample_size=900, end_date=date(2026, 9, 29),
        dem_candidate="James Talarico", dem_pct=d, rep_candidate="Ken Paxton",
        rep_pct=100 - d, margin_d=margin, detected_at=T0, ts=T0)
    base.update(kw)
    return PollReleased(**base)


def test_poll_margin_shock_vs_fv_implied() -> None:
    env = make_env()
    assert env.g.handle_event(poll(4.0)) is None  # implied D+0, diff 4 < 5
    s = env.g.handle_event(poll(-5.5, poll_id="p2"))
    assert s is not None and s.direction == -1 and s.source == "poll"
    assert s.magnitude == pytest.approx(5.5)


def test_poll_uses_r_exchange_when_no_d_fv() -> None:
    env = make_env()
    del env.fvs.v[D_EX]
    env.fvs.set(R_EX, 0.1587, T0)  # P(D)=0.8413 -> implied D+6
    assert env.g.handle_event(poll(9.0)) is None
    assert env.g.handle_event(poll(0.5, poll_id="p3")) is not None  # diff -5.5


def test_poll_in_safe_race_clamped_not_a_shock() -> None:
    env = make_env()
    env.fvs.set(D_EX, 0.995, T0)
    env.fvs.set(R_EX, 0.005, T0)
    assert env.g.handle_event(poll(30.0)) is None  # both beyond the clamp


def test_poll_filters() -> None:
    env = make_env()
    assert env.g.handle_event(poll(9.0, internal=True)) is None
    assert env.g.handle_event(poll(9.0, race=None)) is None
    assert env.g.handle_event(poll(None)) is None
    assert env.g.handle_event(poll(9.0, end_date=date(2026, 8, 1))) is None  # stale
    assert env.g.handle_event(poll(
        9.0, race=RaceKey(office=Office.SENATE, state="WY"))) is None  # not our race


# --------------------------------------------------------------------------------------
# Protective cancels
# --------------------------------------------------------------------------------------


async def test_protective_cancels_only_adverse_side_in_race() -> None:
    env = make_env()
    standard_orders(env)
    env.kalshi("SENATETX-26-D", 0.50)
    env.kalshi("SENATETX-26-D", 0.57)
    await env.g.step()
    assert sorted(env.cancels) == ["d_no", "r_yes"]
    assert env.g.cancel_all_calls == 0


async def test_opposite_shock_cancels_both_sides() -> None:
    env = make_env()
    standard_orders(env)
    env.kalshi("SENATETX-26-D", 0.50)
    env.kalshi("SENATETX-26-D", 0.57)
    env.clock.advance(1)
    env.g.handle_event(poll(-12.0))  # FV still 0.50 -> implied 0 -> toward R
    assert env.g.blocks[TX].direction == 0
    await env.g.step()
    assert sorted(env.cancels) == ["d_no", "d_yes", "r_no", "r_yes"]


async def test_resweep_catches_late_orders_but_trusts_post_shock_ones() -> None:
    env = make_env()
    env.kalshi("SENATETX-26-D", 0.50)
    env.kalshi("SENATETX-26-D", 0.57)
    await env.g.step()
    assert env.cancels == []
    # an old order shows up late in the provider (e.g. ack arrived late) -> cancelled
    env.order("late", D_EX, Side.NO, 0.30, created=T0 - timedelta(seconds=1))
    # catcher re-placed after the shock settled, priced off the new FV -> trusted
    env.order("fresh", D_EX, Side.NO, 0.30, created=T0 + timedelta(seconds=10))
    env.clock.advance(1)
    await env.g.step()  # inside resweep interval: nothing
    assert env.cancels == []
    env.clock.advance(2)
    await env.g.step()
    assert env.cancels == ["late"]
    env.clock.advance(3)
    await env.g.step()
    assert env.cancels == ["late"]  # never twice


async def test_cancel_rate_budget_spreads_over_keys() -> None:
    env = make_env(NewsGuardConfig(cancel_writes_per_min=2))
    for i in range(6):
        env.order(f"n{i}", D_EX, Side.NO, 0.30 + i * 0.01)
    env.kalshi("SENATETX-26-D", 0.50)
    env.kalshi("SENATETX-26-D", 0.57)
    await env.g.step()
    assert len(env.cancels) == 4  # 2 keys x 2
    assert env.cancels[0] == "n5"  # highest (most exposed) price first
    assert len(env.gws[KeyName.OPS].cancels) == 2 and len(env.gws[KeyName.SNIPER].cancels) == 2


async def test_cancel_failure_retries_then_warns() -> None:
    env = make_env(NewsGuardConfig(max_cancel_attempts=2, resweep_s=0.0))
    for gw in env.gws.values():
        gw.fail_cancel = True
    env.order("x", D_EX, Side.NO, 0.40)
    env.kalshi("SENATETX-26-D", 0.50)
    env.kalshi("SENATETX-26-D", 0.57)
    await env.g.step()
    await env.g.step()
    await env.g.step()
    assert env.g.cancel_failures == 2
    assert any(a.level is AlertLevel.WARN for a in env.g.alerts)


async def test_protective_off_alerts_only() -> None:
    env = make_env(NewsGuardConfig(protective_enabled=False))
    standard_orders(env)
    env.kalshi("SENATETX-26-D", 0.50)
    env.kalshi("SENATETX-26-D", 0.57)
    await env.g.step()
    assert env.cancels == [] and len(env.g.alerts) == 1


# --------------------------------------------------------------------------------------
# Cooldown / re-allow
# --------------------------------------------------------------------------------------


async def test_block_lifts_after_cooldown_and_fv_refresh() -> None:
    env = make_env()
    env.kalshi("SENATETX-26-D", 0.50)
    env.kalshi("SENATETX-26-D", 0.57)
    assert env.g.is_blocked(D_EX) and env.g.is_blocked(R_EX) and not env.g.is_blocked(OTHER_EX)
    assert env.g.blocked_side(D_EX) is Side.NO
    env.clock.advance(10)
    env.fvs.set(D_EX, 0.57, env.clock.now())
    env.fvs.set(R_EX, 0.43, env.clock.now())
    await env.g.step()
    assert env.g.is_blocked(D_EX)  # FV fresh but only 10 s
    env.clock.advance(115)
    await env.g.step()
    assert not env.g.is_blocked(D_EX)


async def test_block_holds_without_fv_refresh_until_max() -> None:
    env = make_env()
    env.kalshi("SENATETX-26-D", 0.50)
    env.kalshi("SENATETX-26-D", 0.57)
    env.clock.advance(200)
    await env.g.step()
    assert env.g.is_blocked(D_EX)  # FV inputs older than the shock
    env.clock.advance(700)
    await env.g.step()
    assert not env.g.is_blocked(D_EX)  # max_block_s


async def test_new_shock_extends_block() -> None:
    env = make_env()
    env.kalshi("SENATETX-26-D", 0.50)
    env.kalshi("SENATETX-26-D", 0.57)
    env.clock.advance(90)
    env.kalshi("SENATETX-26-D", 0.57)
    env.clock.advance(10)
    env.kalshi("SENATETX-26-D", 0.63)
    assert len(env.g.shocks) == 2
    env.clock.advance(30)
    env.fvs.set(D_EX, 0.63, env.clock.now())
    env.fvs.set(R_EX, 0.37, env.clock.now())
    await env.g.step()
    assert env.g.is_blocked(D_EX)  # 30 s since the second shock
    env.clock.advance(91)
    await env.g.step()
    assert not env.g.is_blocked(D_EX)


# --------------------------------------------------------------------------------------
# Directional
# --------------------------------------------------------------------------------------


def book(ex: str, bids: list[tuple[float, float]], asks: list[tuple[float, float]]) -> OrderBook:
    return OrderBook(exchange_id=ex, market_id=f"m{ex}",
                     bids=[BookLevel(price=p, quantity=q) for p, q in bids],
                     asks=[BookLevel(price=p, quantity=q) for p, q in asks])


def directional_env() -> Env:
    env = make_env(NewsGuardConfig(directional_enabled=True))
    env.books.b[D_EX] = book(D_EX, [(0.48, 500)], [(0.50, 1000), (0.52, 3000), (0.60, 9000)])
    env.books.b[R_EX] = book(R_EX, [(0.48, 3000), (0.46, 5000)], [(0.52, 500)])
    return env


async def shock_and_refresh(env: Env, p_d: float = 0.60) -> None:
    env.kalshi("SENATETX-26-D", 0.50)
    env.kalshi("SENATETX-26-D", 0.60)
    await env.g.step()  # FV not refreshed yet -> no trade
    assert env.gws[KeyName.SNIPER].submits == []
    env.clock.advance(1)
    env.fvs.set(D_EX, p_d, env.clock.now())
    env.fvs.set(R_EX, 1 - p_d, env.clock.now())


async def test_directional_takes_stale_offers_with_edge_and_size_cap() -> None:
    env = directional_env()
    await shock_and_refresh(env)
    await env.g.step()
    subs = env.gws[KeyName.SNIPER].submits
    d = next(i for i in subs if i.exchange_id == D_EX)
    # fair YES 0.60, min edge 0.06 -> asks <= 0.54: 0.50 x1000 + 0.52 x3000; cap 2000 SUSQies
    assert d.side is Side.YES and d.price == 0.52 and d.strategy == "news"
    assert d.quantity == int(2000 / 0.52)
    assert d.fair_value == 0.60 and d.min_edge == 0.06
    assert d.expiration == env.clock.now() + timedelta(seconds=10)
    # budget used up -> nothing on the R exchange
    assert all(i.exchange_id == D_EX for i in subs)
    assert env.g.blocks[TX].directional_spent <= 2000 + 1e-6


async def test_directional_r_exchange_buys_no() -> None:
    env = directional_env()
    env.books.b[D_EX] = book(D_EX, [(0.48, 500)], [(0.58, 1000)])  # no edge on D
    await shock_and_refresh(env)
    await env.g.step()
    subs = env.gws[KeyName.SNIPER].submits
    assert len(subs) == 1 and subs[0].exchange_id == R_EX
    # fair R YES 0.40 -> NO fair 0.60; NO offers = 1 - bids: 0.52 x3000, 0.54 x5000
    assert subs[0].side is Side.NO and subs[0].price == 0.54


async def test_directional_needs_edge() -> None:
    env = directional_env()
    env.books.b[D_EX] = book(D_EX, [], [(0.545, 1000)])  # edge 0.055 < 0.06
    env.books.b[R_EX] = book(R_EX, [(0.455, 1000)], [])
    await shock_and_refresh(env)
    await env.g.step()
    assert env.gws[KeyName.SNIPER].submits == []


async def test_directional_never_against_own_resting_orders_or_when_killed() -> None:
    env = directional_env()
    env.gws[KeyName.OPS].fail_cancel = True
    env.gws[KeyName.SNIPER].fail_cancel = True
    env.order("mine", D_EX, Side.NO, 0.48)  # our adverse order still open on D
    env.books.b[R_EX] = book(R_EX, [], [])
    await shock_and_refresh(env)
    await env.g.step()
    assert env.gws[KeyName.SNIPER].submits == []
    env2 = directional_env()
    env2.g.handle_event(KillEvent(active=True, reason="t", actor="test"))
    await shock_and_refresh(env2)
    await env2.g.step()
    assert env2.gws[KeyName.SNIPER].submits == []


async def test_directional_off_by_default_and_window_expires() -> None:
    env = make_env()
    env.books.b[D_EX] = book(D_EX, [], [(0.40, 1000)])
    await shock_and_refresh(env)
    await env.g.step()
    assert env.gws[KeyName.SNIPER].submits == []
    env2 = directional_env()
    env2.kalshi("SENATETX-26-D", 0.50)
    env2.kalshi("SENATETX-26-D", 0.60)
    env2.clock.advance(31)
    env2.fvs.set(D_EX, 0.60, env2.clock.now())
    await env2.g.step()
    assert env2.gws[KeyName.SNIPER].submits == []


# --------------------------------------------------------------------------------------
# Alerts and bus wiring
# --------------------------------------------------------------------------------------


async def test_alerts_published_and_throttled_via_bus() -> None:
    env = make_env()
    alerts = env.bus.subscribe(AlertEvent)
    for mid in (0.50, 0.56):
        q = ExternalQuote(source=Source.KALSHI, external_id="SENATETX-26-D", bid=mid - 0.005,
                          ask=mid + 0.005, last=mid, ts=env.clock.now())
        env.bus.publish_nowait(ExternalQuoteEvent(quote=q, ts=env.clock.now()))
    await env.g.step()
    a = alerts.get_nowait()
    assert isinstance(a, AlertEvent) and a.level is AlertLevel.INFO
    assert "TX senate" in a.title and "Democrats" in a.title
    env.clock.advance(5)
    env.kalshi("SENATETX-26-D", 0.62)
    assert alerts.get_nowait() is None  # throttled (same race, < 60 s)
    env.clock.advance(60)
    env.kalshi("SENATETX-26-D", 0.68)
    assert alerts.get_nowait() is not None


async def test_poll_event_via_bus() -> None:
    env = make_env()
    standard_orders(env)
    env.bus.publish_nowait(poll(-9.0))
    await env.g.step()
    assert sorted(env.cancels) == ["d_yes", "r_no"]  # toward R: D YES and R NO adverse


def test_exposure_book_adapter() -> None:
    @dataclass
    class E:
        order_id: str | None
        exchange_id: str
        side: Side
        price: float
        remaining: float
        open: bool = True
        paper: bool = False
        created_at: datetime | None = None
        strategy: str = "catcher"

        def live_remaining(self, now: datetime) -> float:
            return self.remaining if self.open else 0.0

    @dataclass
    class B:
        orders: dict[str, E]

    b = B({"a": E("1", D_EX, Side.NO, 0.4, 10), "b": E(None, D_EX, Side.NO, 0.4, 10),
           "c": E("3", D_EX, Side.YES, 0.4, 10, open=False),
           "d": E("4", D_EX, Side.YES, 0.4, 10, paper=True), "e": E("5", R_EX, Side.YES, .4, 1)})
    prov = open_orders_from_exposure_book(b, FakeClock(T0))  # type: ignore[arg-type]
    assert [o.order_id for o in prov(D_EX)] == ["1"]
