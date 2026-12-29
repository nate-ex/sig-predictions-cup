"""Recycler take-profit mode (Nate ~evening 2026-10-01, the default mode).

"Maximum cash while taking high profits. I do not want to sell out of something at a
loss or something that will eventually profit us." Rules under test:

- never below cost (bot AND risk manager);
- sell only at price - cost >= take_frac x (fair - cost) and >= cost + min_profit, or at
  >= max(fair, cost + 0.01) (at/above our own fair: always);
- fair < cost: never sell;
- take qualifying bids, rest the remainder at max(floor, best foreign ask - 1 tick);
- priority: SIG mark above our fair first, then lowest return per dollar;
- the SIG-valuation floor does not apply in this mode.

Runs against the REAL risk stack (tests/risk/fakes), like tests/bots/test_recycler.py.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.bots.recycler import (
    Recycler,
    RecyclerConfig,
    take_profit_floor,
    take_profit_ok,
)
from sigcup.core.models import (
    TICK,
    Action,
    BookLevel,
    OrderBook,
    Position,
    RejectReason,
    Side,
    is_on_tick,
)
from sigcup.risk.limits import DEFAULT_STRATEGIES, StrategyConfig
from tests.bots.test_recycler import Harness, auto_ack
from tests.risk.fakes import intent, make_env

LIVE = frozenset({"sniper", "probe", "catcher", "recycler"})

# The mechanism tests below pin the original take-profit numbers (75% of the expected
# profit, >= 2 pts). Live defaults since Nate ~21:15 ET 10-01: cost + 1 pt (take_frac 0,
# min_profit 0.01) -- see test_defaults_cost_plus_one_cent.
TP_FRAC, TP_MIN = 0.75, 0.02


def tp_strategies() -> dict[str, StrategyConfig]:
    """make_env's default strategies with the recycler's risk exception pinned to 75%/2pt."""
    s = dict(DEFAULT_STRATEGIES)
    s["sniper"] = s["sniper"].model_copy(update={"budget": 35_000, "exchange_cap": 3_000})
    s["recycler"] = s["recycler"].model_copy(update={
        "close_below_fair_take_frac": TP_FRAC, "close_below_fair_min_profit": TP_MIN})
    return s

# Tonight's book (Nate): exchange, side, qty, cost/share, our fair (side-relative).
BOOK = [
    ("1076", Side.YES, 19_908, 0.888, 0.991),
    ("1077", Side.NO, 17_617, 0.924, 0.991),
    ("849", Side.NO, 5_988, 0.835, 0.887),
    ("980", Side.NO, 4_953, 0.943, 0.998),
    ("891", Side.NO, 4_792, 0.86, 0.918),
    ("998", Side.YES, 2_908, 0.925, 0.971),
    ("1073", Side.YES, 2_503, 0.90, 0.957),
]


class Books:
    def __init__(self) -> None:
        self.books: dict[str, OrderBook] = {}

    def set(self, ex: str, bids: list[tuple[float, float]],
            asks: list[tuple[float, float]]) -> None:
        """YES-normalized levels, best first."""
        self.books[ex] = OrderBook(
            exchange_id=ex, market_id=f"m{ex}",
            bids=[BookLevel(price=p, quantity=q) for p, q in bids],
            asks=[BookLevel(price=p, quantity=q) for p, q in asks])

    def get(self, ex: str) -> OrderBook | None:
        return self.books.get(ex)


def make(tmp_path: Path, books: Books | None = None, **cfg: Any) -> Harness:
    env = make_env(tmp_path, live_strategies=LIVE, strategies=tp_strategies())
    auto_ack(env)
    base: dict[str, Any] = dict(max_order_cost=env.config.limits.max_order_cost,
                                take_frac=TP_FRAC, min_profit=TP_MIN)
    base.update(cfg)
    rec = Recycler(gateway=env.gateway, fair_values=env.fv, mappings=env.mapping,
                   holdings=env.book, clock=env.clock, config=RecyclerConfig(**base),
                   bus=env.bus, books=books)
    return Harness(env, rec)


def hold(h: Harness, *rows: tuple[str, Side, float, float, float | None]) -> None:
    """(exchange, side, qty, cost/share, SIG mark of our side or None)."""
    pos = []
    for ex, side, qty, cost, mark in rows:
        h.env.mapping.add(ex)
        signed = qty if side is Side.YES else -qty
        mark_yes = None if mark is None else (mark if side is Side.YES else 1.0 - mark)
        pos.append(Position(exchange_id=ex, market_id=f"m{ex}", quantity=signed,
                            avg_cost=cost, cost_basis=cost * qty, current_price=mark_yes))
    h.env.book.load_positions(pos, as_of=h.env.clock.now() - timedelta(minutes=1))


def fv_side(h: Harness, ex: str, side: Side, fair_side: float) -> None:
    h.fv(ex, fair_side if side is Side.YES else 1.0 - fair_side)


# --------------------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------------------


def test_worked_example_1077() -> None:
    # cost 0.924, fair 0.991: 75% of 6.7 pts = 5.025 -> >= 0.97425 -> 0.975 on the grid.
    assert take_profit_floor(0.991, 0.924, 0.75, 0.02) == 0.975
    assert take_profit_ok(0.975, 0.991, 0.924, 0.75, 0.02)
    assert take_profit_ok(0.97425, 0.991, 0.924, 0.75, 0.02)
    assert not take_profit_ok(0.97, 0.991, 0.924, 0.75, 0.02)


def test_min_profit_and_at_fair() -> None:
    # Small edge: 75% of 2 pts = 1.5 < min profit 2 -> floor = min(cost + 0.02, fair).
    assert take_profit_floor(0.52, 0.50, 0.75, 0.02) == 0.52
    # Edge 1 pt: the 2 pt minimum is above fair; at/above fair (and >= cost + 1 pt) sells.
    assert take_profit_floor(0.51, 0.50, 0.75, 0.02) == 0.51
    assert take_profit_ok(0.51, 0.51, 0.50, 0.75, 0.02)
    assert not take_profit_ok(0.505, 0.51, 0.50, 0.75, 0.02)
    # Fair == cost: only at cost + 1 pt or better (never a zero-profit exit).
    assert take_profit_floor(0.50, 0.50, 0.75, 0.02) == 0.51
    assert not take_profit_ok(0.50, 0.50, 0.50, 0.75, 0.02)
    # Way above fair is always fine.
    assert take_profit_ok(0.41, 0.125, 0.025, 0.75, 0.02)


def test_never_below_cost_and_never_when_fair_below_cost() -> None:
    assert take_profit_floor(0.48, 0.50, 0.75, 0.02) is None  # expected loss
    assert not take_profit_ok(0.60, 0.48, 0.50, 0.75, 0.02)  # even above fair
    for c in range(1, 199):
        cost = c / 200
        for f in range(0, 201):
            fair = f / 200
            fl = take_profit_floor(fair, cost, 0.75, 0.02)
            if fl is None:  # no tick on the grid qualifies
                assert not any(take_profit_ok(t / 200, fair, cost, 0.75, 0.02)
                               for t in range(1, 200))
                continue
            assert is_on_tick(fl)
            assert fl >= cost + 0.01 - 1e-9  # strictly profitable
            assert take_profit_ok(fl, fair, cost, 0.75, 0.02)
            assert not take_profit_ok(round(fl - TICK, 3), fair, cost, 0.75, 0.02)


def test_floors_on_tonights_book() -> None:
    floors = {ex: take_profit_floor(f, c, 0.75, 0.02) for ex, _, _, c, f in BOOK}
    assert floors == {"1076": 0.97, "1077": 0.975, "849": 0.875, "980": 0.985,
                      "891": 0.905, "998": 0.96, "1073": 0.945}


# --------------------------------------------------------------------------------------
# The bot, through the real risk manager
# --------------------------------------------------------------------------------------


async def test_rests_at_floor_below_fair_and_risk_accepts(tmp_path: Path) -> None:
    h = make(tmp_path)
    hold(h, ("1077", Side.NO, 17_617, 0.924, None))
    fv_side(h, "1077", Side.NO, 0.991)
    await h.rec.step()
    assert [(p.side, p.action, p.price) for p in h.sent] == [(Side.NO, Action.SELL, 0.975)]
    assert sum(p.quantity for p in h.sent) == 17_617  # 100% of the position
    o = h.live()[0]
    assert o.intent.risk_reducing and o.leg.kind == "rest"
    assert h.env.book.entry_by_order_id(o.record.order_id).risk_reducing  # type: ignore


async def test_sells_into_qualifying_bids_then_rests_rest(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.YES, 100, 0.40, None))
    h.fv("100", 0.50)  # floor 0.475
    books.set("100", bids=[(0.49, 60), (0.48, 30), (0.47, 500)], asks=[(0.53, 10)])
    await h.rec.step()
    got = sorted((p.price, p.quantity) for p in h.sent)
    # Take 90 into the 0.49 / 0.48 bids (limit 0.48 >= floor), never the 0.47 bid;
    # the last 10 rest one tick under the foreign 0.53 ask.
    assert got == [(0.48, 90), (0.525, 10)]
    assert {o.leg.kind for o in h.live()} == {"take", "rest"}


async def test_no_side_take_uses_yes_asks(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("1077", Side.NO, 1_000, 0.924, None))
    fv_side(h, "1077", Side.NO, 0.991)
    # NO bids = YES asks at 1 - p: NO 0.98 x 400 (YES ask 0.02), NO 0.97 x 999 (below).
    books.set("1077", bids=[(0.005, 50)], asks=[(0.02, 400), (0.03, 999)])
    await h.rec.step()
    got = sorted((p.side, p.price, p.quantity) for p in h.sent)
    # Take 400 at NO 0.98 (>= the 0.975 floor); the rest sits one tick under the foreign
    # NO ask (1 - 0.005 = 0.995): 0.99.
    assert got == [(Side.NO, 0.98, 400), (Side.NO, 0.99, 600)]


async def test_rest_never_below_floor_when_ask_is_lower(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.YES, 100, 0.40, None))
    h.fv("100", 0.50)
    books.set("100", bids=[(0.44, 100)], asks=[(0.46, 100)])  # someone offers below us
    await h.rec.step()
    assert [(p.price, p.quantity) for p in h.sent] == [(0.475, 100)]


async def test_does_not_undercut_own_previous_offer(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books, order_ttl_s=20.0)
    hold(h, ("100", Side.YES, 100, 0.40, None))
    h.fv("100", 0.50)
    books.set("100", bids=[(0.44, 100)], asks=[(0.53, 100)])
    await h.rec.step()
    assert h.sent[-1].price == 0.525
    # Our offer is now the best ask in the (stale) book; after expiry it is re-placed at
    # the same price, not one more tick lower.
    books.set("100", bids=[(0.44, 100)], asks=[(0.525, 100), (0.53, 100)])
    await h.run_for(25)
    h.resnap()  # the expired offer's position is re-confirmed
    await h.run_for(10)
    assert len(h.sent) >= 2 and all(p.price == 0.525 for p in h.sent)


async def test_fair_below_cost_never_sells(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.YES, 100, 0.40, None))
    h.fv("100", 0.39)
    books.set("100", bids=[(0.45, 100)], asks=[])  # even a bid above cost and fair
    await h.rec.step()
    assert h.sent == []
    assert {s.exchange_id: s.reason for s in h.rec.last_skips} == {"100": "fair_below_cost"}


async def test_fair_drop_below_cost_cancels_offer(tmp_path: Path) -> None:
    h = make(tmp_path)
    hold(h, ("100", Side.YES, 100, 0.40, None))
    h.fv("100", 0.50)
    await h.rec.step()
    assert len(h.live()) == 1
    h.fv("100", 0.395)
    await h.run_for(15)
    assert h.cancels and h.rec.orders[0].cancel_reason == "fair_below_cost"


async def test_sig_valuation_does_not_block(tmp_path: Path) -> None:
    """SIG marks 1077 NO at 0.99 (slow VWAP): the take-profit sale at 0.975 still goes."""
    h = make(tmp_path)
    hold(h, ("1077", Side.NO, 1_000, 0.924, 0.99))
    fv_side(h, "1077", Side.NO, 0.991)
    await h.rec.step()
    assert [p.price for p in h.sent] == [0.975]


async def test_bid_at_or_above_fair_sells_even_with_high_mark(tmp_path: Path) -> None:
    """979-like: cost 0.025, fair 0.125, SIG mark 0.413; a 0.40 NO bid is >= fair: sell
    100% into it (the valuation floor must not block it)."""
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("979", Side.NO, 2_000, 0.025, 0.413))
    fv_side(h, "979", Side.NO, 0.125)
    books.set("979", bids=[(0.10, 100)], asks=[(0.60, 5_000)])  # NO bid 0.40 x 5,000
    await h.rec.step()
    assert [(p.side, p.price, p.quantity) for p in h.sent] == [(Side.NO, 0.40, 2_000)]


def _plan(h: Harness) -> list[Any]:
    return h.rec.plan(h.env.clock.now())


async def test_priority_lowest_return_per_dollar_first(tmp_path: Path) -> None:
    h = make(tmp_path)
    hold(h, *[(ex, side, qty, cost, None) for ex, side, qty, cost, _ in BOOK])
    for ex, side, _, _, fair in BOOK:
        fv_side(h, ex, side, fair)
    legs = _plan(h)
    order = [g.exchange_id for g in legs]
    rpd = [round(g.return_per_dollar, 4) for g in legs]
    assert rpd == sorted(rpd)
    # (fair - floor) / floor: 998 1.15%, 1073 1.27%, 980 1.32%, 849 1.37%, 891 1.44%,
    # 1077 1.64%, 1076 2.16%.
    assert order == ["998", "1073", "980", "849", "891", "1077", "1076"]
    assert {g.exchange_id: g.price for g in legs} == {
        "1076": 0.97, "1077": 0.975, "849": 0.875, "980": 0.985, "891": 0.905,
        "998": 0.96, "1073": 0.945}


async def test_priority_sig_mark_above_fair_first(tmp_path: Path) -> None:
    h = make(tmp_path)
    hold(h, ("998", Side.YES, 100, 0.925, None),
         ("979", Side.NO, 100, 0.025, 0.413),
         ("1058", Side.YES, 100, 0.11, 0.35),
         ("1066", Side.NO, 100, 0.205, 0.20))  # mark below fair: normal priority
    fv_side(h, "998", Side.YES, 0.971)
    fv_side(h, "979", Side.NO, 0.125)
    fv_side(h, "1058", Side.YES, 0.20)
    fv_side(h, "1066", Side.NO, 0.295)
    legs = _plan(h)
    order = [g.exchange_id for g in legs]
    assert set(order[:2]) == {"979", "1058"}
    assert order[2:] == ["998", "1066"]  # then by return per dollar
    assert {g.exchange_id: g.price for g in legs} == {
        "979": 0.10, "1058": 0.18, "1066": 0.275, "998": 0.96}


async def test_premium_mode_still_available(tmp_path: Path) -> None:
    h = make(tmp_path, mode="premium", premium=0.04)
    hold(h, ("100", Side.YES, 100, 0.40, None))
    h.fv("100", 0.50)
    await h.rec.step()
    assert [p.price for p in h.sent] == [0.54]


# --------------------------------------------------------------------------------------
# Risk manager: the double guard
# --------------------------------------------------------------------------------------


def test_defaults_break_even_never_below_cost(tmp_path: Path) -> None:
    """Nate 10-02 ~01:30 ET: sell at or above cost (break-even allowed), never below."""
    cfg = RecyclerConfig()
    assert cfg.take_frac == 0.0 and cfg.min_profit == pytest.approx(0.0)
    rc = DEFAULT_STRATEGIES["recycler"]
    assert rc.close_below_fair_take_frac == 0.0
    assert rc.close_below_fair_min_profit == pytest.approx(0.0)
    # cost 0.40, fair 0.50: the floor is cost.
    assert take_profit_floor(0.50, 0.40, cfg.take_frac, cfg.min_profit,
                             cfg.at_fair_min_profit) == pytest.approx(0.40)
    env = make_env(tmp_path, live_strategies=LIVE)  # production recycler config
    env.book.load_positions([Position(exchange_id="100", market_id="m100", quantity=100,
                                      avg_cost=0.40, cost_basis=40.0)],
                            as_of=env.clock.now())
    env.fv.set("100", 0.50)

    def decide(price: float) -> Any:
        return env.manager.decide(intent("100", side=Side.YES, action=Action.SELL, qty=100,
                                         price=price, risk_reducing=True,
                                         strategy="recycler"), reserve=False)

    assert decide(0.40).approved
    d = decide(0.395)
    assert not d.approved and RejectReason.WRONG_SIDE_OF_FV in d.reasons


def test_risk_manager_take_profit_exception(tmp_path: Path) -> None:
    env = make_env(tmp_path, live_strategies=LIVE, strategies=tp_strategies())
    env.book.load_positions([Position(exchange_id="100", market_id="m100", quantity=100,
                                      avg_cost=0.40, cost_basis=40.0)],
                            as_of=env.clock.now())
    env.fv.set("100", 0.50)

    def decide(price: float, strategy: str = "recycler", qty: int = 100,
               side: Side = Side.YES) -> Any:
        return env.manager.decide(intent("100", side=side, action=Action.SELL, qty=qty,
                                         price=price, risk_reducing=True,
                                         strategy=strategy), reserve=False)

    assert decide(0.475).approved  # >= cost + 75% of the expected profit
    d = decide(0.47)
    assert not d.approved and RejectReason.WRONG_SIDE_OF_FV in d.reasons
    # Other strategies keep "never sell below fair".
    d = decide(0.48, strategy="sniper")
    assert not d.approved and RejectReason.WRONG_SIDE_OF_FV in d.reasons
    # Fair below cost: no below-fair closing sale at all, and never below cost.
    env.fv.set("100", 0.38)
    assert not decide(0.375).approved
    assert decide(0.38).approved  # at fair: the ordinary rule (closing at fair is allowed)
    env.fv.set("100", 0.50)
    d = decide(0.39)
    assert not d.approved and RejectReason.WRONG_SIDE_OF_FV in d.reasons


# --------------------------------------------------------------------------------------
# End to end against the mock SIG server (app wiring: book cache -> take leg)
# --------------------------------------------------------------------------------------


async def test_e2e_mock_take_profit_sells_into_bid(tmp_path: Path) -> None:
    import asyncio
    from collections.abc import Callable

    import httpx

    from sigcup.app import App, AppOptions, mock_settings
    from sigcup.core.models import ExecMode
    from sigcup.mock.engine import ParsedOrder
    from sigcup.mock.scenario import build_scenario, mock_state_for
    from sigcup.mock.server import ME, create_app

    sc = build_scenario(open_in_s=-60.0, plan=((0.50, 0.50), (0.30, 0.30)))
    state = mock_state_for(sc)
    for leg in sc.legs:
        state.engine.requote(leg.exchange_id, leg.ext_fv, spread=0.08, levels=1, depth=1000)
    a = sc.legs[0]
    # 200 YES @ 0.40 on leg a (as in test_recycler.test_e2e_mock_recycler).
    state.engine.place(ME, ParsedOrder(a.exchange_id, "yes", "buy", 200, 0.40, None),
                       enforce_open=False)
    state.engine.place("counterparty-0001", ParsedOrder(
        a.exchange_id, "yes", "sell", 1_200, None, None), enforce_open=False)
    assert state.engine.net_quantity(ME, a.exchange_id) == pytest.approx(200)
    # The MM now bids 0.48 (fair 0.50 +- 0.02): above the 0.475 take-profit floor.
    state.engine.requote(a.exchange_id, a.ext_fv, spread=0.04, levels=1, depth=1000)
    settings = mock_settings("http://mock/api/v1",
                             state_file=str(tmp_path / "kill_switch.json"))
    rcfg = RecyclerConfig(min_write_spacing_s=0.05, tick_s=0.05, full_check_s=0.2,
                          writes_per_min=600)
    assert rcfg.mode == "take_profit"
    opts = AppOptions(
        target="mock", mode=ExecMode.LIVE, live_strategies=frozenset({"recycler"}),
        bots=frozenset({"recycler"}), storage="memory",
        transport=httpx.ASGITransport(app=create_app(state)), control_api=False,
        telegram=False, heartbeat=False, reads_per_min=6_000, seed_reads_per_min=6_000,
        install_signal_handlers=False, mapping=sc.mapping, open_at=sc.open_at,
        sniper_report_path=None, rest_fill_poll_s=0.3, loss_tick_s=1.0,
        recycler_config=rcfg,
    )
    app = App(settings=settings, options=opts)
    sc.start_quotes(app.bus, every_s=0.3)  # external quotes -> fair values

    async def wait_for(cond: Callable[[], bool], limit_s: float = 20.0) -> None:
        end = asyncio.get_running_loop().time() + limit_s
        while not cond():
            assert asyncio.get_running_loop().time() < end, "timed out"
            await asyncio.sleep(0.05)

    try:
        bal0 = state.engine.ensure_account(ME).balance
        await app.start()
        rec = app.recycler
        assert rec is not None
        try:
            await wait_for(lambda: rec.recycled_qty >= 200 - 1e-9)
        except AssertionError:
            raise AssertionError((rec.summary(), rec.last_skips,
                                  [(o.leg, o.record) for o in rec.orders])) from None
        assert state.engine.net_quantity(ME, a.exchange_id) == pytest.approx(0)
        # Real cash: 200 x 0.48 banked at once. (rec.recycled_profit is not checked: the
        # mock's REST fills carry YES-normalized NO prices while live SIG reports them
        # side-relative, which sig_parse converts, so the mock's alert price is off.)
        assert state.engine.ensure_account(ME).balance - bal0 == pytest.approx(200 * 0.48)
        assert [(o.leg.kind, o.intent.price, o.intent.quantity) for o in rec.orders] == [
            ("take", 0.48, 200)]
    finally:
        await sc.stop_quotes()
        await app.shutdown()
