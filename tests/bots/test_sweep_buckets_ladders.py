"""Sweep buckets, 2026-10-02 additions (Nate's overnight test authorization): the near
ladder (levels, test budget, markout stops, pacing), the forecast ladder (construction,
deepest-first funding, re-plan throttle) and "switches off = the old bot"."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from sigcup.bots.sweep_buckets import BucketConfig as LiveBucketConfig
from sigcup.bots.sweep_buckets import (
    BucketPlanner,
    ForecastBook,
    SideInput,
    SweepBuckets,
    SweepModel,
    near_ladder_levels,
    parse_forecast,
    reference_side,
    sig_mid,
)
from sigcup.core.models import Fill, FillEvent, OrderIntent, Side, is_on_tick
from tests.bots.test_sweep_buckets import OLD, T0, Env, _fc, _maps, _RaceRoom, book


class BucketConfig(LiveBucketConfig):
    """The bot's config with the caps Nate removed on 10-02 ~10:45 ET pinned at their
    previous values (the ROLLBACK values in bots/sweep_buckets.py), so the strict
    behaviour stays covered. ``LiveBucketConfig`` is the config with today's defaults."""

    cash_fraction_per_bucket: float = 0.5
    hot_cash_fraction: float = 0.8
    forecast_cash_fraction: float = 0.8
    min_cash: float = 250.0
    max_spend_per_hour_frac: float = 0.75
    near_max_filled_cost_per_hour: float = 25_000.0
    near_max_open_position_cost: float = 50_000.0
    near_max_resting_cost: float = 1_000_000.0


CFG = BucketConfig()
NEAR_ONLY: dict[str, Any] = {"size_model": "shares", "min_write_spacing_s": 0.1,
                             "reprice_min_age_s": 0.0, "forecast_ladder_enabled": False}


# --------------------------------------------------------------------------------------
# Near ladder: level construction (pure)
# --------------------------------------------------------------------------------------


def test_reference_is_worse_of_fair_and_mid() -> None:
    # Buy-sweep catch (we buy NO): the HIGHER of fair and mid in YES terms is worse.
    assert reference_side(Side.NO, 0.05, 0.09) == pytest.approx(0.91)
    assert reference_side(Side.NO, 0.05, 0.02) == pytest.approx(0.95)
    # Sell-sweep catch (we buy YES): the LOWER of the two is worse.
    assert reference_side(Side.YES, 0.95, 0.91) == pytest.approx(0.91)
    assert reference_side(Side.YES, 0.95, 0.98) == pytest.approx(0.95)
    assert reference_side(Side.YES, 0.95, None) == pytest.approx(0.95)


def test_near_levels_gift_floor_sizes_and_ticks() -> None:
    # Fair 0.05, no mid: NO levels at YES 0.11 / 0.13 fail the gift floor
    # ((p - fair) / (1 - p) = 0.067, 0.092 < 0.10); 0.15, 0.175, 0.20, 0.23 pass.
    lv = near_ladder_levels(CFG, Side.NO, 0.05, None)
    assert [x.idx for x in lv] == [2, 3, 4, 5]
    assert [x.price for x in lv] == pytest.approx([0.85, 0.825, 0.80, 0.77])
    assert [round(x.cost, -2) for x in lv] == [1000, 1500, 2000, 3000]
    assert all(x.cost <= c + 1e-6 for x, c in zip(lv, (1000, 1500, 2000, 3000), strict=True))
    for x in lv:
        yes_p = 1 - x.price
        assert x.gift_per_cash == pytest.approx((yes_p - 0.05) / (1 - yes_p))
        assert x.gift_per_cash >= 0.10 and is_on_tick(x.price)
    # SIG's mid (0.09) is worse than our fair (0.05): distance is measured from it, and
    # every level is then >= 10 pts through OUR fair, so all six pass the gift floor.
    lv = near_ladder_levels(CFG, Side.NO, 0.05, 0.09)
    assert [x.price for x in lv] == pytest.approx([0.85, 0.83, 0.81, 0.785, 0.76, 0.73])
    assert all(x.ref_side == pytest.approx(0.91) for x in lv)
    assert lv[0].through_fair == pytest.approx(0.10)
    # A mid BETTER than fair never moves the ladder closer.
    assert [x.price for x in near_ladder_levels(CFG, Side.NO, 0.05, 0.01)] == pytest.approx(
        [0.85, 0.825, 0.80, 0.77])


def test_near_levels_sell_sweep_side_price_range_and_rounding() -> None:
    # Fair 0.10, YES bids (sell-sweep catch): 0.04 and 0.02; the 10-pt level would be
    # at 0.00 (outside the price range) and is skipped.
    lv = near_ladder_levels(CFG, Side.YES, 0.10, None)
    assert [(x.idx, x.price) for x in lv] == [(0, 0.04), (1, 0.02)]
    assert lv[0].gift_per_cash == pytest.approx((0.10 - 0.04) / 0.04)
    assert lv[0].qty == 12_500 and lv[1].qty == 37_500
    # Off-tick reference: every price is rounded DOWN to the 0.005 tick (never closer).
    lv = near_ladder_levels(CFG, Side.YES, 0.953, None)
    assert lv and all(is_on_tick(x.price) for x in lv)
    for x in lv:
        assert 0.953 - x.price >= x.through_ref - 1e-9
    assert lv[0].price == pytest.approx(0.85)  # 0.953 - 0.10 = 0.853 -> 0.85


def test_near_levels_extreme_fair_filter_and_own_fair_floor() -> None:
    for fair in (0.11, 0.3, 0.5, 0.89):
        assert near_ladder_levels(CFG, Side.NO, fair, None) == []
        assert near_ladder_levels(CFG, Side.YES, fair, None) == []
    assert near_ladder_levels(CFG, Side.NO, 0.10, None)
    assert near_ladder_levels(CFG, Side.YES, 0.90, None)
    # A level closer than 5 pts to our own fair is skipped whatever the gift floor says.
    cfg = BucketConfig(near_levels=(0.03, 0.06), near_level_costs=(500.0, 750.0),
                       near_min_gift_per_cash=0.0)
    lv = near_ladder_levels(cfg, Side.NO, 0.05, None)
    assert [x.idx for x in lv] == [1] and lv[0].through_fair >= 0.05
    with pytest.raises(ValueError):
        BucketConfig(near_levels=(0.06,), near_level_costs=(500.0, 750.0))


def test_sig_mid_excludes_our_own_orders_and_wide_books() -> None:
    b = book("1", [(0.04, 100), (0.03, 500)], [(0.06, 200), (0.20, 900)])
    assert sig_mid(b) == pytest.approx(0.05)
    # Our own NO bid at 0.94 is the YES ask at 0.06: without it the ask is 0.20.
    assert sig_mid(b, own_no={0.94: 200.0}) == pytest.approx(0.12)
    assert sig_mid(b, own_yes={0.04: 100.0}) == pytest.approx(0.045)
    assert sig_mid(book("1", [(0.04, 100)], [])) is None  # one-sided
    assert sig_mid(book("1", [(0.04, 100)], [(0.40, 100)])) is None  # too wide
    assert sig_mid(None) is None


# --------------------------------------------------------------------------------------
# Near ladder: the bot
# --------------------------------------------------------------------------------------


def _near_env(**kw: Any) -> Env:
    env = Env(BucketConfig(**{**NEAR_ONLY, **kw}))
    env.add("1077", fair=0.05)  # book 0.045 / 0.06 -> mid 0.0525
    return env


def _fill(env: Env, i: OrderIntent, qty: float | None = None) -> None:
    oid = next(r.order_id for r in env.gw.records.values() if r.intent_id == i.intent_id)
    env.bus.publish_nowait(FillEvent(fill=Fill(
        order_id=oid, exchange_id=i.exchange_id, market_id=i.market_id, side=i.side,
        price=round(1 - i.price, 3) if i.side is Side.NO else i.price,
        quantity=qty if qty is not None else i.quantity, executed_at=env.clock.now())))


async def test_near_ladder_places_one_batch_through_the_risk_gateway() -> None:
    env = _near_env()
    env.maps.add("500")  # mid-priced market: never laddered
    env.fv.set("500", 0.50)
    env.books.books["500"] = book("500", [(0.49, 100)], [(0.51, 100)])
    env.maps.add("999", verified=False)  # longshot but not verified
    env.fv.set("999", 0.05)
    env.books.books["999"] = book("999", [(0.045, 100)], [(0.06, 100)])
    env.maps.add("600")  # longshot but low-confidence fair value
    env.fv.set("600", 0.05, conf=0.5)
    env.books.books["600"] = book("600", [(0.045, 100)], [(0.06, 100)])
    env.maps.add("700")  # longshot but no book seen yet
    env.fv.set("700", 0.05)
    await env.run_for(3)
    assert len(env.gw.batches) == 1, env.bot.summary()["near_ladder"]
    ints = env.gw.intents
    # Reference = worse of fair 0.05 and mid 0.0525 -> NO 0.9475; the 6- and 8-pt levels
    # fail the gift floor.
    assert [i.price for i in ints] == pytest.approx([0.845, 0.82, 0.795, 0.765])
    for i in ints:
        assert i.exchange_id == "1077" and i.side is Side.NO and i.strategy == "bucket"
        assert i.min_edge == pytest.approx(0.05) and "near-ladder" in i.reason
        assert 0.95 - i.price >= 0.05 and i.expiration is not None
        assert i.expiration - env.clock.now() > timedelta(hours=3, minutes=59)
    assert [round(i.max_cost, -2) for i in ints] == [1000, 1500, 2000, 3000]
    s = env.bot.summary()["near_ladder"]
    assert s["state"] == "on" and s["live_orders"] == 4 and s["exchanges"] == 1
    assert s["resting_cost"] <= 7_500 and "near ladder on" in env.bot.status()
    assert env.gw.cancel_all_calls == 0


async def test_near_ladder_reprice_needs_ref_move_and_age() -> None:
    env = _near_env()
    await env.run_for(3)
    n = len(env.gw.intents)
    # Mid moves 3 pts against us right away: nothing is re-priced before 120 s.
    env.books.books["1077"] = book("1077", [(0.075, 1000)], [(0.09, 1000)])
    await env.run_for(60)
    assert env.gw.cancels == []
    # Only the two levels that did not qualify before (gift floor) are added: at the
    # new reference they are >= 9.5 pts through our fair.
    added = env.gw.intents[n:]
    assert [i.price for i in added] == pytest.approx([0.855, 0.835])
    await env.run_for(90)
    assert len(env.gw.cancels) == 4, env.bot.summary()["near_ladder"]
    assert min(i.price for i in env.gw.intents[n:]) < 0.765  # further from the new mid
    live = sorted(o.price for o in env.bot.live_orders() if not o.cancel_requested)
    assert live == pytest.approx([0.735, 0.765, 0.79, 0.815, 0.835, 0.855])
    # A 1-pt reference move never re-prices, however old the orders are.
    env2 = _near_env()
    await env2.run_for(3)
    env2.books.books["1077"] = book("1077", [(0.055, 1000)], [(0.07, 1000)])
    await env2.run_for(200)
    assert env2.gw.cancels == []


async def test_near_ladder_cancels_at_once_when_edge_through_our_fair_is_gone() -> None:
    env = _near_env()
    await env.run_for(3)
    env.fv.set("1077", 0.13)  # NO fair 0.87: the 0.845 level is 2.5 pts through fair
    await env.run_for(3)
    cancelled = {o.price for o in env.bot.orders if o.cancel_requested}
    assert 0.845 in cancelled
    assert all(o.cancel_reason in ("near_edge_gone", "near_dropped")
               for o in env.bot.orders if o.cancel_requested)


async def test_near_budget_per_hour_stops_cancels_alerts_and_resumes() -> None:
    env = _near_env(near_max_filled_cost_per_hour=2_500.0)
    await env.run_for(3)
    ints = env.gw.intents
    deepest = ints[-1]  # ~3,000 of cost: over the 2,500 hourly test budget
    _fill(env, deepest)
    await env.run_for(5)
    s = env.bot.summary()["near_ladder"]
    assert s["state"].startswith("OFF: test budget") and s["fills"] == 1
    assert s["filled_cost"] == pytest.approx(round(deepest.max_cost, 0))
    assert s["gift_at_fill"] == pytest.approx(
        round(deepest.quantity * (0.95 - deepest.price), 0))
    assert any(a.title == "Near ladder TEST BUDGET reached" for a in env.bot.alerts)
    assert any(a.title.startswith("Near-ladder filled") for a in env.bot.alerts)
    assert len(env.gw.cancels) == 3  # the three other levels
    assert len(env.gw.intents) == len(ints)  # nothing new while over budget
    assert not env.bot.stopped  # the deep buckets are not affected
    assert len(env.bot.markouts.fills) == 0  # near fills stay out of the deep guard
    # An hour later the rolling window is empty again: the ladder comes back.
    env.clock.advance(3_600)
    await env.run_for(5)
    assert any(a.title == "Near ladder back under its test budget" for a in env.bot.alerts)
    assert len(env.gw.intents) > len(ints)
    assert env.bot.summary()["near_ladder"]["state"] == "on"


async def test_near_open_position_budget_uses_held_position() -> None:
    held = {"1077": -10_000.0}  # signed: NO shares
    env = _near_env(near_max_open_position_cost=2_500.0)
    env.bot._position_qty = lambda ex: held.get(ex, 0.0)
    await env.run_for(3)
    ints = env.gw.intents
    _fill(env, ints[-1])
    await env.run_for(5)
    assert env.bot.near_paused and "still held" in env.bot.near_pause_reason
    assert env.bot.near_open_cost() == pytest.approx(ints[-1].max_cost)
    # The recycler sold the position: the held cost falls and the ladder resumes.
    held["1077"] = 0.0
    await env.run_for(40)
    assert not env.bot.near_paused and len(env.gw.intents) > len(ints)
    # Without a position feed every near fill counts as held (stricter).
    env.bot._position_qty = None
    assert env.bot.near_open_cost() == pytest.approx(ints[-1].max_cost)


async def test_near_resting_cap_exchange_cap_and_race_room() -> None:
    env = _near_env(near_max_resting_cost=2_600.0)
    await env.run_for(3)
    assert sum(i.max_cost for i in env.gw.intents) <= 2_600.0 + 1e-6
    env2 = _near_env(near_max_exchanges=1)
    env2.add("1075", fair=0.04)
    await env2.run_for(3)
    assert len({i.exchange_id for i in env2.gw.intents}) == 1
    env3 = _near_env()
    env3.bot._race_rooms = lambda: _RaceRoom(0.0)  # race at its cap: nothing is sent
    await env3.run_for(3)
    assert env3.gw.intents == [] and env3.bot.race_capped > 0


async def test_near_exchange_choice_prefers_model_gift_then_thin_book() -> None:
    env = _near_env(near_max_exchanges=1)
    env.add("1075", fair=0.04)
    # 1077 has a thick competitor level near fair, 1075 none: thin book wins.
    env.books.books["1077"] = book("1077", [(0.045, 1000)], [(0.06, 1000), (0.15, 90_000)])
    await env.run_for(1)
    assert env.bot.near_exchanges == ["1075"]
    # The sweep model saw gift on 1077 NO: the model beats the thin-book fallback.
    env2 = _near_env(near_max_exchanges=1)
    env2.add("1075", fair=0.04)
    env2.books.books["1077"] = book("1077", [(0.045, 1000)], [(0.06, 1000), (0.15, 90_000)])
    env2.seed("1077", n=2)
    await env2.run_for(1)
    assert env2.bot.near_exchanges == ["1077"]


async def test_near_markout_stop_per_exchange() -> None:
    env = _near_env()
    env.add("1075", fair=0.04)
    await env.run_for(3)
    on_1077 = [i for i in env.gw.intents if i.exchange_id == "1077"]
    assert on_1077 and any(i.exchange_id == "1075" for i in env.gw.intents)
    for i in on_1077[:3]:
        _fill(env, i)
    await env.run_for(2)
    assert env.bot.summary()["near_ladder"]["fills"] == 3
    assert env.bot.near_stopped_ex == {}  # nothing measured yet
    # Five minutes later our fair has moved 2 pts AGAINST the NO we bought.
    env.fv.set("1077", 0.07)
    await env.run_for(305, tick=5.0)
    s = env.bot.summary()["near_ladder"]
    assert "1077" in s["stopped_exchanges"], s
    assert s["mean_markout_5m"] == pytest.approx(-0.02) and s["measured_5m"] == 3
    assert any(a.title == "Near ladder stopped on exchange 1077" for a in env.bot.alerts)
    await env.run_for(60)
    live = [o for o in env.bot.live_orders() if not o.cancel_requested]
    assert live and all(o.intent.exchange_id == "1075" for o in live)
    assert "1077" not in env.bot.near_exchanges and not env.bot.stopped
    # 30-minute markout is reported too once it is due.
    await env.run_for(1_500, tick=30.0)
    assert env.bot.summary()["near_ladder"]["measured_30m"] == 3


async def test_near_markout_positive_or_too_few_fills_does_not_stop() -> None:
    env = _near_env()
    await env.run_for(3)
    for i in env.gw.intents[:2]:  # only two fills
        _fill(env, i)
    await env.run_for(2)
    env.fv.set("1077", 0.07)
    await env.run_for(305, tick=5.0)
    assert env.bot.near_stopped_ex == {}
    env2 = _near_env()
    await env2.run_for(3)
    for i in env2.gw.intents[:3]:
        _fill(env2, i)
    await env2.run_for(2)
    env2.fv.set("1077", 0.04)  # moved our way
    await env2.run_for(305, tick=5.0)
    assert env2.bot.near_stopped_ex == {} and not env2.bot.near_halted


async def test_kill_and_stale_fv_cancel_near_orders() -> None:
    env = _near_env()
    await env.run_for(3)
    assert env.bot.live_orders()
    for _ in range(12):
        env.fv.vals["1077"] = (0.05, 1.0, 120.0)  # stale fair value
        await env.bot.step()
        env.clock.advance(0.5)
    assert all(o.cancel_requested for o in env.bot.orders)
    assert all(o.cancel_reason == "fv_stale" for o in env.bot.orders)


# --------------------------------------------------------------------------------------
# Switches off = exactly the old bot
# --------------------------------------------------------------------------------------


async def test_flags_off_is_the_old_bot_and_near_does_not_disturb_deep() -> None:
    def deep(env: Env) -> list[tuple[str, Side, float, int]]:
        return [(i.exchange_id, i.side, i.price, i.quantity) for i in env.gw.intents
                if i.min_edge == pytest.approx(0.20)]

    off = Env()  # test default: both switches off
    off.add()  # 1077 at fair 0.01: a longshot the near ladder would use
    off.seed()
    await off.run_for(4)
    assert off.gw.intents and all(i.min_edge == pytest.approx(0.20) for i in off.gw.intents)
    s = off.bot.summary()
    assert s["near_ladder"] == {"enabled": False} and s["forecast_ladders"] == []
    assert off.bot.near_targets == {} and off.bot.fc_plans == {}
    assert "near ladder" not in off.bot.status()

    on = Env(BucketConfig(**NEAR_ONLY))
    on.add()
    on.seed()
    await on.run_for(4)
    assert deep(on) == deep(off)  # same deep buckets, same prices and sizes
    near = [i for i in on.gw.intents if i.min_edge == pytest.approx(0.05)]
    assert near and all("near-ladder" in i.reason for i in near)
    # Deep and near orders are counted apart.
    assert on.bot.open_notional(near=False) == pytest.approx(off.bot.open_notional())
    assert on.bot.open_notional(near=True) == pytest.approx(sum(i.max_cost for i in near))


def test_default_switches_and_lead() -> None:
    c = BucketConfig()
    assert c.near_ladder_enabled and c.forecast_ladder_enabled
    assert c.forecast_lead_s == 120.0 and c.min_through == 0.20
    assert c.near_levels == (0.06, 0.08, 0.10, 0.125, 0.15, 0.18)
    assert c.near_level_costs == (500.0, 750.0, 1_000.0, 1_500.0, 2_000.0, 3_000.0)
    assert c.near_max_filled_cost_per_hour == 25_000.0  # pinned (Nate 10-02 ~10:20 ET)
    assert c.near_max_open_position_cost == 50_000.0 and c.near_max_exchanges == 150
    # Nate 10-02 ~10:45 ET: all caps removed in the live defaults.
    live = LiveBucketConfig()
    assert live.near_max_filled_cost_per_hour == 10_000_000.0
    assert live.near_max_open_position_cost == 10_000_000.0
    assert live.near_max_resting_cost == 10_000_000.0
    assert live.cash_fraction_per_bucket == live.hot_cash_fraction == 1.0
    assert live.forecast_cash_fraction == 1.0 and live.max_spend_per_hour_frac == 1.0
    assert live.manual_min_through == 0.10
    assert ForecastBook().lead_s == 120.0


# --------------------------------------------------------------------------------------
# Forecast ladder
# --------------------------------------------------------------------------------------

# YES asks = competitor NO bids at 0.98 / 0.90 / 0.85 / 0.80 / 0.50 (fair NO 0.99).
LADDER_BOOK = [(0.02, 1000.0), (0.10, 500.0), (0.15, 700.0), (0.20, 2000.0), (0.50, 300.0)]


def _fl_planner(cfg: BucketConfig | None = None, thr: float | None = None,
                confidence: float = 0.9) -> BucketPlanner:
    # These tests exercise the 5-pt ladder geometry; the live default is 0.10.
    cfg = cfg or BucketConfig(size_model="shares", forecast_ladder_min_through=0.05)
    fb = ForecastBook(cfg.forecast_lead_s)
    fb.add(parse_forecast(_fc(confidence=confidence), now=T0, mappings=_maps()))
    return BucketPlanner(cfg, SweepModel(cfg.model), fb, lambda: thr)


def _fl_si(fair: float = 0.01, conf: float = 1.0) -> SideInput:
    b = book("1077", [(0.005, 1000)], LADDER_BOOK)
    return SideInput("1077", "m1077", "RI", Side.NO, fair, conf, b, {}, None)


def test_forecast_ladder_levels_one_tick_in_front_out_to_the_reach() -> None:
    pl = _fl_planner()
    now = T0 + timedelta(minutes=2)
    mid = sig_mid(_fl_si().book)
    assert mid == pytest.approx(0.0125)
    lad = pl.forecast_ladder(_fl_si(), cash=200_000, now=now, mid=mid)
    # Forecast: sweeper buys YES up to 0.30 -> NO 0.70; edge level one tick in front.
    # Competitor levels: 0.98 is < 5 pts from the reference, 0.90 fails the gift floor
    # (0.085 / 0.905), 0.50 is beyond the reach. Deepest first.
    assert [c.price for c in lad] == pytest.approx([0.705, 0.805, 0.855])
    assert [c.front_of for c in lad] == [None, pytest.approx(0.80), pytest.approx(0.85)]
    assert all(c.ladder == "forecast" and c.forecast_ids and not c.high_conf for c in lad)
    # Front-run levels mirror the competitor's size; the edge takes what 1.5 x 90,000
    # leaves after the 4,200 competitor shares ahead of it.
    assert [c.qty for c in lad] == [135_000 - 4_200, 2_000, 700]
    assert sum(c.qty for c in lad) <= 1.5 * 90_000
    assert sum(c.cost for c in lad) <= 0.8 * 200_000 + 1e-6
    assert all(c.ref_side == pytest.approx(0.9875) for c in lad)


def test_forecast_ladder_funds_deepest_first_under_one_cash_cap() -> None:
    pl = _fl_planner()
    now = T0 + timedelta(minutes=2)
    lad = pl.forecast_ladder(_fl_si(), cash=50_000, now=now, mid=0.0125)
    # 80% of 50,000 does not even cover the edge level: it gets all of it.
    assert [c.price for c in lad] == pytest.approx([0.705])
    assert lad[0].qty == int(0.8 * 50_000 / 0.705)
    lad = pl.forecast_ladder(_fl_si(), cash=118_000, now=now, mid=0.0125)
    # 94,400 of cap: edge 92,214, then 2,186 left -> 0.805 gets 2,000 sh (1,610), and
    # 576 is left for the 0.855 level: 673 sh instead of 700.
    assert [c.price for c in lad] == pytest.approx([0.705, 0.805, 0.855])
    assert [c.qty for c in lad] == [130_800, 2_000, 673]
    # FV confidence 0.75 halves the cap (not high-confidence).
    lad = pl.forecast_ladder(_fl_si(conf=0.75), cash=50_000, now=now, mid=0.0125)
    assert sum(c.cost for c in lad) <= 0.4 * 50_000 + 1e-6


def test_forecast_ladder_high_confidence_cap_covers_the_whole_ladder() -> None:
    now = T0 + timedelta(minutes=2)
    lad = _fl_planner(thr=0.8).forecast_ladder(_fl_si(conf=0.75), cash=50_000, now=now,
                                               mid=0.0125)
    assert lad and all(c.high_conf for c in lad)
    assert 0.8 * 50_000 < sum(c.cost for c in lad) <= 50_000 + 1e-6  # 100% of cash, once
    lad = _fl_planner(thr=0.95).forecast_ladder(_fl_si(), cash=50_000, now=now, mid=0.0125)
    assert lad and not any(c.high_conf for c in lad)
    assert sum(c.cost for c in lad) <= 0.8 * 50_000 + 1e-6


def test_forecast_ladder_off_outside_window_or_without_max_price() -> None:
    now = T0 + timedelta(minutes=2)
    off = _fl_planner(BucketConfig(size_model="shares", forecast_ladder_enabled=False))
    assert off.forecast_ladder(_fl_si(), cash=200_000, now=now, mid=0.0125) == []
    pl = _fl_planner()
    assert pl.forecast_ladder(_fl_si(), cash=200_000, now=T0 - timedelta(minutes=5),
                              mid=0.0125) == []  # before the 120 s lead
    assert pl.forecast_ladder(_fl_si(), cash=200_000, now=T0 - timedelta(seconds=30),
                              mid=0.0125)  # inside the 120 s lead (was 60)
    cfg = BucketConfig(size_model="shares")
    fb = ForecastBook(cfg.forecast_lead_s)
    fb.add(parse_forecast(_fc(max_price=None), now=T0, mappings=_maps()))
    no_reach = BucketPlanner(cfg, SweepModel(cfg.model), fb)
    assert no_reach.forecast_ladder(_fl_si(), cash=200_000, now=now, mid=0.0125) == []
    # SIG's mid worse than our fair pushes the top of the ladder away.
    lad = pl.forecast_ladder(_fl_si(), cash=200_000, now=now, mid=0.12)
    assert [c.price for c in lad] == pytest.approx([0.705, 0.805])  # 0.855 < 5 pts from ref


def _fl_env(**kw: Any) -> Env:
    env = Env(BucketConfig(size_model="shares", min_write_spacing_s=0.1,
                           reprice_min_age_s=0.0, near_ladder_enabled=False,
                           **{"forecast_ladder_min_through": 0.05, **kw}),
              cash=200_000.0)
    env.maps.add("1077")
    env.fv.set("1077", 0.01)
    env.books.books["1077"] = book("1077", [(0.005, 1000)], LADDER_BOOK)
    return env


async def test_bot_places_forecast_ladder_replans_every_30s_and_reverts() -> None:
    env = _fl_env()
    assert env.bot.submit_forecast(_fc(confidence=0.9))["ok"]
    await env.run_for(3)  # T0 .. T0+3 s: inside the 120 s lead (window opens T0+60 s)
    ints = env.gw.intents
    assert sorted({i.price for i in ints}) == pytest.approx([0.705, 0.805, 0.855])
    assert all(i.side is Side.NO and i.min_edge == pytest.approx(0.05)
               and "forecast-ladder" in i.reason and i.max_cost <= 15_000 + 1e-6
               for i in ints)
    # Deepest level first in the batch, split at the 15k per-order cap.
    assert ints[0].price == pytest.approx(0.705)
    assert sum(i.quantity for i in ints) <= 1.5 * 90_000
    assert any(a.title == "Sweep forecast acted on" for a in env.bot.alerts)
    assert [x["exchange_id"] for x in env.bot.summary()["forecast_ladders"]] == ["1077"]
    planned_at = env.bot._fc_plan_meta[("1077", Side.NO)][0]
    # The book changes (a new competitor level at NO 0.75): no re-plan inside 30 s.
    env.books.books["1077"] = book("1077", [(0.005, 1000)], [*LADDER_BOOK, (0.25, 4000.0)])
    await env.run_for(20)
    assert env.bot._fc_plan_meta[("1077", Side.NO)][0] == planned_at
    assert 0.755 not in {i.price for i in env.gw.intents}
    await env.run_for(15)
    assert env.bot._fc_plan_meta[("1077", Side.NO)][0] > planned_at
    assert 0.755 in {round(i.price, 3) for i in env.gw.intents}
    # Window over: every ladder order is cancelled, nothing rests at < 20 pts.
    env.clock.advance(17 * 60)
    await env.run_for(30)
    assert all(o.cancel_requested for o in env.bot.orders if o.ladder == "forecast")
    assert env.bot.fc_plans == {} and env.bot.fc_targets == {}


async def test_bot_forecast_ladder_high_confidence_uses_all_cash_once() -> None:
    env = _fl_env()
    env.hc_threshold = 0.8
    env.bot._race_rooms = lambda: _RaceRoom(0.0)  # exemption: race room ignored
    assert env.bot.submit_forecast(_fc(confidence=0.9))["ok"]
    await env.run_for(3)
    ints = env.gw.intents
    assert ints and all("HIGH-CONF" in i.reason for i in ints)
    assert len(ints) == len({i.price for i in ints})  # one order per level, not split
    assert sum(i.max_cost for i in ints) <= 200_000 + 1e-6


async def test_forecast_ladder_switch_off_keeps_the_single_bucket() -> None:
    env = _fl_env(forecast_ladder_enabled=False)
    assert env.bot.submit_forecast(_fc(confidence=0.9))["ok"]
    await env.run_for(3)
    ints = env.gw.intents
    assert ints and {i.price for i in ints} == {0.705}
    assert all(i.min_edge == pytest.approx(0.20) for i in ints)
    assert env.bot.fc_plans == {} and OLD["forecast_ladder_enabled"] is False


def test_bot_type_is_exported() -> None:
    assert SweepBuckets.NEAR_PACED_CANCELS == {"near_reprice", "near_level_gone",
                                               "near_dropped"}


# --------------------------------------------------------------------------------------
# Backtester: one sweep walked across several of our orders
# --------------------------------------------------------------------------------------


def test_backtest_walk_matches_single_order_rule_and_shares_the_sweep() -> None:
    from sigcup.bots.sweep_buckets_backtest import fill_against, walk_fills
    from tests.bots.test_sweep_buckets import ev

    # Sweep (catch-side prices, nearest first): 1,000 @ 0.90, 2,000 @ 0.80, 3,000 @ 0.60.
    sweep = ev(levels=((0.90, 1000.0), (0.80, 2000.0), (0.60, 3000.0)), shares=6000.0)
    for model in ("shares", "dollars"):
        for price in (0.95, 0.85, 0.80, 0.70, 0.60, 0.50):
            one = walk_fills(sweep, [(price, 10_000.0, "a")], 1e9, model)  # type: ignore[arg-type]
            want = fill_against(sweep, price, 10_000.0, 1e9, model)  # type: ignore[arg-type]
            assert sum(q for _, q in one) == pytest.approx(want)
    # Two of our orders: the nearer one takes 1,500 of the 5,000 shares that reach it;
    # the deeper one then sees 5,000 - 1,500 - the 2,000 printed in between = 1,500.
    got = dict(walk_fills(sweep, [(0.85, 1_500.0, "near"), (0.70, 9_000.0, "deep")], 1e9,
                          "shares"))
    assert got == {"near": pytest.approx(1_500.0), "deep": pytest.approx(1_500.0)}
    # Cash runs out on the nearer order first.
    got = dict(walk_fills(sweep, [(0.85, 1_500.0, "near"), (0.70, 9_000.0, "deep")], 850.0,
                          "shares"))
    assert got["near"] == pytest.approx(1_000.0) and "deep" not in got


def test_cli_switches_turn_each_ladder_off() -> None:
    from sigcup.app import options_from_args, parse_args

    _, opts = options_from_args(parse_args(["--mock", "--bots", "bucket"]))
    assert opts.bucket_config is None  # defaults: both ladders on
    _, opts = options_from_args(parse_args(
        ["--mock", "--bots", "bucket", "--no-bucket-near-ladder"]))
    assert opts.bucket_config is not None
    assert not opts.bucket_config.near_ladder_enabled
    assert opts.bucket_config.forecast_ladder_enabled
    _, opts = options_from_args(parse_args(
        ["--mock", "--bots", "bucket", "--no-bucket-near-ladder",
         "--no-bucket-forecast-ladder"]))
    assert opts.bucket_config is not None
    assert not opts.bucket_config.near_ladder_enabled
    assert not opts.bucket_config.forecast_ladder_enabled


# --------------------------------------------------------------------------------------
# Every fill is counted exactly once, whatever delivered it (2026-10-02: the first near
# fill was found by reconciliation from SIG's REST fills; no FillEvent ever reached the
# bot, so the near test budget and the markout stops did not see it)
# --------------------------------------------------------------------------------------


def _oid(env: Env, i: OrderIntent) -> str:
    return next(str(r.order_id) for r in env.gw.records.values()
                if r.intent_id == i.intent_id)


def _book_feed(env: Env) -> dict[str, float]:
    """Stand-in for ``ExposureBook.order_applied_qty``: order id -> shares applied."""
    applied: dict[str, float] = {}
    env.bot._order_filled = lambda oid: applied.get(oid, 0.0)
    return applied


async def test_near_fill_seen_only_by_reconciliation_is_counted_once() -> None:
    env = _near_env(near_max_filled_cost_per_hour=2_500.0)
    applied = _book_feed(env)
    await env.run_for(3)
    ints = env.gw.intents
    deepest = ints[-1]  # ~3,000 of cost: over the 2,500 hourly test budget
    applied[_oid(env, deepest)] = float(deepest.quantity)  # reconciliation applied it
    await env.run_for(5)
    s = env.bot.summary()["near_ladder"]
    assert s["fills"] == 1 and s["filled_shares"] == deepest.quantity
    assert s["filled_cost"] == pytest.approx(round(deepest.max_cost, 0))
    assert s["filled_cost_last_hour"] == pytest.approx(round(deepest.max_cost, 0))
    assert s["open_position_cost"] == pytest.approx(round(deepest.max_cost, 0))
    assert s["by_exchange"]["1077"]["fills"] == 1
    assert s["state"].startswith("OFF: test budget")
    assert any(a.title == "Near ladder TEST BUDGET reached" for a in env.bot.alerts)
    assert len(env.gw.cancels) == 3 and len(env.gw.intents) == len(ints)
    assert len(env.bot.near_markouts.fills) == 1 and len(env.bot.markouts.fills) == 0
    assert env.bot.summary()["fills_without_event"] == 1
    # The filled order is no longer counted as resting.
    o = next(o for o in env.bot.orders if o.intent.intent_id == deepest.intent_id)
    assert o.closed and o.counted_qty == deepest.quantity
    # The realtime fill event for the same execution arrives late: nothing is added.
    _fill(env, deepest)
    await env.run_for(5)
    s = env.bot.summary()["near_ladder"]
    assert s["fills"] == 1 and s["filled_cost"] == pytest.approx(round(deepest.max_cost, 0))
    assert env.bot.near_spent_last_hour(env.clock.now()) == pytest.approx(deepest.max_cost)
    assert len(env.bot.near_markouts.fills) == 1


async def test_fill_event_then_book_is_counted_once_and_partials_add_up() -> None:
    env = _near_env()
    applied = _book_feed(env)
    await env.run_for(3)
    a, b = env.gw.intents[0], env.gw.intents[1]
    # Both paths at once: the realtime event and the book's applied quantity.
    _fill(env, a)
    applied[_oid(env, a)] = float(a.quantity)
    await env.run_for(2)
    assert env.bot.summary()["near_ladder"]["fills"] == 1
    assert env.bot.near_spent_last_hour(env.clock.now()) == pytest.approx(a.max_cost)
    # Partial by event (100), then the book knows 300 of that order: 200 more, once.
    _fill(env, b, qty=100)
    await env.run_for(1)
    applied[_oid(env, b)] = 300.0
    await env.run_for(2)
    await env.run_for(2)
    s = env.bot.summary()["near_ladder"]
    assert s["filled_shares"] == a.quantity + 300
    assert env.bot.near_held[("1077", Side.NO)][0] == pytest.approx(a.quantity + 300)
    assert env.bot.summary()["fills_without_event"] == 1
    # The late event for those 200 shares is absorbed; a further 50 is new.
    _fill(env, b, qty=200)
    await env.run_for(1)
    assert env.bot.summary()["near_ladder"]["filled_shares"] == a.quantity + 300
    env.clock.advance(1)
    _fill(env, b, qty=50)
    await env.run_for(1)
    assert env.bot.summary()["near_ladder"]["filled_shares"] == a.quantity + 350


async def test_near_fill_through_the_real_exposure_book(tmp_path: Any) -> None:
    """The 1072 case end to end: the order is closed by reconciliation, its REST fill
    is force-applied to the ExposureBook, no FillEvent is published."""
    import uuid

    from sigcup.core.models import OrderStatus
    from tests.risk.fakes import make_env

    risk = make_env(tmp_path)
    env = _near_env()
    env.bot._order_filled = risk.book.order_applied_qty
    env.bot._position_qty = risk.book.position_qty
    env.bot._position_cost = risk.book.position_side_cost
    risk.mapping.add("1077")
    await env.run_for(3)
    i = env.gw.intents[0]
    oid, key = _oid(env, i), uuid.uuid4()
    risk.book.reserve(i, key, family="bucket", bucket="bucket", risk_reducing=False,
                      paper=False)
    risk.book.update_from_response(key, order_id=oid, open_=True, traded=0.0,
                                   remaining=-float(i.quantity), status=OrderStatus.RESTING)
    await env.run_for(2)
    assert env.bot.summary()["near_ladder"]["fills"] == 0
    risk.book.close_entry(key, OrderStatus.CANCELLED)  # "recon_not_live"
    assert risk.book.apply_fill(Fill(
        fill_id="f1", order_id=oid, exchange_id=i.exchange_id, market_id=i.market_id,
        side=Side.NO, price=round(1 - i.price, 3), quantity=i.quantity,
        executed_at=risk.clock.now()), force=True)
    await env.run_for(2)
    s = env.bot.summary()["near_ladder"]
    assert s["fills"] == 1 and s["filled_cost"] == pytest.approx(round(i.max_cost, 0))
    assert s["open_position_cost"] == pytest.approx(round(i.max_cost, 0))
    await env.run_for(10)
    assert env.bot.summary()["near_ladder"]["fills"] == 1


async def test_deep_bucket_fill_without_event_feeds_spend_brake_and_markouts() -> None:
    env = Env()
    applied = _book_feed(env)
    env.add()
    env.seed()
    await env.run_for(3)
    ints = env.gw.intents
    assert ints
    for i in ints:
        applied[_oid(env, i)] = float(i.quantity)
    await env.run_for(2)
    s = env.bot.summary()
    assert s["fills"] == len(ints)
    assert s["filled_cost"] == pytest.approx(round(sum(i.max_cost for i in ints), 0))
    assert s["spent_last_hour"] == pytest.approx(round(sum(i.max_cost for i in ints), 0))
    for i in ints:  # late events: absorbed
        _fill(env, i)
    await env.run_for(2)
    assert env.bot.summary()["fills"] == len(ints)
    assert env.bot.summary()["spent_last_hour"] == pytest.approx(
        round(sum(i.max_cost for i in ints), 0))


async def test_reported_traded_size_is_counted_after_the_grace_if_no_fill_event() -> None:
    from sigcup.bots.sweep_buckets import FILL_EVENT_GRACE_S
    from sigcup.core.models import OrderUpdateEvent

    env = _near_env()
    await env.run_for(3)
    i = env.gw.intents[0]
    env.bus.publish_nowait(OrderUpdateEvent(
        order_id=_oid(env, i), exchange_id=i.exchange_id, market_id=i.market_id,
        open=False, quantity_traded=float(i.quantity), total_cost=i.max_cost))
    await env.run_for(FILL_EVENT_GRACE_S - 5)
    assert env.bot.summary()["near_ladder"]["fills"] == 0  # the fill event may still come
    await env.run_for(10)
    assert env.bot.summary()["near_ladder"]["fills"] == 1
    _fill(env, i)  # ... and when it does come, it is not counted again
    await env.run_for(2)
    s = env.bot.summary()["near_ladder"]
    assert s["fills"] == 1 and s["filled_shares"] == i.quantity
    # With the event inside the grace nothing is synthesised.
    env2 = _near_env()
    await env2.run_for(3)
    j = env2.gw.intents[0]
    env2.bus.publish_nowait(OrderUpdateEvent(
        order_id=_oid(env2, j), exchange_id=j.exchange_id, market_id=j.market_id,
        open=False, quantity_traded=float(j.quantity), total_cost=j.max_cost))
    await env2.run_for(2)
    _fill(env2, j)
    await env2.run_for(FILL_EVENT_GRACE_S + 10)
    assert env2.bot.summary()["near_ladder"]["fills"] == 1
    assert env2.bot.summary()["fills_without_event"] == 0


async def test_held_budget_trips_from_the_position_when_every_fill_event_is_lost() -> None:
    cost: dict[tuple[str, Side], float] = {("1077", Side.NO): 4_000.0}  # held before
    env = _near_env(near_max_open_position_cost=2_500.0)
    env.bot._position_cost = lambda ex, side: cost.get((ex, side), 0.0)
    await env.run_for(3)
    ints = env.gw.intents
    # What we held on that side before the ladder went out is not the ladder's.
    assert env.bot.near_open_cost() == 0.0 and not env.bot.near_paused
    # Near orders fill at SIG; no fill event, no book-applied quantity: only the
    # position (adopted from REST) shows it.
    cost[("1077", Side.NO)] = 4_000.0 + 2_600.0
    await env.run_for(5)
    assert env.bot.summary()["near_ladder"]["fills"] == 0
    assert env.bot.near_open_cost() == pytest.approx(2_600.0)
    assert env.bot.near_paused and "still held" in env.bot.near_pause_reason
    assert len(env.gw.cancels) == len(ints)
    assert any(a.title == "Near ladder TEST BUDGET reached" for a in env.bot.alerts)
    # The recycler sells it: back under, the ladder resumes.
    cost[("1077", Side.NO)] = 4_000.0
    await env.run_for(40)
    assert not env.bot.near_paused and len(env.gw.intents) > len(ints)


async def test_position_bound_does_not_double_count_known_fills() -> None:
    cost: dict[tuple[str, Side], float] = {}
    env = _near_env()
    env.bot._position_cost = lambda ex, side: cost.get((ex, side), 0.0)
    await env.run_for(3)
    i = env.gw.intents[0]
    _fill(env, i)
    cost[("1077", Side.NO)] = i.max_cost  # the same fill, as the book's position
    await env.run_for(2)
    assert env.bot.near_open_cost() == pytest.approx(i.max_cost)
    # A failing position read leaves the fill-based figure.

    def boom(ex: str, side: Side) -> float:
        raise RuntimeError("down")

    env.bot._position_cost = boom
    assert env.bot.near_open_cost() == pytest.approx(i.max_cost)
