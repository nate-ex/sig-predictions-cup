"""Recycler cover mode (lead 2026-10-02, research S5).

Positions bought by the bucket strategy are offered (prices of the side we hold):

- cash plentiful (free cash >= 50% of account value): at the HIGHER of our fair and
  SIG's mid;
- cash scarce: 2 points BELOW the LOWER of our fair and SIG's mid;
- never below cost; other positions and the flag-off path are unchanged.

Runs against the REAL risk stack (tests/risk/fakes), like tests/bots/test_recycler.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import structlog

from sigcup.bots.recycler import RECYCLER_RESTART_ONLY, Recycler, RecyclerConfig, cover_price
from sigcup.core.models import Action, FillEvent, OrderStatus, Side, is_on_tick
from sigcup.ops.runtime_tuning import RuntimeTuner, TuneError, TuneTarget
from sigcup.risk.limits import DEFAULT_STRATEGIES, StrategyConfig
from tests.bots.test_recycler import Harness, auto_ack, fill_for
from tests.bots.test_recycler_take_profit import Books, fv_side, hold
from tests.risk.fakes import intent, make_env

LIVE = frozenset({"sniper", "probe", "catcher", "recycler", "bucket"})


def strategies() -> dict[str, StrategyConfig]:
    return {**DEFAULT_STRATEGIES, "bucket": StrategyConfig(name="bucket")}


def make(tmp_path: Path, books: Books | None = None, **cfg: Any) -> Harness:
    """Live defaults (take-profit, cost floor) with the production risk settings."""
    env = make_env(tmp_path, live_strategies=LIVE, strategies=strategies())
    auto_ack(env)
    base: dict[str, Any] = dict(max_order_cost=env.config.limits.max_order_cost)
    base.update(cfg)
    rec = Recycler(gateway=env.gateway, fair_values=env.fv, mappings=env.mapping,
                   holdings=env.book, clock=env.clock, config=RecyclerConfig(**base),
                   bus=env.bus, books=books)
    return Harness(env, rec)


def mark_bucket(h: Harness, ex: str, share: float = 1.0) -> None:
    st = h.env.book.positions[ex]
    st.bucket_qty = abs(st.qty) * share
    st.bucket_cost = st.cost * share


def cash(h: Harness, *, scarce: bool) -> None:
    """Holdings here are worth a few hundred to a few thousand at fair."""
    h.env.book.set_cash_balance(10.0 if scarce else 1_000_000.0, h.env.clock.now())


def sells(h: Harness) -> list[tuple[Side, Action, float, float]]:
    return [(p.side, p.action, p.price, p.quantity) for p in h.sent]


# --------------------------------------------------------------------------------------
# The pure price rule
# --------------------------------------------------------------------------------------


def test_cover_price_worked_example_no_holding() -> None:
    # NO bought at 0.80; YES fair 0.01 -> NO fair 0.99; SIG YES mid 0.06 -> NO mid 0.94.
    assert cover_price(0.99, 0.94, 0.80, cash_scarce=False, past_ref=0.02) == 0.99
    assert cover_price(0.99, 0.94, 0.80, cash_scarce=True, past_ref=0.02) == 0.92
    # Mid above fair: plentiful -> the mid (higher), scarce -> 2 pts under fair (lower).
    assert cover_price(0.90, 0.95, 0.80, cash_scarce=False, past_ref=0.02) == 0.95
    assert cover_price(0.90, 0.95, 0.80, cash_scarce=True, past_ref=0.02) == 0.88
    # No usable mid: fair alone.
    assert cover_price(0.90, None, 0.80, cash_scarce=False, past_ref=0.02) == 0.90
    assert cover_price(0.90, None, 0.80, cash_scarce=True, past_ref=0.02) == 0.88


def test_cover_price_cost_floor_wins_and_never_below_cost() -> None:
    # Reference - 2 pts = 0.68 is below the 0.80 cost: offer at cost.
    assert cover_price(0.99, 0.70, 0.80, cash_scarce=True, past_ref=0.02) == 0.80
    # Off-tick cost rounds UP, never down.
    assert cover_price(0.99, 0.70, 0.8012, cash_scarce=True, past_ref=0.02) == 0.805
    # Fair below cost (expected loss): never sell. Cost above the grid: cannot sell.
    assert cover_price(0.70, 0.90, 0.80, cash_scarce=False, past_ref=0.02) is None
    assert cover_price(0.999, 0.999, 0.997, cash_scarce=False, past_ref=0.02) is None
    for fair in (0.30, 0.55, 0.80, 0.99, 0.999):
        for mid in (None, 0.01, 0.30, 0.62, 0.97):
            for cost in (0.01, 0.2933, 0.50, 0.7999):
                for scarce in (False, True):
                    p = cover_price(fair, mid, cost, cash_scarce=scarce, past_ref=0.02)
                    if p is None:
                        assert fair < cost
                        continue
                    assert p >= cost - 1e-9 and is_on_tick(p) and 0.005 <= p <= 0.995


def test_cover_price_cost_a_hair_above_its_tick_is_still_offered() -> None:
    # 10-02 17:07 UTC, exchange 991: 54,801 NO caught at 0.835; SIG's cost basis is
    # rounded to cents (45,758.84), so cost / qty = 0.83500009. That hair must not read
    # as "no tick at/above cost" (the recycler then never offered the position).
    avg = 45_758.84 / 54_801
    assert avg > 0.835
    assert cover_price(0.9776, 0.9625, avg, cash_scarce=True, past_ref=0.01) == 0.955
    assert cover_price(0.9776, 0.9625, avg, cash_scarce=False, past_ref=0.01) == 0.98
    # The cost floor itself is the tick we paid, not one tick dearer.
    assert cover_price(0.9776, 0.70, avg, cash_scarce=True, past_ref=0.01) == 0.835
    # Noise beyond the 6th decimal place is real cost: round UP as before.
    assert cover_price(0.99, 0.70, 0.835002, cash_scarce=True, past_ref=0.02) == 0.84


async def test_cover_posts_when_rest_cost_basis_is_cent_rounded(tmp_path: Path) -> None:
    """The 991 incident end to end: position adopted from REST (no fill event), cash
    scarce, tuned live settings -> one cover offer, and a skip is never silent."""
    books = Books()
    h = make(tmp_path, books, cover_cash_comfort_frac=1.0, cover_past_ref_pts=0.01,
             order_ttl_s=600)
    hold(h, ("991", Side.NO, 54_801, 45_758.84 / 54_801, None))
    mark_bucket(h, "991")
    fv_side(h, "991", Side.NO, 0.9776)
    books.set("991", bids=[(0.035, 5_000)], asks=[(0.04, 8_000)])  # NO mid 0.9625
    h.env.book.set_cash_balance(68_639.55, h.env.clock.now())
    await h.rec.step()
    assert h.rec.last_skips == []
    sent = sells(h)  # split by the test risk limits' max order cost
    assert {(p[0], p[1], p[2]) for p in sent} == {(Side.NO, Action.SELL, 0.955)}
    assert sum(p[3] for p in sent) == 54_801
    assert all(o.leg.kind == "cover" for o in h.live())


async def test_skip_reason_is_logged_once_per_change(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.NO, 1_000, 0.80, None))
    mark_bucket(h, "100")
    fv_side(h, "100", Side.NO, 0.70)  # fair below cost: never sell
    with structlog.testing.capture_logs() as logs:
        await h.run_for(3)
    skips = [e for e in logs if e["event"] == "recycler.skip"]
    assert skips == [{"event": "recycler.skip", "log_level": "info", "exchange_id": "100",
                      "reason": "fair_below_cost"}]


# --------------------------------------------------------------------------------------
# The bot: both cash regimes, both sides
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("scarce", "price"), [(False, 0.99), (True, 0.92)])
async def test_no_holding_both_cash_regimes(tmp_path: Path, scarce: bool,
                                            price: float) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.NO, 1_000, 0.80, None))
    mark_bucket(h, "100")
    fv_side(h, "100", Side.NO, 0.99)  # YES fair 0.01
    books.set("100", bids=[(0.05, 500)], asks=[(0.07, 500)])  # YES mid 0.06
    cash(h, scarce=scarce)
    assert h.rec.cash_scarce(h.env.clock.now()) is scarce
    await h.rec.step()
    assert sells(h) == [(Side.NO, Action.SELL, price, 1_000)]
    o = h.live()[0]
    assert o.leg.kind == "cover" and o.leg.cash_scarce is scarce
    assert o.leg.mid_side == pytest.approx(0.94)
    assert o.record is not None and o.record.status is not OrderStatus.REJECTED
    assert h.rec.summary()["cover"]["orders_placed"] == 1
    assert h.rec.summary()["cover"]["orders_placed_cash_scarce"] == int(scarce)


@pytest.mark.parametrize(("scarce", "price"), [(False, 0.60), (True, 0.53)])
async def test_yes_holding_both_cash_regimes(tmp_path: Path, scarce: bool,
                                             price: float) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.YES, 400, 0.30, None))
    mark_bucket(h, "100")
    h.fv("100", 0.60)
    books.set("100", bids=[(0.52, 500)], asks=[(0.58, 500)])  # mid 0.55
    cash(h, scarce=scarce)
    await h.rec.step()
    # Plentiful: max(0.60, 0.55). Scarce: min(0.60, 0.55) - 0.02.
    assert sells(h) == [(Side.YES, Action.SELL, price, 400)]


async def test_unknown_cash_is_treated_as_plentiful(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.YES, 400, 0.30, None))
    mark_bucket(h, "100")
    h.fv("100", 0.60)
    books.set("100", bids=[(0.52, 500)], asks=[(0.58, 500)])
    assert h.env.book.cash_estimate() is None
    await h.rec.step()
    assert sells(h) == [(Side.YES, Action.SELL, 0.60, 400)]


async def test_cost_floor_wins_in_the_bot(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.YES, 400, 0.52, None))
    mark_bucket(h, "100")
    h.fv("100", 0.60)
    books.set("100", bids=[(0.48, 500)], asks=[(0.52, 500)])  # mid 0.50 -> 0.48 < cost
    cash(h, scarce=True)
    await h.rec.step()
    assert sells(h) == [(Side.YES, Action.SELL, 0.52, 400)]


async def test_fair_below_cost_never_sells(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.YES, 400, 0.52, None))
    mark_bucket(h, "100")
    h.fv("100", 0.45)
    books.set("100", bids=[(0.58, 500)], asks=[(0.62, 500)])
    cash(h, scarce=True)
    await h.run_for(30)
    assert h.sent == []
    assert [s.reason for s in h.rec.last_skips] == ["fair_below_cost"]


async def test_wide_or_one_sided_book_falls_back_to_fair(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.YES, 400, 0.30, None), ("101", Side.YES, 400, 0.30, None))
    mark_bucket(h, "100")
    mark_bucket(h, "101")
    h.fv("100", 0.60)
    h.fv("101", 0.60)
    books.set("100", bids=[(0.05, 500)], asks=[(0.95, 500)])  # mid 0.50 is noise
    books.set("101", bids=[(0.40, 500)], asks=[])
    cash(h, scarce=True)
    await h.rec.step()
    assert sorted(sells(h)) == [(Side.YES, Action.SELL, 0.58, 400)] * 2


async def test_own_offer_does_not_drag_the_reference(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books, order_ttl_s=20.0)
    hold(h, ("100", Side.YES, 400, 0.30, None))
    mark_bucket(h, "100")
    h.fv("100", 0.60)
    books.set("100", bids=[(0.52, 500)], asks=[(0.58, 500)])
    cash(h, scarce=True)
    await h.rec.step()
    assert h.sent[-1].price == 0.53
    # Our 0.53 offer is now the best ask: the mid must still be (0.52 + 0.58) / 2.
    books.set("100", bids=[(0.52, 500)], asks=[(0.53, 400), (0.58, 500)])
    assert h.rec.sig_mid_side("100", Side.YES, h.env.clock.now()) == pytest.approx(0.55)
    await h.run_for(25)
    h.resnap()  # the expired offer's position is re-confirmed
    await h.run_for(15)
    assert len(h.sent) >= 2 and all(p.price == 0.53 for p in h.sent)


# --------------------------------------------------------------------------------------
# Which positions
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("share", "cover"), [(0.5, True), (0.6, True), (0.49, False),
                                              (0.0, False)])
async def test_mixed_position_rule(tmp_path: Path, share: float, cover: bool) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.YES, 400, 0.30, None))
    mark_bucket(h, "100", share)
    h.fv("100", 0.60)
    books.set("100", bids=[(0.52, 500)], asks=[(0.58, 500)])
    cash(h, scarce=True)
    await h.rec.step()
    if cover:  # the WHOLE position at the cover price
        assert sells(h) == [(Side.YES, Action.SELL, 0.53, 400)]
    else:  # today's rule: take the 0.52 bid (>= cost)
        assert sells(h) == [(Side.YES, Action.SELL, 0.52, 400)]
        assert {o.leg.kind for o in h.live()} == {"take"}


async def _run_scenario(tmp_path: Path, **cfg: Any) -> tuple[list[Any], dict[str, Any]]:
    books = Books()
    h = make(tmp_path, books, **cfg)
    hold(h, ("100", Side.YES, 100, 0.40, None), ("101", Side.NO, 300, 0.80, None))
    h.fv("100", 0.50)
    fv_side(h, "101", Side.NO, 0.99)
    books.set("100", bids=[(0.49, 60), (0.45, 30)], asks=[(0.53, 10)])
    books.set("101", bids=[(0.05, 500)], asks=[(0.07, 100)])
    cash(h, scarce=True)
    await h.run_for(30)
    s = h.rec.summary()
    s.pop("cover")
    return sorted(sells(h)), s


async def test_non_bucket_positions_unchanged_and_flag_off_unchanged(
        tmp_path: Path) -> None:
    on = await _run_scenario(tmp_path / "on")  # no bucket positions
    off = await _run_scenario(tmp_path / "off", cover_mode_enabled=False)
    assert on == off and on[0]


async def test_flag_off_ignores_bucket_origin(tmp_path: Path) -> None:
    async def run(sub: str, bucket: bool) -> list[Any]:
        books = Books()
        h = make(tmp_path / sub, books, cover_mode_enabled=False)
        hold(h, ("100", Side.YES, 400, 0.30, None))
        if bucket:
            mark_bucket(h, "100")
        h.fv("100", 0.60)
        books.set("100", bids=[(0.52, 500)], asks=[(0.58, 500)])
        cash(h, scarce=True)
        await h.run_for(30)
        assert h.rec.summary()["cover"]["orders_placed"] == 0
        assert "covers" not in h.rec.status()
        return sells(h)

    assert await run("a", True) == await run("b", False) != []


# --------------------------------------------------------------------------------------
# Guards
# --------------------------------------------------------------------------------------


async def test_drift_deferred_still_blocks(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.YES, 400, 0.30, None))
    mark_bucket(h, "100")
    h.fv("100", 0.60)
    books.set("100", bids=[(0.52, 500)], asks=[(0.58, 500)])  # no book -> no offer (10-05)
    cash(h, scarce=True)
    h.env.book.drift_deferred = {"100"}
    await h.run_for(30)
    assert h.sent == []
    assert [s.reason for s in h.rec.last_skips] == ["drift_deferred"]
    h.env.book.drift_deferred = set()
    await h.run_for(30)
    assert len(h.sent) == 1


async def test_unresolved_prior_sell_still_blocks(tmp_path: Path) -> None:
    from sigcup.clients.sig_errors import RequestInFlight

    env = make_env(tmp_path, live_strategies=LIVE, strategies=strategies())
    env.client.script("place_batch", RequestInFlight(409, "REQUEST_IN_FLIGHT", "busy"))
    auto_ack(env)
    rec = Recycler(gateway=env.gateway, fair_values=env.fv, mappings=env.mapping,
                   holdings=env.book, clock=env.clock, bus=env.bus,
                   config=RecyclerConfig(max_order_cost=env.config.limits.max_order_cost))
    h = Harness(env, rec)
    hold(h, ("100", Side.YES, 400, 0.30, None))
    mark_bucket(h, "100")
    h.fv("100", 0.60)
    await h.rec.step()
    assert len(h.sent) == 1
    # A new catch arrives while the first sell's outcome is unknown: still no offer,
    # even past the first order's expiration.
    env.bus.publish_nowait(FillEvent(fill=fill_for(h, "zz1", "100", Side.YES, 0.30, 100)))
    await h.run_for(320)
    assert "100" in rec._cover_wake  # woken, and still blocked
    assert len(h.sent) == 1
    assert [s.reason for s in rec.last_skips] == ["prior_sell_unresolved"]


async def test_never_offers_more_than_held(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.YES, 400, 0.30, None))
    mark_bucket(h, "100")
    h.fv("100", 0.60)
    books.set("100", bids=[(0.52, 500)], asks=[(0.58, 500)])  # no book -> no offer (10-05)
    cash(h, scarce=True)
    await h.rec.step()
    # A fill event with nothing new to sell wakes the exchange: no second offer.
    h.rec._cover_wake["100"] = h.env.clock.now()
    await h.run_for(60)
    assert sum(p.quantity for p in h.sent) == 400


# --------------------------------------------------------------------------------------
# Provenance from real fills, immediate posting, stats
# --------------------------------------------------------------------------------------


async def bucket_buy(h: Harness, ex: str, side: Side, price: float, qty: int) -> None:
    """A bucket order placed through the real risk stack, then filled in full."""
    [(decision, record)] = await h.env.gateway.submit_batch(
        [intent(ex, side=side, qty=qty, price=price, strategy="bucket")])
    assert decision.approved and record is not None and record.order_id, decision
    yes_price = price if side is Side.YES else 1.0 - price
    f = fill_for(h, record.order_id, ex, side, yes_price, qty)
    assert h.env.book.apply_fill(f)
    h.env.bus.publish_nowait(FillEvent(fill=f))


async def test_cover_posts_on_the_tick_after_the_bucket_fill(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    h.hold()
    h.env.clock.advance(1)
    h.fv("100", 0.60)
    books.set("100", bids=[(0.52, 500)], asks=[(0.58, 500)])
    cash(h, scarce=True)
    await h.rec.step()
    assert h.rec.orders == []
    await bucket_buy(h, "100", Side.YES, 0.30, 200)
    assert h.env.book.bucket_cost_share("100") == pytest.approx(1.0)
    n = len(h.sent)
    h.env.clock.advance(0.5)
    await h.rec.step()  # the very next tick
    assert sells(h)[n:] == [(Side.YES, Action.SELL, 0.53, 200)]
    # A second catch while that cover still rests: only the new shares, next tick the
    # pacer allows (no wait for the first offer's 300 s expiry).
    await bucket_buy(h, "100", Side.YES, 0.30, 100)
    n = len(h.sent)
    await h.run_for(15)
    new = sells(h)[n:]
    assert [(p[1], p[3]) for p in new] == [(Action.SELL, 100)]
    assert len(h.live()) == 2
    assert sum(o.remaining() for o in h.live()) == 300 == h.env.book.position_qty("100")


async def test_provenance_mixed_fills_and_netting(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.hold()
    h.env.clock.advance(1)
    h.fv("100", 0.60)
    book = h.env.book
    await bucket_buy(h, "100", Side.YES, 0.30, 100)  # bucket cost 30
    book.apply_fill(fill_for(h, "c1", "100", Side.YES, 0.50, 100))  # other: cost 50
    assert book.bucket_cost_share("100") == pytest.approx(30 / 80)
    assert not h.rec.is_cover("100")
    await bucket_buy(h, "100", Side.YES, 0.30, 100)  # bucket 60 of 110
    assert book.bucket_cost_share("100") == pytest.approx(60 / 110)
    assert h.rec.is_cover("100")
    # Selling half (netting) keeps the share; a REST adoption keeps it too.
    book.apply_fill(fill_for(h, "c2", "100", Side.NO, 0.60, 150))
    assert book.bucket_cost_share("100") == pytest.approx(60 / 110)
    h.env.clock.advance(60)
    h.hold(("100", 150, 55.0))
    assert book.bucket_cost_share("100") == pytest.approx(60 / 110)
    # Flat: provenance is gone.
    h.hold()
    assert book.bucket_cost_share("100") == 0.0


def test_provenance_seeded_from_ledger_after_restart(tmp_path: Path) -> None:
    h = make(tmp_path)
    h.env.book.ledger.add_spend("bucket", "100", 70.0)
    h.env.book.ledger.add_spend("catcher", "100", 30.0)
    h.env.book.ledger.add_spend("catcher", "101", 30.0)
    assert h.env.book.positions_as_of is None
    h.hold(("100", 200, 80.0), ("101", 200, 80.0))
    assert h.env.book.bucket_cost_share("100") == pytest.approx(0.7)
    assert h.env.book.bucket_cost_share("101") == 0.0


async def test_stats_placed_filled_cash_and_haircut(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    hold(h, ("100", Side.NO, 1_000, 0.80, None))
    mark_bucket(h, "100")
    fv_side(h, "100", Side.NO, 0.99)
    books.set("100", bids=[(0.05, 500)], asks=[(0.07, 500)])
    cash(h, scarce=True)
    await h.rec.step()
    o = h.live()[0]
    assert o.record is not None and o.record.order_id
    f = fill_for(h, o.record.order_id, "100", Side.NO, 0.08, 600)  # NO sold at 0.92
    assert h.env.book.apply_fill(f)
    h.env.bus.publish_nowait(FillEvent(fill=f))
    h.env.clock.advance(1)
    await h.rec.step()
    c = h.rec.summary()["cover"]
    assert c["enabled"] and c["orders_placed"] == 1 and c["offered_qty"] == 1_000
    assert c["filled_qty"] == 600
    assert c["cash_returned"] == pytest.approx(600 * 0.92)
    assert c["profit"] == pytest.approx(600 * 0.12)
    assert c["haircut_vs_fair"] == pytest.approx(600 * 0.07)
    assert "covers: 1 placed, 600 sh filled" in h.rec.status()


async def test_dearer_second_catch_cancels_offer_below_new_average_cost(
        tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    h.hold()
    h.env.clock.advance(1)
    h.fv("100", 0.60)
    books.set("100", bids=[(0.30, 500)], asks=[(0.34, 500)])  # mid 0.32
    cash(h, scarce=True)
    await bucket_buy(h, "100", Side.YES, 0.20, 100)
    await h.rec.step()
    assert sells(h)[-1] == (Side.YES, Action.SELL, 0.30, 100)
    await bucket_buy(h, "100", Side.YES, 0.50, 300)  # average cost now 0.425
    await h.run_for(40)
    assert h.cancels, "the 0.30 offer is below the new average cost"
    assert all(o.intent.price >= 0.425 for o in h.live())
    assert sum(o.remaining() for o in h.live()) <= 400


# --------------------------------------------------------------------------------------
# cover_fair_blend (Nate 10-02): sell-back limit between the market price and our fair
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("blend", "want"), [(0.0, 0.94), (0.5, 0.965), (1.0, 0.99)])
def test_blend_price_between_market_and_fair(blend: float, want: float) -> None:
    # NO bought at 0.80, NO fair 0.99, SIG's NO mid 0.94. Same in both cash regimes;
    # cover_past_ref_pts plays no part.
    for scarce in (False, True):
        assert cover_price(0.99, 0.94, 0.80, cash_scarce=scarce, past_ref=0.02,
                           blend=blend) == want


def test_blend_edge_cases() -> None:
    def price(fair: float, mid: float | None, cost: float, blend: float) -> float | None:
        return cover_price(fair, mid, cost, cash_scarce=True, past_ref=0.02, blend=blend)

    for blend in (0.0, 0.5, 1.0):
        # No usable mid: our fair is the reference.
        assert price(0.90, None, 0.80, blend) == 0.90
        # Fair below the market: never under the market reference.
        assert price(0.90, 0.95, 0.80, blend) == 0.95
        # Fair below cost: never sell (as before).
        assert price(0.70, 0.90, 0.80, blend) is None
    # Cost floor wins when the blended price is below cost.
    assert price(0.99, 0.70, 0.80, 0.0) == 0.80
    assert price(0.99, 0.70, 0.86, 0.5) == 0.86  # blend 0.845 < cost 0.86
    assert price(0.99, 0.70, 0.80, 0.5) == 0.845
    # Off the grid: rounded UP (the less aggressive side for a seller).
    assert price(0.991, 0.94, 0.80, 0.5) == 0.97  # 0.9655
    assert price(0.99, 0.943, 0.80, 0.0) == 0.945
    # None = exactly the old rules.
    for scarce in (False, True):
        assert cover_price(0.99, 0.94, 0.80, cash_scarce=scarce, past_ref=0.02, blend=None) \
            == cover_price(0.99, 0.94, 0.80, cash_scarce=scarce, past_ref=0.02)
    for fair in (0.30, 0.55, 0.80, 0.99, 0.999):
        for mid in (None, 0.01, 0.30, 0.62, 0.97):
            for cost in (0.01, 0.2933, 0.50, 0.7999):
                for blend in (0.0, 0.25, 0.5, 1.0):
                    p = price(fair, mid, cost, blend)
                    if p is None:
                        assert fair < cost
                        continue
                    assert p >= cost - 1e-9 and is_on_tick(p) and 0.005 <= p <= 0.995
                    ref = fair if mid is None else mid
                    lo, hi = min(max(ref, cost), 0.995), min(max(ref, fair, cost), 0.995)
                    assert lo - 1e-9 <= p <= hi + 0.005 + 1e-9


@pytest.mark.parametrize("scarce", [False, True])
@pytest.mark.parametrize(("blend", "want"), [(0.0, 0.55), (0.5, 0.575), (1.0, 0.60)])
async def test_blend_yes_holding_in_the_bot(tmp_path: Path, scarce: bool, blend: float,
                                            want: float) -> None:
    books = Books()
    h = make(tmp_path, books, cover_fair_blend=blend)
    hold(h, ("100", Side.YES, 400, 0.30, None))
    mark_bucket(h, "100")
    h.fv("100", 0.60)
    books.set("100", bids=[(0.52, 500)], asks=[(0.58, 500)])  # YES mid 0.55
    cash(h, scarce=scarce)
    await h.rec.step()
    assert sells(h) == [(Side.YES, Action.SELL, want, 400)]


@pytest.mark.parametrize(("blend", "want"), [(0.0, 0.94), (0.5, 0.965), (1.0, 0.99)])
async def test_blend_no_holding_in_the_bot(tmp_path: Path, blend: float,
                                           want: float) -> None:
    books = Books()
    h = make(tmp_path, books, cover_fair_blend=blend)
    hold(h, ("100", Side.NO, 1_000, 0.80, None))
    mark_bucket(h, "100")
    fv_side(h, "100", Side.NO, 0.99)
    books.set("100", bids=[(0.05, 500)], asks=[(0.07, 500)])  # YES mid 0.06 = NO mid 0.94
    cash(h, scarce=True)
    await h.rec.step()
    sent = sells(h)
    assert {(p[0], p[1], p[2]) for p in sent} == {(Side.NO, Action.SELL, want)}
    assert sum(p[3] for p in sent) == 1_000


async def test_blend_none_is_the_old_rule_and_no_mid_uses_fair(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)  # default: cover_fair_blend None
    assert h.rec.cfg.cover_fair_blend is None
    hold(h, ("100", Side.YES, 400, 0.30, None), ("101", Side.YES, 400, 0.30, None))
    mark_bucket(h, "100")
    mark_bucket(h, "101")
    h.fv("100", 0.60)
    books.set("100", bids=[(0.52, 500)], asks=[(0.58, 500)])
    cash(h, scarce=True)
    await h.rec.step()
    assert sells(h) == [(Side.YES, Action.SELL, 0.53, 400)]  # min(fair, mid) - 2 pts
    # Blend on, one-sided book (no usable mid): our fair.
    h2 = make(tmp_path / "b", books, cover_fair_blend=0.5)
    hold(h2, ("101", Side.YES, 400, 0.30, None))
    mark_bucket(h2, "101")
    h2.fv("101", 0.60)
    books.set("101", bids=[(0.52, 500)], asks=[])
    cash(h2, scarce=True)
    await h2.rec.step()
    assert sells(h2) == [(Side.YES, Action.SELL, 0.60, 400)]


def test_negative_past_ref_and_bad_blend_are_rejected() -> None:
    with pytest.raises(ValueError, match="cover_past_ref_pts must be >= 0"):
        RecyclerConfig(cover_past_ref_pts=-0.03)
    for bad in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="cover_fair_blend must be between 0"):
            RecyclerConfig(cover_fair_blend=bad)
    assert RecyclerConfig(cover_past_ref_pts=0.0, cover_fair_blend=0.5).cover_fair_blend == 0.5


async def test_blend_live_tune_applies_and_rejects_bad_values(tmp_path: Path) -> None:
    books = Books()
    h = make(tmp_path, books)
    tuner = RuntimeTuner(tmp_path / "runtime_overrides.json")
    tuner.register(TuneTarget("recycler", RecyclerConfig, lambda: h.rec.config,
                              lambda c: h.rec.set_config(c),  # type: ignore[arg-type]
                              RECYCLER_RESTART_ONLY))
    assert "cover_fair_blend" in tuner.values()["recycler"]["tunable"]
    res = tuner.tune("recycler", {"cover_fair_blend": 0.5}, reason="halfway to fair")
    assert res["changes"]["cover_fair_blend"] == {"old": None, "new": 0.5}
    assert res["persisted"] and h.rec.cfg.cover_fair_blend == 0.5
    hold(h, ("100", Side.YES, 400, 0.30, None))
    mark_bucket(h, "100")
    h.fv("100", 0.60)
    books.set("100", bids=[(0.52, 500)], asks=[(0.58, 500)])
    cash(h, scarce=True)
    await h.rec.step()
    assert sells(h) == [(Side.YES, Action.SELL, 0.575, 400)]
    with pytest.raises(TuneError, match="cover_past_ref_pts must be >= 0"):
        tuner.tune("recycler", {"cover_past_ref_pts": -0.03}, reason="negative")
    with pytest.raises(TuneError, match="cover_fair_blend must be between 0"):
        tuner.tune("recycler", {"cover_fair_blend": 2}, reason="out of range")
    assert h.rec.cfg.cover_fair_blend == 0.5 and h.rec.cfg.cover_past_ref_pts == 0.02
    tuner.tune("recycler", {"cover_fair_blend": None}, reason="rollback")
    assert h.rec.cfg.cover_fair_blend is None


async def test_blend_per_exchange_overrides_the_global_blend(tmp_path: Path) -> None:
    # Nate 10-02 18:55: hold 100 for fair (1.0) while 101 flips at the market (0.0).
    books = Books()
    h = make(tmp_path, books)
    tuner = RuntimeTuner(tmp_path / "runtime_overrides.json")
    tuner.register(TuneTarget("recycler", RecyclerConfig, lambda: h.rec.config,
                              lambda c: h.rec.set_config(c),  # type: ignore[arg-type]
                              RECYCLER_RESTART_ONLY))
    tuner.tune("recycler", {"cover_fair_blend": 0.0,
                            "cover_fair_blend_by_exchange": {"100": 1.0}}, reason="hold 100")
    hold(h, ("100", Side.NO, 1_000, 0.80, None), ("101", Side.NO, 1_000, 0.80, None))
    for ex in ("100", "101"):
        mark_bucket(h, ex)
        fv_side(h, ex, Side.NO, 0.99)
        books.set(ex, bids=[(0.05, 500)], asks=[(0.07, 500)])  # NO mid 0.94
    cash(h, scarce=True)
    await h.rec.step()
    by_ex = {(o.intent.exchange_id, o.intent.price) for o in h.rec.orders}
    assert ("100", 0.99) in by_ex and ("101", 0.94) in by_ex
    with pytest.raises(TuneError, match=r"cover_fair_blend_by_exchange\[100\] must be"):
        tuner.tune("recycler", {"cover_fair_blend_by_exchange": {"100": 1.5}}, reason="bad")
    assert RecyclerConfig().cover_fair_blend_by_exchange == {}


async def test_cover_waits_for_the_book_then_offers_off_the_mid(tmp_path: Path) -> None:
    """10-05: right after a restart the book is missing; no offer at fair, wait."""
    books = Books()
    h = make(tmp_path, books, cover_fair_blend=0.0)
    hold(h, ("100", Side.YES, 400, 0.30, None))
    mark_bucket(h, "100")
    h.fv("100", 0.60)
    cash(h, scarce=True)
    await h.rec.step()
    assert sells(h) == []
    books.set("100", bids=[(0.52, 500)], asks=[(0.58, 500)])  # YES mid 0.55
    h.env.clock.advance(1)
    await h.rec.step()
    assert sells(h) == [(Side.YES, Action.SELL, 0.55, 400)]


async def test_cover_reprices_when_the_target_moves_not_only_fair(tmp_path: Path) -> None:
    """10-05: a blend change (or the mid moving) re-prices a live cover offer."""
    books = Books()
    h = make(tmp_path, books, cover_fair_blend=1.0)
    hold(h, ("100", Side.YES, 400, 0.30, None))
    mark_bucket(h, "100")
    h.fv("100", 0.60)
    books.set("100", bids=[(0.52, 500)], asks=[(0.58, 500)])
    cash(h, scarce=True)
    await h.rec.step()
    assert sells(h)[-1] == (Side.YES, Action.SELL, 0.60, 400)
    h.rec.set_config(h.rec.config.model_copy(update={"cover_fair_blend": 0.0}))
    await h.run_for(40)
    assert h.cancels, "the 0.60 offer is re-priced toward the 0.55 mid"
