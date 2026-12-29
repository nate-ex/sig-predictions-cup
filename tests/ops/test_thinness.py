from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from sigcup.core.clock import FakeClock
from sigcup.core.models import BookLevel, FairValue, OrderBook, Side
from sigcup.ops.control_api import create_app
from sigcup.ops.dashboard import render_thinness
from sigcup.ops.kill_switch import KillSwitch
from sigcup.ops.thinness import (
    SNAPSHOT_COLS,
    SNAPSHOT_SQL,
    ThinnessTracker,
    book_row,
    build_ladder,
    catcher_economics,
    ddl_statements,
    dollars_to_move,
    market_order,
    net_levels,
    side_metrics,
    snapshot_args,
    summarize,
    thinness_metrics,
)
from sigcup.risk.state import RiskState
from tests.risk.fakes import FakeWriteClient, no_sleep

NOW = datetime(2026, 10, 2, 16, 0, tzinfo=UTC)
ASKS = [(0.10, 10_000.0), (0.20, 10_000.0), (0.50, 10_000.0)]  # $1k, $2k, $5k
BIDS = [(0.90, 1_000.0), (0.80, 1_000.0), (0.50, 2_000.0)]  # $900, $800, $1,000


def book(ex: str = "1070", bids: list[tuple[float, float]] | None = None,
         asks: list[tuple[float, float]] | None = None) -> OrderBook:
    return OrderBook(
        exchange_id=ex, market_id="m-" + ex,
        bids=[BookLevel(price=p, quantity=q) for p, q in (bids or [])],
        asks=[BookLevel(price=p, quantity=q) for p, q in (asks or [])],
        received_at=NOW)


def fair(ex: str = "1070", p: float = 0.05, age_s: float = 5, conf: float = 0.8) -> FairValue:
    return FairValue(exchange_id=ex, p=p, confidence=conf, ts=NOW,
                     input_ts=NOW - timedelta(seconds=age_s))


class Books:
    def __init__(self, *books: OrderBook) -> None:
        self.d = {b.exchange_id: b for b in books}

    def get(self, ex: str) -> OrderBook | None:
        return self.d.get(ex)

    def exchange_ids(self) -> list[str]:
        return list(self.d)


class Fvs:
    def __init__(self, *fvs: FairValue) -> None:
        self.d = {f.exchange_id: f for f in fvs}

    def get(self, ex: str) -> FairValue | None:
        return self.d.get(ex)


@dataclass
class Row:
    title: str


class Mapping_:
    def __init__(self, verified: set[str]) -> None:
        self.verified = verified

    def get(self, ex: str) -> Row:
        return Row(f"Race {ex}")

    def is_verified(self, ex: str) -> bool:
        return ex in self.verified


@dataclass
class Entry:  # duck type of risk.exposure.OrderEntry
    exchange_id: str
    side: Side
    price: float
    remaining: float
    paper: bool = False
    open: bool = True


class FakeStorage:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fail = fail

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        if self.fail:
            raise ConnectionError("db down")
        self.calls.append((sql, args))
        return []


# ---- pure functions ----------------------------------------------------------------------


def test_market_buy_walks_asks_last_price_and_vwap() -> None:
    lad = build_ladder("buy", ASKS)
    o = market_order(lad, 1_000, fair=0.05)  # exactly clears the first level
    assert (o["last"], o["vwap"], o["exhausted"], o["move"]) == (0.10, 0.10, False, 0.05)
    o = market_order(lad, 2_000, fair=0.05)  # $1k @ .10 (10k sh) + $1k @ .20 (5k sh)
    assert o["last"] == 0.20 and o["shares"] == 15_000
    assert o["vwap"] == pytest.approx(2_000 / 15_000, abs=1e-4)
    assert o["move"] == pytest.approx(0.15)
    o = market_order(lad, 5_000, fair=0.05)
    assert o["last"] == 0.50 and not o["exhausted"] and o["move"] == pytest.approx(0.45)


def test_money_exhausts_the_book() -> None:
    lad = build_ladder("buy", ASKS)
    o = market_order(lad, 100_000, fair=0.05)
    assert o["exhausted"] and o["last"] == 0.50 and o["dollars"] == 8_000
    assert o["reach"] == 0.99 and o["move"] == pytest.approx(0.94)  # runs to the cap
    assert o["vwap"] == pytest.approx(8_000 / 30_000, abs=1e-4)
    c = catcher_economics("buy", o, 0.05)
    assert c["price"] == 0.99 and c["cash_per_share"] == pytest.approx(0.01)
    s = market_order(build_ladder("sell", BIDS), 100_000, fair=0.95)
    assert s["exhausted"] and s["reach"] == 0.01 and s["move"] == pytest.approx(0.94)


def test_market_sell_walks_bids_down_proceeds() -> None:
    lad = build_ladder("sell", list(reversed(BIDS)))  # order of input does not matter
    assert lad.prices == [0.90, 0.80, 0.50]
    o = market_order(lad, 1_300, fair=0.95)  # $900 @ .90 + $400 @ .80 (500 sh)
    assert o["last"] == 0.80 and o["shares"] == 1_500
    assert o["vwap"] == pytest.approx(1_300 / 1_500, abs=1e-4)
    assert o["move"] == pytest.approx(0.15)


def test_sell_no_cost_basis() -> None:
    lad = build_ladder("sell", BIDS, "no_cost")  # NO costs .10, .20, .50 per share
    o = market_order(lad, 200, fair=0.95)  # $100 clears .90, $100 buys 500 NO at .80
    assert o["last"] == 0.80 and o["shares"] == 1_500
    assert o["vwap"] == pytest.approx((900 + 400) / 1_500, abs=1e-4)


def test_dollars_to_move_targets_and_caps() -> None:
    m = side_metrics("buy", ASKS, 0.05)
    assert m["depth"]["0.05"] == {"target": 0.10, "dollars": 0.0, "exhausted": False}
    assert m["depth"]["0.10"] == {"target": 0.15, "dollars": 1_000.0, "exhausted": False}
    assert m["depth"]["0.20"] == {"target": 0.25, "dollars": 3_000.0, "exhausted": False}
    assert m["depth"]["0.40"] == {"target": 0.45, "dollars": 3_000.0, "exhausted": False}
    hi = dollars_to_move(build_ladder("buy", ASKS), 0.99)
    assert hi == {"target": 0.99, "dollars": 8_000.0, "exhausted": True}
    s = side_metrics("sell", BIDS, 0.95)
    assert s["depth"]["0.05"]["dollars"] == 0.0
    assert s["depth"]["0.10"] == {"target": 0.85, "dollars": 900.0, "exhausted": False}
    assert s["depth"]["0.20"]["dollars"] == 1_700.0
    assert s["depth"]["0.40"] == {"target": 0.55, "dollars": 1_700.0, "exhausted": False}


def test_fair_at_extremes_clamps_targets() -> None:
    m = thinness_metrics(BIDS, ASKS, 0.97)
    assert {d["target"] for d in m["buy"]["depth"].values()} == {0.99}
    assert m["buy"]["depth"]["0.05"]["exhausted"]  # no ask at or above 0.99
    m = thinness_metrics(BIDS, ASKS, 0.02)
    assert {d["target"] for d in m["sell"]["depth"].values()} == {0.01}
    assert m["sell"]["depth"]["0.40"] == {"target": 0.01, "dollars": 2_700.0,
                                          "exhausted": True}
    # A buy that stops below fair has a negative move (it never got past fair).
    assert thinness_metrics([], ASKS, 0.99)["buy"]["orders"]["1000"]["move"] < 0
    json.dumps(m)  # plain JSON all the way down


def test_empty_and_one_sided_book() -> None:
    m = thinness_metrics([], [], 0.30)
    for side, reach in (("buy", 0.99), ("sell", 0.01)):
        o = m[side]["orders"]["10000"]
        assert o["last"] is None and o["vwap"] is None and o["exhausted"]
        assert o["reach"] == reach and o["dollars"] == 0.0
        assert all(d["dollars"] == 0.0 and d["exhausted"] for d in m[side]["depth"].values())
        assert m[side]["best"] is None and m[side]["levels"] == 0
    assert m["buy"]["catcher"]["10000"]["price"] == 0.99
    assert m["sell"]["catcher"]["10000"]["price"] == 0.01
    one = thinness_metrics([], ASKS, 0.05)
    assert one["buy"]["orders"]["1000"]["last"] == 0.10
    assert one["sell"]["orders"]["1000"]["last"] is None


def test_catcher_economics_one_tick_in_front() -> None:
    m = thinness_metrics(BIDS, ASKS, 0.05)
    c = m["buy"]["catcher"]["10000"]  # $10k outlasts the $8k book -> the cap
    assert c["price"] == 0.99
    lad = build_ladder("buy", ASKS)
    c = catcher_economics("buy", market_order(lad, 5_000, 0.05), 0.05)  # runs out at .50
    assert c["price"] == 0.495
    assert c["profit_per_share"] == pytest.approx(0.445)
    assert c["cash_per_share"] == pytest.approx(0.505)
    assert c["profit_per_dollar"] == pytest.approx(0.445 / 0.505, abs=1e-4)
    lad = build_ladder("sell", BIDS)
    c = catcher_economics("sell", market_order(lad, 1_300, 0.95), 0.95)  # runs out at .80
    assert c["price"] == 0.805
    assert c["profit_per_share"] == pytest.approx(0.145)
    assert c["cash_per_share"] == pytest.approx(0.805)
    assert c["profit_per_dollar"] == pytest.approx(0.145 / 0.805, abs=1e-4)


def test_net_levels_excludes_own_orders() -> None:
    assert net_levels(ASKS, {0.10: 4_000.0, 0.20: 10_000.0}) == [(0.10, 6_000.0),
                                                                 (0.50, 10_000.0)]
    assert net_levels([(0.3, 0.0)]) == []


def test_book_row_flags_and_own_exclusion() -> None:
    b = book(bids=BIDS, asks=ASKS)
    row = book_row(b, fair(p=0.05, age_s=30), NOW, verified=True, title="Race",
                   own={("ask", 0.10): 10_000.0})
    assert row["verified"] and row["fair_fresh"] and row["confidence"] == 0.8
    assert row["mid"] == 0.5 and row["mid_gap"] == pytest.approx(0.45)
    assert row["buy"]["best"] == 0.20 and row["own_shares_excluded"] == 10_000
    stale = book_row(b, fair(age_s=61), NOW, verified=False)
    assert not stale["fair_fresh"] and not stale["verified"] and stale["buy"]["best"] == 0.10
    assert book_row(book(asks=ASKS), fair(), NOW, verified=True)["mid_gap"] is None


def _rows() -> list[dict[str, Any]]:
    out = []
    for i in range(14):
        ex = f"{1000 + i}"
        # thinner as i grows: fewer shares at the first ask / bid
        b = book(ex, bids=[(0.93, 20_000.0 / (i + 1)), (0.60, 1e6)],
                 asks=[(0.07, 200_000.0 / (i + 1)), (0.40, 1e6)])
        f = fair(ex, p=0.05 if i % 2 == 0 else 0.95, age_s=100 if i == 12 else 5)
        out.append(book_row(b, f, NOW, verified=i != 13, title=f"Race {ex}"))
    out.append(book_row(book("mid", bids=[(0.01, 1.0)], asks=[(0.99, 1.0)]),
                        fair("mid", p=0.50), NOW, verified=True))
    return out


def test_summary_filters_and_ranks() -> None:
    s = summarize(_rows())
    assert s["size"] == 10_000 and len(s["buy"]) == 10 and len(s["sell"]) == 10
    ids = {e["exchange_id"] for e in s["buy"]} | {e["exchange_id"] for e in s["sell"]}
    assert not ids & {"1012", "1013", "mid"}  # stale / unverified / not an extreme fair
    moves = [e["move"] for e in s["buy"]]
    assert moves == sorted(moves, reverse=True) and s["buy"][0]["fair"] == 0.05
    assert s["sell"][0]["fair"] == 0.95 and s["sell"][0]["move"] == pytest.approx(0.35)
    assert len(s["overall"]) == 10 and s["overall"][0]["exchange_id"] == "mid"
    assert "1012" not in {e["exchange_id"] for e in s["overall"]}  # stale never ranked
    assert set(s["buy"][0]) >= {"title", "reach", "catch_price", "catch_profit_per_dollar",
                                "dollars_to_move_10pts", "exhausted"}


# ---- tracker -----------------------------------------------------------------------------


def tracker(**kw: Any) -> ThinnessTracker:
    books = Books(book("a", BIDS, ASKS), book("b", BIDS, ASKS), book("nofair", BIDS, ASKS))
    fvs = Fvs(fair("a", 0.05), fair("b", 0.95, age_s=500))
    kw.setdefault("clock", FakeClock(NOW))
    return ThinnessTracker(books=books, fair_values=fvs, mappings=Mapping_({"a", "b"}), **kw)


def test_tracker_table_and_summary() -> None:
    t = tracker(our_orders=lambda: [Entry("a", Side.NO, 0.90, 10_000.0),  # ask at 0.10
                                    Entry("a", Side.YES, 0.90, 1_000.0, paper=True)])
    assert t.summary()["buy"] == [] and t.table()["rows"] == []
    t.refresh_now()
    tab = t.table()
    assert tab["exchanges"] == 2 and tab["no_fair"] == 1 and tab["own_orders_excluded"]
    assert tab["compute_ms"] is not None and tab["computed_at"] == NOW.isoformat()
    a = next(r for r in tab["rows"] if r["exchange_id"] == "a")
    assert a["title"] == "Race a" and a["buy"]["best"] == 0.20  # our 0.10 ask is excluded
    assert a["sell"]["best"] == 0.90  # the paper order is not
    s = t.summary()
    assert [e["exchange_id"] for e in s["buy"]] == ["a"]  # b's fair value is stale
    json.dumps(tab)
    json.dumps(s)


def test_tracker_survives_bad_inputs() -> None:
    def boom() -> list[Any]:
        raise RuntimeError("exposure broke")

    t = tracker(our_orders=boom)
    t._fv.d["b"] = "garbage"  # type: ignore[attr-defined]
    t.refresh_now()
    assert [r["exchange_id"] for r in t.table()["rows"]] == ["a"]
    assert t.counts["row_errors"] == 1


async def test_tracker_persists_snapshot_idempotent_ddl() -> None:
    st = FakeStorage()
    t = tracker(storage=st)
    assert await t.persist() == 0  # nothing computed yet
    await t.refresh()
    assert await t.persist() == 2 and await t.persist() == 2
    ddl = [sql for sql, _ in st.calls if sql.startswith("CREATE")]
    assert len(ddl) == 2 and all("IF NOT EXISTS" in s for s in ddl)  # applied once
    sql, args = st.calls[-1]
    assert sql == SNAPSHOT_SQL and args[0] == NOW and len(args) == 1 + len(SNAPSHOT_COLS)
    assert all(len(a) == 2 for a in args[1:])
    cols = dict(zip((c for c, _ in SNAPSHOT_COLS), args[1:], strict=True))
    i = cols["exchange_id"].index("a")
    assert cols["buy_move_10k"][i] == pytest.approx(0.94) and cols["verified"][i] is True
    assert json.loads(cols["metrics"][i])["exchange_id"] == "a"
    assert t.summary()["snapshots"] == 2 and t.persisted_at == NOW


def test_ddl_and_insert_match() -> None:
    stmts = ddl_statements()
    assert stmts[0].startswith("CREATE TABLE IF NOT EXISTS thinness_snapshots")
    for col, _ in SNAPSHOT_COLS:
        assert f" {col} " in stmts[0]
    assert len(snapshot_args(NOW, [])) == 1 + len(SNAPSHOT_COLS)


async def test_persist_failure_and_memory_storage_never_raise() -> None:
    t = tracker(storage=FakeStorage(fail=True))
    await t.refresh()
    assert await t.persist() == 0 and t.counts["persist_errors"] == 1
    t2 = tracker(storage=object())  # no ``fetch`` (MemoryStorage): persistence off
    await t2.refresh()
    assert await t2.persist() == 0 and t2.counts["persist_errors"] == 0


async def test_run_loop_never_raises_and_persists_on_schedule() -> None:
    st = FakeStorage()
    clock = FakeClock(NOW)
    t = tracker(storage=st, clock=clock, interval_s=0.001, persist_every_s=300)
    calls = 0
    real = t.refresh

    async def flaky() -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("boom")
        return await real()

    t.refresh = flaky  # type: ignore[method-assign]
    task = asyncio.create_task(t.run())
    for _ in range(200):
        await asyncio.sleep(0.002)
        if calls >= 4:
            break
    assert not task.done() and t.counts["errors"] == 1 and t.counts["snapshots"] == 1
    clock.advance(301)
    for _ in range(200):
        await asyncio.sleep(0.002)
        if t.counts["snapshots"] >= 2:
            break
    assert t.counts["snapshots"] == 2
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_compute_time_237_books() -> None:
    rng = random.Random(7)
    books, fvs = [], []
    for i in range(237):
        mid = rng.choice([0.03, 0.06, 0.5, 0.94, 0.97])
        asks = [(round(min(0.995, mid + 0.005 * (k + 1)), 3), rng.uniform(100, 50_000))
                for k in range(60)]
        bids = [(round(max(0.005, mid - 0.005 * (k + 1)), 3), rng.uniform(100, 50_000))
                for k in range(60)]
        books.append(book(str(i), bids, asks))
        fvs.append(fair(str(i), mid))
    t = ThinnessTracker(books=Books(*books), fair_values=Fvs(*fvs), clock=FakeClock(NOW))
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        t.refresh_now()
        best = min(best, time.perf_counter() - t0)
    print(f"thinness: 237 books x 60 levels/side in {best * 1000:.1f} ms")
    assert len(t.table()["rows"]) == 237
    assert best < 0.5  # generous CI bound; measured ~tens of ms


# ---- control API + dashboard ---------------------------------------------------------------


def test_control_api_thinness_endpoint(tmp_path: Path) -> None:
    ks = KillSwitch(state=RiskState(tmp_path / "k.json"), clients={"ops": FakeWriteClient()},
                    tournament_id="t-1", sleep=no_sleep)
    t = tracker()
    t.refresh_now()
    app = create_app(kill_switch=ks, token="s3cret", status=lambda: {"thinness": t.summary()},
                     thinness=t.table)
    c = TestClient(app)
    r = c.get("/thinness")
    assert r.status_code == 200 and r.json()["exchanges"] == 2
    assert {x["exchange_id"] for x in r.json()["rows"]} == {"a", "b"}
    st = c.get("/status").json()["thinness"]
    assert "rows" not in st and st["buy"][0]["exchange_id"] == "a"
    assert c.post("/thinness").status_code == 405  # read-only
    bare = TestClient(create_app(kill_switch=ks, token=None))
    assert bare.get("/thinness").status_code == 404
    unready = TestClient(create_app(kill_switch=ks, token=None, thinness=lambda: None))
    assert unready.get("/thinness").status_code == 404


def test_dashboard_section() -> None:
    assert "No thinness data yet" in render_thinness(None)
    html = render_thinness(summarize(_rows()))
    assert "Where a buyer/seller moves the price most" in html
    assert "A buyer moves the price most here" in html and "Race 1010" in html
    assert "Our profit per $1" in html and "pts</b>" in html
    half = summarize(_rows())
    half["sell"] = []
    assert "None right now." in render_thinness(half)
