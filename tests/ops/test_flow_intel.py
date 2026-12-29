from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from sigcup.core.bus import EventBus
from sigcup.core.clock import FakeClock
from sigcup.core.models import (
    AlertEvent,
    BookLevel,
    BookUpdate,
    BookVersion,
    Fill,
    FillEvent,
    OrderBook,
    Side,
    Trade,
    TradeEvent,
)
from sigcup.data.storage import MemoryStorage
from sigcup.ops.flow_intel import (
    BucketMap,
    FlowIntelConfig,
    FlowIntelWriter,
    FlowStats,
    Print,
    SweepDetector,
    SweepRecord,
    VwapMarks,
    build_flow_intel,
    ddl_statements,
    our_resting_levels,
    pre_state_from,
    replay,
    sweep_alert,
)

T0 = datetime(2026, 10, 1, 18, 0, tzinfo=UTC)  # 14:00 ET


def book(ex: str = "1070", bids: list[tuple[float, float]] | None = None,
         asks: list[tuple[float, float]] | None = None, at: datetime = T0,
         seq: int = 1) -> OrderBook:
    return OrderBook(
        exchange_id=ex, market_id="m" + ex,
        bids=[BookLevel(price=p, quantity=q) for p, q in (bids or [])],
        asks=[BookLevel(price=p, quantity=q) for p, q in (asks or [])],
        as_of=BookVersion(sequence=seq, at=at), received_at=at, origin="realtime",
    )


@dataclass
class Entry:
    """Shape of risk.exposure.OrderEntry the tracker relies on."""

    exchange_id: str
    side: Side
    price: float
    remaining: float
    open: bool = True
    paper: bool = False

    def live_remaining(self, now: datetime) -> float:
        return self.remaining if self.open else 0.0


# ---------------------------------------------------------------------------- buckets


def test_bucket_detection_threshold_and_distance() -> None:
    bm = BucketMap()
    b = book(bids=[(0.86, 1_000), (0.70, 25_000), (0.055, 198_000), (0.03, 15_000)],
             asks=[(0.88, 1_000), (0.99, 40_000)])
    ch = bm.update(b, 0.87, None, T0)
    got = {(x.side, x.price) for x in ch.opened}
    # 0.70 is only 0.17 from fair and 0.99 only 0.12 -> not buckets; 0.03 too small.
    assert got == {("bid", 0.055)}
    ch = bm.update(b, 0.60, None, T0)
    assert {(x.side, x.price) for x in ch.opened} == {("ask", 0.99)}
    assert bm.best_competitor_bucket("1070", Side.YES) == (0.055, 198_000)
    assert bm.best_competitor_bucket("1070", "ask") == (0.99, 40_000)


def test_bucket_aging_history_and_close() -> None:
    bm = BucketMap()
    bm.update(book(bids=[(0.05, 100_000)]), 0.87, None, T0)
    t1 = T0 + timedelta(seconds=30)
    ch = bm.update(book(bids=[(0.05, 60_000)]), 0.87, None, t1)
    assert len(ch.changed) == 1
    b = bm.buckets("1070")[0]
    assert b.first_seen == T0 and b.last_seen == t1
    assert [s for _, s in b.history] == [100_000, 60_000]
    assert b.peak == 100_000 and b.age_s(t1) == 30
    # Unchanged size: no history growth.
    bm.update(book(bids=[(0.05, 60_000)]), 0.87, None, t1 + timedelta(seconds=5))
    assert len(b.history) == 2
    t2 = T0 + timedelta(seconds=60)
    ch = bm.update(book(bids=[(0.85, 500)]), 0.87, None, t2)
    assert ch.closed and ch.closed[0].gone_at == t2
    assert bm.buckets("1070") == [] and bm.closed[-1] is b


def test_bucket_ours_vs_theirs() -> None:
    bm = BucketMap()
    # Our NO buy at 0.60 rests as a YES ask at 0.40; a competitor's YES ask at 0.99.
    entries = [Entry("1077", Side.NO, 0.60, 30_000), Entry("1077", Side.NO, 0.015, 50_000)]
    ours = our_resting_levels(entries, T0)["1077"]
    assert ours == {("ask", 0.40): 30_000, ("ask", 0.985): 50_000}
    b = book("1077", bids=[(0.005, 80_000)],
             asks=[(0.40, 30_000), (0.985, 80_000), (0.99, 100_001)])
    bm.update(b, 0.01, ours, T0)
    ask_ours = bm.level("1077", "ask", 0.40)
    assert ask_ours is not None and ask_ours.is_ours and ask_ours.competitor == 0
    # Mixed level: 80k at 0.985 of which 50k ours -> 30k competitor (still a bucket).
    mixed = bm.level("1077", "ask", 0.985)
    assert mixed is not None and mixed.ours == 50_000 and mixed.competitor == 30_000
    # Our own bucket is never the "competitor" bucket; nearest competitor is the mixed one.
    assert bm.best_competitor_bucket("1077", Side.NO) == (0.985, 30_000)
    # 0.005 bid is < 0.20 from fair 0.01 -> not tracked.
    assert bm.best_competitor_bucket("1077", Side.YES) is None


def test_our_levels_skip_paper_closed_and_zero() -> None:
    entries = [Entry("1", Side.YES, 0.1, 100, paper=True), Entry("1", Side.YES, 0.1, 100,
               open=False), Entry("1", Side.YES, 0.1, 0)]
    assert our_resting_levels(entries, T0) == {}


def test_best_competitor_bucket_nearest_to_fair_and_beyond() -> None:
    bm = BucketMap()
    bm.update(book(bids=[(0.40, 20_000), (0.055, 198_000), (0.03, 105_000)]), 0.87, None, T0)
    assert bm.best_competitor_bucket("1070", Side.YES) == (0.40, 20_000)
    assert bm.best_competitor_bucket("1070", Side.YES, beyond=0.30) == (0.055, 198_000)
    assert bm.best_competitor_bucket("1070", Side.YES, beyond=0.01) is None
    assert bm.best_competitor_bucket("9999", Side.YES) is None


def test_catcher_price_one_tick_better_and_min_edge() -> None:
    bm = BucketMap()
    bm.update(book(bids=[(0.055, 198_000)], asks=[(0.97, 50_000)]), 0.50, None, T0)
    assert bm.catcher_price("1070", Side.YES, fair=0.50, min_edge=0.20) == 0.06
    # NO side: YES ask 0.97 -> we ask 0.965 -> NO price 0.035, edge 0.465.
    assert bm.catcher_price("1070", Side.NO, fair=0.50, min_edge=0.20) == 0.035
    assert bm.catcher_price("1070", Side.YES, fair=0.50, min_edge=0.45) is None
    assert bm.catcher_price("1070", Side.NO, fair=0.50, min_edge=0.47) is None


# ---------------------------------------------------------------------------- sweeps


def p(price: float, qty: float, dt: float, ex: str = "1070", fair: float | None = 0.87,
      tid: str | None = None) -> Print:
    return Print(ex, "m" + ex, price, qty, T0 + timedelta(seconds=dt), fair, tid)


def pre_nh() -> Any:
    b = book(bids=[(0.77, 2_000), (0.70, 14_000), (0.055, 101_785)], asks=[(0.88, 1_000)])
    return pre_state_from(b, {("bid", 0.055): 1_785}, [])


def nh_burst(det: SweepDetector) -> None:
    prices = [(0.77, 2_000), (0.765, 1_000), (0.70, 14_000), (0.425, 800), (0.055, 101_785)]
    for i, (px, q) in enumerate(prices):
        det.on_print(p(px, q, i * 0.1, tid=f"t{i}"), pre_nh)


def test_sweep_detection_from_synthetic_burst() -> None:
    det = SweepDetector()
    nh_burst(det)
    det.on_fill(Fill(order_id="o1", exchange_id="1070", market_id="m1070", side=Side.YES,
                     price=0.055, quantity=1_785, executed_at=T0 + timedelta(seconds=0.4)))
    assert det.flush(T0 + timedelta(seconds=1)) == []  # still inside window
    out = det.flush(T0 + timedelta(seconds=10))
    assert len(out) == 1
    r = out[0]
    assert r.direction == "sell"
    assert r.total_shares == 119_585
    assert (r.price_lo, r.price_hi) == (0.055, 0.77)
    assert r.levels_hit == 5
    assert [lv.price for lv in r.levels] == [0.77, 0.765, 0.70, 0.425, 0.055]
    assert r.ours_shares == 1_785 and r.others_shares == 117_800
    deep = r.levels[-1]
    assert deep.resting_before == 101_785 and deep.ours_resting_before == 1_785
    vwap = (0.77 * 2000 + 0.765 * 1000 + 0.70 * 14000 + 0.425 * 800 + 0.055 * 101785) / 119585
    assert r.vwap == pytest.approx(vwap, abs=1e-4)


def test_gift_calc() -> None:
    det = SweepDetector()
    nh_burst(det)
    r = det.flush(T0 + timedelta(seconds=10))[0]
    expect = (0.10 * 2000 + 0.105 * 1000 + 0.17 * 14000 + 0.445 * 800 + 0.815 * 101785)
    assert r.gift == pytest.approx(expect, abs=0.01)


def test_small_or_single_level_near_fair_is_not_a_sweep() -> None:
    det = SweepDetector()
    det.on_print(p(0.86, 3_000, 0), pre_nh)
    det.on_print(p(0.855, 1_000, 0.1), pre_nh)
    det.on_print(p(0.88, 9_000, 30), pre_nh)  # single level, 1 pt from fair
    assert det.flush(T0 + timedelta(seconds=60)) == []
    assert det.discarded == 2


def test_single_far_print_counts_and_direction_buy() -> None:
    det = SweepDetector()
    pre = pre_state_from(book("1077", bids=[(0.005, 1000)], asks=[(0.99, 100_001)]), None, [])
    det.on_print(p(0.99, 99_649, 0, ex="1077", fair=0.01), pre)
    r = det.flush(T0 + timedelta(seconds=10))[0]
    assert r.direction == "buy" and r.levels_hit == 1
    assert r.gift == pytest.approx(0.98 * 99_649)


def test_direction_reversal_splits_bursts() -> None:
    det = SweepDetector()
    pre = pre_state_from(book(bids=[(0.80, 10)], asks=[(0.90, 10)]), None, [])
    det.on_print(p(0.90, 4_000, 0), pre)
    det.on_print(p(0.95, 4_000, 0.2), pre)  # buy
    det.on_print(p(0.60, 4_000, 0.4), pre)  # sell -> new burst
    det.on_print(p(0.50, 4_000, 0.5), pre)
    out = det.flush(T0 + timedelta(seconds=30))
    assert [r.direction for r in out] == ["buy", "sell"]


def test_gap_beyond_window_splits() -> None:
    det = SweepDetector()
    det.on_print(p(0.70, 3_000, 0), pre_nh)
    det.on_print(p(0.60, 3_000, 3.0), pre_nh)  # > 2 s gap
    out = det.flush(T0 + timedelta(seconds=30))
    assert out == []  # each burst alone is < 5,000 shares


def test_suspicious_just_placed_bucket_flag() -> None:
    det = SweepDetector()
    bm = BucketMap()
    placed = T0 - timedelta(seconds=8)
    bm.update(book("1077", bids=[(0.005, 1000)], asks=[(0.99, 100_001)], at=placed), 0.01,
              None, placed)
    pre = pre_state_from(book("1077", asks=[(0.99, 100_001)]), None, bm.buckets("1077"))
    det.on_print(p(0.99, 100_001, 0, ex="1077", fair=0.01), pre)
    r = det.flush(T0 + timedelta(seconds=10))[0]
    assert r.flags and "just_placed_bucket_hit" in r.flags[0]
    # An old bucket (placed 10 min earlier) is organic: no flag.
    det2 = SweepDetector()
    old = T0 - timedelta(minutes=10)
    bm2 = BucketMap()
    bm2.update(book("1077", asks=[(0.99, 100_001)], at=old), 0.01, None, old)
    det2.on_print(p(0.99, 100_001, 0, ex="1077", fair=0.01),
                  pre_state_from(None, None, bm2.buckets("1077")))
    assert det2.flush(T0 + timedelta(seconds=10))[0].flags == ()


# ---------------------------------------------------------------------------- stats / alerts


def rec(ex: str, gift: float, shares: float, at: datetime) -> SweepRecord:
    return SweepRecord(str(uuid.uuid4()), ex, "m", "buy", at, at, shares, 0.5, 0.9, 0.7, (),
                       0.1, gift, 0.0, 0.0)


def test_hot_exchanges_and_hour_of_day() -> None:
    st = FlowStats()
    st.add(rec("1077", 50_000, 100_000, T0))
    st.add(rec("1070", 10_000, 30_000, T0 + timedelta(minutes=10)))
    st.add(rec("1070", 15_000, 30_000, T0 + timedelta(minutes=70)))
    st.add(rec("979", 1_000, 5_000, T0 + timedelta(minutes=80)))
    now = T0 + timedelta(minutes=90)
    hot = st.hot_exchanges(2, now=now, hours=6)
    assert [ex for ex, _ in hot] == ["1077", "1070"]
    assert hot[1][1].gift == 25_000 and hot[1][1].count == 2
    assert [ex for ex, _ in st.hot_exchanges(3, now=now, hours=1)] == ["1070", "979"]
    by_h = st.by_hour_of_day()
    assert by_h[14].count == 2 and by_h[15].count == 2  # ET hours
    assert st.hot_exchanges(1, now=now, hours=6, by="count")[0][0] in {"1070"}


def test_vwap_marks_window_and_seed() -> None:
    m = VwapMarks()
    m.seed("1", 30.0, 100.0)
    m.add("1", 0.5, 100, T0)
    assert m.mark("1") == pytest.approx(0.4)
    w = VwapMarks(window_h=1)
    w.add("1", 0.99, 100, T0)
    w.add("1", 0.01, 100, T0 + timedelta(minutes=30))
    assert w.mark("1") == pytest.approx(0.5)
    w.add("1", 0.01, 100, T0 + timedelta(minutes=90))
    assert w.mark("1") == pytest.approx(0.01)


def test_alert_formatting() -> None:
    r = SweepRecord("id", "1077", "m", "buy", T0, T0, 99_649, 0.42, 0.99, 0.97, (), 0.01,
                    97_000, 20_000, 19_000, ("just_placed_bucket_hit: x",))
    a = sweep_alert(r, "RI Senate R")
    assert a.title == ("Sweep: RI Senate R 99,649 shares buy YES through 0.420–0.990; "
                       "we caught 20,000, others caught 79,649")
    assert "FLAG for Nate" in a.body and "gift 97,000" in a.body
    assert sweep_alert(r).title.startswith("Sweep: exchange 1077 ")


# ---------------------------------------------------------------------------- runtime


class FV:
    def __init__(self, p: dict[str, float]) -> None:
        self.p = p

    def get(self, ex: str) -> Any:
        class _F:
            pass

        if ex not in self.p:
            return None
        f = _F()
        f.p = self.p[ex]  # type: ignore[attr-defined]
        return f


class Mapping_:
    def get(self, ex: str) -> Any:
        class R:
            title = "NH Senate D"
        return R()


async def test_runtime_bus_alert_and_persistence() -> None:
    bus = EventBus()
    alerts = bus.subscribe(AlertEvent)
    clock = FakeClock(T0)
    store = MemoryStorage()
    ours = [Entry("1070", Side.YES, 0.055, 1_785)]
    fi = build_flow_intel(bus=bus, books=None, fair_values=FV({"1070": 0.87}),
                          exposure_view=lambda: ours, storage=store, clock=clock,
                          config=FlowIntelConfig(), mappings=Mapping_())
    fi.handle(BookUpdate(book=book(bids=[(0.77, 2000), (0.70, 14_000), (0.055, 101_785)],
                                   asks=[(0.88, 1000)], at=T0 - timedelta(seconds=5))))
    assert fi.best_competitor_bucket("1070", Side.YES) == (0.055, 100_000)
    for i, (px, q) in enumerate([(0.77, 2000), (0.70, 14_000), (0.055, 101_785)]):
        fi.handle(TradeEvent(trade=Trade(trade_id=f"t{i}", sequence=i, exchange_id="1070",
                                         market_id="m1070", price=px, quantity=q,
                                         executed_at=T0 + timedelta(seconds=i * 0.1))))
    # duplicate print is ignored
    fi.handle(TradeEvent(trade=Trade(trade_id="t0", sequence=0, exchange_id="1070",
                                     market_id="m1070", price=0.77, quantity=2000,
                                     executed_at=T0)))
    fi.handle(FillEvent(fill=Fill(order_id="o", exchange_id="1070", market_id="m1070",
                                  side=Side.YES, price=0.055, quantity=1_785,
                                  executed_at=T0 + timedelta(seconds=0.2))))
    clock.advance(10)
    done = fi.tick()
    assert len(done) == 1 and fi.counts["dup_trades"] == 1
    ev = alerts.get_nowait()
    assert isinstance(ev, AlertEvent)
    assert ev.title.startswith("Sweep: NH Senate D 117,785 shares sell YES through 0.055–0.770")
    assert "we caught 1,785, others caught 116,000" in ev.title
    assert fi.marks.mark("1070") is not None
    assert fi.hot_exchanges(1)[0][0] == "1070"
    assert fi.writer is not None
    n = await fi.writer.drain()
    assert n >= 2  # bucket open + sweep
    kinds = {r["kind"] for r in store.tables["events"]}
    assert {"flow_sweep", "flow_bucket"} <= kinds
    assert fi.status()["sweeps"] == 1


async def test_pre_book_uses_previous_when_current_is_post_trade() -> None:
    clock = FakeClock(T0)
    fi = build_flow_intel(bus=None, books=None, fair_values=FV({"1": 0.5}),
                          exposure_view=None, storage=None, clock=clock)
    fi.on_book(book("1", bids=[(0.45, 1000)], asks=[(0.55, 1000)], at=T0 - timedelta(seconds=1)))
    fi.on_book(book("1", bids=[(0.45, 1000)], asks=[(0.70, 1000)], at=T0 + timedelta(seconds=1),
                    seq=2))
    fi.on_trade("1", "m1", 0.55, 3000, T0, "a")
    fi.on_trade("1", "m1", 0.65, 3000, T0 + timedelta(milliseconds=100), "b")
    clock.advance(10)
    r = fi.tick()[0]
    assert r.direction == "buy" and r.levels[0].resting_before == 1000


class FakePg:
    """Records SQL sent through Storage.fetch."""

    def __init__(self, fail_insert: bool = False) -> None:
        self.sql: list[tuple[str, tuple[Any, ...]]] = []
        self.fail_insert = fail_insert
        self.events: list[Any] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        if self.fail_insert and sql.startswith("INSERT"):
            raise RuntimeError("boom")
        self.sql.append((sql, args))
        return []

    async def record_event(self, e: Any) -> None:
        self.events.append(e)


async def test_writer_uses_tables_and_falls_back() -> None:
    pg = FakePg()
    w = FlowIntelWriter(pg)
    r = rec("1", 5, 10_000, T0)
    w.submit_sweep(r)
    await w.drain()
    ddl = [s for s, _ in pg.sql if s.startswith("CREATE")]
    assert len(ddl) == len(ddl_statements()) and ddl
    ins = [a for s, a in pg.sql if s.startswith("INSERT INTO flow_sweeps")]
    assert len(ins) == 1 and ins[0][0] == r.sweep_id
    bad = FakePg(fail_insert=True)
    w2 = FlowIntelWriter(bad)
    w2.submit_sweep(r)
    await w2.drain()
    assert w2.fallback == 1 and bad.events[0].kind == "flow_sweep"


def test_ddl_is_idempotent_text() -> None:
    for s in ddl_statements():
        assert "IF NOT EXISTS" in s


def test_replay_offline() -> None:
    books = [book(bids=[(0.77, 2000), (0.055, 101_785)], at=T0 - timedelta(seconds=30))]
    trades = [p(0.77, 2000, 0, fair=None), p(0.055, 101_785, 0.1, fair=None)]
    ours = Fill(order_id="o", exchange_id="1070", market_id="m1070", side=Side.YES,
                price=0.055, quantity=5_000, executed_at=T0 + timedelta(seconds=0.1))
    res = replay(trades, books, fair_at=lambda ex, ts: 0.87,
                 mark_times=[T0 - timedelta(minutes=1), T0 + timedelta(minutes=1)],
                 fills=[ours])
    assert len(res.sweeps) == 1 and res.sweeps[0].direction == "sell"
    assert res.sweeps[0].ours_shares == 5_000
    assert res.sweeps[0].gift > 80_000
    assert res.mark_series[0][1] == {} and "1070" in res.mark_series[1][1]
    # bucket was consumed? no later book -> still live in the map
    assert res.buckets.best_competitor_bucket("1070", Side.YES) == (0.055, 101_785)
