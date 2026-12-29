from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.core.clock import FakeClock
from sigcup.ops.flow_intel import SweepRecord
from sigcup.ops.leader_intel import (
    Interval,
    LeaderIntel,
    LeaderIntelConfig,
    analyze,
    attribute_sweeps,
    fit_holdings,
    load_csv_dir,
    ols,
)

T0 = datetime(2026, 10, 1, 17, 0, tzinfo=UTC)


def test_ols_exact() -> None:
    x = [[1.0, 2.0, 3.0, 4.0], [1.0, 0.0, 1.0, 0.0]]
    y = [2 * a - 3 * b for a, b in zip(*x, strict=True)]
    res = ols(x, y)
    assert res is not None
    beta, _, r2 = res
    assert beta == pytest.approx([2.0, -3.0])
    assert r2 == pytest.approx(1.0)


def synth_snapshots(seed: int = 1, n: int = 40) -> tuple[list[dict[str, Any]], list[datetime],
                                                         list[dict[str, float]]]:
    """Leader A: long 50k YES on ex 1, short (NO) 30k YES-eq on ex 2; trades sometimes.
    Leader B: holds nothing, P&L flat except for trading jumps."""
    rng = random.Random(seed)
    marks = {"1": 0.30, "2": 0.60, "3": 0.50}
    pnl = {"A": 0.0, "B": 0.0}
    trades = {"A": 0, "B": 0}
    rows_by_t: list[dict[str, Any]] = []
    times: list[datetime] = []
    mark_series: list[dict[str, float]] = []
    for i in range(n):
        if i:
            dm = {ex: rng.gauss(0, 0.01) for ex in marks}
            for ex in marks:
                marks[ex] += dm[ex]
            pnl["A"] += 50_000 * dm["1"] - 30_000 * dm["2"] + rng.gauss(0, 20)
            if i % 5 == 0:  # trading intervals: jump
                trades["A"] += 3
                pnl["A"] += 5_000
                trades["B"] += 1
                pnl["B"] += 2_000
        t = T0 + timedelta(minutes=2 * i)
        times.append(t)
        mark_series.append(dict(marks))
        rows_by_t.append({
            "A": {"rank": 1, "profileId": "pA", "username": "calm-badger", "pnl": pnl["A"],
                  "tradesCount": trades["A"], "volume": 1e5},
            "B": {"rank": 2, "profileId": "pB", "username": "bright-badger", "pnl": pnl["B"],
                  "tradesCount": trades["B"], "volume": 1e5},
        })
    return rows_by_t, times, mark_series


def build_li(**kw: Any) -> LeaderIntel:
    rows, times, marks = synth_snapshots()
    li = LeaderIntel(clock=FakeClock(times[-1]), **kw)
    sweeps = [
        SweepRecord(f"s{i}", "1077", "m", "buy", times[i] - timedelta(seconds=30),
                    times[i] - timedelta(seconds=29), 100_000, 0.4, 0.99, 0.9, (), 0.01,
                    5_000, 0, 0)
        for i in range(5, len(times), 5)
    ]
    for t, r, m in zip(times, rows, marks, strict=True):
        li.observe(t, r.values(), m, [s for s in sweeps if s.started_at <= t])
    return li


def test_leader_regression_recovers_holdings() -> None:
    li = build_li()
    pa = li.profile("pA")
    assert pa is not None and pa.fit is not None
    got = {h.exchange_id: h.shares for h in pa.fit.holdings}
    assert set(got) == {"1", "2"}
    assert got["1"] == pytest.approx(50_000, rel=0.05)
    assert got["2"] == pytest.approx(-30_000, rel=0.05)
    assert pa.fit.r2 > 0.95
    sides = {h.exchange_id: h.side for h in pa.fit.holdings}
    assert sides == {"1": "YES", "2": "NO"}
    assert all(h.t is not None and abs(h.t) > 5 for h in pa.fit.holdings)
    # Trading vs remarking split: 7 trading intervals x 5k
    assert pa.trading_pnl == pytest.approx(7 * 5_000, abs=2_000)


def test_flat_leader_has_no_holdings_and_sweep_catches() -> None:
    li = build_li()
    pb = li.profile("pB")
    assert pb is not None
    assert pb.fit is not None and pb.fit.holdings == ()
    assert pb.catches and pb.catches[0].exchange_id == "1077"
    assert pb.catches[0].side == "NO"  # buy sweeps are caught by YES sellers -> NO
    assert pb.catches[0].pnl == pytest.approx(7 * 2_000)
    assert pb.sweep_corr is not None and pb.sweep_corr > 0.9


def test_attribute_sweeps_split_by_gift() -> None:
    iv = Interval(T0, T0 + timedelta(minutes=2), 9_000, 2, 0, {})
    s1 = SweepRecord("a", "1", "m", "sell", T0 + timedelta(seconds=10), T0, 1, 0, 0, 0, (),
                     0.5, 2_000, 0, 0)
    s2 = SweepRecord("b", "2", "m", "buy", T0 + timedelta(seconds=20), T0, 1, 0, 0, 0, (),
                     0.5, 1_000, 0, 0)
    catches, _ = attribute_sweeps([iv], [s1, s2])
    d = {(c.exchange_id, c.side): c.pnl for c in catches}
    assert d == {("1", "YES"): pytest.approx(6_000), ("2", "NO"): pytest.approx(3_000)}


def test_fit_needs_enough_quiet_intervals() -> None:
    ivs = [Interval(T0, T0, 10.0, 0, 0, {"1": 0.01}) for _ in range(3)]
    fit = fit_holdings(ivs, LeaderIntelConfig(min_intervals=6))
    assert fit is not None and fit.holdings == ()


def test_flag_matching_and_report(tmp_path: Path) -> None:
    rows, times, marks = synth_snapshots()
    li = LeaderIntel(clock=FakeClock(times[-1]), report_dir=tmp_path,
                     labels=lambda ex: {"1077": "RI Senate R"}.get(ex))
    flagged = SweepRecord("f", "1077", "m", "buy", times[10] - timedelta(seconds=20),
                          times[10] - timedelta(seconds=19), 100_001, 0.99, 0.99, 0.99, (),
                          0.01, 5_000, 0, 0, ("just_placed_bucket_hit: 100,001 @ 0.990",))
    for t, r, m in zip(times, rows, marks, strict=True):
        li.observe(t, r.values(), m, [flagged] if t >= flagged.started_at else [])
    flags = li.flags()
    assert len(flags) == 1 and "calm-badger" in flags[0].suspects
    path = li.write_report()
    text = path.read_text()
    assert path.name == "leader-intel-2026-10-01.md"
    assert "calm-badger" in text and "RI Senate R (1077)" in text
    assert "Nate decides; no action taken" in text
    d = li.as_dict()
    assert d["leaders"][0]["username"] == "calm-badger" and d["flags"]


def test_observe_ignores_old_snapshots() -> None:
    li = LeaderIntel()
    assert li.observe(T0, [{"rank": 1, "profile_id": "p", "pnl": 1}], {})
    assert not li.observe(T0, [{"rank": 1, "profile_id": "p", "pnl": 2}], {})


def test_poll_once_from_snapshotter_latest() -> None:
    class Snap:
        def __init__(self, ts: datetime) -> None:
            self.ts = ts
            self.entries = [{"rank": 1, "profileId": "p", "pnl": 5.0, "tradesCount": 1}]

    holder: dict[str, Any] = {"s": None}
    li = LeaderIntel(snapshot_source=lambda: holder["s"])
    assert not li.poll_once()
    holder["s"] = Snap(T0)
    assert li.poll_once() and not li.poll_once()
    assert li.leaders()[0].pnl == 5.0


def test_offline_csv_analysis(tmp_path: Path) -> None:
    (tmp_path / "trades.csv").write_text(
        "ts,trade_id,exchange_id,market_id,price,quantity\n"
        "2026-10-01 17:34:27.100+00,a,1070,m,0.77,2000\n"
        "2026-10-01 17:34:27.200+00,b,1070,m,0.70,14000\n"
        "2026-10-01 17:34:27.300+00,c,1070,m,0.055,101785\n")
    (tmp_path / "books.csv").write_text(
        "ts,exchange_id,market_id,bids,asks\n"
        '2026-10-01 17:30:00+00,1070,m,"[[0.77, 2000], [0.055, 198000]]","[[0.88, 1000]]"\n')
    (tmp_path / "fvs.csv").write_text("ts,exchange_id,p\n2026-10-01 17:30:00+00,1070,0.87\n")
    (tmp_path / "leaderboard.csv").write_text(
        "ts,rank,profile_id,username,pnl,trades_count,volume\n"
        "2026-10-01 17:33:00+00,1,p,x,100,1,10\n"
        "2026-10-01 17:35:00+00,1,p,x,80000,2,20\n")
    data = load_csv_dir(tmp_path)
    res, li = analyze(data, clock=FakeClock(T0 + timedelta(hours=1)))
    assert len(res.sweeps) == 1 and res.sweeps[0].direction == "sell"
    assert res.buckets.best_competitor_bucket("1070", "bid") == (0.055, 198_000)
    p = li.profile("p")
    assert p is not None and p.catches and p.catches[0].side == "YES"
