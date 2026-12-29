"""Paper replay harness: synthetic night end to end (no research data needed), plus a
real-data smoke run when the research pull is present."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from sigcup.core.models import MAX_PRICE, MIN_PRICE, Office, Party, Side, is_on_tick
from sigcup.election.model import PreElectionPrior, RaceModel
from sigcup.election.paper_replay import (
    PaperReplayConfig,
    _Ctx,
    build_rows,
    headline_p,
    make_book,
    render_report,
    run_paper_replay,
)
from sigcup.election.priors import NYT_TIMESERIES, Snapshot
from sigcup.election.replay import ReplayRace, SwingTimeline
from sigcup.election.results import race_key
from tests.election.helpers import T0, flat_priors

HAVE_DATA = NYT_TIMESERIES.exists()
BLUE_LATE = race_key(Office.SENATE, "PA")
SAFE_R = race_key(Office.SENATE, "OH")


def _race(rk, margins: list[tuple[float, float]], final_votes: int, winner: str,
          rid_state: str) -> ReplayRace:
    """margins: (minutes after T0, counted share, D margin) -> snapshots."""
    snaps, times = [], []
    for k, (c, m) in enumerate(margins):
        v = int(final_votes * c)
        d = v * (1 + m / 100) / 2
        r = v - d
        t = T0 + timedelta(minutes=30 * (k + 1))
        snaps.append(Snapshot(t.strftime("%Y-%m-%dT%H:%M:%SZ"), v, d, r))
        times.append(t)
    fm = margins[-1][1]
    return ReplayRace(
        rid=(2024, rid_state, "Senate", 0, False), race=rk, snaps=tuple(snaps),
        times=tuple(times), final_votes=final_votes, final_margin_d=fm,
        expected_total=final_votes, winner=winner,
        accepted=tuple(range(len(snaps))), suspect=tuple(False for _ in snaps),
    )


def synthetic_ctx(cfg: PaperReplayConfig) -> _Ctx:
    # PA counts R-first: R leads by 6 at 40%, by 3 at 60%, D wins by 2.
    pa = _race(BLUE_LATE, [(0.2, -8.0), (0.4, -6.0), (0.6, -3.0), (0.8, 0.0), (1.0, 2.0)],
               1_000_000, "D", "PA")
    oh = _race(SAFE_R, [(0.3, -12.0), (0.6, -10.0), (1.0, -9.0)], 800_000, "R", "OH")
    priors = flat_priors(lean=0.0, sd=3.0, state_rows={"PA": 10.0})
    model = RaceModel(priors)
    pre = {BLUE_LATE: PreElectionPrior(1.0, 5.0, "test"), SAFE_R: PreElectionPrior(-8.0, 5.0)}
    grid = [T0 + timedelta(minutes=5 * k) for k in range(12 * 4)]
    races = [pa, oh]
    return _Ctx(
        year=2024, races=races, pre=pre, full=model, nolean=model, swing=SwingTimeline(),
        grid=grid, cutoff=T0 + timedelta(hours=17),
        prior_p={r.race: model.project(r.race, None, pre[r.race]).p_d for r in races},
    )


def test_make_book_on_tick_and_ordered() -> None:
    cfg = PaperReplayConfig(half_spread=0.02, levels=3, depth=100)
    for mid in (0.0, 0.003, 0.37, 0.5, 0.991, 1.0):
        b = make_book("1", "m", mid, cfg, T0)
        assert b.bids and b.asks
        assert all(is_on_tick(lv.price) for lv in [*b.bids, *b.asks])
        assert b.bids[0].price < b.asks[0].price
        assert [lv.price for lv in b.bids] == sorted((lv.price for lv in b.bids), reverse=True)
        assert all(MIN_PRICE <= lv.price <= MAX_PRICE for lv in [*b.bids, *b.asks])


def test_headline_crowd_follows_current_margin() -> None:
    cfg = PaperReplayConfig()
    ctx = synthetic_ctx(cfg)
    pa = ctx.races[0]
    assert headline_p(pa, None, 0.6) == 0.6
    p40 = headline_p(pa, 1, 0.6)  # R +6 at 40%: the crowd likes R
    assert p40 < 0.5


def test_build_rows_two_legs_per_race() -> None:
    ctx = synthetic_ctx(PaperReplayConfig())
    rows, by_ex = build_rows(ctx.races)
    assert len(rows) == 4 and len(by_ex) == 4
    assert {r.party for r in rows} == {Party.DEM, Party.REP}
    assert all(r.tradable for r in rows)


def test_synthetic_night_profits_on_blue_late_and_settles_exactly() -> None:
    cfg = PaperReplayConfig(scenario="headline", n_sources=2, lag_min=10, step_min=5)
    ctx = synthetic_ctx(cfg)
    r = asyncio.run(run_paper_replay(2024, cfg, ctx=ctx))
    assert r.paper_modes == {"paper"}
    assert r.fills, (r.skipped, r.rejections)
    pa_fills = [f for f in r.fills if f.race_label == BLUE_LATE.label]
    assert pa_fills
    # the late count is blue: most PA money goes pro-D (D-YES or R-NO) while R leads
    pro_d = sum(f.qty * f.price for f in pa_fills if (f.party == "D") == (f.side is Side.YES))
    assert pro_d > 0.5 * sum(f.qty * f.price for f in pa_fills)
    early = [f for f in pa_fills if f.t < T0 + timedelta(minutes=95)]  # R still leads
    assert early and all((f.party == "D") == (f.side is Side.YES) for f in early)
    # settlement: P&L = winning shares - cost, summed over positions
    exp = 0.0
    for key, p in r.positions.items():
        won = p.wins(ctx.races[0].winner if p.race == BLUE_LATE else ctx.races[1].winner)
        exp += (p.qty if won else 0.0) - p.cost
        assert r.race_pnl[key] == pytest.approx((p.qty if won else 0.0) - p.cost)
    assert r.pnl == pytest.approx(exp)
    assert r.pnl > 0
    assert r.cost == pytest.approx(sum(f.qty * f.price for f in r.fills))
    md = render_report([r], "2026-10-01")
    assert "PAPER ONLY" in md and "headline" in md


def test_latency_crowd_with_zero_lag_never_trades() -> None:
    cfg = PaperReplayConfig(scenario="latency", n_sources=2, lag_min=0)
    r = asyncio.run(run_paper_replay(2024, cfg, ctx=synthetic_ctx(cfg)))
    assert r.fills == [] and r.pnl == 0.0


def test_replay_is_deterministic() -> None:
    cfg = PaperReplayConfig(scenario="headline", n_sources=2)
    a = asyncio.run(run_paper_replay(2024, cfg, ctx=synthetic_ctx(cfg)))
    b = asyncio.run(run_paper_replay(2024, cfg, ctx=synthetic_ctx(cfg)))
    assert [(f.exchange_id, f.qty, f.price) for f in a.fills] == [
        (f.exchange_id, f.qty, f.price) for f in b.fills]
    assert a.pnl == b.pnl


@pytest.mark.skipif(not HAVE_DATA, reason="research data not present")
def test_real_2020_headline_smoke() -> None:
    from sigcup.election.paper_replay import build_context

    cfg = PaperReplayConfig(scenario="headline", n_sources=1)
    ctx = build_context(2020, cfg)
    assert ctx.races and ctx.grid[-1] < ctx.cutoff
    r = asyncio.run(run_paper_replay(2020, cfg, ctx=ctx))
    assert r.paper_modes <= {"paper"}
    assert r.cost <= cfg.sweep.max_total_cost + 1e-6
