"""Replay clocks, replay source, and an end-to-end score on real 2020 data."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from sigcup.core.models import Office
from sigcup.election.priors import NYT_TIMESERIES, Snapshot
from sigcup.election.replay import (
    NytReplaySource,
    ReplayRace,
    SteppedClock,
    TimeWarpClock,
    checkpoints,
    load_replay_races,
    render_report,
    run_replay,
)
from sigcup.election.results import ResultsHub, race_key

HAVE_DATA = NYT_TIMESERIES.exists()


def test_time_warp_clock() -> None:
    t = [100.0]
    start = datetime(2024, 11, 6, 0, 0, tzinfo=UTC)
    c = TimeWarpClock(start, speed=60, monotonic=lambda: t[0])
    assert c.now() == start
    t[0] += 10
    assert c.now() == start + timedelta(minutes=10)
    with pytest.raises(ValueError):
        TimeWarpClock(start, speed=0)


def _rr() -> ReplayRace:
    t0 = datetime(2024, 11, 6, 1, 0, tzinfo=UTC)
    snaps = (Snapshot("a", 100, 60, 40), Snapshot("b", 1000, 500, 500))
    return ReplayRace(
        rid=(2024, "PA", "Senate", 0, False),
        race=race_key(Office.SENATE, "PA"),
        snaps=snaps,
        times=(t0, t0 + timedelta(hours=1)),
        final_votes=1000,
        final_margin_d=0.0,
        expected_total=1000,
        winner="R",
    )


async def test_replay_source_serves_as_clock_passes() -> None:
    rr = _rr()
    clock = SteppedClock(rr.times[0] - timedelta(minutes=1))
    src = NytReplaySource([rr], clock, 2024)
    hub = ResultsHub([src], now=clock.now)
    assert await hub.poll_once(src) == []
    clock.set(rr.times[0])
    got = await hub.poll_once(src)
    assert (
        len(got) == 1
        and got[0].total_votes == 100
        and got[0].counted_fraction == pytest.approx(0.1)
    )
    assert await hub.poll_once(src) == []  # nothing new
    clock.set(rr.times[1] + timedelta(seconds=1))
    assert (await hub.poll_once(src))[0].total_votes == 1000


def test_checkpoints_cover_night_to_noon() -> None:
    cps = checkpoints(2024)
    labels = [lab for lab, _ in cps]
    assert labels[0] == "19:00 ET" and "+1d 12:00 ET" in labels
    assert cps[0][1] == datetime(2024, 11, 6, 0, 0, tzinfo=UTC)


@pytest.mark.skipif(not HAVE_DATA, reason="research data not present")
def test_load_replay_races_2020() -> None:
    races = load_replay_races(2020)
    labels = {r.race.label for r in races}
    assert "GA senate" in labels and "PA-08" in labels
    ga = next(r for r in races if r.race.label == "GA senate")
    assert ga.winner == "D"  # runoff override
    assert all(r.accepted and len(r.accepted) == len(r.snaps) for r in races)
    assert len(races) > 380


@pytest.mark.skipif(not HAVE_DATA, reason="research data not present")
def test_run_replay_2020_end_to_end() -> None:
    rep = run_replay(2020)
    full = next(v for v in rep.variants if v.name == "full model")
    prior = next(v for v in rep.variants if v.name == "prior only")
    noon = "+1d 12:00 ET"
    assert full.brier_close[noon] < prior.brier_close[noon]
    assert full.brier_all[noon] < 0.03
    n, wr = rep.hi_conf["00-12 ET (to cutoff)"]
    assert n > 1000 and wr > 0.97
    text = render_report(rep, "2026-10-01")
    assert "Brier by checkpoint" in text and "GA senate" in text
