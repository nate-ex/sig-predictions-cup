"""2022 replay scaffold: Votes Pro CSV -> NYT-schema timeseries -> replay machinery."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from sigcup.core.models import Office
from sigcup.election.ddhq import VotesProColumns
from sigcup.election.model import RaceModel
from sigcup.election.priors import load_nyt_timeseries
from sigcup.election.replay import ELECTION_DAY, RESEARCH, load_replay_races
from sigcup.election.replay2022 import (
    ImportReport,
    VotesProFormatError,
    check_header,
    import_votes_pro_dir,
    parse_export,
    to_timeseries_rows,
)
from sigcup.election.results import race_key
from tests.election.helpers import flat_priors

HEADER = "timestamp,state,office,district,candidate,party,votes,estimated_votes\n"


def drop(ts: str, st: str, off: str, dist: str, d: int, r: int, o: int = 0,
         ev: int = 1_000_000) -> str:
    rows = [f"{ts},{st},{off},{dist},Dem Cand,Democratic,{d},{ev}",
            f"{ts},{st},{off},{dist},Rep Cand,Republican,{r},{ev}"]
    if o:
        rows.append(f"{ts},{st},{off},{dist},Lib Cand,Libertarian,{o},{ev}")
    return "\n".join(rows) + "\n"


PA_CSV = (
    HEADER
    + drop("2022-11-09T01:00:00Z", "PA", "Senate", "", 200_000, 260_000, 5_000)
    + drop("2022-11-09T03:00:00Z", "PA", "Senate", "", 400_000, 420_000, 9_000)
    + drop("2022-11-09T08:00:00Z", "PA", "Senate", "", 520_000, 470_000, 12_000)
    + drop("2022-11-08T21:30:00-05:00", "AK", "House", "AL", 50_000, 45_000)
    + drop("2022-11-09T06:00:00Z", "AK", "House", "AL", 90_000, 80_000)
    + drop("2022-11-09T04:00:00", "OH", "Senate", "", 1, 1)  # naive time: dropped
)


def test_check_header() -> None:
    assert check_header(HEADER.strip().split(",")) == []
    assert check_header(["ts", "state"]) != []
    with pytest.raises(VotesProFormatError):
        parse_export("ts,state\n1,2\n")


def test_parse_export_drops_naive_times_and_maps_at_large() -> None:
    rep = ImportReport()
    res = parse_export(PA_CSV, report=rep)
    assert rep.dropped_naive_ts == 2
    races = {r.race for r in res}
    assert races == {race_key(Office.SENATE, "PA"), race_key(Office.HOUSE, "AK", 1)}
    ak = [r for r in res if r.race.office is Office.HOUSE]
    assert ak[0].timestamp == datetime(2022, 11, 9, 2, 30, tzinfo=UTC)  # offset honoured
    pa = sorted((r for r in res if r.race.office is Office.SENATE), key=lambda r: r.timestamp)
    assert pa[-1].d_votes == 520_000 and pa[-1].expected_total_votes == 1_000_000


def test_increment_mode_cumulates() -> None:
    inc = (HEADER + drop("2022-11-09T01:00:00Z", "PA", "Senate", "", 100, 150)
           + drop("2022-11-09T02:00:00Z", "PA", "Senate", "", 50, 10))
    res = parse_export(inc, cumulative=False)
    last = max(res, key=lambda r: r.timestamp)
    assert last.d_votes == 150 and last.r_votes == 160


def test_custom_columns() -> None:
    cols = VotesProColumns(timestamp="time", votes="vote_count")
    text = PA_CSV.replace("timestamp", "time", 1).replace(",votes,", ",vote_count,", 1)
    assert len(parse_export(text, cols)) == len(parse_export(PA_CSV))


def test_timeseries_rows_monotonic_and_schema() -> None:
    res = parse_export(PA_CSV)
    # a corrected drop that lowers the total is dropped from the replay series
    res.append(res[-1].model_copy(update={
        "timestamp": datetime(2022, 11, 9, 23, tzinfo=UTC), "total_votes": 10}))
    rep = ImportReport()
    rows = to_timeseries_rows(res, 2022, rep)
    assert rep.dropped_non_monotonic == 1 and rep.races == 2
    assert set(rows[0]) >= {"year", "state", "office", "district", "special", "ts", "votes",
                            "d", "r"}
    assert all(r["ts"].endswith("Z") for r in rows)


def test_import_dir_feeds_existing_replay(tmp_path: Path) -> None:
    src = tmp_path / "ddhq_2022"
    src.mkdir()
    (src / "pa.csv").write_text(PA_CSV)
    out = tmp_path / "ts.csv"
    rep = import_votes_pro_dir(src, out)
    assert rep.files == 1 and rep.races == 2 and rep.snapshots == 5
    series = load_nyt_timeseries(out, years=[2022])
    assert len(series) == 2
    races = load_replay_races(2022, path=out, guard=True)
    pa = next(r for r in races if r.race == race_key(Office.SENATE, "PA"))
    assert pa.winner == "D" and pa.final_margin_d > 0
    model = RaceModel(flat_priors(lean=0.0, sd=5.0, state_rows={"PA": 8.0}))
    pr = model.project(pa.race, pa.result(1, "replay:ddhq2022"))
    assert pr.method == "count" and 0.0 < pr.p_d < 1.0
    assert 2022 in ELECTION_DAY


def test_import_dir_empty_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        import_votes_pro_dir(tmp_path, tmp_path / "x.csv")


@pytest.mark.skipif(not (RESEARCH / "raw/538/us_senate_elections.csv").exists(),
                    reason="research data not present")
def test_2022_pre_election_priors_from_538() -> None:
    from sigcup.election.replay import load_pre_election_priors

    pre = load_pre_election_priors(2022)
    pa = pre[race_key(Office.SENATE, "PA")]
    assert "2022-11-08" in pa.source and -10 < pa.margin_d < 10
    assert race_key(Office.GOVERNOR, "AZ") in pre
    assert sum(1 for k in pre if k.office is Office.HOUSE) > 300
