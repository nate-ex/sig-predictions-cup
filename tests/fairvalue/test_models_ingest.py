"""Forecast-model file ingest (models_ingest.py)."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from sigcup.core.models import Office, Party
from sigcup.fairvalue.models_ingest import (
    ADAPTER_GENERIC,
    ADAPTER_SILVER,
    ADAPTER_SPLIT,
    ModelStore,
    detect_adapter,
    norm_district,
    parse_as_of,
    parse_file,
    parse_probability,
    parse_race_label,
)


def write(p: Path, text: str) -> Path:
    p.write_text(text.strip() + "\n", encoding="utf-8")
    return p


def test_race_labels() -> None:
    assert parse_race_label("AZ-06") == (Office.HOUSE, "AZ", 6)
    assert parse_race_label("az06") == (Office.HOUSE, "AZ", 6)
    assert parse_race_label("WY-AL") == (Office.HOUSE, "WY", 0)
    assert parse_race_label("TX-Sen") == (Office.SENATE, "TX", None)
    assert parse_race_label("Texas Senate") == (Office.SENATE, "TX", None)
    assert parse_race_label("New Hampshire Governor") == (Office.GOVERNOR, "NH", None)
    assert parse_race_label("GA-Gov") == (Office.GOVERNOR, "GA", None)
    assert parse_race_label("Senate control") == (Office.CHAMBER, "US-SENATE", None)
    assert parse_race_label("US-HOUSE") == (Office.CHAMBER, "US-HOUSE", None)
    assert parse_race_label("ZZ-01") is None
    assert parse_race_label("garbage") is None


def test_probability_parsing() -> None:
    assert parse_probability("0.31", False) == 0.31
    assert parse_probability("31%", False) == pytest.approx(0.31)
    assert parse_probability("31", True) == pytest.approx(0.31)
    assert parse_probability("1", True) == pytest.approx(0.01)  # percent column
    assert parse_probability("<1%", False) == 0.005
    assert parse_probability(">99%", False) == 0.995
    assert parse_probability("1.5", False) is None
    assert parse_probability("NA", False) is None
    assert parse_probability("", False) is None


def test_misc_normalizers() -> None:
    assert norm_district("AL") == 0
    assert norm_district("06") == 6
    assert norm_district("AZ-06") == 6
    assert norm_district("") is None
    assert norm_district("x") == "bad"
    assert parse_as_of("2026-10-01") == datetime(2026, 10, 1, tzinfo=UTC)
    assert parse_as_of("10/01/2026") == datetime(2026, 10, 1, tzinfo=UTC)
    assert parse_as_of("nope") is None
    assert detect_adapter("silver_bulletin_2026-10-01.csv") == ADAPTER_SILVER
    assert detect_adapter("sb_house.csv") == ADAPTER_SILVER
    assert detect_adapter("split_ticket_senate.csv") == ADAPTER_SPLIT
    assert detect_adapter("the-argument-house.csv") == ADAPTER_SPLIT
    assert detect_adapter("economist.csv") == ADAPTER_GENERIC


def test_generic_long_csv(tmp_path: Path) -> None:
    f = write(
        tmp_path / "economist.csv",
        """
race,state,office,district,party,probability,as_of
TX Senate,TX,senate,,D,0.31,2026-10-01
TX Senate,TX,senate,,R,0.69,2026-10-01
AZ-06,AZ,house,6,R,54%,2026-10-01T09:00:00-04:00
,AZ,house,AL,D,0.40,2026-10-01
,NY,governor,,Working Families,0.10,2026-10-01
,ZZ,senate,,D,0.5,2026-10-01
""",
    )
    res = parse_file(f)
    keys = {(p.office, p.state, p.district, p.party): p for p in res.points}
    assert keys[(Office.SENATE, "TX", None, Party.DEM)].p == 0.31
    assert keys[(Office.HOUSE, "AZ", 6, Party.REP)].p == pytest.approx(0.54)
    assert keys[(Office.HOUSE, "AZ", 0, Party.DEM)].p == 0.40
    assert all(p.model == "economist" for p in res.points)
    assert len(res.points) == 4  # third party silently skipped, ZZ errored
    assert len(res.errors) == 1 and "cannot identify race" in res.errors[0]
    az = keys[(Office.HOUSE, "AZ", 6, Party.REP)]
    assert az.as_of == datetime(2026, 10, 1, 13, 0, tzinfo=UTC)


def test_wide_percent_file_with_filename_office_and_date(tmp_path: Path) -> None:
    f = write(
        tmp_path / "split_ticket_house_2026-09-30.csv",
        """
District,Dem Win %,Rep Win %,Margin
AZ-06,46,54,R+1.2
NY-17,61.5,38.5,D+3
CA-13,1,99,R+20
""",
    )
    res = parse_file(f)
    assert not res.errors
    by = {(p.state, p.district, p.party): p for p in res.points}
    assert by[("AZ", 6, Party.DEM)].p == pytest.approx(0.46)
    assert by[("CA", 13, Party.DEM)].p == pytest.approx(0.01)  # '1' in a % column
    assert all(p.model == "split_ticket" for p in res.points)
    assert all(p.office is Office.HOUSE for p in res.points)
    assert all(p.as_of == datetime(2026, 9, 30, tzinfo=UTC) for p in res.points)


def test_wide_state_rows_need_office(tmp_path: Path) -> None:
    f = write(tmp_path / "silver_senate.csv", "state,dem_win_prob\nMaine,0.55\nOhio,0.2\n")
    res = parse_file(f)
    assert {(p.office, p.state) for p in res.points} == {
        (Office.SENATE, "ME"),
        (Office.SENATE, "OH"),
    }
    assert all(p.model == "silver_bulletin" for p in res.points)
    g = write(tmp_path / "mixed.csv", "state,dem_win_prob\nMaine,0.55\n")
    assert parse_file(g).errors == ["mixed.csv:2: no office"]


def test_pair_sum_sanity_drops_race(tmp_path: Path) -> None:
    f = write(
        tmp_path / "x.csv",
        "race,dem,rep,as_of\nTX-Sen,0.7,0.7,2026-10-01\nOH-Sen,0.4,0.6,2026-10-01\n",
    )
    res = parse_file(f)
    assert {p.state for p in res.points} == {"OH"}
    assert any("D + R" in e for e in res.errors)


def test_unusable_headers(tmp_path: Path) -> None:
    f = write(tmp_path / "bad.csv", "foo,bar\n1,2\n")
    res = parse_file(f)
    assert not res.points and "no probability columns" in res.errors[0]


def test_mtime_fallback_for_as_of(tmp_path: Path) -> None:
    f = write(tmp_path / "nodate.csv", "race,dem\nTX-Sen,0.3\n")
    ts = datetime(2026, 9, 29, 12, tzinfo=UTC).timestamp()
    os.utime(f, (ts, ts))
    (pt,) = parse_file(f).points
    assert pt.as_of == datetime(2026, 9, 29, 12, tzinfo=UTC)


def test_store_reload_latest_per_model_and_missing_dir(tmp_path: Path) -> None:
    missing = ModelStore(tmp_path / "nope")
    assert missing.maybe_reload() is True and len(missing) == 0
    assert missing.maybe_reload() is False

    st = ModelStore(tmp_path)
    assert st.maybe_reload() is True and len(st) == 0
    write(
        tmp_path / "a.csv",
        "race,dem,as_of,model\nTX-Sen,0.30,2026-09-30,m\nTX-Sen,0.35,2026-10-01,m\n",
    )
    assert st.maybe_reload() is True
    (pt,) = st.points(Office.SENATE, "TX", None, Party.DEM)
    assert pt.p == 0.35  # latest as_of wins
    assert st.maybe_reload() is False  # unchanged
    write(tmp_path / "b.csv", "race,dem,as_of,model\nTX-Sen,0.40,2026-10-01,other\n")
    assert st.maybe_reload() is True
    assert {p.model for p in st.points(Office.SENATE, "TX", None, Party.DEM)} == {"m", "other"}
    # district ignored for non-House lookups
    assert len(st.points(Office.SENATE, "TX", 3, Party.DEM)) == 2
    (tmp_path / "b.csv").unlink()
    assert st.maybe_reload() is True
    assert st.models() == {"m"}


def test_unreadable_file_does_not_break_store(tmp_path: Path) -> None:
    (tmp_path / "bin.csv").write_bytes(b"\xff\xfe\x00\x01garbage")
    write(tmp_path / "ok.csv", "race,dem,as_of\nTX-Sen,0.3,2026-10-01\n")
    st = ModelStore(tmp_path)
    st.maybe_reload()
    assert len(st.points(Office.SENATE, "TX", None, Party.DEM)) == 1
    assert st.errors
