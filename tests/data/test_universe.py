"""Title parsing and universe verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sigcup.core.models import Office, Party, RaceKey
from sigcup.data.universe import (
    STATE_CODES,
    TitleParseError,
    Universe,
    market_from_api,
    parse_title,
)

SNAPSHOT = Path(__file__).resolve().parents[2] / "data/snapshots/sig_markets_2026-10-01.json"


@pytest.mark.parametrize(
    ("title", "label", "office", "state", "district"),
    [
        ("Will the Democratic Party win the Texas Senate?", "D", Office.SENATE, "TX", None),
        ("Will the Republican Party win the Texas Senate?", "R", Office.SENATE, "TX", None),
        ("Will the Republican Party win the New Hampshire Governor?", "R", Office.GOVERNOR,
         "NH", None),
        ("Will the Democratic Party win the West Virginia Senate?", "D", Office.SENATE, "WV",
         None),
        ("Will the Democratic Party win the AZ-06 House race?", "D", Office.HOUSE, "AZ", 6),
        ("Will the Republican Party win the NY-17 House race?", "R", Office.HOUSE, "NY", 17),
        ("Will the Republican Party win the AK-AL House race?", "R", Office.HOUSE, "AK", 0),
        ("Will the Democratic Party win the U.S. House?", "D", Office.CHAMBER, "US-HOUSE", None),
        ("Will the Republican Party win the U.S. Senate?", "R", Office.CHAMBER, "US-SENATE",
         None),
        ("Will the Independent Party win the Nebraska Senate?", "I", Office.SENATE, "NE", None),
        ("Will the Independent Party win the Rhode Island Governor?", "I", Office.GOVERNOR,
         "RI", None),
    ],
)
def test_parse_templates(
    title: str, label: str, office: Office, state: str, district: int | None
) -> None:
    p = parse_title(title)
    assert p.party_label == label
    assert p.race == RaceKey(office=office, state=state, district=district)
    assert p.party == {"D": Party.DEM, "R": Party.REP, "I": None}[label]


@pytest.mark.parametrize(
    "title",
    [
        "Will the Green Party win the Texas Senate?",
        "Will the Democratic Party win the Texass Senate?",
        "Will the Democratic Party win the Texas Senate",  # no ?
        "Will the Democratic Party win the Texas Senate special?",
        "Will the Democratic Party win the Texas Attorney General?",
        "Will the Democratic Party win the ZZ-01 House race?",
        "Will the Democratic Party win the TX-1 House race?",
        "Will the Democratic Party win the TX-001 House race?",
        "Will the Independent Party win the U.S. Senate?",
        "Will the democratic Party win the Texas Senate?",
        "Will the Democratic Party win the District of Columbia Governor?",
        "",
    ],
)
def test_parse_failures_never_guess(title: str) -> None:
    with pytest.raises(TitleParseError):
        parse_title(title)


def test_state_table_complete() -> None:
    assert len(STATE_CODES) == 50
    assert len(set(STATE_CODES.values())) == 50


def _raw(mid: str, title: str, ex: str, composite: bool = False) -> dict[str, object]:
    return {
        "id": mid, "title": title, "status": "open", "isComposite": composite,
        "isMultiOutcome": False, "settlementDate": "2026-11-04T17:00:00.000Z",
        "settledWith": None, "categories": ["Election Outcome"],
        "exchanges": [{"id": ex, "option": "YES", "latestPrice": None, "initialPrice": 0.5}],
    }


def test_market_from_api_and_failure_is_recorded() -> None:
    ok = market_from_api(_raw("1", "Will the Democratic Party win the Iowa Senate?", "10"))
    assert ok.market.party is Party.DEM and ok.market.race is not None
    assert ok.exchange is not None and ok.exchange.exchange_id == "10"
    bad = market_from_api(_raw("2", "Will the Democratic Party win Iowa?", "11"))
    assert bad.market.race is None and bad.parse_error


def test_verify_report_synthetic() -> None:
    u = Universe.from_raw(
        [
            _raw("1", "Will the Democratic Party win the Iowa Senate?", "10"),
            _raw("2", "Will the Republican Party win the Iowa Senate?", "11"),
            _raw("3", "Will the Republican Party win the IA-01 House race?", "12"),
            _raw("4", "Will the Independent Party win the Iowa Senate?", "13"),
            _raw("5", "nonsense", "14"),
        ],
        [{"id": "r1", "nodes": [{"marketId": "1"}, {"marketId": "2"}]}],
    )
    rep = u.verify_report()
    assert rep["total_markets"] == 5 and rep["parsed"] == 4
    assert rep["races_missing_D_or_R"] == ["IA-01"]
    assert rep["races_with_independent_market"] == ["IA senate"]
    assert rep["markets_with_relationship_links"] == ["1", "2"]
    assert len(rep["parse_failures"]) == 1
    assert rep["duplicate_race_party"] == []


@pytest.mark.skipif(not SNAPSHOT.exists(), reason="live snapshot not present")
def test_live_snapshot_parses_fully() -> None:
    u = Universe.from_snapshot(SNAPSHOT)
    rep = u.verify_report()
    assert rep["total_markets"] == 237
    assert rep["parse_failures"] == []
    assert rep["duplicate_race_party"] == []
    assert rep["markets_not_single_exchange"] == []
    # every exchange id unique
    ids = [e.exchange_id for m in u.markets for e in m.market.exchanges]
    assert len(ids) == len(set(ids))
    raw = json.loads(SNAPSHOT.read_text())
    assert len(raw["markets"]) == 237
