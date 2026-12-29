"""Clarity detail.xml parser (real WV 2024 export) and the polling source."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx
import pytest

from sigcup.core.models import Office
from sigcup.election.clarity import (
    ClaritySource,
    contest_to_race,
    parse_clarity_detail_xml,
    parse_clarity_timestamp,
    unzip_detail_xml,
)
from sigcup.election.results import race_key

FIX = Path(__file__).parent / "fixtures" / "clarity_wv_2024_general_detail.xml"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("U.S. SENATOR", race_key(Office.SENATE, "WV")),
        ("United States Senator", race_key(Office.SENATE, "WV")),
        (
            "U.S. HOUSE OF REPRESENTATIVES, 1st Congressional District",
            race_key(Office.HOUSE, "WV", 1),
        ),
        ("U.S. Representative District 3", race_key(Office.HOUSE, "WV", 3)),
        ("Representative in Congress District 12", race_key(Office.HOUSE, "WV", 12)),
        ("U.S. Representative At-Large", race_key(Office.HOUSE, "WV", None)),
        ("GOVERNOR", race_key(Office.GOVERNOR, "WV")),
        ("Governor and Lieutenant Governor", race_key(Office.GOVERNOR, "WV")),
        ("STATE SENATOR, 1st Senatorial District", None),
        ("LIEUTENANT GOVERNOR", None),
        ("HOUSE OF DELEGATES, 1st District", None),
        ("SECRETARY OF STATE", None),
    ],
)
def test_contest_mapping(text: str, expected: object) -> None:
    assert contest_to_race(text, "WV") == expected


def test_timestamp_parse() -> None:
    ts = parse_clarity_timestamp("11/5/2024 9:15:00 PM EST")
    assert ts.utcoffset() is not None and ts.hour == 21
    assert (
        parse_clarity_timestamp("11/5/2024 9:15:00 PM CST").utcoffset().total_seconds() == -6 * 3600
    )  # type: ignore[union-attr]


def test_parse_real_wv_2024() -> None:
    races = {r.race: r for r in parse_clarity_detail_xml(FIX.read_bytes(), "WV")}
    assert set(races) == {
        race_key(Office.SENATE, "WV"),
        race_key(Office.HOUSE, "WV", 1),
        race_key(Office.HOUSE, "WV", 2),
        race_key(Office.GOVERNOR, "WV"),
    }
    sen = races[race_key(Office.SENATE, "WV")]
    assert sen.votes_by_candidate["JIM JUSTICE"] == 514_079
    assert sen.candidate_party["JIM JUSTICE"] == "R"
    assert sen.r_votes == 514_079
    assert sen.margin_d == pytest.approx(-42.48, abs=0.05)
    assert sen.reporting_pct == 100.0
    assert len(sen.counties) == 55
    assert sum(c.total_votes for c in sen.counties) == sen.total_votes
    assert sen.expected_vote_pct is None  # Clarity has no expected-vote estimate
    assert sen.timestamp.year == 2024 and sen.timestamp.tzinfo is not None


def test_county_fips_mapping_and_bad_contest_skipped() -> None:
    xml = FIX.read_bytes()
    races = parse_clarity_detail_xml(xml, "WV", county_fips={"Kanawha": "54039"})
    sen = next(r for r in races if r.race.office is Office.SENATE)
    assert next(c for c in sen.counties if c.name == "Kanawha").fips == "54039"
    broken = xml.replace(b'totalVotes="514079"', b'totalVotes="n/a"', 1)
    left = parse_clarity_detail_xml(broken, "WV")
    assert len(left) == 3  # only the broken contest is dropped


def test_expected_votes_mapping() -> None:
    k = race_key(Office.SENATE, "WV")
    races = {
        r.race: r
        for r in parse_clarity_detail_xml(
            FIX.read_bytes(), "WV", expected_total_votes={k: 1_000_000}
        )
    }
    assert races[k].counted_fraction == pytest.approx(races[k].total_votes / 1_000_000)


def _zip(xml: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("detail.xml", xml)
    return buf.getvalue()


def test_unzip_requires_detail() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("summary.csv", "x")
    with pytest.raises(ValueError):
        unzip_detail_xml(buf.getvalue())


async def test_clarity_source_downloads_only_on_new_version() -> None:
    calls: list[str] = []
    zipped = _zip(FIX.read_bytes())

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        if req.url.path.endswith("current_ver.txt"):
            return httpx.Response(200, text="356048\n")
        if req.url.path.endswith("detailxml.zip"):
            return httpx.Response(200, content=zipped)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
        src = ClaritySource("wv", "122766", client=c, poll_interval_s=1)
        assert src.poll_interval_s == 30.0  # politeness floor
        first = await src.fetch()
        assert len(first) == 4 and first[0].source == "clarity:WV"
        assert await src.fetch() == []
    assert calls == [
        "/WV/122766/current_ver.txt",
        "/WV/122766/356048/reports/detailxml.zip",
        "/WV/122766/current_ver.txt",
    ]


async def test_clarity_source_rejects_garbage_version() -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text="<html>blocked</html>"))
    ) as c:
        with pytest.raises(ValueError):
            await ClaritySource("WV", "1", client=c).fetch()
