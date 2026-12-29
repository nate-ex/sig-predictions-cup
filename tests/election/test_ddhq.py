"""DDHQ v4 race parser, API source (mocked), Votes Pro CSV parser."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from sigcup.core.models import Office
from sigcup.election.ddhq import DDHQApiSource, parse_ddhq_race, parse_votes_pro_csv
from sigcup.election.results import race_key


def ddhq_race(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "race_id": 9001,
        "test_data": False,
        "year": 2026,
        "state": "PA",
        "office": "House",
        "district": "7",
        "uncontested": False,
        "last_updated": "2026-11-04T02:15:00Z",
        "reporting_type": "estimated",
        "candidates": [
            {"cand_id": 1, "party_name": "Democratic", "first_name": "Susan", "last_name": "Wild"},
            {
                "cand_id": 2,
                "party_name": "Republican",
                "first_name": "Ryan",
                "last_name": "Mackenzie",
            },
            {"cand_id": 3, "party_name": "Libertarian", "first_name": "L", "last_name": "Other"},
        ],
        "topline_results": {
            "votes": {"1": 60_000, "2": 55_000, "3": 5_000},
            "total_votes": 120_000,
            "estimated_votes": {
                "estimated_votes_low": 280_000,
                "estimated_votes_mid": 300_000,
                "estimated_votes_high": 320_000,
            },
            "precincts": {"total": 300, "reporting": 150, "percent": 50.0},
            "called_candidates": [],
            "call_times": [],
        },
    }
    base.update(over)
    return base


def test_parse_race() -> None:
    r = parse_ddhq_race(ddhq_race())
    assert r is not None
    assert r.race == race_key(Office.HOUSE, "PA", 7)
    assert r.votes_by_party == {"D": 60_000, "R": 55_000, "O": 5_000}
    assert r.votes_by_candidate["Susan Wild"] == 60_000
    assert r.expected_total_votes == 300_000
    assert r.counted_fraction == pytest.approx(0.4)
    assert r.reporting_pct == 50.0
    assert r.timestamp.tzinfo is not None and r.timestamp.hour == 2


def test_counties_parsed() -> None:
    raw = ddhq_race(
        counties=[
            {
                "fips": "42077",
                "county": "Lehigh",
                "votes": {"1": 30_000, "2": 25_000},
                "estimated_votes": {"estimated_votes_mid": 150_000},
                "precincts": {"percent": 40.0},
            }
        ]
    )
    r = parse_ddhq_race(raw)
    assert r is not None and len(r.counties) == 1
    c = r.counties[0]
    assert c.fips == "42077" and c.votes_by_party == {"D": 30_000, "R": 25_000}
    assert c.expected_vote_pct == pytest.approx(100 * 55_000 / 150_000)


def test_test_data_and_uncontested_dropped() -> None:
    assert parse_ddhq_race(ddhq_race(test_data=True)) is None
    assert parse_ddhq_race(ddhq_race(uncontested=True)) is None
    assert parse_ddhq_race(ddhq_race(office="State Senate")) is None


def test_call_parsed() -> None:
    raw = ddhq_race()
    raw["topline_results"]["called_candidates"] = [2]
    r = parse_ddhq_race(raw)
    assert r is not None and r.called_party == "R"


async def test_api_source_token_and_pagination() -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(f"{req.method} {req.url.path} {req.url.params.get('page', '')}")
        if req.url.path == "/api/v4/oauth/token":
            body = json.loads(req.content)
            assert body["grant_type"] == "client_credentials"
            return httpx.Response(
                200, json={"access_token": "tok", "expires_in": 3600, "token_type": "Bearer"}
            )
        assert req.headers["Authorization"] == "Bearer tok"
        page = int(req.url.params["page"])
        data = [ddhq_race(race_id=page, district=str(page))]
        if page == 2:
            data.append(ddhq_race(test_data=True))
        return httpx.Response(
            200,
            json={
                "data": data,
                "total_pages": 2,
                "page": page,
                "next_page_url": "x" if page == 1 else None,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
        src = DDHQApiSource(
            client=c, client_id="id-1234567890", client_secret="secret-123456", offices=["House"]
        )
        out = await src.fetch()
    assert [r.race.district for r in out] == [1, 2]
    assert seen[0] == "POST /api/v4/oauth/token "
    assert sum(s.startswith("POST") for s in seen) == 1  # token reused


def test_votes_pro_csv() -> None:
    text = (
        "timestamp,state,office,district,candidate,party,votes,estimated_votes\n"
        "2026-11-04T01:00:00Z,GA,Senate,,Ossoff,DEM,1000,5000000\n"
        "2026-11-04T01:00:00Z,GA,Senate,,Collins,REP,900,5000000\n"
        "2026-11-04T02:00:00Z,GA,Senate,,Ossoff,DEM,2000,5000000\n"
        "2026-11-04T02:00:00Z,GA,Senate,,Collins,REP,2100,5000000\n"
        "2026-11-04T02:00:00Z,GA,Dogcatcher,,X,REP,1,\n"
    )
    out = parse_votes_pro_csv(text)
    assert len(out) == 2
    assert out[0].timestamp < out[1].timestamp
    assert out[1].votes_by_party == {"D": 2000, "R": 2100}
    assert out[1].expected_total_votes == 5_000_000
