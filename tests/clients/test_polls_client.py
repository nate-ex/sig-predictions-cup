"""VoteHub polls client: parsing (real recorded sample), race mapping, party toplines,
new-release detection, cadence."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

import httpx
import pytest

from sigcup.clients.polls_client import (
    CandidateDirectory,
    PollReleased,
    VoteHubPollsClient,
    parse_poll,
    race_for_poll,
    to_event,
    toplines,
)
from sigcup.core.bus import EventBus
from sigcup.core.clock import FakeClock
from sigcup.core.models import Office, Party, RaceKey, Semantics, Source
from sigcup.data.mapping import ExternalContract
from tests.clients.fakes import fixture

SAMPLE = "votehub_polls_from_2026-09-20.json"  # real response, recorded 2026-10-01
T0 = datetime(2026, 10, 1, 20, 0, tzinfo=UTC)

MI_SEN = RaceKey(office=Office.SENATE, state="MI")
MI_GOV = RaceKey(office=Office.GOVERNOR, state="MI")
TX_15 = RaceKey(office=Office.HOUSE, state="TX", district=15)
NC_SEN = RaceKey(office=Office.SENATE, state="NC")
AK_AL = RaceKey(office=Office.HOUSE, state="AK", district=0)


def contract(race: RaceKey, cand: str, party: str, sem: Semantics = Semantics.PARTY,
             ext: str = "X") -> ExternalContract:
    return ExternalContract(source=Source.KALSHI, external_id=f"{ext}-{cand}",
                            office=race.office, state=race.state, district=race.district,
                            party=party, candidate=cand, semantics=sem)  # type: ignore[arg-type]


@pytest.fixture
def directory() -> CandidateDirectory:
    return CandidateDirectory.from_contracts([
        contract(MI_SEN, "Abdul El-Sayed", "D"),
        contract(MI_SEN, "Mike Rogers", "R"),
        contract(MI_SEN, "Haley Stevens", "D", Semantics.CANDIDATE),
        contract(MI_GOV, "Jocelyn Benson", "D"),
        contract(MI_GOV, "John James", "R"),
        contract(MI_GOV, "Mike Duggan", "I", Semantics.CANDIDATE),
        contract(TX_15, "Bobby Pulido", "D"),
        contract(TX_15, "Monica De La Cruz", "R"),
        contract(NC_SEN, "Roy Cooper", "D"),
        contract(NC_SEN, "Michael Whatley", "R"),
    ])


def test_parse_real_sample_all_records() -> None:
    raw = fixture(SAMPLE)
    assert isinstance(raw, list) and len(raw) >= 50
    polls = [parse_poll(r) for r in raw]
    assert all(p is not None for p in polls)
    p = next(p for p in polls if p is not None and p.id == "us-202beac0286b40")
    assert p.poll_type == "us-senator" and p.subject == "2026 Michigan"
    assert p.pollster.startswith("Beacon Research")
    assert p.sample_size == 1028 and p.population == "lv"
    assert p.end_date == date(2026, 9, 28) and p.created_at == date(2026, 10, 1)
    assert [(a.choice, a.pct) for a in p.answers] == [("Abdul El-Sayed", 50.0),
                                                     ("Mike Rogers", 49.0)]
    assert p.sponsors == ["Fox News"] and p.internal is False


def test_parse_tolerates_junk() -> None:
    assert parse_poll({"id": "x"}) is None  # no poll_type
    p = parse_poll({"id": "y", "poll_type": "governor", "answers": [{"choice": "A", "pct": "x"},
                    {"choice": ""}, "bad"], "created_at": "garbage", "new_field": 1})
    assert p is not None and [a.choice for a in p.answers] == ["A"]
    assert p.answers[0].pct is None and p.created_at is None


def _poll(**kw: Any) -> Any:
    base = {"id": "p1", "poll_type": "us-senator", "subject": "2026 Michigan",
            "pollster": "X", "answers": []}
    base.update(kw)
    p = parse_poll(base)
    assert p is not None
    return p


def test_race_mapping_statewide_house_and_rejections() -> None:
    assert race_for_poll(_poll()) == MI_SEN
    assert race_for_poll(_poll(poll_type="governor", subject="2026 New Hampshire")) == (
        RaceKey(office=Office.GOVERNOR, state="NH"))
    assert race_for_poll(_poll(poll_type="us-representative", subject="2026 TX-15",
                               seat_name="TX-15")) == TX_15
    # primaries, other cycles, generic ballot, approval
    assert race_for_poll(_poll(subject="2026 Texas Democratic")) is None
    assert race_for_poll(_poll(poll_type="governor", subject="2025 Virginia")) is None
    assert race_for_poll(_poll(poll_type="generic-ballot", subject="2026")) is None
    assert race_for_poll(_poll(poll_type="approval", subject="Donald Trump")) is None


def test_race_mapping_respects_known_and_at_large() -> None:
    assert race_for_poll(_poll(), known=[MI_GOV]) is None
    ak = _poll(poll_type="us-representative", subject="2026 AK-01", seat_name="AK-01")
    assert race_for_poll(ak, known=[AK_AL]) == AK_AL
    assert race_for_poll(ak, known=[]) is None


def test_toplines_party_from_directory(directory: CandidateDirectory) -> None:
    raw = fixture(SAMPLE)
    nc = parse_poll(next(r for r in raw if r["id"] == "us-202bigf2db767c"))
    assert nc is not None
    dn, dp, rn, rp, unmatched = toplines(nc, NC_SEN, directory)
    assert (dn, dp, rn, rp) == ("Roy Cooper", 51.0, "Michael Whatley", 39.0)
    assert unmatched == ["Shannon Bray", "Michael Dublin"]


def test_toplines_name_variants_and_best_of_party(directory: CandidateDirectory) -> None:
    p = _poll(answers=[{"choice": "Abdul El Sayed", "pct": 44},  # no hyphen
                       {"choice": "Haley Stevens", "pct": 46},  # another D: best D wins
                       {"choice": "Rep. Mike Rogers (R)", "pct": 41}])
    dn, dp, rn, rp, _ = toplines(p, MI_SEN, directory)
    assert (dn, dp, rn, rp) == ("Haley Stevens", 46.0, "Rep. Mike Rogers (R)", 41.0)
    # last-name only match
    assert directory.party_of(MI_SEN, "Rogers") == Party.REP.value


def test_independent_not_counted_as_d_or_r(directory: CandidateDirectory) -> None:
    p = _poll(poll_type="governor", answers=[{"choice": "Mike Duggan", "pct": 30},
                                             {"choice": "John James", "pct": 35}])
    ev = to_event(p, directory=directory, known=None, now=T0)
    assert ev.race == MI_GOV and ev.rep_pct == 35.0 and ev.dem_pct is None
    assert ev.margin_d is None and ev.unmatched == []


def test_generic_ballot_toplines(directory: CandidateDirectory) -> None:
    p = _poll(poll_type="generic-ballot", subject="2026",
              answers=[{"choice": "Dem", "pct": 47}, {"choice": "Rep", "pct": 43}])
    ev = to_event(p, directory=directory, known=None, now=T0)
    assert ev.race is None and ev.is_generic_ballot and ev.margin_d == 4.0


def test_event_margin_on_real_house_poll(directory: CandidateDirectory) -> None:
    raw = next(r for r in fixture(SAMPLE) if r["id"] == "us-202nor348bad95")
    p = parse_poll(raw)
    assert p is not None
    ev = to_event(p, directory=directory, known=[TX_15], now=T0)
    assert ev.race == TX_15 and ev.margin_d == 13.0 and ev.partisan == "DEM"
    assert ev.kind == "poll_released" and ev.detected_at == T0


def test_directory_from_real_snapshot_contract_shape() -> None:
    # The discovery snapshot rows load through mapping.ExternalContract (extra ignored).
    from sigcup.data.mapping import external_from_dict

    c = external_from_dict({"source": "kalshi", "external_id": "HOUSETX15-26-D",
                            "office": "house", "state": "TX", "district": 15, "party": "D",
                            "candidate": "Bobby Pulido", "semantics": "party",
                            "title": "TX-15 House winner?"})
    assert c is not None
    d = CandidateDirectory.from_contracts([c])
    assert d.party_of(TX_15, "Bobby Pulido") == "D"


# --------------------------------------------------------------------------------------
# Client: priming, dedupe, cadence, bus
# --------------------------------------------------------------------------------------


def _client(directory: CandidateDirectory, handler: Any, clock: FakeClock,
            bus: EventBus | None = None, **kw: Any) -> VoteHubPollsClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return VoteHubPollsClient(directory=directory, bus=bus, http=http, clock=clock, **kw)


async def test_first_fetch_primes_then_emits_only_new(directory: CandidateDirectory) -> None:
    raw = fixture(SAMPLE)
    pages = [raw[1:], raw]  # second response adds raw[0]
    seen_params: list[dict[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_params.append(dict(req.url.params))
        assert req.url.path == "/polls"
        return httpx.Response(200, content=json.dumps(pages.pop(0)))

    clock = FakeClock(T0)
    bus = EventBus()
    sub = bus.subscribe(PollReleased)
    c = _client(directory, handler, clock, bus=bus, known_races=lambda: [MI_SEN, TX_15])
    assert await c.poll_once() == []
    clock.advance(60)
    new = await c.poll_once()
    assert [e.poll_id for e in new] == [raw[0]["id"]]
    got = sub.get_nowait()
    assert isinstance(got, PollReleased) and got.poll_id == raw[0]["id"]
    assert seen_params[0]["from_date"] == "2026-09-10"  # 21-day lookback on END date
    clock.advance(60)
    pages.append(raw)
    assert await c.poll_once() == []  # nothing new
    await c.aclose()


async def test_ignores_untracked_poll_types(directory: CandidateDirectory) -> None:
    clock = FakeClock(T0)
    c = _client(directory, lambda r: httpx.Response(200, json=[]), clock)
    c.ingest([])  # prime
    out = c.ingest([{"id": "a1", "poll_type": "approval", "subject": "Donald Trump",
                     "answers": []},
                    {"id": "g1", "poll_type": "governor", "subject": "2026 Michigan",
                     "pollster": "P", "answers": [{"choice": "Jocelyn Benson", "pct": 50},
                                                  {"choice": "John James", "pct": 44}]}])
    assert [e.poll_id for e in out] == ["g1"] and out[0].margin_d == 6.0
    await c.aclose()


async def test_cadence_enforced(directory: CandidateDirectory) -> None:
    with pytest.raises(ValueError):
        VoteHubPollsClient(directory=directory, poll_interval_s=30)
    clock = FakeClock(T0)
    c = _client(directory, lambda r: httpx.Response(200, json=[]), clock)
    await c.poll_once()
    clock.advance(59)
    with pytest.raises(RuntimeError):
        await c.poll_once()
    clock.advance(1)
    await c.poll_once()
    assert c.requests == 2
    await c.aclose()


async def test_http_error_raises_and_counts(directory: CandidateDirectory) -> None:
    clock = FakeClock(T0)
    c = _client(directory, lambda r: httpx.Response(503), clock)
    with pytest.raises(httpx.HTTPStatusError):
        await c.poll_once()
    await c.aclose()
