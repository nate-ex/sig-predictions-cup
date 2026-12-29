"""Decision Desk HQ adapters.

Two products, very different:

1. **DDHQ Results API v4** (enterprise, quoted at $5,000+). Documented publicly at
   https://docs.decisiondeskhq.com (OpenAPI pulled 2026-10-01):
   - ``POST /api/v4/oauth/token`` with ``{client_id, client_secret,
     grant_type: "client_credentials"}`` -> ``{access_token, expires_in, token_type}``
   - ``GET /api/v4/races?year=&race_date=&state=&office=&page=&limit=`` -> paginated
     ``{data: [Race], next_page_url, ...}``
   - ``GET /api/v4/race/{raceID}`` -> one Race (adds ``rcvData`` rounds)
   - Race: ``race_id, test_data, year, state, office, district, uncontested,
     last_updated, reporting_type ("estimated"|"precincts"), candidates[{cand_id,
     party_name, first_name, last_name, ...}], topline_results{votes{cand_id: n},
     total_votes, estimated_votes{estimated_votes_low|mid|high}, precincts{total,
     reporting, percent}, called_candidates, call_times[{cand_id, called_time}]},
     counties[{fips, county, votes, estimated_votes, precincts}]``.
   ``parse_ddhq_race`` implements this. **Rule:** races with ``test_data: true``
   are dropped (DDHQ pushes test votes before the night; trading on them would be
   a disaster).
   A low-latency paid feed is not MNPI (it's a public commercial product), but ask SIG
   before relying on it (research report §7).

2. **DDHQ Votes Pro** ($24.99, the one we plan to buy). No API, CSV downloads
   capped at 10 races/day, "Decision View" dashboard. Not machine-pollable on the
   night: use it for (a) vote-drop history to build late-count priors and
   rehearsal datasets, (b) a human cross-check screen. ``DDHQVotesProCsv`` parses an
   exported CSV with a configurable column map, because the export schema is not
   documented publicly. VERIFY the column names after purchase.
"""

from __future__ import annotations

import csv
import io
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx
import structlog

from sigcup.core.models import Office, RaceKey
from sigcup.election.results import CountyResult, RaceResult, normalize_party, race_key

log = structlog.get_logger(__name__)

DDHQ_BASE = "https://resultsapi.decisiondeskhq.com"

_OFFICE_MAP = {
    "senate": Office.SENATE,
    "us senate": Office.SENATE,
    "u.s. senate": Office.SENATE,
    "house": Office.HOUSE,
    "us house": Office.HOUSE,
    "u.s. house": Office.HOUSE,
    "governor": Office.GOVERNOR,
}


def _office(raw: str | None) -> Office | None:
    return _OFFICE_MAP.get((raw or "").strip().lower())


def _parse_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    s = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        try:
            dt = datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)  # DDHQ: last_updated is UTC


_TEST_DATA_LOGGED: set[Any] = set()


def _ddhq_counties(raw: Mapping[str, Any], cand_party: Mapping[str, str]) -> list[CountyResult]:
    """``counties[{fips, county, votes{cand_id: n}, estimated_votes, precincts}]``."""
    out: list[CountyResult] = []
    for c in raw.get("counties") or []:
        by_party: dict[str, int] = {}
        for cid, n in (c.get("votes") or {}).items():
            p = cand_party.get(str(cid), "O")
            by_party[p] = by_party.get(p, 0) + int(n or 0)
        est = (c.get("estimated_votes") or {}).get("estimated_votes_mid")
        pct = (c.get("precincts") or {}).get("percent")
        fips = str(c.get("fips") or "").strip()
        out.append(
            CountyResult(
                fips=fips.zfill(5) if fips else None,
                name=str(c.get("county") or fips or "?"),
                votes_by_party=by_party,
                total_votes=sum(by_party.values()),
                reporting_pct=float(pct) if pct is not None else None,
                expected_votes=int(est) if est else None,
            )
        )
    return out


def parse_ddhq_race(raw: Mapping[str, Any], *, source: str = "ddhq") -> RaceResult | None:
    """One DDHQ v4 Race -> RaceResult. Returns None for test data, uncontested races,
    and offices we do not trade."""
    if raw.get("test_data"):
        rid = raw.get("race_id")
        if rid not in _TEST_DATA_LOGGED:  # once per race, not every 15 s poll
            _TEST_DATA_LOGGED.add(rid)
            log.warning("ddhq.test_data_dropped", race_id=rid)
        return None
    if raw.get("uncontested"):
        return None
    office = _office(raw.get("office"))
    state = (raw.get("state") or "").upper()
    if office is None or len(state) != 2:
        return None
    district: int | None = None
    if office is Office.HOUSE:
        d = str(raw.get("district") or "").strip()
        district = int(d) if d.isdigit() else None
    race = race_key(office, state, district)

    cands = {str(c.get("cand_id")): c for c in raw.get("candidates") or []}
    top = raw.get("topline_results") or {}
    votes = {str(k): int(v or 0) for k, v in (top.get("votes") or {}).items()}
    by_cand: dict[str, int] = {}
    cand_party: dict[str, str] = {}
    by_party: dict[str, int] = {}
    for cid, n in votes.items():
        c = cands.get(cid, {})
        name = " ".join(x for x in (c.get("first_name"), c.get("last_name")) if x) or cid
        party = normalize_party(c.get("party_name"))
        by_cand[name] = by_cand.get(name, 0) + n
        cand_party[name] = party
        by_party[party] = by_party.get(party, 0) + n
    total = int(top.get("total_votes") or sum(votes.values()))
    est = (top.get("estimated_votes") or {}).get("estimated_votes_mid")
    expected = int(est) if est else None
    prec = top.get("precincts") or {}
    rep = prec.get("percent")
    called = None
    called_ids = [str(x) for x in top.get("called_candidates") or []]
    if called_ids and called_ids[0] in cands:
        called = normalize_party(cands[called_ids[0]].get("party_name"))
    ts = _parse_dt(raw.get("last_updated")) or datetime.now(UTC)
    # VERIFY: we read estimated_votes_mid as DDHQ's modeled FINAL total ("turnout_mid"
    # is then the % of it counted). The concept page wording is ambiguous; confirm with
    # DDHQ before the night. Precinct % stays only in reporting_pct.
    exp_pct = min(100.0, 100.0 * total / expected) if expected else None
    return RaceResult(
        race=race,
        timestamp=ts,
        source=source,
        total_votes=total,
        votes_by_party=by_party,
        votes_by_candidate=by_cand,
        candidate_party=cand_party,
        reporting_pct=float(rep) if rep is not None else None,
        expected_total_votes=expected,
        expected_vote_pct=exp_pct,
        called_party=called,
        counties=_ddhq_counties(
            raw, {cid: normalize_party(c.get("party_name")) for cid, c in cands.items()}
        ),
    )


class DDHQApiSource:
    """Polls ``/api/v4/races`` for one election date. Needs enterprise credentials
    (env ``DDHQ_CLIENT_ID`` / ``DDHQ_CLIENT_SECRET``); never log them."""

    name = "ddhq"

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        client_id: str,
        client_secret: str,
        race_date: str = "2026-11-03",
        offices: Iterable[str] = ("Senate", "House", "Governor"),
        poll_interval_s: float = 15.0,
        base_url: str = DDHQ_BASE,
        page_limit: int = 100,
    ) -> None:
        self.client = client
        self._cid = client_id
        self._secret = client_secret
        self.race_date = race_date
        self.offices = list(offices)
        self.poll_interval_s = poll_interval_s
        self.base = base_url.rstrip("/")
        self.page_limit = page_limit
        self._token: str | None = None
        self._token_exp = 0.0

    async def _auth(self) -> dict[str, str]:
        if self._token is None or time.monotonic() > self._token_exp - 60:
            r = await self.client.post(
                f"{self.base}/api/v4/oauth/token",
                json={
                    "client_id": self._cid,
                    "client_secret": self._secret,
                    "grant_type": "client_credentials",
                },
            )
            r.raise_for_status()
            body = r.json()
            self._token = str(body["access_token"])
            self._token_exp = time.monotonic() + float(body.get("expires_in", 3600))
        return {"Authorization": f"Bearer {self._token}"}

    async def fetch(self) -> list[RaceResult]:
        out: list[RaceResult] = []
        for office in self.offices:
            page = 1
            while True:
                r = await self.client.get(
                    f"{self.base}/api/v4/races",
                    params={
                        "race_date": self.race_date,
                        "office": office,
                        "page": page,
                        "limit": self.page_limit,
                    },
                    headers=await self._auth(),
                )
                if r.status_code == 401:
                    self._token = None
                r.raise_for_status()
                body = r.json()
                for raw in body.get("data") or []:
                    try:
                        rr = parse_ddhq_race(raw)
                    except Exception as exc:  # one bad race must not kill the batch
                        log.warning("ddhq.parse_failed", race_id=raw.get("race_id"), error=str(exc))
                        continue
                    if rr is not None:
                        out.append(rr)
                total_pages = int(body.get("total_pages") or 1)
                if page >= total_pages or not body.get("next_page_url"):
                    break
                page += 1
        return out


@dataclass
class VotesProColumns:
    """Column names in a DDHQ Votes Pro CSV export. VERIFY after purchase."""

    timestamp: str = "timestamp"
    state: str = "state"
    office: str = "office"
    district: str = "district"
    candidate: str = "candidate"
    party: str = "party"
    votes: str = "votes"
    expected_votes: str = "estimated_votes"
    extra: dict[str, str] = field(default_factory=dict)


def parse_votes_pro_csv(
    text: str, cols: VotesProColumns | None = None, *, source: str = "ddhq-votespro"
) -> list[RaceResult]:
    """Long-format CSV (one row per candidate per vote drop) -> RaceResults ordered by
    time. Used offline to build rehearsal data and priors, not as a live feed."""
    c = cols or VotesProColumns()
    groups: dict[tuple[RaceKey, datetime], list[dict[str, str]]] = {}
    for row in csv.DictReader(io.StringIO(text)):
        office = _office(row.get(c.office))
        ts = _parse_dt(row.get(c.timestamp))
        st = (row.get(c.state) or "").strip().upper()
        if office is None or ts is None or len(st) != 2:
            continue
        d = (row.get(c.district) or "").strip()
        race = race_key(office, st, int(d) if d.isdigit() else None)
        groups.setdefault((race, ts), []).append(row)
    out: list[RaceResult] = []
    for (race, ts), rows in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0].label)):
        by_cand: dict[str, int] = {}
        cand_party: dict[str, str] = {}
        by_party: dict[str, int] = {}
        exp: int | None = None
        for row in rows:
            name = (row.get(c.candidate) or "?").strip()
            party = normalize_party(row.get(c.party))
            n = int(float(row.get(c.votes) or 0))
            by_cand[name] = by_cand.get(name, 0) + n
            cand_party[name] = party
            by_party[party] = by_party.get(party, 0) + n
            ev = (row.get(c.expected_votes) or "").strip()
            if ev:
                exp = int(float(ev))
        total = sum(by_cand.values())
        out.append(
            RaceResult(
                race=race,
                timestamp=ts,
                source=source,
                total_votes=total,
                votes_by_party=by_party,
                votes_by_candidate=by_cand,
                candidate_party=cand_party,
                expected_total_votes=exp,
                expected_vote_pct=(min(100.0, 100.0 * total / exp) if exp else None),
            )
        )
    return out
