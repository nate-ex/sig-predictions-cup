"""State Clarity / Scytl ENR feed adapter (``results.enr.clarityelections.com``).

Clarity is the results-website vendor for many states and counties (WV, KY, AR, GA
before 2024, many counties). Each election has a numeric id and a moving "version";
the full detail export is a zip containing ``detail.xml``:

    {base}/{ST}/{election_id}/current_ver.txt            -> e.g. "356048"
    {base}/{ST}/{election_id}/{version}/reports/detailxml.zip

This is the same format the openelections ``clarify`` library parses; we implement a
small stdlib parser instead of adding a dependency (format verified against the real
WV 2024 general export, election 122766, version 356048, saved as a test fixture).

Caveats
-------
- Clarity has NO expected-vote estimate. ``reporting_pct`` is precincts reporting,
  which overstates progress in mail-heavy states. Pass ``expected_total_votes`` (our
  own turnout estimate per race) to get ``expected_vote_pct``; otherwise the model
  falls back to its turnout prior.
- Some Clarity hosts return HTTP 403 to non-browser clients (KY and AR roots did on
  2026-10-01). Test each state's endpoint during rehearsals, not on the night.
- Old versions are deleted (the 2024 WV night-time versions 404 now), so Clarity
  cannot be used to build historical timeseries after the fact. Record it ourselves.
- Public, official, free data: not MNPI. Poll politely (default every 60 s) and only
  download the zip when ``current_ver.txt`` changes.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Mapping
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import structlog

from sigcup.core.models import Office, RaceKey
from sigcup.election.results import CountyResult, RaceResult, normalize_party, race_key

log = structlog.get_logger(__name__)

CLARITY_BASE = "https://results.enr.clarityelections.com"
_ET = ZoneInfo("America/New_York")
_TZ_ABBR = {
    "EST": "America/New_York",
    "EDT": "America/New_York",
    "CST": "America/Chicago",
    "CDT": "America/Chicago",
    "MST": "America/Denver",
    "MDT": "America/Denver",
    "PST": "America/Los_Angeles",
    "PDT": "America/Los_Angeles",
}

_ORD = r"(\d+)(?:st|nd|rd|th)?"
_HOUSE_RES = (
    re.compile(
        rf"(?:U\.?\s?S\.?|UNITED STATES)\s+"
        rf"(?:HOUSE OF REPRESENTATIVES|REPRESENTATIVE|CONGRESS)\b.*?{_ORD}",
        re.I,
    ),
    re.compile(rf"{_ORD}\s+CONGRESSIONAL DISTRICT", re.I),
    re.compile(rf"(?:REPRESENTATIVE IN CONGRESS|CONGRESSIONAL)\b.*?DISTRICT\s*{_ORD}", re.I),
)
_SENATE_RE = re.compile(r"^(?:U\.?\s?S\.?|UNITED STATES)\s+SENAT(?:E|OR)\b", re.I)
_GOV_RE = re.compile(r"^GOVERNOR\b", re.I)
_AT_LARGE_RE = re.compile(r"AT[- ]LARGE", re.I)


def contest_to_race(text: str, state: str) -> RaceKey | None:
    """Map a Clarity contest title to a federal/governor RaceKey, else None.

    Deliberately strict: anything that is not clearly US Senate, US House, or
    Governor (e.g. "STATE SENATOR", "LIEUTENANT GOVERNOR") returns None.
    """
    t = " ".join(text.split())
    if _SENATE_RE.search(t):
        return race_key(Office.SENATE, state)
    if _GOV_RE.search(t) and "LIEUTENANT" not in t.upper().split(" AND ")[0]:
        return race_key(Office.GOVERNOR, state)
    is_house = bool(
        re.search(r"(?:U\.?\s?S\.?|UNITED STATES)\s+(?:HOUSE|REPRESENTATIVE)|CONGRESS", t, re.I)
    )
    if not is_house:
        return None
    if _AT_LARGE_RE.search(t):
        return race_key(Office.HOUSE, state, None)
    for rx in _HOUSE_RES:
        m = rx.search(t)
        if m:
            return race_key(Office.HOUSE, state, int(m.group(1)))
    return None


def parse_clarity_timestamp(raw: str) -> datetime:
    """'12/18/2024 8:57:03 AM EST' -> aware datetime (zone from the abbreviation)."""
    parts = raw.strip().rsplit(" ", 1)
    tz = _ET
    body = raw.strip()
    if len(parts) == 2 and parts[1].upper() in _TZ_ABBR:
        tz = ZoneInfo(_TZ_ABBR[parts[1].upper()])
        body = parts[0]
    return datetime.strptime(body, "%m/%d/%Y %I:%M:%S %p").replace(tzinfo=tz)


def _f(x: str | None) -> float | None:
    try:
        return float(x) if x not in (None, "") else None
    except ValueError:
        return None


def parse_clarity_detail_xml(
    xml_bytes: bytes,
    state: str,
    *,
    expected_total_votes: Mapping[RaceKey, int] | None = None,
    contest_mapper: Callable[[str, str], RaceKey | None] = contest_to_race,
    source: str | None = None,
    county_fips: Mapping[str, str] | None = None,
) -> list[RaceResult]:
    """Parse a Clarity ``detail.xml`` into RaceResults (federal + governor only).

    Clarity names counties but gives no FIPS; pass ``county_fips`` (name -> 5-digit
    FIPS) so the national swing estimator can match county baselines.

    Python's expat (3.12) has billion-laughs protection and does not resolve
    external entities, so parsing a state server's XML is safe enough here.
    """
    root = ET.fromstring(xml_bytes)
    ts_el = root.find("Timestamp")
    if ts_el is None or not (ts_el.text or "").strip():
        raise ValueError("detail.xml has no <Timestamp>")
    ts = parse_clarity_timestamp(ts_el.text or "")
    src = source or f"clarity:{state.upper()}"
    out: list[RaceResult] = []
    seen: set[RaceKey] = set()
    for contest in root.iter("Contest"):
        text = contest.get("text", "")
        race = contest_mapper(text, state)
        if race is None:
            continue
        if race in seen:
            log.warning("clarity.duplicate_contest", race=race.label, text=text)
            continue
        seen.add(race)
        try:
            out.append(
                _contest_result(
                    contest,
                    race,
                    ts,
                    src,
                    (expected_total_votes or {}).get(race),
                    county_fips or {},
                )
            )
        except (ValueError, TypeError) as exc:  # one malformed contest must not kill the file
            log.warning("clarity.contest_parse_failed", race=race.label, error=str(exc))
    return out


def _contest_result(
    contest: ET.Element,
    race: RaceKey,
    ts: datetime,
    src: str,
    exp: int | None,
    county_fips: Mapping[str, str],
) -> RaceResult:
    by_party: dict[str, int] = {}
    by_cand: dict[str, int] = {}
    cand_party: dict[str, str] = {}
    county_votes: dict[str, dict[str, int]] = {}
    for choice in contest.iter("Choice"):
        name = choice.get("text", "").strip()
        party = normalize_party(choice.get("party"))
        if not name or name.upper() in {"OVER VOTES", "UNDER VOTES"}:
            continue
        total = int(choice.get("totalVotes", "0") or 0)
        by_cand[name] = by_cand.get(name, 0) + total
        cand_party[name] = party
        by_party[party] = by_party.get(party, 0) + total
        for vt in choice.findall("VoteType"):
            for c in vt.findall("County"):
                cn = c.get("name", "")
                cv = county_votes.setdefault(cn, {})
                cv[party] = cv.get(party, 0) + int(c.get("votes", "0") or 0)
    rep: dict[str, float | None] = {}
    pc = contest.find("ParticipatingCounties")
    if pc is not None:
        for c in pc.findall("County"):
            rep[c.get("name", "")] = _f(c.get("precinctsReportingPercent"))
    counties = [
        CountyResult(
            fips=county_fips.get(cn),
            name=cn,
            votes_by_party=v,
            total_votes=sum(v.values()),
            reporting_pct=rep.get(cn),
        )
        for cn, v in sorted(county_votes.items())
    ]
    total_votes = sum(by_cand.values())
    return RaceResult(
        race=race,
        timestamp=ts,
        source=src,
        total_votes=total_votes,
        votes_by_party=by_party,
        votes_by_candidate=by_cand,
        candidate_party=cand_party,
        reporting_pct=_f(contest.get("precinctsReportingPercent")),
        expected_total_votes=exp,
        expected_vote_pct=(min(100.0, 100.0 * total_votes / exp) if exp else None),
        counties=counties,
    )


def unzip_detail_xml(zip_bytes: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith("detail.xml")]
        if not names:
            raise ValueError("zip has no detail.xml")
        return zf.read(names[0])


class ClaritySource:
    """Polls one state's Clarity election. Downloads only when the version changes."""

    def __init__(
        self,
        state: str,
        election_id: str,
        *,
        client: httpx.AsyncClient,
        expected_total_votes: Mapping[RaceKey, int] | None = None,
        poll_interval_s: float = 60.0,
        base_url: str = CLARITY_BASE,
        county: str | None = None,  # county-level Clarity sites: {ST}/{County}/{id}
    ) -> None:
        self.state = state.upper()
        self.election_id = election_id
        self.client = client
        self.expected_total_votes = dict(expected_total_votes or {})
        self.poll_interval_s = max(30.0, poll_interval_s)  # politeness floor
        path = f"{self.state}/{county}/{election_id}" if county else f"{self.state}/{election_id}"
        self._root = f"{base_url.rstrip('/')}/{path}"
        self.name = f"clarity:{self.state}" + (f":{county}" if county else "")
        self.version: str | None = None
        self._last: list[RaceResult] = []

    async def fetch(self) -> list[RaceResult]:
        r = await self.client.get(f"{self._root}/current_ver.txt")
        r.raise_for_status()
        ver = r.text.strip()
        if not ver.isdigit():
            raise ValueError(f"unexpected current_ver.txt body: {ver[:40]!r}")
        if ver == self.version:
            return []
        z = await self.client.get(f"{self._root}/{ver}/reports/detailxml.zip")
        z.raise_for_status()
        results = parse_clarity_detail_xml(
            unzip_detail_xml(z.content),
            self.state,
            expected_total_votes=self.expected_total_votes,
            source=self.name,
        )
        self.version = ver
        self._last = results
        log.info("clarity.version", source=self.name, version=ver, races=len(results))
        return results
