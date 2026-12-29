"""VoteHub polls client: detect newly published public polls and map them to our races.

Source (PUBLIC, no key): ``GET https://api.votehub.com/polls`` (verified live 2026-10-01).
License: Creative Commons Attribution 4.0 (attribution: "Poll data: VoteHub").
Documented filters (https://votehub.com/polls/api/; the page itself sits behind a
Cloudflare browser check, the API does not):

- ``poll_type`` exact match: ``us-senator``, ``governor``, ``us-representative``,
  ``generic-ballot``, ``approval``, ``favorability``, ...
- ``from_date`` / ``to_date`` (YYYY-MM-DD) filter on the poll's END date (fieldwork),
  not on when it was published. A poll fielded two weeks ago can appear today, so we
  ask for a generous lookback and dedupe by poll id.
- ``pollster``, ``subject``, ``min_sample_size``.

Record shape (all keys always present)::

    {"id": "us-202beac0286b40", "poll_type": "us-senator", "subject": "2026 Michigan",
     "seat_name": null | "TX-15", "pollster": "...", "sponsors": [...],
     "partisan": null | "DEM" | "REP", "internal": false, "population": "lv",
     "sample_size": 1028, "url": "...", "created_at": "2026-10-01",
     "start_date": "2026-09-24", "end_date": "2026-09-28",
     "answers": [{"choice": "Abdul El-Sayed", "pct": 50.0}, ...]}

Answers carry candidate NAMES only (no party). Party comes from a
``CandidateDirectory`` built from our Kalshi/Polymarket discovery snapshots
(``data/external/*_midterm_markets.json``), whose race contracts name each party's
nominee. ``created_at`` is a DATE only: VoteHub adds polls minutes to hours after the
pollster publishes, so this feed is a slow, protective signal (Kalshi moves first).

Cadence: at most one request per ``poll_interval_s`` (>= 60 s enforced). The first
successful fetch only primes the "seen" set (no events for the back catalogue).
"""

from __future__ import annotations

import asyncio
import re
import unicodedata
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
import structlog
from pydantic import BaseModel, ConfigDict, Field

from sigcup.clients.external_common import parse_house_code, state_code
from sigcup.core.bus import EventBus
from sigcup.core.clock import Clock, SystemClock
from sigcup.core.models import Event, Office, RaceKey, Semantics, Source
from sigcup.data.mapping import ExternalContract, load_external_snapshot

log = structlog.get_logger(__name__)

VOTEHUB_BASE = "https://api.votehub.com"
VOTEHUB_ATTRIBUTION = "Poll data: VoteHub (votehub.com), CC BY 4.0"
MIN_POLL_INTERVAL_S = 60.0
CYCLE_YEAR = 2026

POLL_TYPE_OFFICE: dict[str, Office] = {
    "us-senator": Office.SENATE,
    "governor": Office.GOVERNOR,
    "us-representative": Office.HOUSE,
}
GENERIC_BALLOT = "generic-ballot"
DEFAULT_POLL_TYPES: frozenset[str] = frozenset({*POLL_TYPE_OFFICE, GENERIC_BALLOT})

# States whose single House seat VoteHub labels "XX-01" while sources may use 0 / None.
AT_LARGE_STATES = frozenset({"AK", "DE", "ND", "SD", "VT", "WY"})

PartyLetter = Literal["D", "R", "I"]
_GENERIC_PARTY: dict[str, PartyLetter] = {
    "dem": "D", "dems": "D", "democrat": "D", "democrats": "D", "democratic": "D",
    "rep": "R", "reps": "R", "gop": "R", "republican": "R", "republicans": "R",
}  # fmt: skip


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------


class _M(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class PollAnswer(_M):
    choice: str
    pct: float | None = None


class VoteHubPoll(_M):
    """One VoteHub record, parsed (unknown keys ignored so new fields never break us)."""

    id: str
    poll_type: str
    subject: str = ""
    seat_name: str | None = None
    pollster: str = ""
    sponsors: list[str] = Field(default_factory=list)
    partisan: str | None = None
    internal: bool = False
    population: str | None = None
    sample_size: int | None = None
    url: str | None = None
    created_at: date | None = None
    start_date: date | None = None
    end_date: date | None = None
    answers: list[PollAnswer] = Field(default_factory=list)


class PollReleased(Event):
    """A poll we had not seen before. Defined here (not in core/models.AnyEvent yet);
    the in-process bus delivers any ``Event`` subclass by type.

    ``margin_d`` = D share minus R share in points (D candidate's pct - R candidate's
    pct), None unless both a D and an R answer were identified. ``race`` is None for
    the generic ballot and for polls we could not map (primaries, other cycles)."""

    kind: Literal["poll_released"] = "poll_released"
    source: Literal["votehub"] = "votehub"
    poll_id: str
    poll_type: str
    subject: str
    race: RaceKey | None = None
    pollster: str
    sponsors: list[str] = Field(default_factory=list)
    partisan: str | None = None
    internal: bool = False
    population: str | None = None
    sample_size: int | None = None
    start_date: date | None = None
    end_date: date | None = None
    created_at: date | None = None
    url: str | None = None
    dem_candidate: str | None = None
    dem_pct: float | None = None
    rep_candidate: str | None = None
    rep_pct: float | None = None
    margin_d: float | None = None
    answers: list[PollAnswer] = Field(default_factory=list)
    unmatched: list[str] = Field(default_factory=list)  # answers with no known party
    detected_at: datetime

    @property
    def is_generic_ballot(self) -> bool:
        return self.poll_type == GENERIC_BALLOT


def parse_poll(raw: Mapping[str, Any]) -> VoteHubPoll | None:
    """Parse one record; None (logged) if it is malformed."""
    try:
        answers = [
            PollAnswer(choice=str(a.get("choice", "")).strip(), pct=_pct(a.get("pct")))
            for a in (raw.get("answers") or [])
            if isinstance(a, Mapping) and str(a.get("choice", "")).strip()
        ]
        data = dict(raw)
        data["answers"] = answers
        data["sponsors"] = [str(s) for s in (raw.get("sponsors") or []) if s]
        data["internal"] = bool(raw.get("internal") or False)
        for k in ("created_at", "start_date", "end_date"):
            data[k] = _date(raw.get(k))
        return VoteHubPoll.model_validate(data)
    except Exception as exc:  # pydantic ValidationError, bad types
        log.warning("polls.parse_failed", poll_id=str(raw.get("id")), error=str(exc)[:200])
        return None


def _pct(v: Any) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _date(v: Any) -> date | None:
    if v in (None, ""):
        return None
    try:
        return date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


# --------------------------------------------------------------------------------------
# Race mapping
# --------------------------------------------------------------------------------------

_SUBJECT = re.compile(r"^\s*(?P<year>\d{4})\s+(?P<rest>.+?)\s*$")


def race_for_poll(poll: VoteHubPoll, known: Iterable[RaceKey] | None = None) -> RaceKey | None:
    """Map a poll to our RaceKey. None for the generic ballot, other cycles, primaries
    (subjects like "2026 Texas Democratic") and unknown places.

    ``known``: our races (from the mapping table). Used to resolve at-large House seats
    (VoteHub "AK-01" vs our district 0/1/None) and, if given, to require the race to be
    one we trade."""
    office = POLL_TYPE_OFFICE.get(poll.poll_type)
    if office is None:
        return None
    m = _SUBJECT.match(poll.subject or "")
    if not m or int(m.group("year")) != CYCLE_YEAR:
        return None
    rest = m.group("rest")
    known_set = set(known) if known is not None else None
    if office is Office.HOUSE:
        code = parse_house_code((poll.seat_name or "").upper()) or parse_house_code(rest.upper())
        if code is None:
            return None
        st, dist = code
        cands = [RaceKey(office=office, state=st, district=dist)]
        if st in AT_LARGE_STATES:
            cands += [RaceKey(office=office, state=st, district=d) for d in (0, 1)
                      if d != dist]
            cands.append(RaceKey(office=office, state=st, district=None))
        if known_set is None:
            return cands[0]
        return next((c for c in cands if c in known_set), None)
    st_code = state_code(rest)
    if st_code is None:
        return None  # "Texas Democratic" (primary), "Generic", ...
    race = RaceKey(office=office, state=st_code, district=None)
    if known_set is not None and race not in known_set:
        return None
    return race


def _norm_name(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"\([^)]*\)", " ", s)  # "(D)" / "(inc.)"
    s = re.sub(r"[^a-zA-Z\s-]", " ", s).lower().replace("-", " ")
    toks = [t for t in s.split() if t not in {"jr", "sr", "ii", "iii", "iv", "dr", "sen",
                                                "rep", "gov", "senator", "governor"}]
    return " ".join(toks)


@dataclass
class _Cand:
    norm: str
    last: str
    party: PartyLetter
    priority: int  # 2 = party-semantics contract (the nominee), 1 = candidate contract


@dataclass
class CandidateDirectory:
    """(race, candidate name) -> party, from Kalshi/Polymarket discovery contracts."""

    by_race: dict[RaceKey, list[_Cand]] = field(default_factory=dict)

    def add(self, race: RaceKey, name: str, party: PartyLetter, priority: int = 1) -> None:
        norm = _norm_name(name)
        if not norm:
            return
        lst = self.by_race.setdefault(race, [])
        for c in lst:
            if c.norm == norm:
                if priority > c.priority:
                    c.party, c.priority = party, priority
                return
        lst.append(_Cand(norm=norm, last=norm.split()[-1], party=party, priority=priority))

    @classmethod
    def from_contracts(cls, contracts: Iterable[ExternalContract]) -> CandidateDirectory:
        d = cls()
        for c in contracts:
            race = c.race
            if race is None or not c.candidate or c.party is None:
                continue
            d.add(race, c.candidate, c.party, 2 if c.semantics is Semantics.PARTY else 1)
        return d

    @classmethod
    def from_snapshots(cls, paths: Mapping[Source, Path]) -> CandidateDirectory:
        contracts: list[ExternalContract] = []
        for src, p in paths.items():
            contracts.extend(load_external_snapshot(p, src))
        d = cls.from_contracts(contracts)
        log.info("polls.directory_loaded", races=len(d.by_race),
                 candidates=sum(len(v) for v in d.by_race.values()))
        return d

    def party_of(self, race: RaceKey, name: str) -> PartyLetter | None:
        """Exact normalized name, else a unique last-name match (ignoring priority-1
        conflicts), else None."""
        cands = self.by_race.get(race, [])
        norm = _norm_name(name)
        if not norm:
            return None
        for c in cands:
            if c.norm == norm:
                return c.party
        last = norm.split()[-1]
        hits = [c for c in cands if c.last == last]
        parties = {c.party for c in hits}
        if len(parties) == 1:
            return hits[0].party
        top = [c for c in hits if c.priority == 2]
        if len({c.party for c in top}) == 1:
            return top[0].party
        return None


def toplines(poll: VoteHubPoll, race: RaceKey | None,
             directory: CandidateDirectory) -> tuple[str | None, float | None,
                                                     str | None, float | None, list[str]]:
    """(dem_name, dem_pct, rep_name, rep_pct, unmatched). The best-polling answer of
    each party wins (handles multi-candidate fields)."""
    dem: tuple[str, float] | None = None
    rep: tuple[str, float] | None = None
    unmatched: list[str] = []
    for a in poll.answers:
        if a.pct is None:
            continue
        party: PartyLetter | None = _GENERIC_PARTY.get(a.choice.strip().lower())
        if party is None and race is not None:
            party = directory.party_of(race, a.choice)
        if party == "D":
            if dem is None or a.pct > dem[1]:
                dem = (a.choice, a.pct)
        elif party == "R":
            if rep is None or a.pct > rep[1]:
                rep = (a.choice, a.pct)
        elif party is None:
            unmatched.append(a.choice)
    return (dem[0] if dem else None, dem[1] if dem else None,
            rep[0] if rep else None, rep[1] if rep else None, unmatched)


def to_event(poll: VoteHubPoll, *, directory: CandidateDirectory,
             known: Iterable[RaceKey] | None, now: datetime) -> PollReleased:
    race = race_for_poll(poll, known)
    dn, dp, rn, rp, unmatched = toplines(poll, race, directory)
    margin = round(dp - rp, 3) if dp is not None and rp is not None else None
    return PollReleased(
        poll_id=poll.id, poll_type=poll.poll_type, subject=poll.subject, race=race,
        pollster=poll.pollster, sponsors=poll.sponsors, partisan=poll.partisan,
        internal=poll.internal, population=poll.population, sample_size=poll.sample_size,
        start_date=poll.start_date, end_date=poll.end_date, created_at=poll.created_at,
        url=poll.url, dem_candidate=dn, dem_pct=dp, rep_candidate=rn, rep_pct=rp,
        margin_d=margin, answers=poll.answers, unmatched=unmatched, detected_at=now, ts=now,
    )


# --------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------

PollCallback = Callable[[PollReleased], Awaitable[None] | None]


class VoteHubPollsClient:
    """Polls VoteHub, publishes ``PollReleased`` on the bus for polls not seen before.

    ``known_races``: callable -> our races (mapping table); None = no filtering.
    """

    def __init__(
        self,
        *,
        directory: CandidateDirectory,
        bus: EventBus | None = None,
        known_races: Callable[[], Iterable[RaceKey]] | None = None,
        http: httpx.AsyncClient | None = None,
        base_url: str = VOTEHUB_BASE,
        poll_interval_s: float = MIN_POLL_INTERVAL_S,
        lookback_days: int = 21,
        poll_types: frozenset[str] = DEFAULT_POLL_TYPES,
        emit_on_prime: bool = False,
        clock: Clock | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        timeout_s: float = 20.0,
    ) -> None:
        if poll_interval_s < MIN_POLL_INTERVAL_S:
            raise ValueError(f"poll_interval_s must be >= {MIN_POLL_INTERVAL_S:.0f}s "
                             "(VoteHub is a free public API)")
        self.directory = directory
        self.bus = bus
        self._known = known_races
        self._http = http
        self._own_http = http is None
        self.base_url = base_url.rstrip("/")
        self.poll_interval_s = poll_interval_s
        self.lookback_days = lookback_days
        self.poll_types = poll_types
        self.emit_on_prime = emit_on_prime
        self.clock: Clock = clock or SystemClock()
        self._sleep = sleep
        self._timeout = timeout_s
        self._seen: set[str] = set()
        self._primed = False
        self._last_request: datetime | None = None
        self._callbacks: list[PollCallback] = []
        self.requests = 0
        self.errors = 0
        self.emitted = 0
        self.last_error: str | None = None
        self.last_ok: datetime | None = None

    @property
    def has_known_races(self) -> bool:
        return self._known is not None

    def set_known_races(self, fn: Callable[[], Iterable[RaceKey]]) -> None:
        self._known = fn

    def on_poll(self, cb: PollCallback) -> None:
        self._callbacks.append(cb)

    def stats(self) -> dict[str, Any]:
        return {"source": "votehub", "requests": self.requests, "errors": self.errors,
                "emitted": self.emitted, "seen": len(self._seen), "primed": self._primed,
                "last_ok": self.last_ok.isoformat() if self.last_ok else None,
                "last_error": self.last_error}

    async def fetch(self) -> list[dict[str, Any]]:
        """One GET /polls (all types; filtered client-side = one request per cycle)."""
        now = self.clock.now()
        if self._last_request is not None:
            wait = self.poll_interval_s - (now - self._last_request).total_seconds()
            if wait > 0:
                raise RuntimeError(f"VoteHub cadence: next request allowed in {wait:.0f}s")
        self._last_request = now
        since = (now.date() - timedelta(days=self.lookback_days)).isoformat()
        http = self._http
        if http is None:
            http = self._http = httpx.AsyncClient(
                timeout=self._timeout,
                headers={"User-Agent": "sigcup-polls/0.1 (+public poll monitor)",
                         "Accept": "application/json"},
            )
        self.requests += 1
        resp = await http.get(f"{self.base_url}/polls", params={"from_date": since})
        resp.raise_for_status()
        body = resp.json()
        if not isinstance(body, list):
            raise ValueError(f"unexpected VoteHub payload type {type(body).__name__}")
        return [r for r in body if isinstance(r, dict)]

    def ingest(self, raw: Sequence[Mapping[str, Any]]) -> list[PollReleased]:
        """Parse + dedupe. First call primes (returns [] unless ``emit_on_prime``)."""
        now = self.clock.now()
        known = list(self._known()) if self._known is not None else None
        out: list[PollReleased] = []
        priming = not self._primed
        for r in raw:
            pid = str(r.get("id") or "")
            if not pid or pid in self._seen:
                continue
            if str(r.get("poll_type")) not in self.poll_types:
                self._seen.add(pid)
                continue
            poll = parse_poll(r)
            if poll is None:
                continue  # retried next cycle (not marked seen)
            self._seen.add(pid)
            if priming and not self.emit_on_prime:
                continue
            out.append(to_event(poll, directory=self.directory, known=known, now=now))
        self._primed = True
        return out

    async def poll_once(self) -> list[PollReleased]:
        raw = await self.fetch()
        events = self.ingest(raw)
        self.last_ok = self.clock.now()
        for ev in events:
            self.emitted += 1
            log.info("polls.released", poll_id=ev.poll_id, race=ev.race.label if ev.race
                     else None, pollster=ev.pollster, margin_d=ev.margin_d,
                     subject=ev.subject)
            if self.bus is not None:
                await self.bus.publish(ev)
            for cb in self._callbacks:
                try:
                    res = cb(ev)
                    if res is not None:
                        await res
                except Exception:
                    log.exception("polls.callback_failed", poll_id=ev.poll_id)
        return events

    async def run(self) -> None:
        backoff = self.poll_interval_s
        try:
            while True:
                try:
                    await self.poll_once()
                    backoff = self.poll_interval_s
                except Exception as exc:
                    self.errors += 1
                    self.last_error = f"{type(exc).__name__}: {exc}"[:200]
                    log.warning("polls.fetch_failed", error=self.last_error)
                    backoff = min(backoff * 2, 15 * 60.0)
                await self._sleep(backoff)
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        if self._own_http and self._http is not None:
            await self._http.aclose()
            self._http = None


def default_directory(root: Path) -> CandidateDirectory:
    """Directory from the discovery snapshots under ``<root>/data/external``."""
    ext = root / "data" / "external"
    return CandidateDirectory.from_snapshots({
        Source.KALSHI: ext / "kalshi_midterm_markets.json",
        Source.POLYMARKET: ext / "polymarket_midterm_markets.json",
    })
