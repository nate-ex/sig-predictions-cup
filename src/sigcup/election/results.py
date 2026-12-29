"""Results-feed abstraction: one normalized ``RaceResult`` shape for every source.

Every adapter (DDHQ API, state Clarity feeds, historical replay) turns its native
format into ``RaceResult`` snapshots. Downstream code (the race model, the national
swing estimator, the replay scorer) only ever sees ``RaceResult``.

Conventions
-----------
- ``votes_by_party`` keys are ``"D"``, ``"R"``, ``"I"`` (independents, incl. NPA) and
  ``"O"`` (everything else: Libertarian, Green, write-ins).
- Margins are in percentage points, D minus R, over the two-party vote (D + R).
- ``reporting_pct``: precincts reporting, 0..100 (None if the source has no precinct
  count). It is NOT the share of the vote counted; mail-heavy states can show 100% of
  precincts with 30% of the vote still to count.
- ``expected_vote_pct``: votes counted / the source's estimate of the final total,
  0..100 (None if no estimate). This is what the model uses.
- House at-large seats use district 1 (``AT_LARGE_DISTRICT``).
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

import structlog
from pydantic import BaseModel, ConfigDict, Field, field_validator

from sigcup.core.models import Office, RaceKey

log = structlog.get_logger(__name__)

AT_LARGE_DISTRICT = 1
PARTY_KEYS = ("D", "R", "I", "O")


def normalize_party(raw: str | None) -> str:
    """Map a source's party label to D / R / I / O."""
    p = " ".join((raw or "").strip().upper().replace("_", " ").split())
    if p.endswith(" PARTY"):
        p = p[: -len(" PARTY")]
    if p in _DEM or p.startswith(("DEMOCRATIC-", "DEMOCRATIC ")):
        return "D"
    if p in {"R", "REP", "GOP", "REPUBLICAN"}:
        return "R"
    if p in {"I", "IND", "INDEPENDENT", "NPA", "NONPARTISAN", "NO PARTY", "UNAFFILIATED", "U"}:
        return "I"
    if p and p not in _UNMAPPED_LOGGED:
        _UNMAPPED_LOGGED.add(p)
        log.info("results.party_unmapped", label=p)  # once per label; counted as "O"
    return "O"


_DEM = frozenset({"D", "DEM", "DEMOCRAT", "DEMOCRATIC", "DFL", "DEM-NPL", "NPL"})
# DEMOCRATIC-FARMER-LABOR (MN), DEMOCRATIC-NPL / DEMOCRATIC-NONPARTISAN LEAGUE (ND)
# are caught by the "DEMOCRATIC-" prefix rule.
_UNMAPPED_LOGGED: set[str] = set()


def two_party_margin(d: float, r: float) -> float | None:
    """D-minus-R margin in points over D + R; None when nobody has votes."""
    tot = d + r
    if tot <= 0:
        return None
    return 100.0 * (d - r) / tot


class CountyResult(BaseModel):
    """One county (or county-equivalent / township in New England) inside a race."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fips: str | None = None
    name: str
    votes_by_party: dict[str, int] = Field(default_factory=dict)
    total_votes: int = 0
    reporting_pct: float | None = None
    expected_votes: int | None = None  # source's estimate of this county's final total

    @property
    def expected_vote_pct(self) -> float | None:
        if not self.expected_votes:
            return None
        return min(100.0, 100.0 * self.total_votes / self.expected_votes)

    @property
    def margin_d(self) -> float | None:
        return two_party_margin(self.votes_by_party.get("D", 0), self.votes_by_party.get("R", 0))


class RaceResult(BaseModel):
    """A point-in-time snapshot of one race's count, normalized across sources."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    race: RaceKey
    timestamp: datetime  # when the SOURCE says the count was published (tz-aware)
    source: str  # e.g. "ddhq", "clarity:WV", "replay:nyt2024"
    total_votes: int
    votes_by_party: dict[str, int] = Field(default_factory=dict)
    votes_by_candidate: dict[str, int] = Field(default_factory=dict)
    candidate_party: dict[str, str] = Field(default_factory=dict)
    reporting_pct: float | None = None
    expected_vote_pct: float | None = None
    expected_total_votes: int | None = None
    counties: list[CountyResult] = Field(default_factory=list)
    called_party: str | None = None  # a source's race call (DDHQ/AP), informational only
    certified: bool = False
    received_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("timestamp", "received_at")
    @classmethod
    def _tz_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("timestamps must be timezone-aware")
        return v

    @field_validator("votes_by_party")
    @classmethod
    def _party_keys(cls, v: dict[str, int]) -> dict[str, int]:
        bad = set(v) - set(PARTY_KEYS)
        if bad:
            raise ValueError(f"unknown party keys {sorted(bad)}; use D/R/I/O")
        if any(x < 0 for x in v.values()):
            raise ValueError("negative vote count")
        return v

    @property
    def d_votes(self) -> int:
        return self.votes_by_party.get("D", 0)

    @property
    def r_votes(self) -> int:
        return self.votes_by_party.get("R", 0)

    @property
    def margin_d(self) -> float | None:
        """Current two-party D-minus-R margin in points."""
        return two_party_margin(self.d_votes, self.r_votes)

    @property
    def other_share(self) -> float:
        """Share of all votes that went to neither D nor R (0..1)."""
        if self.total_votes <= 0:
            return 0.0
        return max(0.0, 1.0 - (self.d_votes + self.r_votes) / self.total_votes)

    @property
    def counted_fraction(self) -> float | None:
        """Counted share of the expected final vote, 0..1 (None if unknown)."""
        if self.expected_vote_pct is not None:
            return max(0.0, min(1.0, self.expected_vote_pct / 100.0))
        if self.expected_total_votes:
            return max(0.0, min(1.0, self.total_votes / self.expected_total_votes))
        return None

    @property
    def exceeds_expected(self) -> bool:
        """Count at or above the source's expected final total: the estimate is stale
        (unless certified), so 'fully counted' must NOT be inferred."""
        if self.certified:
            return False
        if self.expected_total_votes:
            return self.total_votes >= self.expected_total_votes
        return self.expected_vote_pct is not None and self.expected_vote_pct >= 100.0

    def fingerprint(self) -> tuple[object, ...]:
        """Identity of the count itself (ignores receive time), for de-duplication."""
        return (
            self.race,
            self.total_votes,
            tuple(sorted(self.votes_by_party.items())),
            self.expected_total_votes,
            self.expected_vote_pct,
        )


@runtime_checkable
class ResultsSource(Protocol):
    """Anything that can return the latest snapshot of the races it covers.

    ``fetch`` returns every race whose count it currently knows (adapters may return
    only changed races; the hub de-duplicates either way). It must not raise for a
    single bad race: log and skip it. Network errors may raise; the hub catches them,
    counts the failure, and keeps polling.
    """

    name: str
    poll_interval_s: float

    async def fetch(self) -> list[RaceResult]: ...


ResultHandler = Callable[[RaceResult], Awaitable[None] | None]


@dataclass
class SourceHealth:
    name: str
    last_ok: datetime | None = None
    last_error: str | None = None
    consecutive_errors: int = 0
    snapshots: int = 0
    last_new_data: datetime | None = None


@dataclass
class ResultsHub:
    """Polls sources, de-duplicates, keeps the latest snapshot per (race, source),
    and forwards new snapshots to handlers.

    A newer snapshot from a source replaces the older one only if its source
    timestamp is not earlier (sources occasionally re-serve stale versions behind a
    CDN). Vote totals going DOWN is legal (corrections) and is logged, not dropped.
    """

    sources: Sequence[ResultsSource]
    handlers: list[ResultHandler] = field(default_factory=list)
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    latest: dict[tuple[RaceKey, str], RaceResult] = field(default_factory=dict)
    health: dict[str, SourceHealth] = field(default_factory=dict)
    guard: SnapshotGuard | None = None  # per-(race, source) glitch quarantine
    suspect: dict[tuple[RaceKey, str], list[str]] = field(default_factory=dict)
    _raw_last: dict[tuple[RaceKey, str], tuple[object, ...]] = field(default_factory=dict)
    _raw: dict[tuple[RaceKey, str], RaceResult] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for s in self.sources:
            self.health.setdefault(s.name, SourceHealth(s.name))

    async def ingest(self, source_name: str, results: Iterable[RaceResult]) -> list[RaceResult]:
        """Apply a batch from one source; return the snapshots that were new."""
        fresh: list[RaceResult] = []
        h = self.health.setdefault(source_name, SourceHealth(source_name))
        for r in results:
            key = (r.race, source_name)
            fp = r.fingerprint()
            # Dedup only against this source's previous raw snapshot, so a revert to an
            # earlier count (glitch A -> B -> A) is NOT dropped.
            if self._raw_last.get(key) == fp:
                continue
            prev = self.latest.get(key)
            if prev is not None and r.timestamp < prev.timestamp:
                log.warning("results.out_of_order", race=r.race.label, source=source_name)
                continue
            if prev is not None and r.total_votes < prev.total_votes:
                log.warning(
                    "results.votes_decreased",
                    race=r.race.label,
                    source=source_name,
                    before=prev.total_votes,
                    after=r.total_votes,
                )
            self._raw_last[key] = fp
            self._raw[key] = r
            if self.guard is not None:
                use, sus, why = self.guard.update(r)
                if sus and self.guard.is_suspect(r.race, source_name):
                    self._try_confirm(r)
                    if not self.guard.is_suspect(r.race, source_name):
                        use, sus = r, False  # a second source agreed
                if sus:
                    self.suspect[key] = why
                    log.warning("results.suspect", race=r.race.label, source=source_name, why=why)
                else:
                    self.suspect.pop(key, None)
                if use is None or use is self.latest.get(key):
                    continue  # quarantined: keep serving the last good snapshot
                r = use
            self.latest[key] = r
            fresh.append(r)
        h.snapshots += len(fresh)
        if fresh:
            h.last_new_data = self.now()
        for r in fresh:
            for handler in self.handlers:
                out = handler(r)
                if asyncio.iscoroutine(out):
                    await out
        return fresh

    def _try_confirm(self, r: RaceResult) -> None:
        """Another source's latest RAW snapshot agreeing (votes within 0.5%, margin
        within 0.5 pt) confirms a quarantined snapshot, for both sources."""
        if self.guard is None or r.margin_d is None:
            return
        for (race, src), other in self._raw.items():
            if race != r.race or src == r.source:
                continue
            om = other.margin_d
            if (
                om is not None
                and abs(other.total_votes - r.total_votes) <= 0.005 * max(r.total_votes, 1)
                and abs(om - r.margin_d) <= 0.5
            ):
                self.guard.confirm(r.race, r.source)
                self.guard.confirm(race, src)
                if (race, src) in self.suspect:
                    self.suspect.pop((race, src))
                    self.latest[(race, src)] = other
                return

    def is_suspect(self, race: RaceKey) -> bool:
        """Any source for this race currently quarantined (bots: take no new risk)."""
        return any(k[0] == race for k in self.suspect)

    async def poll_once(self, source: ResultsSource) -> list[RaceResult]:
        h = self.health.setdefault(source.name, SourceHealth(source.name))
        try:
            batch = await source.fetch()
        except Exception as exc:  # network / parse failure: keep polling
            h.consecutive_errors += 1
            h.last_error = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("results.fetch_failed", source=source.name, error=h.last_error)
            return []
        h.consecutive_errors = 0
        h.last_ok = self.now()
        return await self.ingest(source.name, batch)

    async def run(self, stop: asyncio.Event) -> None:
        """Poll every source on its own interval until ``stop`` is set."""

        async def loop(src: ResultsSource) -> None:
            while not stop.is_set():
                await self.poll_once(src)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=src.poll_interval_s)

        await asyncio.gather(*(loop(s) for s in self.sources))

    def stale_sources(self, max_age_s: float) -> list[str]:
        """Sources with no successful fetch in ``max_age_s`` (feed-outage alarm)."""
        now = self.now()
        out = []
        for name, h in self.health.items():
            if h.last_ok is None or (now - h.last_ok).total_seconds() > max_age_s:
                out.append(name)
        return out

    def best(self, race: RaceKey, prefer: Sequence[str] = ()) -> RaceResult | None:
        """Latest snapshot for a race: the most-counted one, ties broken by ``prefer``
        order, then by recency. Sources disagreeing by > 2% of votes are logged."""
        cands = [r for (k, _), r in self.latest.items() if k == race]
        if not cands:
            return None
        rank = {n: i for i, n in enumerate(prefer)}
        cands.sort(
            key=lambda r: (r.total_votes, -rank.get(r.source, len(rank)), r.timestamp),
            reverse=True,
        )
        top = cands[0]
        for other in cands[1:]:
            if (
                top.total_votes
                and abs(top.total_votes - other.total_votes) > 0.02 * top.total_votes
            ):
                log.info(
                    "results.source_lag",
                    race=race.label,
                    leader=top.source,
                    lagger=other.source,
                    gap=top.total_votes - other.total_votes,
                )
        return top


@dataclass(frozen=True)
class GuardConfig:
    """Thresholds for :class:`SnapshotGuard`. Found by replaying 2024: NYT's own feed
    briefly showed FL-27 at 138% of its final vote and IL-13 with a 108k-vote batch
    at D-65 in a D+16 district (later reverted). Real feeds glitch; so will DDHQ."""

    overshoot: float = 1.10  # total > 110% of expected final vote
    big_batch_frac: float = 0.20  # batch >= 20% of expected vote ...
    big_batch_dev: float = 55.0  # ... whose margin is >= 55 pts off the current margin
    drop_frac: float = 0.01  # total falls by > 1%: accept the new snapshot
    big_drop_frac: float = 0.10  # ... by > 10%: accept but flag suspect (truncated feed?)
    hold_s: float = 1800.0  # single-source suspect accepted after 30 min of persistence


@dataclass
class _GuardState:
    good: RaceResult | None = None
    suspect: RaceResult | None = None
    suspect_since: datetime | None = None
    reasons: list[str] = field(default_factory=list)
    overshoot_ok: bool = False  # set once an overshoot was confirmed: estimate is stale


class SnapshotGuard:
    """Per-race sanity filter between the feed and the model.

    State is per (race, source): two feeds at different stages never look like a
    "vote drop" to each other. A suspicious snapshot is quarantined: the model keeps
    using the last good one and
    the race is flagged ``suspect`` (bots must not take new risk on it). The suspect
    is accepted when a second source confirms it (``confirm``) or after it persists
    for ``hold_s``. A drop in votes is accepted immediately (it usually means the
    previous snapshot was the glitch) but flagged.
    """

    def __init__(self, cfg: GuardConfig | None = None) -> None:
        self.cfg = cfg or GuardConfig()
        self._st: dict[tuple[RaceKey, str], _GuardState] = {}

    def check(
        self, prev: RaceResult | None, new: RaceResult, *, overshoot_ok: bool = False
    ) -> list[str]:
        cfg = self.cfg
        why: list[str] = []
        exp = new.expected_total_votes
        if exp is None and new.expected_vote_pct and new.expected_vote_pct > 0:
            exp = round(new.total_votes / (new.expected_vote_pct / 100.0))
        if exp and not overshoot_ok and new.total_votes > cfg.overshoot * exp:
            why.append(f"votes {new.total_votes} > {cfg.overshoot:.0%} of expected {exp}")
        if prev is not None and exp:
            dv = new.total_votes - prev.total_votes
            dd, dr = new.d_votes - prev.d_votes, new.r_votes - prev.r_votes
            pm = prev.margin_d
            if dv >= cfg.big_batch_frac * exp and dd + dr > 0 and pm is not None:
                bm = 100.0 * (dd - dr) / (dd + dr)
                if abs(bm - pm) >= cfg.big_batch_dev:
                    why.append(f"batch of {dv} votes at {bm:+.0f} vs running {pm:+.0f}")
        return why

    def update(self, new: RaceResult) -> tuple[RaceResult | None, bool, list[str]]:
        """Feed one snapshot; returns (snapshot the model should use, suspect?, reasons)."""
        st = self._st.setdefault((new.race, new.source), _GuardState())
        prev = st.good
        if prev is not None and new.total_votes < prev.total_votes * (1 - self.cfg.drop_frac):
            # Usually the previous snapshot was the glitch: use the new one. A big drop
            # can also be a truncated feed (missing county), so flag it as suspect.
            big = new.total_votes < prev.total_votes * (1 - self.cfg.big_drop_frac)
            st.good, st.suspect, st.suspect_since = new, None, None
            st.reasons = [f"votes fell {prev.total_votes} -> {new.total_votes}; accepted"]
            return new, big, st.reasons
        why = self.check(prev, new, overshoot_ok=st.overshoot_ok)
        if not why:
            st.good, st.suspect, st.suspect_since, st.reasons = new, None, None, []
            return new, False, []
        if st.suspect is None or st.suspect_since is None:
            st.suspect_since = new.timestamp
        st.suspect, st.reasons = new, why
        if (new.timestamp - st.suspect_since).total_seconds() >= self.cfg.hold_s:
            st.good, st.suspect, st.suspect_since = new, None, None
            st.overshoot_ok = st.overshoot_ok or any("expected" in w for w in why)
            return new, False, [*why, "accepted after hold"]
        return st.good, True, why

    def is_suspect(self, race: RaceKey, source: str) -> bool:
        st = self._st.get((race, source))
        return st is not None and st.suspect is not None

    def confirm(self, race: RaceKey, source: str) -> None:
        """A second, independent source agrees with the quarantined snapshot."""
        st = self._st.get((race, source))
        if st is not None and st.suspect is not None:
            st.overshoot_ok = st.overshoot_ok or any("expected" in w for w in st.reasons)
            st.good, st.suspect, st.suspect_since = st.suspect, None, None


def race_key(office: Office, state: str, district: int | None = None) -> RaceKey:
    """Build a RaceKey with the at-large convention applied."""
    if office is Office.HOUSE:
        d = AT_LARGE_DISTRICT if not district else district
        return RaceKey(office=office, state=state.upper(), district=d)
    return RaceKey(office=office, state=state.upper(), district=None)
