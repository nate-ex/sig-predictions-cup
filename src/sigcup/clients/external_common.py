"""Shared pieces for the Kalshi and Polymarket feeds.

- ``ExternalContract``: one tradable external YES contract relevant to a 2026 race, as
  found by discovery. The mapping workstream matches these to SIG exchanges.
- Parsing helpers (state names, House districts, party markers).
- A rate-limited, retrying JSON fetcher for public REST endpoints.
- ``FeedStats``: health counters each feed exposes through ``stats()``.

Conventions: prices are in the external contract's own YES terms, 0..1. House
at-large seats use ``district = AT_LARGE_DISTRICT`` (0).
"""

from __future__ import annotations

import asyncio
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import structlog
from pydantic import BaseModel, ConfigDict, Field

from sigcup.core.models import Office, Party, Semantics, Source, utcnow
from sigcup.core.ratelimit import TokenBucket

log = structlog.get_logger(__name__)

AT_LARGE_DISTRICT = 0
CHAMBER_HOUSE = "US-HOUSE"
CHAMBER_SENATE = "US-SENATE"

STATE_CODES: dict[str, str] = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID", "illinois": "IL",
    "indiana": "IN", "iowa": "IA", "kansas": "KS", "kentucky": "KY", "louisiana": "LA",
    "maine": "ME", "maryland": "MD", "massachusetts": "MA", "michigan": "MI",
    "minnesota": "MN", "mississippi": "MS", "missouri": "MO", "montana": "MT",
    "nebraska": "NE", "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ",
    "new mexico": "NM", "new york": "NY", "north carolina": "NC", "north dakota": "ND",
    "ohio": "OH", "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA",
    "rhode island": "RI", "south carolina": "SC", "south dakota": "SD",
    "tennessee": "TN", "texas": "TX", "utah": "UT", "vermont": "VT", "virginia": "VA",
    "washington": "WA", "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
}  # fmt: skip
VALID_CODES = frozenset(STATE_CODES.values())


class ExternalContract(BaseModel):
    """One external YES contract. ``external_id`` is what quotes are keyed by."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Source
    external_id: str  # Kalshi market ticker / Polymarket CLOB YES token id
    event_id: str  # Kalshi event ticker / Polymarket Gamma event id
    series_id: str | None = None  # Kalshi series ticker / Polymarket event slug
    market_id: str | None = None  # Polymarket conditionId (Kalshi: None)
    title: str  # event-level title, e.g. "Texas Senate winner?"
    subtitle: str | None = None  # outcome label, e.g. "James Talarico (D)"
    office: Office | None = None
    state: str | None = None  # USPS code, or US-HOUSE / US-SENATE for chambers
    district: int | None = None  # House only; 0 = at-large
    party: Party | None = None  # party the YES side pays on (or the candidate's party)
    candidate: str | None = None
    semantics: Semantics | None = None
    yes_means: str  # human-readable resolution condition
    status: str
    volume_24h: float | None = None
    liquidity: float | None = None
    close_time: datetime | None = None
    bid: float | None = None  # snapshot at discovery time
    ask: float | None = None
    last: float | None = None
    party_inferred: bool = False  # party filled from another contract's candidate
    third_party: bool = False  # independent / "other" / non-D-R outcome
    notes: list[str] = Field(default_factory=list)
    discovered_at: datetime = Field(default_factory=utcnow)


# --------------------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------------------

_PARTY_SUFFIX = re.compile(r"\(\s*([DRI])\s*\)\s*$")
_HOUSE_CODE = re.compile(r"\b([A-Z]{2})-(\d{1,2}|AL)\b")


def state_code(name: str) -> str | None:
    """'New Hampshire' -> 'NH'. Accepts USPS codes too. None if unknown."""
    s = " ".join(name.strip().replace(".", "").split()).lower()
    if s.upper() in VALID_CODES and len(s) == 2:
        return s.upper()
    return STATE_CODES.get(s)


def parse_house_code(text: str) -> tuple[str, int] | None:
    """'AZ-06 House winner?' -> ('AZ', 6); 'AK-AL' -> ('AK', 0)."""
    m = _HOUSE_CODE.search(text)
    if not m or m.group(1) not in VALID_CODES:
        return None
    d = m.group(2)
    return m.group(1), AT_LARGE_DISTRICT if d == "AL" else int(d)


def party_from_word(text: str | None) -> Party | None:
    """Detect an explicit D/R party word ('Democratic party', 'Republicans')."""
    if not text:
        return None
    t = text.lower()
    dem = bool(re.search(r"\bdemocrat", t))
    rep = bool(re.search(r"\brepublican", t))
    if dem and not rep:
        return Party.DEM
    if rep and not dem:
        return Party.REP
    return None


def split_candidate_label(label: str) -> tuple[str, str | None]:
    """'James Talarico (D)' -> ('James Talarico', 'D'); 'Sen. Dan Sullivan' -> name."""
    label = label.strip()
    m = _PARTY_SUFFIX.search(label)
    letter = m.group(1) if m else None
    name = _PARTY_SUFFIX.sub("", label).strip()
    name = re.sub(r"^(Sen\.|Rep\.|Gov\.|Senator|Governor)\s+", "", name)
    return name, letter


def letter_to_party(letter: str | None) -> Party | None:
    if letter == "D":
        return Party.DEM
    if letter == "R":
        return Party.REP
    return None


def is_party_label(label: str | None) -> bool:
    """True for generic party labels ('Democratic party', 'Republican', 'Democrat')."""
    if not label:
        return False
    return bool(
        re.fullmatch(r"(the\s+)?(democrat(s|ic)?|republican(s)?)(\s+party)?", label.strip(), re.I)
    )


def normalize_name(name: str) -> str:
    """Accent/punctuation-insensitive key for matching candidate names across sources."""
    n = unicodedata.normalize("NFKD", name)
    n = "".join(c for c in n if not unicodedata.combining(c)).lower()
    n = re.sub(r"[“”\"'’.]", "", n)
    n = re.sub(r"\b(jr|sr|ii|iii)\b", "", n)
    return " ".join(n.split())


def to_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_dt(v: Any) -> datetime | None:
    """ISO-8601 string, unix seconds or unix milliseconds -> aware UTC datetime."""
    if v is None or v == "":
        return None
    if isinstance(v, int | float) or (isinstance(v, str) and v.isdigit()):
        x = float(v)
        if x > 1e11:  # milliseconds
            x /= 1000.0
        return datetime.fromtimestamp(x, tz=UTC)
    if isinstance(v, str):
        try:
            dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            return None
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    return None


def clean_price(v: Any, *, is_ask: bool = False) -> float | None:
    """Price 0..1, with 'no bid' (0) and 'no ask' (0 or 1) mapped to None."""
    p = to_float(v)
    if p is None:
        return None
    if p <= 0.0:
        return None
    if is_ask and p >= 1.0:
        return None
    if p > 1.0:
        return None
    return p


# --------------------------------------------------------------------------------------
# Party enrichment across contracts (candidate -> party)
# --------------------------------------------------------------------------------------


def race_key(c: ExternalContract) -> tuple[str | None, str | None, int | None]:
    return (c.office.value if c.office else None, c.state, c.district)


def enrich_candidate_parties(contracts: Sequence[ExternalContract]) -> list[ExternalContract]:
    """Fill ``party`` on candidate-semantics contracts from party-semantics contracts in
    the same race (either source) that name the same candidate. Marks
    ``party_inferred=True`` so the mapping team can review it."""
    known: dict[tuple[tuple[str | None, str | None, int | None], str], Party] = {}
    for c in contracts:
        if c.party is not None and c.candidate and not c.party_inferred:
            known.setdefault((race_key(c), normalize_name(c.candidate)), c.party)
    out: list[ExternalContract] = []
    for c in contracts:
        if c.semantics is Semantics.CANDIDATE and c.party is None and c.candidate:
            p = known.get((race_key(c), normalize_name(c.candidate)))
            if p is not None:
                c = c.model_copy(
                    update={
                        "party": p,
                        "party_inferred": True,
                        "notes": [*c.notes, f"party {p.value} inferred from other contract"],
                    }
                )
        out.append(c)
    return out


# --------------------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------------------


def save_contracts(path: str | Path, contracts: Sequence[ExternalContract]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": utcnow().isoformat(),
        "count": len(contracts),
        "contracts": [c.model_dump(mode="json") for c in contracts],
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False))
    tmp.replace(p)


def load_contracts(path: str | Path) -> list[ExternalContract]:
    data = json.loads(Path(path).read_text())
    return [ExternalContract.model_validate(c) for c in data["contracts"]]


def counts_by_office(contracts: Iterable[ExternalContract]) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in contracts:
        k = c.office.value if c.office else "unknown"
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


# --------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------


class HttpError(RuntimeError):
    def __init__(self, status: int, url: str) -> None:
        super().__init__(f"HTTP {status} for {url}")
        self.status = status


class RateLimitedFetcher:
    """Token-bucket rate limit + retry on 429/5xx/network errors for public GET/POSTs."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        rps: float,
        burst: float | None = None,
        max_retries: int = 5,
        backoff_base_s: float = 1.0,
        name: str = "http",
    ) -> None:
        self.client = client
        cap = burst if burst is not None else max(1.0, rps)
        self.bucket = TokenBucket(cap, period_s=cap / rps)
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.name = name
        self.requests = 0
        self.errors = 0
        self.throttled = 0

    async def _acquire(self) -> None:
        while not self.bucket.try_acquire():  # noqa: ASYNC110 - token bucket wait
            await asyncio.sleep(max(self.bucket.wait_time(), 0.005))

    async def request_json(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            await self._acquire()
            self.requests += 1
            try:
                resp = await self.client.request(
                    method, url, params=params, json=json_body, headers=headers
                )
            except httpx.HTTPError as exc:
                self.errors += 1
                last_exc = exc
                log.warning("http.error", feed=self.name, url=url, error=type(exc).__name__)
                await asyncio.sleep(self.backoff_base_s * (2**attempt))
                continue
            if resp.status_code == 429:
                self.throttled += 1
                retry_after = to_float(resp.headers.get("retry-after"))
                wait = retry_after if retry_after else self.backoff_base_s * (2**attempt)
                log.warning("http.429", feed=self.name, url=url, wait_s=wait)
                self.bucket.penalize(min(wait, 60.0))
                await asyncio.sleep(min(wait, 60.0))
                continue
            if resp.status_code >= 500:
                self.errors += 1
                last_exc = HttpError(resp.status_code, url)
                await asyncio.sleep(self.backoff_base_s * (2**attempt))
                continue
            if resp.status_code >= 400:
                self.errors += 1
                raise HttpError(resp.status_code, url)
            return resp.json()
        raise last_exc or HttpError(429, url)


# --------------------------------------------------------------------------------------
# Health
# --------------------------------------------------------------------------------------


@dataclass
class FeedStats:
    source: str
    ws_enabled: bool = False
    ws_connected: bool = False
    ws_connects: int = 0
    ws_disconnects: int = 0
    ws_messages: int = 0
    last_ws_message: datetime | None = None
    rest_polls: int = 0
    last_rest_poll: datetime | None = None
    quotes_emitted: int = 0
    last_quote: datetime | None = None
    errors: int = 0
    last_error: str | None = None
    tracked: int = 0
    quoted: set[str] = field(default_factory=set)

    def as_dict(self) -> dict[str, Any]:
        def iso(d: datetime | None) -> str | None:
            return d.isoformat() if d else None

        return {
            "source": self.source,
            "ws_enabled": self.ws_enabled,
            "ws_connected": self.ws_connected,
            "ws_connects": self.ws_connects,
            "ws_disconnects": self.ws_disconnects,
            "ws_messages": self.ws_messages,
            "last_ws_message": iso(self.last_ws_message),
            "rest_polls": self.rest_polls,
            "last_rest_poll": iso(self.last_rest_poll),
            "quotes_emitted": self.quotes_emitted,
            "last_update": iso(self.last_quote),
            "errors": self.errors,
            "last_error": self.last_error,
            "tracked": self.tracked,
            "quoted": len(self.quoted),
        }


def backoff_delay(attempt: int, base: float = 1.0, cap: float = 30.0) -> float:
    return float(min(cap, base * (2 ** max(0, attempt))))
