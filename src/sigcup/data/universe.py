"""SIG market universe: load every tournament market and parse its title into a race.

Title templates (verified against the live snapshot of 2026-10-01, 237 markets):

- ``Will the {Democratic|Republican|Independent} Party win the {State} {Senate|Governor}?``
- ``Will the {Democratic|Republican} Party win the {ST-NN} House race?``
- ``Will the {Democratic|Republican} Party win the U.S. {House|Senate}?``  (chamber control)

Parsing is strict: anything that does not match a template exactly raises
:class:`TitleParseError`. We never guess a race from a fuzzy title, because a wrong
parse means trading the wrong race.

"Independent Party" markets exist (MT Senate, NE Senate, RI Governor). The shared
``Party`` enum has only D/R, so these parse with ``party=None`` and
``party_label="I"``; they are never auto-matched by sign inversion.

This module performs only read-only GETs against SIG (markets, relationships, bulk
prices). It never touches order endpoints.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from sigcup.core.models import Exchange, Market, Office, Party, Quote, RaceKey

PartyLabel = Literal["D", "R", "I"]

STATE_CODES: dict[str, str] = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA",
    "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
    "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC",
    "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT",
    "Virginia": "VA", "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI",
    "Wyoming": "WY",
}  # fmt: skip
USPS_CODES: frozenset[str] = frozenset(STATE_CODES.values())
STATE_NAMES: dict[str, str] = {v: k for k, v in STATE_CODES.items()}

CHAMBER_HOUSE = "US-HOUSE"
CHAMBER_SENATE = "US-SENATE"

_PARTY_WORDS: dict[str, PartyLabel] = {"Democratic": "D", "Republican": "R", "Independent": "I"}

_PREFIX = r"^Will the (?P<party>Democratic|Republican|Independent) Party win the "
_RE_STATEWIDE = re.compile(_PREFIX + r"(?P<state>[A-Z][A-Za-z ]+?) (?P<office>Senate|Governor)\?$")
# House districts: two-letter code and a 2-digit number. "AL" (at-large) is accepted
# so an at-large title parses as district 0 if SIG ever lists one (none as of 10-01).
_RE_HOUSE = re.compile(_PREFIX + r"(?P<st>[A-Z]{2})-(?P<dist>\d{2}|AL) House race\?$")
_RE_CHAMBER = re.compile(_PREFIX + r"U\.S\. (?P<chamber>House|Senate)\?$")

SIG_BASE_URL = "https://sig.thesuper.market/api/v1"
TOURNAMENT_ID = "bda92870-621e-47b0-bc3c-3602c5c26f55"
TOURNAMENT_SLUG = "midterm-elections"


class TitleParseError(ValueError):
    """The title does not match any known SIG template exactly."""


@dataclass(frozen=True, slots=True)
class ParsedTitle:
    party_label: PartyLabel
    race: RaceKey

    @property
    def party(self) -> Party | None:
        if self.party_label == "D":
            return Party.DEM
        if self.party_label == "R":
            return Party.REP
        return None


def parse_title(title: str) -> ParsedTitle:
    """Parse a SIG market title. Raises :class:`TitleParseError` on anything unexpected."""
    t = title.strip()
    if m := _RE_CHAMBER.match(t):
        label = _PARTY_WORDS[m["party"]]
        if label == "I":
            raise TitleParseError(f"independent chamber market not supported: {title!r}")
        st = CHAMBER_HOUSE if m["chamber"] == "House" else CHAMBER_SENATE
        return ParsedTitle(label, RaceKey(office=Office.CHAMBER, state=st))
    if m := _RE_HOUSE.match(t):
        label = _PARTY_WORDS[m["party"]]
        st = m["st"]
        if st not in USPS_CODES:
            raise TitleParseError(f"unknown state code {st!r} in {title!r}")
        dist = 0 if m["dist"] == "AL" else int(m["dist"])
        return ParsedTitle(label, RaceKey(office=Office.HOUSE, state=st, district=dist))
    if m := _RE_STATEWIDE.match(t):
        label = _PARTY_WORDS[m["party"]]
        name = m["state"]
        if name not in STATE_CODES:
            raise TitleParseError(f"unknown state name {name!r} in {title!r}")
        office = Office.SENATE if m["office"] == "Senate" else Office.GOVERNOR
        return ParsedTitle(label, RaceKey(office=office, state=STATE_CODES[name]))
    raise TitleParseError(f"title matches no template: {title!r}")


def _parse_dt(v: Any) -> datetime | None:
    if not v:
        return None
    return datetime.fromisoformat(str(v).replace("Z", "+00:00"))


@dataclass(slots=True)
class UniverseMarket:
    """A SIG market plus parse details that don't fit the shared ``Market`` contract."""

    market: Market
    party_label: PartyLabel | None
    parse_error: str | None = None

    @property
    def exchange(self) -> Exchange | None:
        return self.market.exchanges[0] if len(self.market.exchanges) == 1 else None


def market_from_api(raw: Mapping[str, Any]) -> UniverseMarket:
    """Convert one SIG ``Market`` JSON object (API schema) into a parsed UniverseMarket."""
    title = str(raw["title"])
    exchanges = [
        Exchange(
            exchange_id=str(e["id"]),
            market_id=str(raw["id"]),
            option=e.get("option"),
            initial_price=e.get("initialPrice"),
            latest_price=e.get("latestPrice"),
        )
        for e in raw.get("exchanges", [])
    ]
    parsed: ParsedTitle | None
    err: str | None = None
    try:
        parsed = parse_title(title)
    except TitleParseError as exc:
        parsed, err = None, str(exc)
    market = Market(
        market_id=str(raw["id"]),
        title=title,
        status=raw.get("status", "open"),
        is_composite=bool(raw.get("isComposite", False)),
        is_multi_outcome=bool(raw.get("isMultiOutcome", False)),
        settlement_date=_parse_dt(raw.get("settlementDate")),
        settled_with=raw.get("settledWith"),
        categories=list(raw.get("categories") or []),
        exchanges=exchanges,
        race=parsed.race if parsed else None,
        party=parsed.party if parsed else None,
    )
    return UniverseMarket(market, parsed.party_label if parsed else None, err)


@dataclass(slots=True)
class Universe:
    markets: list[UniverseMarket]
    relationships: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_raw(
        cls, raw_markets: Iterable[Mapping[str, Any]],
        relationships: Iterable[dict[str, Any]] = (),
    ) -> Universe:
        return cls([market_from_api(m) for m in raw_markets], list(relationships))

    @classmethod
    def from_snapshot(cls, markets_path: Path, relationships_path: Path | None = None) -> Universe:
        mk = json.loads(markets_path.read_text())
        rel: list[dict[str, Any]] = []
        if relationships_path is not None and relationships_path.exists():
            rel = json.loads(relationships_path.read_text()).get("relationships", [])
        return cls.from_raw(mk["markets"], rel)

    # --- queries -----------------------------------------------------------------------
    @property
    def parsed(self) -> list[UniverseMarket]:
        return [m for m in self.markets if m.market.race is not None]

    @property
    def failures(self) -> list[UniverseMarket]:
        return [m for m in self.markets if m.market.race is None]

    def by_race(self) -> dict[RaceKey, list[UniverseMarket]]:
        out: dict[RaceKey, list[UniverseMarket]] = defaultdict(list)
        for m in self.parsed:
            assert m.market.race is not None
            out[m.market.race].append(m)
        return dict(out)

    def by_exchange(self) -> dict[str, UniverseMarket]:
        return {e.exchange_id: m for m in self.markets for e in m.market.exchanges}

    def duplicates(self) -> list[tuple[RaceKey, str]]:
        """(race, party_label) pairs that appear more than once: must be zero."""
        c = Counter((m.market.race, m.party_label) for m in self.parsed)
        return [(r, p) for (r, p), n in c.items() if n > 1 and r is not None and p is not None]

    def linked_market_ids(self) -> set[str]:
        """Market ids that appear anywhere in a relationship payload."""
        ids: set[str] = set()

        def walk(o: Any) -> None:
            if isinstance(o, dict):
                for k, v in o.items():
                    if k in ("marketId", "market_id") and v is not None:
                        ids.add(str(v))
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        walk(self.relationships)
        return ids

    def verify_report(self) -> dict[str, Any]:
        """The VERIFY facts from the reference doc (§4 items 8-9)."""
        races = self.by_race()
        office_counts = Counter(
            m.market.race.office.value for m in self.parsed if m.market.race is not None
        )
        race_counts = Counter(r.office.value for r in races)
        single_party = sorted(
            r.label for r, ms in races.items()
            if {m.party_label for m in ms} & {"D", "R"} != {"D", "R"}
        )
        with_ind = sorted(
            r.label for r, ms in races.items() if any(m.party_label == "I" for m in ms)
        )
        multi_ex = [m.market.market_id for m in self.markets if len(m.market.exchanges) != 1]
        return {
            "total_markets": len(self.markets),
            "parsed": len(self.parsed),
            "parse_failures": [(m.market.title, m.parse_error) for m in self.failures],
            "markets_by_office": dict(office_counts),
            "races_by_office": dict(race_counts),
            "races_total": len(races),
            "races_missing_D_or_R": single_party,
            "races_with_independent_market": with_ind,
            "composite_markets": [
                (m.market.market_id, m.market.title, [e.exchange_id for e in m.market.exchanges])
                for m in self.markets if m.market.is_composite
            ],
            "markets_not_single_exchange": multi_ex,
            "duplicate_race_party": [(r.label, p) for r, p in self.duplicates()],
            "relationships_total": len(self.relationships),
            "markets_with_relationship_links": sorted(self.linked_market_ids()),
            "categories": dict(Counter("/".join(m.market.categories) for m in self.markets)),
            "statuses": dict(Counter(m.market.status for m in self.markets)),
        }


# --------------------------------------------------------------------------------------
# Minimal read-only SIG fetchers (snapshot + bulk prices). Workstream A owns the full
# client; these exist so the mapping can be built independently and re-run at 08:00.
# --------------------------------------------------------------------------------------


async def _get_paginated(
    client: httpx.AsyncClient, path: str, params: dict[str, Any], max_pages: int = 20
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    cursor: str | None = None
    for _ in range(max_pages):
        p = dict(params)
        if cursor:
            p["cursor"] = cursor
        r = await client.get(path, params=p)
        r.raise_for_status()
        body = r.json()
        items.extend(body.get("data") or [])
        cursor = (body.get("pagination") or {}).get("nextCursor")
        if not cursor:
            return items
    raise RuntimeError(f"pagination for {path} exceeded {max_pages} pages")


def _client(api_key: str, base_url: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=base_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=30.0
    )


async def fetch_sig_snapshot(
    api_key: str,
    *,
    base_url: str = SIG_BASE_URL,
    slug: str = TOURNAMENT_SLUG,
    tournament_id: str = TOURNAMENT_ID,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (markets, relationships) raw JSON for the tournament. ~4 reads."""
    async with _client(api_key, base_url) as c:
        markets = await _get_paginated(c, f"/tournaments/{slug}/markets", {"limit": 100})
        rels = await _get_paginated(
            c, "/relationships", {"limit": 100, "tournamentId": tournament_id}
        )
    return markets, rels


async def fetch_sig_quotes(
    api_key: str,
    exchange_ids: Sequence[str],
    *,
    base_url: str = SIG_BASE_URL,
    tournament_id: str = TOURNAMENT_ID,
) -> dict[str, Quote]:
    """Bulk top-of-book via ``GET /exchanges/prices`` (<=100 ids per read)."""
    out: dict[str, Quote] = {}
    async with _client(api_key, base_url) as c:
        for i in range(0, len(exchange_ids), 100):
            chunk = exchange_ids[i : i + 100]
            r = await c.get(
                "/exchanges/prices",
                params={"ids": ",".join(chunk), "tournamentId": tournament_id},
            )
            r.raise_for_status()
            for row in r.json().get("data", []):
                q = Quote(
                    exchange_id=str(row["exchangeId"]),
                    market_id=str(row["marketId"]),
                    latest_price=row.get("latestPrice"),
                    best_bid=row.get("bestBid"),
                    best_ask=row.get("bestAsk"),
                    spread=row.get("spread"),
                )
                out[q.exchange_id] = q
    return out


def save_snapshot(
    markets: list[dict[str, Any]], relationships: list[dict[str, Any]], out_dir: Path, day: str
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = out_dir / f"sig_markets_{day}.json"
    rp = out_dir / f"sig_relationships_{day}.json"
    mp.write_text(json.dumps(
        {"fetched_via": f"/tournaments/{TOURNAMENT_SLUG}/markets",
         "tournament_id": TOURNAMENT_ID, "markets": markets}, indent=1))
    rp.write_text(json.dumps({"tournament_id": TOURNAMENT_ID, "relationships": relationships},
                             indent=1))
    return mp, rp
