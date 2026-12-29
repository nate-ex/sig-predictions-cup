"""Market universe for the mock SIG server.

Two sources:
- ``generate_universe()``: a deterministic synthetic universe shaped like production
  (237 binary markets: 4 chamber-control + 233 race markets, one exchange each).
- ``load_snapshot(path)``: real markets captured from SIG into ``data/snapshots/`` as JSON.
  Accepted shapes: a list of API ``Market`` objects, ``{"data": [...]}`` (one GET /markets
  page), or ``{"markets": [...], "prices": [BulkExchangePrice...], "fair_values": {...},
  "tournament": {...}}``.

Fair values are what the seeded SIG market maker quotes around.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STATE_NAMES: dict[str, str] = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
}

SENATE_2026 = (
    "AL AK AR CO DE FL GA ID IL IA KS KY LA ME MA MI MN MS MT NE NH NJ NM NC OH OK OR RI "
    "SC SD TN TX VA WV WY"
).split()
GOVERNOR_2026 = (
    "AL AK AZ AR CA CO CT FL GA HI ID IL IA KS ME MD MA MI MN NE NV NH NM NY OH OK OR PA "
    "RI SC SD TN TX VT WI WY"
).split()
HOUSE_2026 = (
    "AK-01 AZ-01 AZ-06 CA-13 CA-22 CA-27 CA-45 CA-47 CO-03 CO-08 FL-13 IA-01 IA-03 "
    "ME-02 MI-03 MI-07 MI-08 MI-10 MN-02 NC-01 NE-02 NJ-07 NM-02 NV-01 NV-03 NV-04 NY-01 "
    "NY-03 NY-04 NY-17 NY-19 NY-22 OH-09 OH-13 OR-05 PA-01 PA-07 PA-08 PA-10 TX-15 TX-28 "
    "TX-34 VA-02 VA-07 WA-03 WI-03"
).split()

DEM = "Democratic"
REP = "Republican"


@dataclass
class ExchangeFixture:
    exchange_id: str
    option: str | None = "YES"
    initial_price: float | None = 0.5
    fair_value: float = 0.5  # what the seeded market maker quotes around


@dataclass
class MarketFixture:
    market_id: str
    title: str
    status: str = "open"
    categories: list[str] = field(default_factory=lambda: ["Election Outcome"])
    is_composite: bool = False
    is_multi_outcome: bool = False
    settlement_date: str | None = "2026-11-03T00:00:00.000Z"
    created_at: str = "2026-09-15T00:00:00.000Z"
    exchanges: list[ExchangeFixture] = field(default_factory=list)


@dataclass
class TournamentFixture:
    id: str = "6f1c1f9e-2026-4d1a-9c55-5e1ec7105c0d"
    slug: str = "midterm-elections"
    name: str = "2026 Midterm Elections"
    description: str | None = "Susquehanna Predictions Cup, 2026 Midterm Elections"
    status: str = "active"
    start_date: str = "2026-10-01T16:00:00.000Z"
    end_date: str = "2026-11-04T17:00:00.000Z"
    initial_balance: float = 100_000.0
    currency_name: str = "SUSQies"


@dataclass
class Universe:
    tournament: TournamentFixture
    markets: list[MarketFixture]

    @property
    def exchange_count(self) -> int:
        return sum(len(m.exchanges) for m in self.markets)


def _unit(label: str, seed: int) -> float:
    """Deterministic pseudo-random number in [0, 1) from a label."""
    h = hashlib.sha256(f"{seed}:{label}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def _tick(p: float) -> float:
    return round(min(0.97, max(0.03, round(p / 0.005) * 0.005)), 3)


def generate_universe(seed: int = 7, *, house_single_party: int = 1) -> Universe:
    """237 markets: 4 chamber + 35 Senate x2 + 36 Governor x2 + House (46 races, the last
    ``house_single_party`` with only a Democratic market), one YES exchange each."""
    markets: list[MarketFixture] = []
    next_market = 100
    next_exchange = 1000

    def add(title: str, fv: float, *, chamber: bool = False) -> None:
        nonlocal next_market, next_exchange
        markets.append(
            MarketFixture(
                market_id=str(next_market),
                title=title,
                categories=["Other"] if chamber else ["Election Outcome"],
                is_composite=chamber,
                settlement_date=None if chamber else "2026-11-03T00:00:00.000Z",
                exchanges=[ExchangeFixture(exchange_id=str(next_exchange), fair_value=_tick(fv))],
            )
        )
        next_market += 1
        next_exchange += 1

    chamber_fv = {"House": 0.70, "Senate": 0.35}
    for chamber, d in chamber_fv.items():
        add(f"Will the {DEM} Party win the U.S. {chamber}?", d, chamber=True)
        add(f"Will the {REP} Party win the U.S. {chamber}?", 1 - d, chamber=True)

    def race(label: str, title_suffix: str, *, single: bool = False) -> None:
        d = 0.05 + 0.9 * _unit(label, seed)
        third = 0.01 if _unit(label + ":3p", seed) > 0.8 else 0.0
        add(f"Will the {DEM} Party win the {title_suffix}?", d)
        if not single:
            add(f"Will the {REP} Party win the {title_suffix}?", 1 - d - third)

    for st in SENATE_2026:
        race(f"senate:{st}", f"{STATE_NAMES[st]} Senate")
    for st in GOVERNOR_2026:
        race(f"governor:{st}", f"{STATE_NAMES[st]} Governor")
    n_house = len(HOUSE_2026)
    for i, district in enumerate(HOUSE_2026):
        race(
            f"house:{district}", f"{district} House race", single=i >= n_house - house_single_party
        )

    return Universe(tournament=TournamentFixture(), markets=markets)


# --------------------------------------------------------------------------------------
# Snapshots
# --------------------------------------------------------------------------------------


def _fv_from_price_row(row: dict[str, Any]) -> float | None:
    bid, ask, last = row.get("bestBid"), row.get("bestAsk"), row.get("latestPrice")
    if isinstance(bid, int | float) and isinstance(ask, int | float):
        return (float(bid) + float(ask)) / 2
    if isinstance(last, int | float):
        return float(last)
    return None


def universe_from_snapshot(raw: Any) -> Universe:
    """Build a Universe from captured SIG JSON (see module docstring for shapes)."""
    tournament = TournamentFixture()
    prices: dict[str, float] = {}
    if isinstance(raw, list):
        market_rows: list[dict[str, Any]] = raw
    elif isinstance(raw, dict):
        market_rows = list(raw.get("markets") or raw.get("data") or [])
        t = raw.get("tournament")
        if isinstance(t, dict):
            tournament = TournamentFixture(
                id=str(t.get("id", tournament.id)),
                slug=str(t.get("slug", tournament.slug)),
                name=str(t.get("name", tournament.name)),
                description=t.get("description", tournament.description),
                status=str(t.get("status", tournament.status)),
                start_date=str(t.get("startDate") or tournament.start_date),
                end_date=str(t.get("endDate") or tournament.end_date),
                initial_balance=float(t.get("initialBalance", tournament.initial_balance)),
                currency_name=str(t.get("currencyName", tournament.currency_name)),
            )
        for row in raw.get("prices") or []:
            fv = _fv_from_price_row(row)
            if fv is not None:
                prices[str(row["exchangeId"])] = fv
        for ex_id, fv in (raw.get("fair_values") or {}).items():
            prices[str(ex_id)] = float(fv)
    else:
        raise ValueError("unrecognised snapshot shape")

    markets: list[MarketFixture] = []
    for m in market_rows:
        exchanges = []
        for ex in m.get("exchanges", []):
            ex_id = str(ex["id"])
            init = ex.get("initialPrice")
            fv = prices.get(ex_id)
            if fv is None:
                latest = ex.get("latestPrice")
                fv = float(latest if latest is not None else (init if init is not None else 0.5))
            exchanges.append(
                ExchangeFixture(
                    exchange_id=ex_id,
                    option=ex.get("option"),
                    initial_price=None if init is None else float(init),
                    fair_value=_tick(fv),
                )
            )
        markets.append(
            MarketFixture(
                market_id=str(m["id"]),
                title=str(m["title"]),
                status=str(m.get("status", "open")),
                categories=list(m.get("categories") or []),
                is_composite=bool(m.get("isComposite", False)),
                is_multi_outcome=bool(m.get("isMultiOutcome", False)),
                settlement_date=m.get("settlementDate"),
                created_at=str(m.get("createdAt") or "2026-09-15T00:00:00.000Z"),
                exchanges=exchanges,
            )
        )
    return Universe(tournament=tournament, markets=markets)


def load_snapshot(path: str | Path) -> Universe:
    return universe_from_snapshot(json.loads(Path(path).read_text()))


def dump_snapshot(universe: Universe, path: str | Path) -> None:
    """Write a universe in the snapshot shape (round-trips through ``load_snapshot``)."""
    t = universe.tournament
    payload = {
        "captured_at": datetime.now(UTC).isoformat(),
        "tournament": {
            "id": t.id,
            "slug": t.slug,
            "name": t.name,
            "description": t.description,
            "status": t.status,
            "startDate": t.start_date,
            "endDate": t.end_date,
            "initialBalance": t.initial_balance,
            "currencyName": t.currency_name,
        },
        "markets": [
            {
                "id": m.market_id,
                "title": m.title,
                "status": m.status,
                "categories": m.categories,
                "isComposite": m.is_composite,
                "isMultiOutcome": m.is_multi_outcome,
                "settlementDate": m.settlement_date,
                "createdAt": m.created_at,
                "exchanges": [
                    {
                        "id": e.exchange_id,
                        "option": e.option,
                        "initialPrice": e.initial_price,
                        "latestPrice": None,
                    }
                    for e in m.exchanges
                ],
            }
            for m in universe.markets
        ],
        "fair_values": {e.exchange_id: e.fair_value for m in universe.markets for e in m.exchanges},
    }
    Path(path).write_text(json.dumps(payload, indent=1))
