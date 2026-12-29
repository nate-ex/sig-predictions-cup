"""New-market sniper (approved by Nate ~16:00 ET, 2026-10-01).

Why: 73% of day 1's careless "sweep" flow hit the 12 NEWEST markets (exchanges
1066-1077), very likely because new listings show up first on SIG's site. If SIG lists
more markets, being first with deep resting orders and a fair value is the edge.

Pipeline (deterministic code only; no LLM anywhere in this path):

1. LISTING WATCHER. Every ``poll_interval_s`` (60 s) read ``GET /markets?tournamentId=..``
   (cursor-paged, status=any; ~3 reads) on a dedicated read key (``read_key``, default
   ``"extra5"``, resolved at wiring time), diff against the previous snapshot and the
   mapping table: NEW_MARKET, NEW_EXCHANGE (on an existing market), REOPENED (closed ->
   open), STATUS (open -> closed/settled), REMOVED. On the first poll, any market whose
   exchange is not in the mapping table counts as new (it was listed while we were down).
2. AUTO-ONBOARDING. Parse the title with the strict template parser
   (``data.universe.parse_title``), find Kalshi/Polymarket contracts for that race (cached
   discovery files; one throttled re-discovery if the race is missing), build the mapping
   row with the existing matcher (``data.mapping.build_row``), fetch LIVE external quotes
   for the two matched contracts, then score the mapping (:func:`assess_mapping`).

   AUTO-VERIFY RULE (Nate approved fast auto-verification for unambiguous cases). The row
   is set ``verified`` automatically ONLY if every check passes:

   - ``title_template``: the title matched a SIG template exactly, party is D or R;
   - ``binary_market``: exactly one exchange, not composite, not multi-outcome;
   - ``kalshi_party`` / ``poly_party``: BOTH sources matched, both with party semantics
     ("party X wins"), same party as the SIG title, party stated by the source (not
     inferred from a sibling contract);
   - ``exact_race``: both contracts' (office, state, district) equal the parsed race, both
     signs are +1 (no inversion), and the matcher raised no CHECK/AMBIGUOUS/INFERRED note;
   - ``sources_agree``: live two-sided quotes on both (spread <= 0.10) whose mids agree
     within ``agree_within`` (0.03);
   - ``no_flags``: no third-party, RCV, runoff or fusion flag on the race;
   - ``no_duplicate``: no other non-rejected mapping row already covers the same race and
     party (a relisting/replacement market needs a human).

   Otherwise the row is saved as ``auto`` with a ``NEWMKT-PENDING`` note and Nate gets a
   Telegram request: "reply /approve <exchange_id>" (or /reject). Either way the row is
   persisted to race_map.csv through ``MappingTable`` with an audit note.
3. GO-LIVE within seconds of verification: subscribe the market's realtime channel
   (``SigRealtime.add_markets`` if present, else REST book polling), start an external
   quote bridge for the new Kalshi/Polymarket ids (the running feeds only know the
   startup tickers), reload the FV engine's mapping, add the exchange to the catcher's
   deep-ladder targets (``Catcher.set_config``) or, if the catcher's deep ladder is not
   running, place this module's own deep ladder (offsets 0.40/0.60/0.80/0.95 through fair
   + one level one tick in front of any competitor bucket >= 20k shares, <= 1,500 cost per
   level), plus a sniper scan of the fresh book (the SIG MM's seed quotes are often far
   from consensus) for ``snipe_window_s``.
4. ALERTS on every listing / status change (what, mapping confidence, auto-verified or
   awaiting /approve) via ``AlertEvent`` on the bus.

Every order goes through the risk-gated ``OrderGateway`` under its OWN risk family
``newmkt`` (strategies ``newmkt:ladder`` / ``newmkt:snipe``; ``StrategyConfig("newmkt")``
in ``risk/limits.py``), so it trades LIVE only when ``newmkt`` is listed in
``--live-strategies``; the account limits, cash floor, loss stops and kill switch apply
unchanged. (When the catcher's deep ladder rests the new exchange, those orders are the
catcher's own, family ``catcher``; the app only allows that when the catcher and
``newmkt`` run in the same mode, and turns auto-verify off while ``newmkt`` is paper.)
Kill / pause -> no new orders; on kill our own resting orders are cancelled one by one
(never ``cancel_all``).

The Telegram bot runs in a separate process, so /approve and /reject reach this bot
through a small JSONL inbox file (:func:`telegram_command` writes it; the bot polls it
every tick). Only exchanges this pipeline marked ``NEWMKT-PENDING`` can be approved this
way: the inbox can never verify an arbitrary row.
"""

from __future__ import annotations

import inspect
import json
import math
import re
import uuid
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import structlog
from pydantic import BaseModel, ConfigDict

from sigcup.clients.sig_parse import parse_exchange_book
from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import Clock, SystemClock
from sigcup.core.config import PROJECT_ROOT
from sigcup.core.interfaces import OrderGateway
from sigcup.core.models import (
    MIN_PRICE,
    TICK,
    Action,
    AlertEvent,
    AlertLevel,
    Event,
    ExternalQuote,
    ExternalQuoteEvent,
    FairValue,
    KeyName,
    KillEvent,
    MappingRow,
    MappingStatus,
    OrderBook,
    OrderIntent,
    OrderStatus,
    OrderUpdateEvent,
    PauseEvent,
    RaceKey,
    RiskDecision,
    Semantics,
    Side,
    Source,
    Speed,
    round_to_tick,
)
from sigcup.data.mapping import (
    ExternalContract,
    MappingTable,
    MappingValidationError,
    build_row,
    external_from_dict,
    load_external_snapshot,
)
from sigcup.data.universe import TOURNAMENT_ID, UniverseMarket, market_from_api

log = structlog.get_logger(__name__)

LADDER_STRATEGY = "newmkt:ladder"  # risk family "newmkt"
SNIPE_STRATEGY = "newmkt:snipe"  # risk family "newmkt"
PENDING_MARK = "NEWMKT-PENDING"
APPROVED_MARK = "NEWMKT-APPROVED"
REJECTED_MARK = "NEWMKT-REJECTED"
RULE_ACTOR = "new-market rule"
DEFAULT_MAPPING_PATH = PROJECT_ROOT / "data" / "mappings" / "race_map.csv"
DEFAULT_INBOX = PROJECT_ROOT / "data" / "mappings" / "new_market_inbox.jsonl"
DEFAULT_KALSHI_JSON = PROJECT_ROOT / "data" / "external" / "kalshi_midterm_markets.json"
DEFAULT_POLY_JSON = PROJECT_ROOT / "data" / "external" / "polymarket_midterm_markets.json"
EPS = 1e-9
_EXCHANGE_ID_RE = re.compile(r"^\d{1,12}$")


class NewMarketConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    tournament_id: str = TOURNAMENT_ID
    # Key names as strings, resolved against the live KeyName enum at wiring time
    # (:func:`resolve_key`), so EXTRA5..EXTRA8 can be added without touching this file.
    read_key: str = "extra5"
    write_key: str = "extra5"
    fallback_write_keys: tuple[str, ...] = ("extra4", "sniper", "ops")
    poll_interval_s: float = 60.0
    page_limit: int = 100
    max_pages: int = 20
    reads_per_min: int = 20  # this module's own cap on the read key (watcher ~3/min)
    writes_per_min: int = 10
    min_write_spacing_s: float = 3.0
    tick_s: float = 2.0
    mapping_path: Path | None = DEFAULT_MAPPING_PATH
    inbox_path: Path | None = DEFAULT_INBOX
    inbox_max_age_s: float = 24 * 3600.0
    # ---- auto-verify
    auto_verify: bool = True
    agree_within: float = 0.03
    max_quote_spread: float = 0.10
    # ---- go-live
    use_catcher: bool = True
    deep_offsets: tuple[float, ...] = (0.40, 0.60, 0.80, 0.95)
    deep_level_cost: float = 1_500.0
    bucket_front: bool = True
    bucket_min_qty: float = 20_000.0
    bucket_min_through: float = 0.20
    ladder_ttl_s: float = 1_800.0
    ladder_rearm_s: float = 2.0
    ladder_fv_move_cancel: float = 0.05
    reject_cooldown_s: float = 600.0
    min_confidence: float = 0.7
    fv_max_age_s: float = 60.0
    min_price: float = MIN_PRICE
    # ---- snipe of the fresh book
    snipe_enabled: bool = True
    snipe_min_edge: float = 0.07
    snipe_cost_cap: float = 1_500.0
    snipe_ttl_s: float = 15.0
    snipe_window_s: float = 600.0
    snipe_rescan_s: float = 5.0
    book_depth: int = 200
    book_poll_s: float = 10.0  # REST book refresh while realtime cannot add the market
    # ---- external quote bridge (new tickers are not on the running feeds)
    bridge_enabled: bool = True
    bridge_interval_s: float = 10.0
    # ---- external re-discovery when a race is missing from the cached files
    rediscover_min_interval_s: float = 600.0


# --------------------------------------------------------------------------------------
# Protocols (duck-typed so other workstreams' classes plug in without imports)
# --------------------------------------------------------------------------------------


class HttpReader(Protocol):
    """``SigHttp`` (rate-limited, retried, logged): ``get`` returns parsed JSON."""

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any: ...


class FvEngineLike(Protocol):
    def get(self, exchange_id: str) -> FairValue | None: ...

    def reload_mapping(self) -> None: ...


class ContractSource(Protocol):
    async def contracts_for(
        self, race: RaceKey
    ) -> tuple[list[ExternalContract], list[ExternalContract]]: ...


class ExternalQuoteSource(Protocol):
    async def fetch(
        self, kalshi_tickers: Sequence[str], poly_tokens: Sequence[str]
    ) -> list[ExternalQuote]: ...


def resolve_key(name: str, available: Iterable[KeyName]) -> KeyName | None:
    """``"extra5"`` -> ``KeyName.EXTRA5`` if that key exists in ``available``."""
    want = name.strip().lower()
    return next((k for k in available if k.value == want), None)


# --------------------------------------------------------------------------------------
# Listing diff (pure)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MarketSnap:
    market_id: str
    title: str
    status: str
    exchange_ids: tuple[str, ...]


def snap_of(um: UniverseMarket) -> MarketSnap:
    m = um.market
    return MarketSnap(m.market_id, m.title, m.status,
                      tuple(e.exchange_id for e in m.exchanges))


class ChangeKind(StrEnum):
    NEW_MARKET = "new_market"
    NEW_EXCHANGE = "new_exchange"
    REOPENED = "reopened"
    STATUS = "status"
    REMOVED = "removed"


@dataclass(frozen=True, slots=True)
class ListingChange:
    kind: ChangeKind
    market_id: str
    title: str
    exchange_ids: tuple[str, ...]  # NEW_EXCHANGE: only the new ones
    old_status: str | None = None
    new_status: str | None = None


def diff_listings(
    prev: Mapping[str, MarketSnap] | None,
    cur: Sequence[MarketSnap],
    known_exchanges: Collection[str],
) -> list[ListingChange]:
    """Changes between two SIG listing snapshots.

    ``prev is None`` (first poll): only markets with an exchange missing from
    ``known_exchanges`` (the mapping table) are reported, as NEW_MARKET.
    """
    out: list[ListingChange] = []
    if prev is None:
        for s in cur:
            if any(e not in known_exchanges for e in s.exchange_ids):
                out.append(ListingChange(ChangeKind.NEW_MARKET, s.market_id, s.title,
                                         s.exchange_ids, None, s.status))
        return out
    seen: set[str] = set()
    for s in cur:
        seen.add(s.market_id)
        p = prev.get(s.market_id)
        if p is None:
            if any(e not in known_exchanges for e in s.exchange_ids):
                out.append(ListingChange(ChangeKind.NEW_MARKET, s.market_id, s.title,
                                         s.exchange_ids, None, s.status))
            continue
        new_ex = tuple(e for e in s.exchange_ids if e not in p.exchange_ids)
        if new_ex:
            out.append(ListingChange(ChangeKind.NEW_EXCHANGE, s.market_id, s.title, new_ex,
                                     p.status, s.status))
        if s.status != p.status:
            kind = (ChangeKind.REOPENED if s.status == "open" and p.status != "open"
                    else ChangeKind.STATUS)
            out.append(ListingChange(kind, s.market_id, s.title, s.exchange_ids,
                                     p.status, s.status))
    for mid, p in prev.items():
        if mid not in seen:
            out.append(ListingChange(ChangeKind.REMOVED, mid, p.title, p.exchange_ids,
                                     p.status, None))
    return out


# --------------------------------------------------------------------------------------
# Auto-verify rule (pure)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    ok: bool
    detail: str
    weight: float


@dataclass(frozen=True, slots=True)
class VerifyAssessment:
    checks: tuple[Check, ...]
    kalshi_p: float | None
    poly_p: float | None

    @property
    def passed(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.ok]

    @property
    def score(self) -> float:
        """Mapping confidence 0..1 (informational; the rule is ``passed``)."""
        return max(0.0, 1.0 - sum(c.weight for c in self.failures))

    def summary(self) -> str:
        if self.passed:
            return "all checks passed"
        return "; ".join(f"{c.name}: {c.detail}" for c in self.failures)


def quote_mid(q: ExternalQuote | None, max_spread: float) -> float | None:
    """Two-sided mid only (no last-trade fallback), spread <= ``max_spread``."""
    if q is None or q.bid is None or q.ask is None:
        return None
    if q.ask < q.bid - EPS or q.ask - q.bid > max_spread + EPS:
        return None
    return (q.bid + q.ask) / 2


def signed_p(mid: float | None, sign: int) -> float | None:
    if mid is None:
        return None
    return mid if sign == 1 else 1 - mid


def _same_race(c: ExternalContract | None, race: RaceKey | None) -> bool:
    return c is not None and race is not None and c.race == race


def assess_mapping(
    um: UniverseMarket,
    row: MappingRow,
    kalshi: ExternalContract | None,
    poly: ExternalContract | None,
    kalshi_p: float | None,
    poly_p: float | None,
    existing_rows: Iterable[MappingRow],
    *,
    agree_within: float = 0.03,
) -> VerifyAssessment:
    """Score one auto-built mapping row. ``kalshi_p``/``poly_p`` are LIVE mids already
    converted into this SIG exchange's YES terms (sign applied)."""
    m = um.market
    race = m.race
    checks: list[Check] = []
    title_ok = race is not None and um.party_label in ("D", "R") and um.parse_error is None
    checks.append(Check("title_template", title_ok,
                        "ok" if title_ok else (um.parse_error or
                                               f"party {um.party_label!r} is not D/R"), 0.25))
    binary = len(m.exchanges) == 1 and not m.is_composite and not m.is_multi_outcome
    checks.append(Check("binary_market", binary,
                        "ok" if binary else f"{len(m.exchanges)} exchanges / composite / "
                                            "multi-outcome", 0.25))
    for name, c, ext_id, sem in (
        ("kalshi_party", kalshi, row.kalshi_ticker, row.kalshi_semantics),
        ("poly_party", poly, row.poly_token_id, row.poly_semantics),
    ):
        if ext_id is None or c is None:
            checks.append(Check(name, False, "no contract matched", 0.15))
        elif sem is not Semantics.PARTY or c.semantics is not Semantics.PARTY:
            checks.append(Check(name, False, "candidate semantics (not 'party wins')", 0.15))
        elif c.party_inferred:
            checks.append(Check(name, False, "party inferred from a sibling contract", 0.15))
        else:
            checks.append(Check(name, True, "ok", 0.15))
    race_problems: list[str] = []
    for label, c, ext_id, sign in (("kalshi", kalshi, row.kalshi_ticker, row.kalshi_sign),
                                   ("poly", poly, row.poly_token_id, row.poly_sign)):
        if ext_id is None or c is None:
            race_problems.append(f"{label} missing")
            continue
        if not _same_race(c, race):
            race_problems.append(f"{label} race {c.race} != {race}")
        if sign != 1:
            race_problems.append(f"{label} inverted (other party's contract)")
        if c.party is not None and c.party != um.party_label:
            race_problems.append(f"{label} party {c.party} != {um.party_label}")
    for marker in ("CHECK:", "AMBIGUOUS", "INFERRED"):
        if marker in row.notes:
            race_problems.append(f"matcher note {marker.rstrip(':')}")
    checks.append(Check("exact_race", not race_problems,
                        "; ".join(race_problems) or "ok", 0.25))
    if kalshi_p is None or poly_p is None:
        checks.append(Check("sources_agree", False,
                            "no live two-sided quote on both sources", 0.2))
    else:
        gap = abs(kalshi_p - poly_p)
        checks.append(Check("sources_agree", gap <= agree_within + EPS,
                            f"K {kalshi_p:.3f} vs P {poly_p:.3f} (gap {gap:.3f}, "
                            f"limit {agree_within:.2f})", 0.2))
    flags = [n for n, on in (("third-party", row.third_party_flag), ("RCV", row.rcv_flag),
                             ("runoff", row.runoff_flag), ("fusion", row.fusion_flag)) if on]
    checks.append(Check("no_flags", not flags, ", ".join(flags) or "ok", 0.2))
    dupes = [
        r.sig_exchange_id for r in existing_rows
        if r.sig_exchange_id != row.sig_exchange_id and r.status is not MappingStatus.REJECTED
        and r.party is not None and r.party == row.party and r.office == row.office
        and r.state == row.state and r.district == row.district and row.office is not None
    ]
    checks.append(Check("no_duplicate", not dupes,
                        f"same race+party already mapped: {dupes}" if dupes else "ok", 0.25))
    return VerifyAssessment(tuple(checks), kalshi_p, poly_p)


# --------------------------------------------------------------------------------------
# Default external sources
# --------------------------------------------------------------------------------------


def to_mapping_contracts(items: Iterable[Any], source: Source) -> list[ExternalContract]:
    """Accept mapping ``ExternalContract`` or the clients' discovery model (or dicts)."""
    out: list[ExternalContract] = []
    for it in items:
        if isinstance(it, ExternalContract):
            out.append(it)
            continue
        d = it.model_dump(mode="json") if hasattr(it, "model_dump") else it
        if isinstance(d, Mapping):
            c = external_from_dict(d, default_source=source)
            if c is not None:
                out.append(c)
    return out


Refresher = Callable[[], Awaitable[tuple[Sequence[Any], Sequence[Any]]]]


class CachedContractSource:
    """Contracts from the discovery files; one throttled re-discovery (``refresher``,
    e.g. ``functools.partial(external_feeds.discover_all, save=True)``: public Kalshi
    REST + Polymarket Gamma only) when a race is missing from either source."""

    def __init__(
        self,
        *,
        kalshi: Sequence[ExternalContract] | None = None,
        poly: Sequence[ExternalContract] | None = None,
        kalshi_path: Path = DEFAULT_KALSHI_JSON,
        poly_path: Path = DEFAULT_POLY_JSON,
        refresher: Refresher | None = None,
        clock: Clock | None = None,
        min_refresh_interval_s: float = 600.0,
    ) -> None:
        self.kalshi = list(kalshi) if kalshi is not None else load_external_snapshot(
            kalshi_path, Source.KALSHI)
        self.poly = list(poly) if poly is not None else load_external_snapshot(
            poly_path, Source.POLYMARKET)
        self._refresher = refresher
        self._clock: Clock = clock or SystemClock()
        self._min_interval = min_refresh_interval_s
        self._last_refresh: datetime | None = None
        self.refreshes = 0

    def _has(self, race: RaceKey) -> tuple[bool, bool]:
        return (any(c.race == race for c in self.kalshi),
                any(c.race == race for c in self.poly))

    async def contracts_for(
        self, race: RaceKey
    ) -> tuple[list[ExternalContract], list[ExternalContract]]:
        hk, hp = self._has(race)
        now = self._clock.now()
        if (not (hk and hp) and self._refresher is not None and (
                self._last_refresh is None
                or (now - self._last_refresh).total_seconds() >= self._min_interval)):
            self._last_refresh = now
            self.refreshes += 1
            try:
                k, p = await self._refresher()
                self.kalshi = to_mapping_contracts(k, Source.KALSHI) or self.kalshi
                self.poly = to_mapping_contracts(p, Source.POLYMARKET) or self.poly
            except Exception as exc:
                log.warning("new_markets.rediscovery_failed", error=repr(exc))
        return ([c for c in self.kalshi if c.race == race],
                [c for c in self.poly if c.race == race])


class LiveExternalQuotes:
    """Live quotes from Kalshi public REST + Polymarket CLOB (light: 1 request each)."""

    def __init__(self, kalshi_client: Any, poly_client: Any) -> None:
        self.kalshi = kalshi_client
        self.poly = poly_client

    async def fetch(
        self, kalshi_tickers: Sequence[str], poly_tokens: Sequence[str]
    ) -> list[ExternalQuote]:
        from sigcup.clients.kalshi_client import quote_from_market
        from sigcup.clients.polymarket_client import best_from_book

        out: list[ExternalQuote] = []
        if kalshi_tickers:
            try:
                for m in await self.kalshi.get_markets(list(kalshi_tickers)):
                    out.append(quote_from_market(m))
            except Exception as exc:
                log.warning("new_markets.kalshi_quote_failed", error=repr(exc))
        if poly_tokens:
            try:
                for b in await self.poly.get_books(list(poly_tokens)):
                    bid, ask = best_from_book(b)
                    out.append(ExternalQuote(source=Source.POLYMARKET,
                                             external_id=str(b.get("asset_id", "")),
                                             bid=bid, ask=ask, last=None))
            except Exception as exc:
                log.warning("new_markets.poly_quote_failed", error=repr(exc))
        return out


# --------------------------------------------------------------------------------------
# Telegram hook (runs in the Telegram bot's process; file I/O only)
# --------------------------------------------------------------------------------------


def telegram_command(
    cmd: str, args: Sequence[str], *, inbox_path: Path = DEFAULT_INBOX,
    actor: str = "nate:telegram", now: datetime | None = None,
) -> str:
    """Handle ``/approve <exchange_id>`` / ``/reject <exchange_id>`` from the Telegram bot.

    Appends one JSON line per exchange id to the inbox; the new-market bot (trading app)
    applies it within one tick (~2 s) and confirms with its own alert. Returns the reply.
    """
    cmd = cmd.strip().lower().lstrip("/")
    if cmd not in ("approve", "reject"):
        return f"Unknown command /{cmd}."
    ids = [a.strip() for a in args if a.strip()]
    if not ids:
        return f"Usage: /{cmd} <exchange_id>, e.g. /{cmd} 1080"
    bad = [a for a in ids if not _EXCHANGE_ID_RE.match(a)]
    if bad:
        return f"Not an exchange id: {', '.join(bad)}. Usage: /{cmd} <exchange_id>"
    ts = (now or datetime.now(UTC)).astimezone(UTC).isoformat()
    inbox_path.parent.mkdir(parents=True, exist_ok=True)
    with inbox_path.open("a", encoding="utf-8") as f:
        for ex in ids:
            f.write(json.dumps({"id": str(uuid.uuid4()), "cmd": cmd, "exchange_id": ex,
                                "actor": actor, "ts": ts}) + "\n")
    return (f"Queued /{cmd} {' '.join(ids)}. The new-market bot applies it within a few "
            "seconds and confirms here.")


# --------------------------------------------------------------------------------------
# Pacing
# --------------------------------------------------------------------------------------


class SlidingPacer:
    """At most ``per_min`` events in any 60 s window, ``spacing_s`` apart."""

    def __init__(self, per_min: int, spacing_s: float = 0.0) -> None:
        self.per_min = max(1, per_min)
        self.spacing_s = spacing_s
        self.times: deque[datetime] = deque()

    def _trim(self, now: datetime) -> None:
        while self.times and (now - self.times[0]).total_seconds() >= 60.0:
            self.times.popleft()

    def wait_s(self, now: datetime) -> float:
        self._trim(now)
        w = 0.0
        if self.times:
            w = max(w, self.spacing_s - (now - self.times[-1]).total_seconds())
        if len(self.times) >= self.per_min:
            w = max(w, 60.0 - (now - self.times[0]).total_seconds())
        return max(0.0, w)

    def ready(self, now: datetime) -> bool:
        return self.wait_s(now) <= EPS

    def record(self, now: datetime) -> None:
        self.times.append(now)

    def used(self, now: datetime) -> int:
        self._trim(now)
        return len(self.times)


# --------------------------------------------------------------------------------------
# Deep ladder pricing (pure; mirrors the catcher's deep ladder for the fallback path)
# --------------------------------------------------------------------------------------


def _side_bids(book: OrderBook | None, side: Side) -> list[tuple[float, float]]:
    """Bids for ``side`` as side-relative prices, best first (NO bids are YES asks)."""
    if book is None:
        return []
    if side is Side.YES:
        return [(round(b.price, 3), float(b.quantity))
                for b in sorted(book.bids, key=lambda b: -b.price)]
    return [(round(1 - a.price, 3), float(a.quantity))
            for a in sorted(book.asks, key=lambda a: a.price)]


def ladder_price(fair_side: float, offset: float, min_price: float = MIN_PRICE) -> float | None:
    raw = fair_side - offset
    if raw < min_price - EPS:
        return None
    p = round_to_tick(raw, "down")
    return p if p >= min_price - EPS else None


def size_by_cost(price: float, confidence: float, cost_cap: float) -> int:
    """floor(cost cap x confidence factor / price); never above the cost cap."""
    cf = min(1.0, max(0.0, (confidence - 0.5) / 0.5))
    if price <= 0 or cf <= 0 or cost_cap <= 0 or not math.isfinite(cost_cap):
        return 0
    q = math.floor(cost_cap * cf / price + EPS)
    while q > 0 and q * price > cost_cap + 1e-6:
        q -= 1
    return max(0, q)


def bucket_front(fair_side: float, book: OrderBook | None, side: Side,
                 own: Mapping[float, float] | None, *, min_qty: float,
                 min_through: float, min_price: float = MIN_PRICE
                 ) -> tuple[float | None, float | None]:
    """(price one tick in front of the best competitor bucket, bucket price) or Nones.

    Bucket = a bid level on ``side`` with >= ``min_qty`` competitor shares (ours
    excluded). Our price must still be >= ``min_through`` through fair."""
    for price, qty in _side_bids(book, side):
        if qty - (own or {}).get(price, 0.0) < min_qty - EPS:
            continue
        ours = round(price + TICK, 3)
        if fair_side - ours < min_through - EPS:
            continue  # too close to fair: deeper buckets may still qualify
        if ours < min_price - EPS:
            return None, None
        return ours, price
    return None, None


@dataclass(frozen=True, slots=True)
class SnipeLeg:
    side: Side
    price: float  # side-relative limit
    qty: int
    edge: float  # fair_side - price (at the limit)


def snipe_legs(book: OrderBook | None, fv: FairValue, *, min_edge: float,
               cost_cap: float) -> list[SnipeLeg]:
    """Marketable buys against resting quotes at least ``min_edge`` through fair.

    YES: asks priced <= fair - min_edge; NO: bids priced >= fair + min_edge (bought as NO
    at 1 - bid). The limit is the deepest qualifying level; size = shares available at or
    better than the limit, capped by ``cost_cap`` and scaled by the confidence factor."""
    if book is None:
        return []
    cf = min(1.0, max(0.0, (fv.confidence - 0.5) / 0.5))
    out: list[SnipeLeg] = []
    for side in (Side.YES, Side.NO):
        fair_side = fv.p if side is Side.YES else 1 - fv.p
        if side is Side.YES:
            levels = [(round(a.price, 3), float(a.quantity))
                      for a in sorted(book.asks, key=lambda a: a.price)]
        else:
            levels = [(round(1 - b.price, 3), float(b.quantity))
                      for b in sorted(book.bids, key=lambda b: -b.price)]
        good = [(p, q) for p, q in levels if fair_side - p >= min_edge - EPS and q > 0]
        if not good:
            continue
        limit = max(p for p, _ in good)
        avail = sum(q for _, q in good)
        qty = min(math.floor(avail + EPS), size_by_cost(limit, 1.0, cost_cap))
        qty = math.floor(qty * cf + EPS)
        if qty >= 1 and limit >= MIN_PRICE - EPS:
            out.append(SnipeLeg(side, limit, qty, round(fair_side - limit, 4)))
    return out


# --------------------------------------------------------------------------------------
# The bot
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class Pending:
    exchange_id: str
    market_id: str
    title: str
    since: datetime
    summary: str = ""


@dataclass(slots=True)
class LiveMarket:
    exchange_id: str
    market_id: str
    title: str
    since: datetime
    ladder_owner: str  # "catcher" | "own" | "none" (catcher stopped: respect its stop)
    snipe_until: datetime
    rest_books: bool  # realtime could not add it: poll the REST book
    last_snipe: datetime | None = None
    last_book_poll: datetime | None = None
    steps: list[str] = field(default_factory=list)


@dataclass(slots=True)
class LadderOrder:
    exchange_id: str
    side: Side
    level: int  # 0..n-1 deep offsets, 99 = bucket front
    price: float
    qty: int
    fv_at_place: float
    expires_at: datetime
    idempotency_key: str | None
    order_id: str | None = None
    closed: bool = False


BUCKET_LEVEL = 99
Slot = tuple[str, Side, int]


class NewMarketSniper:
    """Run with ``await NewMarketSniper(...).run()`` (spawn under the app supervisor)."""

    def __init__(
        self,
        *,
        http_reader: HttpReader,
        mapping_table: MappingTable,
        fv_engine: FvEngineLike | None,
        realtime: Any | None,
        catcher: Any | None,
        gateway: OrderGateway | None,
        write_key: KeyName | None,
        bus: EventBus | None,
        clock: Clock | None = None,
        config: NewMarketConfig | None = None,
        contract_source: ContractSource | None = None,
        quote_source: ExternalQuoteSource | None = None,
        books: Any | None = None,
        register_market: Callable[[UniverseMarket], None] | None = None,
    ) -> None:
        self.cfg = config or NewMarketConfig()
        self.http = http_reader
        self.mapping = mapping_table
        self.fv = fv_engine
        self.realtime = realtime
        self.catcher = catcher
        self.gateway = gateway
        self.write_key = write_key
        self.bus = bus
        self.clock: Clock = clock or SystemClock()
        self.contracts = contract_source
        self.quotes = quote_source
        self.books = books if books is not None else getattr(realtime, "books", None)
        self.register_market = register_market
        self._sub: Subscription | None = (
            bus.subscribe(KillEvent, PauseEvent, OrderUpdateEvent, name="new_markets")
            if bus is not None else None)
        self.read_pacer = SlidingPacer(self.cfg.reads_per_min)
        self.write_pacer = SlidingPacer(self.cfg.writes_per_min, self.cfg.min_write_spacing_s)

        self.snapshot: dict[str, MarketSnap] | None = None
        self.markets: dict[str, UniverseMarket] = {}  # market_id -> latest listing
        self.pending: dict[str, Pending] = {}
        self.live: dict[str, LiveMarket] = {}
        self.added_to_catcher: set[str] = set()
        self.bridge: dict[Source, set[str]] = {Source.KALSHI: set(), Source.POLYMARKET: set()}
        self._last_bridge: datetime | None = None
        self.ladder: dict[Slot, LadderOrder] = {}
        self.cooldown: dict[Slot, datetime] = {}
        self._inbox_offset = 0
        self._inbox_seen: set[str] = set()
        self.killed = False
        self.paused: set[str] = set()
        self.stopped = False
        self.alerts: list[AlertEvent] = []
        self.polls = 0
        self.poll_errors = 0
        self.changes: list[ListingChange] = []
        self.rejections: Counter[str] = Counter()
        self.submitted: list[OrderIntent] = []
        self._fresh_books: dict[str, OrderBook] = {}
        self._snipe_sent: dict[tuple[str, Side], datetime] = {}
        self._quiet_status: list[str] = []
        self._next_poll: datetime | None = None
        self._load_pending_from_mapping()

    # ---------------------------------------------------------------- helpers

    def _now(self) -> datetime:
        return self.clock.now()

    def _alert(self, level: AlertLevel, title: str, body: str = "") -> None:
        ev = AlertEvent(level=level, title=title, body=body, ts=self._now())
        self.alerts.append(ev)
        log.info("new_markets.alert", level=level.value, title=title, body=body)
        if self.bus is not None:
            self.bus.publish_nowait(ev)

    def _stamp(self) -> str:
        return self._now().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _save_mapping(self) -> None:
        if self.cfg.mapping_path is None:
            return
        try:
            self.mapping.save(self.cfg.mapping_path)
        except Exception as exc:
            log.error("new_markets.mapping_save_failed", error=repr(exc))
            self._alert(AlertLevel.CRITICAL, "New-market bot could not save race_map.csv",
                        f"{type(exc).__name__}: {exc}. The change is live in memory only.")

    def _load_pending_from_mapping(self) -> None:
        now = self._now()
        for r in self.mapping.rows():
            if r.status is MappingStatus.AUTO and PENDING_MARK in r.notes:
                self.pending[r.sig_exchange_id] = Pending(
                    r.sig_exchange_id, r.sig_market_id, r.title, now, "restored at start")

    def can_trade(self) -> bool:
        return (not self.killed and not self.stopped and self.gateway is not None
                and self.write_key is not None
                and not ({"all", "catcher", "sniper", "new_markets", "newmkt"} & self.paused)
                and (self.write_key.value not in self.paused))

    async def _read(self, path: str, params: dict[str, Any]) -> Any:
        w = self.read_pacer.wait_s(self._now())
        if w > 0:
            await self.clock.sleep_until(self._now() + timedelta(seconds=w))
        self.read_pacer.record(self._now())
        return await self.http.get(path, params)

    # ---------------------------------------------------------------- events

    def handle_event(self, ev: Event) -> None:
        if isinstance(ev, KillEvent):
            self.killed = ev.active
        elif isinstance(ev, PauseEvent):
            if ev.active:
                self.paused.add(ev.scope.lower())
            else:
                self.paused.discard(ev.scope.lower())
        elif isinstance(ev, OrderUpdateEvent) and not ev.open:
            now = self._now()
            for slot, o in self.ladder.items():
                if o.order_id == ev.order_id and not o.closed:
                    o.closed = True
                    self.cooldown[slot] = now + timedelta(seconds=self.cfg.ladder_rearm_s)
                    if ev.quantity_traded > 0:
                        self._alert(AlertLevel.INFO,
                                    f"New-market ladder filled: exchange {o.exchange_id} "
                                    f"{o.side.value.upper()} @ {o.price:.3f}",
                                    f"{ev.quantity_traded:g} shares; re-arming in "
                                    f"{self.cfg.ladder_rearm_s:.0f} s.")

    def _drain(self) -> None:
        if self._sub is None:
            return
        while (ev := self._sub.get_nowait()) is not None:
            self.handle_event(ev)

    # ---------------------------------------------------------------- watcher

    async def fetch_listing(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        cursor: str | None = None
        seen: set[str] = set()
        for _ in range(self.cfg.max_pages):
            params: dict[str, Any] = {"tournamentId": self.cfg.tournament_id,
                                      "limit": self.cfg.page_limit, "status": "any"}
            if cursor:
                params["cursor"] = cursor
            body = await self._read("/markets", params)
            out.extend((body or {}).get("data") or [])
            pag = (body or {}).get("pagination") or {}
            nxt = pag.get("nextCursor")
            if not pag.get("hasMore") or not nxt:
                return out
            if nxt in seen:
                raise RuntimeError("SIG /markets pagination repeated a cursor")
            seen.add(nxt)
            cursor = nxt
        raise RuntimeError(f"SIG /markets pagination exceeded {self.cfg.max_pages} pages")

    async def poll_once(self) -> list[ListingChange]:
        raw = await self.fetch_listing()
        ums: list[UniverseMarket] = []
        for r in raw:
            try:
                ums.append(market_from_api(r))
            except Exception as exc:  # one malformed market must not blind the watcher
                log.warning("new_markets.bad_market", error=repr(exc))
        known = {r.sig_exchange_id for r in self.mapping.rows()}
        cur = [snap_of(um) for um in ums]
        changes = diff_listings(self.snapshot, cur, known)
        self.snapshot = {s.market_id: s for s in cur}
        self.markets = {um.market.market_id: um for um in ums}
        self.polls += 1
        self._quiet_status = []
        for ch in changes:
            self.changes.append(ch)
            try:
                await self.handle_change(ch)
            except Exception as exc:
                log.exception("new_markets.change_failed", market_id=ch.market_id)
                self._alert(AlertLevel.WARN, f"New-market bot failed on {ch.title}",
                            f"{ch.kind.value}: {type(exc).__name__}: {exc}")
        if self._quiet_status:
            n = len(self._quiet_status)
            self._alert(AlertLevel.INFO, f"{n} SIG market status change(s)",
                        "\n".join(self._quiet_status[:20])
                        + (f"\n... and {n - 20} more" if n > 20 else ""))
        return changes

    def market_status(self, market_id: str) -> str | None:
        s = (self.snapshot or {}).get(market_id)
        return s.status if s is not None else None

    async def handle_change(self, ch: ListingChange) -> None:
        um = self.markets.get(ch.market_id)
        if ch.kind is ChangeKind.NEW_MARKET:
            if um is None:
                return
            await self.onboard(um)
        elif ch.kind is ChangeKind.NEW_EXCHANGE:
            self._alert(AlertLevel.WARN, f"New exchange on an existing SIG market: {ch.title}",
                        f"Exchange(s) {', '.join(ch.exchange_ids)} added to market "
                        f"{ch.market_id}. Race markets should have exactly one exchange, so "
                        "this is NOT auto-onboarded. Please review by hand.")
        elif ch.kind is ChangeKind.REOPENED:
            await self._on_reopened(ch, um)
        elif ch.kind is ChangeKind.STATUS:
            await self._on_closed(ch)
        elif ch.kind is ChangeKind.REMOVED:
            self._alert(AlertLevel.WARN, f"SIG market disappeared from the listing: {ch.title}",
                        f"Market {ch.market_id} (exchanges {', '.join(ch.exchange_ids)}) is no "
                        "longer returned by GET /markets. Nothing was cancelled automatically.")

    async def _on_reopened(self, ch: ListingChange, um: UniverseMarket | None) -> None:
        msgs: list[str] = []
        for ex in ch.exchange_ids:
            row = self.mapping.get(ex)
            if row is None:
                if um is not None:
                    await self.onboard(um)
                    return
                continue
            if row.tradable:
                await self.go_live(ex)
                msgs.append(f"{ex}: verified, going live")
            elif ex in self.pending:
                msgs.append(f"{ex}: still awaiting /approve {ex}")
            else:
                msgs.append(f"{ex}: mapping is '{row.status.value}' (not touched: use the "
                            "normal mapping review)")
        self._alert(AlertLevel.INFO, f"SIG market re-opened: {ch.title}",
                    f"{ch.old_status} -> open. " + "; ".join(msgs))

    async def _on_closed(self, ch: ListingChange) -> None:
        ours = any(ex in self.live or ex in self.pending for ex in ch.exchange_ids)
        cancelled = 0
        for ex in ch.exchange_ids:
            cancelled += await self.go_dark(ex, f"market {ch.new_status}")
        if not ours and not cancelled:
            # Not one of ours: batched into one summary alert per poll (a mass close at
            # the cutoff must not send 237 messages).
            self._quiet_status.append(f"{ch.title}: {ch.old_status} -> {ch.new_status}")
            return
        self._alert(AlertLevel.INFO, f"SIG market {ch.new_status}: {ch.title}",
                    f"{ch.old_status} -> {ch.new_status}. Stopped new-market quoting there "
                    f"(cancelled {cancelled} of our ladder orders).")

    # ---------------------------------------------------------------- onboarding

    async def _live_probs(self, row: MappingRow) -> tuple[float | None, float | None]:
        if self.quotes is None:
            return None, None
        kt = [row.kalshi_ticker] if row.kalshi_ticker else []
        pt = [row.poly_token_id] if row.poly_token_id else []
        if not kt and not pt:
            return None, None
        try:
            qs = await self.quotes.fetch(kt, pt)
        except Exception as exc:
            log.warning("new_markets.quote_fetch_failed", error=repr(exc))
            return None, None
        by = {(q.source, q.external_id): q for q in qs}
        kq = by.get((Source.KALSHI, row.kalshi_ticker or ""))
        pq = by.get((Source.POLYMARKET, row.poly_token_id or ""))
        return (signed_p(quote_mid(kq, self.cfg.max_quote_spread), row.kalshi_sign),
                signed_p(quote_mid(pq, self.cfg.max_quote_spread), row.poly_sign))

    async def onboard(self, um: UniverseMarket) -> VerifyAssessment | None:
        """Map one newly listed market; auto-verify or ask Nate; go live if verified."""
        m = um.market
        ex = um.exchange
        if ex is None:
            self._alert(AlertLevel.WARN, f"New SIG market (not binary): {m.title}",
                        f"Market {m.market_id} has {len(m.exchanges)} exchanges: not "
                        "auto-onboarded. Please review by hand.")
            return None
        eid = ex.exchange_id
        existing = self.mapping.get(eid)
        if existing is not None and existing.tradable:
            if m.status == "open":
                await self.go_live(eid)
            return None
        if existing is not None and existing.status is MappingStatus.REJECTED:
            self._alert(AlertLevel.INFO, f"New SIG listing previously rejected: {m.title}",
                        f"Exchange {eid} is 'rejected' in race_map.csv; not trading it.")
            return None
        if existing is not None and PENDING_MARK not in existing.notes:
            # An existing auto row Nate has not approved: never auto-verify it here.
            self._alert(AlertLevel.INFO, f"SIG listing with an unapproved mapping: {m.title}",
                        f"Exchange {eid} is already in race_map.csv as "
                        f"'{existing.status.value}'. Use the normal mapping review.")
            return None
        kalshi: list[ExternalContract] = []
        poly: list[ExternalContract] = []
        if m.race is not None and self.contracts is not None:
            try:
                kalshi, poly = await self.contracts.contracts_for(m.race)
            except Exception as exc:
                log.warning("new_markets.contracts_failed", error=repr(exc))
        try:
            row = build_row(um, kalshi, poly)
        except MappingValidationError as exc:
            self._alert(AlertLevel.WARN, f"New SIG market could not be mapped: {m.title}",
                        str(exc))
            return None
        kc = next((c for c in kalshi if c.external_id == row.kalshi_ticker), None)
        pc = next((c for c in poly if c.external_id == row.poly_token_id), None)
        kp, pp = await self._live_probs(row)
        a = assess_mapping(um, row, kc, pc, kp, pp, self.mapping.rows(),
                           agree_within=self.cfg.agree_within)
        stamp = self._stamp()
        prices = (f"K {kp:.3f}" if kp is not None else "K -") + " / " + (
            f"P {pp:.3f}" if pp is not None else "P -")
        what = (f"{m.title}\nexchange {eid}, market {m.market_id}, status {m.status}\n"
                f"Kalshi: {row.kalshi_ticker or '-'} | Polymarket: "
                f"{(row.poly_token_id or '-')[:16]}{'...' if row.poly_token_id else ''}\n"
                f"Outside prices (this contract's YES): {prices}\n"
                f"Mapping confidence: {a.score:.2f}")
        if self.cfg.auto_verify and a.passed:
            note = f"auto-verified by new-market rule at {stamp} ({prices})"
            row = row.model_copy(update={"notes": "; ".join(n for n in (row.notes, note) if n)})
            self.mapping.upsert(row)
            changed, skipped = self.mapping.approve([eid], actor=RULE_ACTOR,
                                                    now=self._now())
            if changed:
                self.pending.pop(eid, None)
                self._save_mapping()
                self._alert(AlertLevel.WARN, f"NEW MARKET auto-verified: {m.title}",
                            what + "\nAll auto-verify checks passed. "
                            + ("Going live now." if m.status == "open"
                               else "Will go live when it opens.")
                            + f"\nTo undo: /reject {eid} does NOT apply to verified rows; "
                            "use `sigcup kill` or edit race_map.csv.")
                if m.status == "open":
                    await self.go_live(eid)
                return a
            a = VerifyAssessment((*a.checks, Check("approve", False, "; ".join(skipped), 1.0)),
                                 a.kalshi_p, a.poly_p)
            row = self.mapping.get(eid) or row
        failed = a.summary()
        note = f"{PENDING_MARK} {stamp} awaiting /approve {eid} (failed: {failed})"
        row = row.model_copy(update={
            "status": MappingStatus.AUTO,
            "notes": "; ".join(n for n in (row.notes, note) if n)})
        self.mapping.upsert(row)
        self._save_mapping()
        self.pending[eid] = Pending(eid, m.market_id, m.title, self._now(), failed)
        approvable = row.party is not None and (row.kalshi_ticker or row.poly_token_id)
        how = (f"Reply /approve {eid} to trade it, or /reject {eid}."
               if approvable else
               "It CANNOT be approved yet (no outside market or no D/R party): it stays "
               "untradable until the mapping is fixed by hand.")
        self._alert(AlertLevel.WARN, f"NEW MARKET needs your OK: {m.title}",
                    what + f"\nNot auto-verified because: {failed}\n{how}")
        return a

    # ---------------------------------------------------------------- approvals

    async def approve(self, exchange_id: str, actor: str = "nate") -> str:
        p = self.pending.get(exchange_id)
        if p is None:
            return f"Exchange {exchange_id} is not awaiting a new-market approval."
        changed, skipped = self.mapping.approve([exchange_id], actor=actor, now=self._now())
        if not changed:
            return f"Could not verify {exchange_id}: {'; '.join(skipped)}"
        row = self.mapping.get(exchange_id)
        if row is not None:
            self.mapping.upsert(row.model_copy(update={
                "notes": row.notes.replace(PENDING_MARK, APPROVED_MARK)}))
        self.pending.pop(exchange_id, None)
        self._save_mapping()
        status = self.market_status(p.market_id)
        msg = f"Approved {exchange_id} ({p.title})."
        if status in (None, "open"):
            await self.go_live(exchange_id)
            msg += " Going live now."
        else:
            msg += f" Market is {status}; goes live when it opens."
        self._alert(AlertLevel.INFO, "New market approved", msg)
        return msg

    async def reject(self, exchange_id: str, actor: str = "nate") -> str:
        p = self.pending.get(exchange_id)
        if p is None:
            return f"Exchange {exchange_id} is not awaiting a new-market approval."
        changed, skipped = self.mapping.reject([exchange_id], actor=actor, now=self._now())
        if not changed:
            return f"Could not reject {exchange_id}: {'; '.join(skipped)}"
        row = self.mapping.get(exchange_id)
        if row is not None:
            self.mapping.upsert(row.model_copy(update={
                "notes": row.notes.replace(PENDING_MARK, REJECTED_MARK)}))
        self.pending.pop(exchange_id, None)
        self._save_mapping()
        msg = f"Rejected {exchange_id} ({p.title}). It will not be traded."
        self._alert(AlertLevel.INFO, "New market rejected", msg)
        return msg

    async def handle_command(self, cmd: str, args: Sequence[str], actor: str = "nate") -> str:
        """In-process command hook (same semantics as the inbox)."""
        cmd = cmd.strip().lower().lstrip("/")
        if cmd not in ("approve", "reject") or not args:
            return "Usage: /approve <exchange_id> or /reject <exchange_id>"
        out = []
        for ex in args:
            ex = ex.strip()
            if not _EXCHANGE_ID_RE.match(ex):
                out.append(f"Not an exchange id: {ex}")
                continue
            out.append(await (self.approve(ex, actor) if cmd == "approve"
                              else self.reject(ex, actor)))
        return "\n".join(out)

    async def process_inbox(self) -> int:
        """Apply new /approve and /reject lines from the Telegram inbox file."""
        path = self.cfg.inbox_path
        if path is None or not path.exists():
            return 0
        try:
            if path.stat().st_size < self._inbox_offset:
                self._inbox_offset = 0  # file was truncated/rotated
            with path.open("rb") as f:
                f.seek(self._inbox_offset)
                data = f.read()
        except OSError as exc:
            log.warning("new_markets.inbox_read_failed", error=repr(exc))
            return 0
        end = data.rfind(b"\n")
        if end < 0:
            return 0
        self._inbox_offset += end + 1
        n = 0
        now = self._now()
        for line in data[: end + 1].decode("utf-8", errors="replace").splitlines():
            try:
                d = json.loads(line)
                cid, cmd, ex = str(d["id"]), str(d["cmd"]), str(d["exchange_id"])
                ts = datetime.fromisoformat(str(d["ts"]))
            except Exception:
                log.warning("new_markets.inbox_bad_line")
                continue
            if cid in self._inbox_seen:
                continue
            self._inbox_seen.add(cid)
            age = (now - ts).total_seconds()
            if age > self.cfg.inbox_max_age_s:
                continue
            if ex not in self.pending:
                if age <= 600:
                    self._alert(AlertLevel.INFO, f"/{cmd} {ex} ignored",
                                f"Exchange {ex} is not awaiting a new-market approval.")
                continue
            actor = str(d.get("actor") or "nate:telegram")
            if cmd == "approve":
                await self.approve(ex, actor)
            elif cmd == "reject":
                await self.reject(ex, actor)
            n += 1
        return n

    # ---------------------------------------------------------------- go live / dark

    async def go_live(self, exchange_id: str) -> LiveMarket | None:
        row = self.mapping.get(exchange_id)
        if row is None or not row.tradable:  # guardrail 4: never trade unverified
            log.warning("new_markets.go_live_unverified", exchange_id=exchange_id)
            return None
        if exchange_id in self.live:
            return self.live[exchange_id]
        now = self._now()
        steps: list[str] = []
        um = self.markets.get(row.sig_market_id)
        if um is not None and self.register_market is not None:
            try:
                self.register_market(um)
                steps.append("registered in app universe")
            except Exception as exc:
                steps.append(f"register_market failed ({type(exc).__name__})")
        rest_books = True
        add = getattr(self.realtime, "add_markets", None)
        if callable(add):
            try:
                res = add([row.sig_market_id])
                if inspect.isawaitable(res):
                    await res
                rest_books = False
                steps.append("realtime channel subscribed")
            except Exception as exc:
                steps.append(f"realtime add failed ({type(exc).__name__}); REST book polling")
        else:
            steps.append("realtime add_markets missing; REST book polling")
        if self.cfg.bridge_enabled:
            if row.kalshi_ticker:
                self.bridge[Source.KALSHI].add(row.kalshi_ticker)
            if row.poly_token_id:
                self.bridge[Source.POLYMARKET].add(row.poly_token_id)
        if self.fv is not None:
            try:
                self.fv.reload_mapping()
                steps.append("fair value engine reloaded")
            except Exception as exc:
                steps.append(f"FV reload failed ({type(exc).__name__})")
        if self.cfg.bridge_enabled:
            n = await self.bridge_tick(force=True,
                                       only=(row.kalshi_ticker, row.poly_token_id))
            steps.append(f"external quote bridge on ({n} quotes)")
        await self.refresh_book(exchange_id, row.sig_market_id)
        lm = LiveMarket(exchange_id, row.sig_market_id, row.title, now,
                        ladder_owner="own",
                        snipe_until=now + timedelta(seconds=self.cfg.snipe_window_s),
                        rest_books=rest_books, last_book_poll=now, steps=steps)
        self.live[exchange_id] = lm
        lm.ladder_owner = self._ladder_owner()
        if lm.ladder_owner == "catcher":
            if self._add_to_catcher(exchange_id):
                steps.append("added to catcher deep ladder targets")
            else:
                lm.ladder_owner = "own"
        elif lm.ladder_owner == "none":
            steps.append("catcher is stopped: no deep ladder (respecting its stop)")
        if self.can_trade():
            if self.cfg.snipe_enabled:
                n_snipes = await self.snipe(exchange_id)
                lm.last_snipe = self._now()
                steps.append(f"snipe scan: {n_snipes} order(s)")
            if lm.ladder_owner == "own":
                n_lad = await self.place_ladder(exchange_id)
                steps.append(f"own deep ladder: {n_lad} order(s)")
        else:
            steps.append("trading blocked (kill/pause/no gateway): no orders")
        fv = self.fv.get(exchange_id) if self.fv is not None else None
        fv_txt = (f"fair {fv.p:.3f} (confidence {fv.confidence:.2f})" if fv is not None
                  else "no fair value yet (will retry)")
        self._alert(AlertLevel.INFO, f"LIVE on new market: {row.title}",
                    f"exchange {exchange_id}: {fv_txt}. " + "; ".join(steps))
        return lm

    def _ladder_owner(self) -> str:
        """Who rests the deep ladder: the catcher if its deep ladder runs; nobody if the
        catcher stopped (markout guard / window end: never override its judgement); else
        this module's own fallback ladder."""
        c = self.catcher
        if not self.cfg.use_catcher or c is None:
            return "own"
        if getattr(c, "stopped", False):
            return "none"
        cfg = getattr(c, "cfg", None)
        return "catcher" if cfg is not None and getattr(cfg, "deep_enabled", False) else "own"

    def _add_to_catcher(self, exchange_id: str) -> bool:
        c = self.catcher
        cfg = getattr(c, "cfg", None)
        if c is None or cfg is None or not getattr(cfg, "deep_enabled", False):
            return False
        targets = tuple(getattr(cfg, "deep_exchanges", ()))
        if exchange_id in targets:
            return True
        try:
            c.set_config(cfg.model_copy(update={"deep_exchanges": (*targets, exchange_id)}))
        except Exception as exc:
            log.warning("new_markets.catcher_add_failed", error=repr(exc))
            return False
        self.added_to_catcher.add(exchange_id)
        return True

    def _remove_from_catcher(self, exchange_id: str) -> None:
        c = self.catcher
        if exchange_id not in self.added_to_catcher or c is None:
            return
        cfg = getattr(c, "cfg", None)
        if cfg is None:
            return
        targets = tuple(e for e in getattr(cfg, "deep_exchanges", ()) if e != exchange_id)
        try:
            c.set_config(cfg.model_copy(update={"deep_exchanges": targets}))
            self.added_to_catcher.discard(exchange_id)
        except Exception as exc:
            log.warning("new_markets.catcher_remove_failed", error=repr(exc))

    async def go_dark(self, exchange_id: str, reason: str) -> int:
        self.live.pop(exchange_id, None)
        self._remove_from_catcher(exchange_id)
        return await self.cancel_ladder(exchange_id, reason)

    # ---------------------------------------------------------------- data plumbing

    async def refresh_book(self, exchange_id: str, market_id: str) -> OrderBook | None:
        try:
            raw = await self._read(f"/exchanges/{exchange_id}/orderbook",
                                   {"tournamentId": self.cfg.tournament_id,
                                    "depth": self.cfg.book_depth})
            book = parse_exchange_book(raw)
        except Exception as exc:
            log.warning("new_markets.book_failed", exchange_id=exchange_id, error=repr(exc))
            return None
        apply = getattr(self.books, "apply", None)
        if callable(apply):
            try:
                apply(book)
            except Exception as exc:
                log.warning("new_markets.book_apply_failed", error=repr(exc))
        self._fresh_books[exchange_id] = book
        return book

    def book(self, exchange_id: str) -> OrderBook | None:
        got = self.books.get(exchange_id) if self.books is not None else None
        cached = got if isinstance(got, OrderBook) else None
        mine = self._fresh_books.get(exchange_id)
        if cached is None:
            return mine
        if mine is None:
            return cached
        return mine if mine.received_at > cached.received_at else cached

    async def bridge_tick(self, *, force: bool = False,
                          only: Sequence[str | None] | None = None) -> int:
        """Poll live quotes for bridged external ids and feed them to FV."""
        if self.quotes is None:
            return 0
        now = self._now()
        if not force and self._last_bridge is not None and (
                now - self._last_bridge).total_seconds() < self.cfg.bridge_interval_s:
            return 0
        kt = sorted(self.bridge[Source.KALSHI])
        pt = sorted(self.bridge[Source.POLYMARKET])
        if only is not None:
            keep = {x for x in only if x}
            kt = [t for t in kt if t in keep]
            pt = [t for t in pt if t in keep]
        if not kt and not pt:
            return 0
        if only is None:
            self._last_bridge = now
        try:
            qs = await self.quotes.fetch(kt, pt)
        except Exception as exc:
            log.warning("new_markets.bridge_failed", error=repr(exc))
            return 0
        on_quote = getattr(self.fv, "on_quote", None)
        for q in qs:
            q = q.model_copy(update={"ts": now})
            if callable(on_quote):
                try:
                    on_quote(q)
                except Exception:
                    log.exception("new_markets.fv_on_quote_failed")
            if self.bus is not None:
                self.bus.publish_nowait(ExternalQuoteEvent(quote=q, ts=now))
        return len(qs)

    def usable_fv(self, exchange_id: str) -> FairValue | None:
        fv = self.fv.get(exchange_id) if self.fv is not None else None
        if fv is None or not (math.isfinite(fv.p) and 0 <= fv.p <= 1):
            return None
        if fv.confidence < self.cfg.min_confidence - EPS:
            return None
        if fv.age_s(self._now()) > self.cfg.fv_max_age_s:
            return None
        return fv

    # ---------------------------------------------------------------- orders

    def _intent(self, *, strategy: str, exchange_id: str, market_id: str, side: Side,
                price: float, qty: int, fv: FairValue, min_edge: float, ttl_s: float,
                reason: str) -> OrderIntent:
        assert self.write_key is not None
        now = self._now()
        return OrderIntent(
            bot=self.write_key, strategy=strategy, speed=Speed.FAST,
            exchange_id=exchange_id, market_id=market_id, side=side, action=Action.BUY,
            quantity=qty, price=price, expiration=now + timedelta(seconds=ttl_s),
            fair_value=fv.p, min_edge=round(max(0.0, min_edge), 4), reason=reason,
            created_at=now,
        )

    async def _submit(self, intents: Sequence[OrderIntent]
                      ) -> list[tuple[RiskDecision, Any]]:
        assert self.gateway is not None
        w = self.write_pacer.wait_s(self._now())
        if w > 0:
            await self.clock.sleep_until(self._now() + timedelta(seconds=w))
        self.write_pacer.record(self._now())
        self.submitted.extend(intents)
        if len(intents) == 1:
            return [await self.gateway.submit(intents[0])]
        return list(await self.gateway.submit_batch(list(intents)))

    async def snipe(self, exchange_id: str) -> int:
        if not self.can_trade():
            return 0
        row = self.mapping.get(exchange_id)
        fv = self.usable_fv(exchange_id)
        if row is None or not row.tradable or fv is None:
            return 0
        now = self._now()
        busy = timedelta(seconds=self.cfg.snipe_ttl_s + 5.0)
        legs = [lg for lg in snipe_legs(self.book(exchange_id), fv,
                                        min_edge=self.cfg.snipe_min_edge,
                                        cost_cap=self.cfg.snipe_cost_cap)
                if (last := self._snipe_sent.get((exchange_id, lg.side))) is None
                or now - last >= busy]  # never stack a snipe on an unexpired one
        if not legs:
            return 0
        for lg in legs:
            self._snipe_sent[(exchange_id, lg.side)] = now
        intents = [self._intent(
            strategy=SNIPE_STRATEGY, exchange_id=exchange_id, market_id=row.sig_market_id,
            side=lg.side, price=lg.price, qty=lg.qty, fv=fv,
            min_edge=self.cfg.snipe_min_edge, ttl_s=self.cfg.snipe_ttl_s,
            reason=(f"new-market snipe: buy {lg.side.value.upper()} at {lg.price:.3f}, edge "
                    f"{lg.edge:+.3f} vs fair {fv.p:.3f}")) for lg in legs]
        results = await self._submit(intents)
        n = 0
        for intent, (dec, _rec) in zip(intents, results, strict=False):
            if dec.approved:
                n += 1
            else:
                for r in dec.reasons:
                    self.rejections[str(r)] += 1
                log.info("new_markets.snipe_rejected", exchange_id=exchange_id,
                         side=intent.side.value, detail=dec.detail)
        if n:
            self._alert(AlertLevel.INFO, f"New-market snipe sent on {row.title}",
                        "; ".join(i.reason for i in intents))
        return n

    def own_levels(self, exchange_id: str, side: Side) -> dict[float, float]:
        out: dict[float, float] = {}
        now = self._now()
        for o in self.ladder.values():
            if o.exchange_id == exchange_id and o.side is side and self._order_live(o, now):
                out[o.price] = out.get(o.price, 0.0) + o.qty
        return out

    def _order_live(self, o: LadderOrder, now: datetime) -> bool:
        return not o.closed and now < o.expires_at

    def ladder_plan(self, exchange_id: str) -> list[tuple[Slot, float, int, float, str]]:
        """(slot, price, qty, min_edge, label) for every free ladder slot."""
        fv = self.usable_fv(exchange_id)
        if fv is None:
            return []
        now = self._now()
        cfg = self.cfg
        book = self.book(exchange_id)
        out: list[tuple[Slot, float, int, float, str]] = []
        for side in (Side.YES, Side.NO):
            fair_side = fv.p if side is Side.YES else 1 - fv.p
            prices: set[float] = set()
            for k, off in enumerate(cfg.deep_offsets):
                slot: Slot = (exchange_id, side, k)
                price = ladder_price(fair_side, off, cfg.min_price)
                if price is not None:
                    prices.add(price)
                if not self._slot_free(slot, now) or price is None:
                    continue
                qty = size_by_cost(price, fv.confidence, cfg.deep_level_cost)
                if qty >= 1:
                    out.append((slot, price, qty, off, f"deep {off:.2f}"))
            if not cfg.bucket_front:
                continue
            bslot: Slot = (exchange_id, side, BUCKET_LEVEL)
            if not self._slot_free(bslot, now):
                continue
            bprice, bucket = bucket_front(
                fair_side, book, side, self.own_levels(exchange_id, side),
                min_qty=cfg.bucket_min_qty, min_through=cfg.bucket_min_through,
                min_price=cfg.min_price)
            if bprice is None or bprice in prices:
                continue
            through = math.floor((fair_side - bprice) * 1000 + EPS) / 1000
            qty = size_by_cost(bprice, fv.confidence, cfg.deep_level_cost)
            if qty >= 1:
                out.append((bslot, bprice, qty, through,
                            f"bucket-front (bucket at {bucket:.3f})"))
        return out

    def _slot_free(self, slot: Slot, now: datetime) -> bool:
        o = self.ladder.get(slot)
        if o is not None and self._order_live(o, now):
            return False
        until = self.cooldown.get(slot)
        return until is None or now >= until

    async def place_ladder(self, exchange_id: str) -> int:
        if not self.can_trade():
            return 0
        row = self.mapping.get(exchange_id)
        fv = self.usable_fv(exchange_id)
        if row is None or not row.tradable or fv is None:
            return 0
        plan = self.ladder_plan(exchange_id)
        if not plan:
            return 0
        intents = [self._intent(
            strategy=LADDER_STRATEGY, exchange_id=exchange_id, market_id=row.sig_market_id,
            side=slot[1], price=price, qty=qty, fv=fv, min_edge=min_edge,
            ttl_s=self.cfg.ladder_ttl_s,
            reason=(f"new-market ladder {label}: buy {slot[1].value.upper()} at {price:.3f}, "
                    f"fair {fv.p:.3f}"))
            for slot, price, qty, min_edge, label in plan]
        results = await self._submit(intents)
        now = self._now()
        n = 0
        for (slot, price, qty, _me, _lb), intent, (dec, rec) in zip(
                plan, intents, results, strict=False):
            if not dec.approved:
                for r in dec.reasons:
                    self.rejections[str(r)] += 1
                self.cooldown[slot] = now + timedelta(seconds=self.cfg.reject_cooldown_s)
                continue
            status = getattr(rec, "status", None)
            if status in (OrderStatus.REJECTED, OrderStatus.CANCELLED, OrderStatus.EXPIRED):
                self.cooldown[slot] = now + timedelta(seconds=self.cfg.reject_cooldown_s)
                continue
            self.ladder[slot] = LadderOrder(
                exchange_id, slot[1], slot[2], price, qty, fv.p,
                intent.expiration or now + timedelta(seconds=self.cfg.ladder_ttl_s),
                str(dec.idempotency_key) if dec.idempotency_key else None,
                order_id=getattr(rec, "order_id", None),
                closed=status in (OrderStatus.FILLED, OrderStatus.PARTIAL))
            n += 1
        return n

    async def cancel_ladder(self, exchange_id: str | None, reason: str) -> int:
        if self.gateway is None:
            return 0
        n = 0
        now = self._now()
        for o in list(self.ladder.values()):
            if (exchange_id is not None and o.exchange_id != exchange_id) or \
                    not self._order_live(o, now):
                continue
            if o.order_id is None:
                continue  # not acked yet: it expires on its own (TTL)
            try:
                await self.gateway.cancel_order(o.order_id, reason=f"new_markets: {reason}")
                n += 1
            except Exception as exc:
                log.warning("new_markets.cancel_failed", order_id=o.order_id, error=repr(exc))
                continue
            o.closed = True
        return n

    async def maintain(self) -> None:
        """FV guard + re-arm for our own ladder; snipe rescans; REST book refresh."""
        now = self._now()
        if self.killed:
            await self.cancel_ladder(None, "kill")
            return
        for ex, lm in list(self.live.items()):
            if lm.rest_books and lm.last_book_poll is not None and now < lm.snipe_until and (
                    now - lm.last_book_poll).total_seconds() >= self.cfg.book_poll_s:
                lm.last_book_poll = now
                await self.refresh_book(ex, lm.market_id)
            if not self.can_trade():
                continue
            if self.cfg.snipe_enabled and now < lm.snipe_until and (
                    lm.last_snipe is None
                    or (now - lm.last_snipe).total_seconds() >= self.cfg.snipe_rescan_s):
                lm.last_snipe = now
                await self.snipe(ex)
            if lm.ladder_owner != "own":
                continue
            fv = self.usable_fv(ex)
            for o in list(self.ladder.values()):
                if o.exchange_id != ex or not self._order_live(o, now) or o.order_id is None:
                    continue
                if fv is None or abs(fv.p - o.fv_at_place) >= self.cfg.ladder_fv_move_cancel:
                    try:
                        await self.gateway.cancel_order(  # type: ignore[union-attr]
                            o.order_id, reason="new_markets: fv moved/unusable")
                        o.closed = True
                    except Exception as exc:
                        log.warning("new_markets.cancel_failed", error=repr(exc))
            if fv is not None and self.write_pacer.ready(self._now()):
                await self.place_ladder(ex)

    # ---------------------------------------------------------------- loop

    async def step(self) -> None:
        self._drain()
        now = self._now()
        if self._next_poll is None or now >= self._next_poll:
            self._next_poll = now + timedelta(seconds=self.cfg.poll_interval_s)
            try:
                await self.poll_once()
            except Exception as exc:
                self.poll_errors += 1
                log.warning("new_markets.poll_failed", error=repr(exc))
                if self.poll_errors in (3, 30):
                    self._alert(AlertLevel.WARN, "New-market watcher cannot read SIG",
                                f"{self.poll_errors} failed polls; last: "
                                f"{type(exc).__name__}: {exc}")
        await self.process_inbox()
        await self.bridge_tick()
        await self.maintain()

    async def run(self) -> dict[str, Any]:
        if not self.cfg.enabled:
            return self.summary()
        self._alert(AlertLevel.INFO, "New-market watcher started",
                    f"polling SIG listings every {self.cfg.poll_interval_s:.0f} s; "
                    f"auto-verify {'ON' if self.cfg.auto_verify else 'OFF'}; "
                    f"{len(self.pending)} listing(s) awaiting /approve")
        tick = timedelta(seconds=self.cfg.tick_s)
        while not self.stopped:
            try:
                await self.step()
            except Exception:
                log.exception("new_markets.step_failed")
            await self.clock.sleep_until(self._now() + tick)
        return self.summary()

    def stop(self) -> None:
        self.stopped = True

    def summary(self) -> dict[str, Any]:
        now = self._now()
        return {
            "polls": self.polls, "poll_errors": self.poll_errors,
            "changes": len(self.changes), "pending": sorted(self.pending),
            "live": sorted(self.live), "catcher_targets_added": sorted(self.added_to_catcher),
            "own_ladder_live": sum(self._order_live(o, now) for o in self.ladder.values()),
            "submitted": len(self.submitted), "rejections": dict(self.rejections),
            "reads_last_min": self.read_pacer.used(now),
            "writes_last_min": self.write_pacer.used(now),
        }

    def status(self) -> str:
        return (f"new-markets: {len(self.live)} live, {len(self.pending)} awaiting /approve, "
                f"{self.polls} polls")


# --------------------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------------------


def build_new_market_sniper(
    *,
    http_reader: HttpReader,
    settings: Any,
    mapping_table: MappingTable,
    fv_engine: FvEngineLike | None,
    realtime: Any | None,
    catcher: Any | None,
    gateways: Mapping[KeyName, OrderGateway],
    bus: EventBus | None,
    clock: Clock | None,
    config: NewMarketConfig | None = None,
    contract_source: ContractSource | None = None,
    quote_source: ExternalQuoteSource | None = None,
    books: Any | None = None,
    register_market: Callable[[UniverseMarket], None] | None = None,
) -> NewMarketSniper:
    """Wire the bot. ``http_reader`` should be the ``SigHttp`` of ``config.read_key``
    (``resolve_key(cfg.read_key, app.https)``); the write gateway is ``config.write_key``,
    else the first of ``fallback_write_keys`` present in ``gateways`` (None = watch +
    map + alert only, never trade). ``settings`` is accepted for future use (limits);
    nothing secret is read from it here."""
    cfg = config or NewMarketConfig()
    clk: Clock = clock or SystemClock()
    wkey = None
    for name in (cfg.write_key, *cfg.fallback_write_keys):
        k = resolve_key(name, gateways.keys())
        if k is not None:
            wkey = k
            break
    gw = gateways.get(wkey) if wkey is not None else None
    if contract_source is None:
        contract_source = CachedContractSource(
            clock=clk, min_refresh_interval_s=cfg.rediscover_min_interval_s)
    if quote_source is None:
        from sigcup.clients.kalshi_client import KalshiClient
        from sigcup.clients.polymarket_client import PolymarketClient

        quote_source = LiveExternalQuotes(KalshiClient(), PolymarketClient())
    del settings
    return NewMarketSniper(
        http_reader=http_reader, mapping_table=mapping_table, fv_engine=fv_engine,
        realtime=realtime, catcher=catcher, gateway=gw, write_key=wkey, bus=bus, clock=clk,
        config=cfg, contract_source=contract_source, quote_source=quote_source,
        books=books, register_market=register_market,
    )
