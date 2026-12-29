"""SIG exchange -> Kalshi / Polymarket mapping (``data/mappings/race_map.csv``).

Pipeline
--------
1. ``universe.Universe`` parses every SIG title into (party, office, state, district).
2. External discovery (workstream C) produces ``ExternalContract`` rows, adapted here
   from ``data/external/{kalshi,polymarket}_midterm_markets.json``.
3. :func:`match_exchange` finds, per source, the external contract for the same race and
   party. Candidate-semantics contracts count only when their party is explicit in the
   source data. If only the *opposite* party's contract exists in a two-way race (no
   viable third party), it is used with sign ``-1``.
4. Every auto-matched row is ``auto``. Nothing is ever auto-``verified``: only
   :meth:`MappingTable.approve` (Nate's explicit reply) sets ``verified``.

Safety rules enforced on load: unique exchange ids, signs in {+1, -1}, verified rows
must carry at least one external id, inverted signs are forbidden when
``third_party_flag`` is set, and a sign is only meaningful with an external id.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from sigcup.core.models import (
    MappingRow,
    MappingStatus,
    Office,
    Party,
    RaceKey,
    Semantics,
    Source,
)
from sigcup.data.race_flags import RaceFlags, flags_for
from sigcup.data.universe import (
    CHAMBER_HOUSE,
    CHAMBER_SENATE,
    STATE_CODES,
    STATE_NAMES,
    USPS_CODES,
    PartyLabel,
    Universe,
    UniverseMarket,
)

CSV_COLUMNS: list[str] = [
    "sig_market_id", "sig_exchange_id", "title", "party", "office", "state", "district",
    "kalshi_ticker", "kalshi_semantics", "kalshi_sign",
    "poly_market_id", "poly_token_id", "poly_semantics", "poly_sign",
    "third_party_flag", "rcv_flag", "runoff_flag", "fusion_flag", "status", "notes",
]  # fmt: skip

Sign = Literal[1, -1]


class MappingValidationError(ValueError):
    pass


# --------------------------------------------------------------------------------------
# External contracts (input to the matcher)
# --------------------------------------------------------------------------------------


class ExternalContract(BaseModel):
    """One external YES contract, normalized. ``party`` is D/R/I or None if unknown.

    For Kalshi ``external_id`` = market ticker. For Polymarket ``external_id`` = the YES
    CLOB token id and ``market_id`` = the Gamma market id (or condition id).
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    source: Source
    external_id: str
    market_id: str | None = None
    event_id: str | None = None
    title: str = ""
    outcome_label: str | None = None
    office: Office | None = None
    state: str | None = None
    district: int | None = None
    party: PartyLabel | None = None
    candidate: str | None = None
    semantics: Semantics = Semantics.PARTY
    yes_means: str | None = None
    close_time: str | None = None  # ISO string as given by the source
    party_inferred: bool = False  # party taken from a sibling contract, not this one
    active: bool = True
    bid: float | None = None
    ask: float | None = None
    last: float | None = None
    volume_24h: float | None = None

    @property
    def race(self) -> RaceKey | None:
        if self.office is None or self.state is None:
            return None
        if self.office is Office.HOUSE and self.district is None:
            return None
        return RaceKey(
            office=self.office,
            state=self.state,
            district=self.district if self.office is Office.HOUSE else None,
        )

    @property
    def mid(self) -> float | None:
        if self.bid is not None and self.ask is not None and self.ask >= self.bid:
            return (self.bid + self.ask) / 2
        return self.last

    @property
    def display(self) -> str:
        parts = [self.title]
        if self.outcome_label and self.outcome_label not in self.title:
            parts.append(f"[{self.outcome_label}]")
        return " ".join(p for p in parts if p)


_PARTY_ALIASES: dict[str, PartyLabel] = {
    "d": "D", "dem": "D", "democrat": "D", "democratic": "D", "democratic party": "D",
    "r": "R", "rep": "R", "gop": "R", "republican": "R", "republican party": "R",
    "i": "I", "ind": "I", "independent": "I", "nonpartisan": "I",
}  # fmt: skip
_OFFICE_ALIASES: dict[str, Office] = {
    "senate": Office.SENATE, "us senate": Office.SENATE, "u.s. senate": Office.SENATE,
    "governor": Office.GOVERNOR, "gov": Office.GOVERNOR, "gubernatorial": Office.GOVERNOR,
    "house": Office.HOUSE, "us house": Office.HOUSE, "u.s. house": Office.HOUSE,
    "chamber": Office.CHAMBER, "control": Office.CHAMBER,
    "senate_control": Office.CHAMBER, "house_control": Office.CHAMBER,
}  # fmt: skip


def _norm_party(v: Any) -> PartyLabel | None:
    if v is None:
        return None
    return _PARTY_ALIASES.get(str(v).strip().lower())


def _norm_state(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    if s.upper() in USPS_CODES or s.upper() in (CHAMBER_HOUSE, CHAMBER_SENATE):
        return s.upper()
    if s in STATE_CODES:
        return STATE_CODES[s]
    if s.upper() in ("US", "USA", "NATIONAL"):
        return None  # chamber resolved from office text below
    return None


def _first(d: Mapping[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _num(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f / 100 if f > 1.0 else f  # tolerate cents


def external_from_dict(d: Mapping[str, Any], default_source: Source | None = None) -> (
    ExternalContract | None
):
    """Adapt one row of workstream C's discovery JSON. Returns None if unusable.

    Tolerant of field-name variants; strict about meaning: office/state must normalize,
    otherwise the row is dropped (it simply won't match anything).
    """
    src_raw = _first(d, "source") or (default_source.value if default_source else None)
    if src_raw is None:
        return None
    source = Source(str(src_raw).lower())
    ext_id = _first(d, "external_id", "token_id", "yes_token_id", "ticker")
    if ext_id is None:
        return None
    office_raw = _first(d, "office")
    office = _OFFICE_ALIASES.get(str(office_raw).strip().lower()) if office_raw else None
    if isinstance(office_raw, Office):
        office = office_raw
    state = _norm_state(_first(d, "state"))
    if office is Office.CHAMBER and state is None:
        chamber = str(_first(d, "chamber", "state", "office_detail") or "").lower()
        if "house" in chamber or "house" in str(office_raw).lower():
            state = CHAMBER_HOUSE
        elif "senate" in chamber or "senate" in str(office_raw).lower():
            state = CHAMBER_SENATE
    dist_raw = _first(d, "district")
    district: int | None = None
    if dist_raw is not None:
        ds = str(dist_raw).strip().upper()
        if ds in ("AL", "AT-LARGE", "0"):
            district = 0
        elif ds.isdigit():
            district = int(ds)
    party = _norm_party(_first(d, "party"))
    if party is None and d.get("third_party") is True:
        party = "I"
    sem_val = _first(d, "semantics")
    if sem_val is None:
        # Unknown semantics: fall back on candidate presence, but never trust the party
        # unless the source said it explicitly.
        semantics = Semantics.CANDIDATE if _first(d, "candidate") else Semantics.PARTY
    else:
        semantics = (
            Semantics.CANDIDATE if str(sem_val).lower().startswith("cand") else Semantics.PARTY
        )
    status = str(_first(d, "status") or "active").lower()
    active = status in ("active", "open", "initialized", "trading", "live", "unopened")
    bid = _num(_first(d, "bid", "yes_bid", "best_bid", "bestBid"))
    ask = _num(_first(d, "ask", "yes_ask", "best_ask", "bestAsk"))
    last = _num(_first(d, "last", "last_price", "lastTradePrice", "mid", "price"))
    return ExternalContract(
        source=source,
        external_id=str(ext_id),
        market_id=(str(m) if (m := _first(d, "market_id", "condition_id", "ticker")) else None),
        event_id=(str(e) if (e := _first(d, "event_id", "event_ticker")) else None),
        title=str(_first(d, "title", "question") or ""),
        outcome_label=_first(d, "outcome_label", "subtitle", "outcome", "yes_sub_title"),
        office=office,
        state=state,
        district=district,
        party=party,
        candidate=_first(d, "candidate"),
        semantics=semantics,
        yes_means=_first(d, "yes_means"),
        close_time=(str(ct) if (ct := _first(d, "close_time")) else None),
        party_inferred=bool(d.get("party_inferred", False)),
        active=active,
        bid=bid,
        ask=ask,
        last=last,
        volume_24h=_num_raw(_first(d, "volume_24h", "volume24hr", "volume")),
    )


def _num_raw(v: Any) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def load_external_snapshot(path: Path, source: Source) -> list[ExternalContract]:
    """Load C's discovery file; accepts a list or ``{"markets"|"contracts"|"data": [...]}``."""
    if not path.exists():
        return []
    body = json.loads(path.read_text())
    rows: Any = body
    if isinstance(body, dict):
        rows = _first(body, "markets", "contracts", "data", "rows") or []
    out: list[ExternalContract] = []
    for r in rows:
        if isinstance(r, dict):
            c = external_from_dict(r, default_source=source)
            if c is not None:
                out.append(c)
    return out


# --------------------------------------------------------------------------------------
# Matcher
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SourceMatch:
    contract: ExternalContract | None
    sign: Sign = 1
    note: str = ""

    @property
    def ambiguous(self) -> bool:
        return self.contract is None and self.note.startswith("AMBIGUOUS")


NEGLIGIBLE_PRICE = 0.02


def _negligible(c: ExternalContract) -> bool:
    """Priced as near-impossible (ask, else last, at most 2c). Unpriced = not negligible."""
    ref = c.ask if c.ask is not None else c.last
    return ref is not None and ref <= NEGLIGIBLE_PRICE


def _opposite(p: PartyLabel) -> PartyLabel | None:
    return {"D": "R", "R": "D"}.get(p)  # type: ignore[return-value]


def match_source(
    race: RaceKey,
    party_label: PartyLabel,
    flags: RaceFlags,
    contracts: Sequence[ExternalContract],
) -> SourceMatch:
    """Pick one external contract (from a single source) for this SIG exchange."""
    in_race = [c for c in contracts if c.active and c.race == race]
    if not in_race:
        return SourceMatch(None, 1, "no external market for this race")
    # Dedupe by external id.
    uniq = list({c.external_id: c for c in in_race}.values())
    unknown_party = [c for c in uniq if c.party is None]
    same_all = [c for c in uniq if c.party == party_label]
    # Prefer "party wins" contracts; fall back to candidate contracts only if no party one.
    same_party_sem = [c for c in same_all if c.semantics is Semantics.PARTY]
    same = same_party_sem or same_all
    ignored = 0
    if not same_party_sem and len(same) > 1:
        # Several same-party candidates (e.g. a stale primary field): keep the single one
        # with a real price if all the others are priced as near-impossible.
        live = [c for c in same if not _negligible(c)]
        if len(live) == 1:
            ignored = len(same) - 1
            same = live
    if len(same) == 1:
        c = same[0]
        note = ""
        if c.semantics is Semantics.CANDIDATE:
            # A candidate market stands in for "party wins" only if every other
            # candidate in the race whose party we don't know is priced near zero.
            risky = [o for o in unknown_party if not _negligible(o)]
            if risky:
                return SourceMatch(None, 1, (
                    f"AMBIGUOUS: candidate market but {len(risky)} other candidate(s) with "
                    "unknown party have a real price"
                ))
            note = f"candidate market ({c.candidate or c.outcome_label}) mapped via party"
            if ignored:
                note += f"; ignored {ignored} near-zero same-party candidate(s)"
        if c.party_inferred:
            note = (note + "; " if note else "") + "PARTY INFERRED from sibling contract"
        return SourceMatch(c, 1, note)
    if len(same) > 1:
        ids = ", ".join(sorted(c.external_id for c in same))
        return SourceMatch(None, 1, f"AMBIGUOUS: {len(same)} contracts for this party ({ids})")
    if [o for o in unknown_party if not _negligible(o)]:
        return SourceMatch(
            None, 1,
            f"AMBIGUOUS: {len(unknown_party)} contract(s) with unknown party in this race",
        )
    opp = _opposite(party_label)
    if opp is None:
        return SourceMatch(None, 1, "no contract for this (independent) party")
    others = [c for c in uniq if c.party == opp]
    if flags.third_party:
        return SourceMatch(
            None, 1, "only opposite-party contract exists; inversion blocked (third party)"
        )
    if flags.fusion:
        return SourceMatch(
            None, 1, "only opposite-party contract exists; inversion blocked (fusion)"
        )
    if len(others) == 1 and not any(c.party == "I" for c in uniq):
        return SourceMatch(others[0], -1, f"INVERTED: external YES = {opp} wins")
    return SourceMatch(None, 1, "AMBIGUOUS: no same-party contract and inversion not safe")


_TICKER_STATE = re.compile(r"(?:SENATE|GOVPARTY|GOV|HOUSE|HOUSERACE-)([A-Z]{2})")
_TICKER_YEAR = re.compile(r"-(\d{2})(?:[A-Z]{3})?(?:-|$)")


def contract_warnings(race: RaceKey, c: ExternalContract) -> list[str]:
    """Cheap cross-checks between our race and the external contract's own text.

    These don't block a match. They put the row on Nate's review list."""
    out: list[str] = []
    text = f"{c.title} {c.yes_means or ''}".lower()
    if race.office in (Office.SENATE, Office.GOVERNOR):
        name = STATE_NAMES.get(race.state, "").lower()
        if name and name not in text:
            out.append(f"CHECK: contract text does not mention {name.title()}")
    if c.source is Source.KALSHI and race.office is not Office.CHAMBER:
        if (m := _TICKER_STATE.search(c.external_id)) and m.group(1) in USPS_CODES \
                and m.group(1) != race.state:
            out.append(f"CHECK: ticker says {m.group(1)}, contract text says {race.state}")
        if (y := _TICKER_YEAR.search(c.external_id)) and y.group(1) != "26":
            out.append(f"CHECK: ticker year '{y.group(1)}' (rules text must say 2026)")
    in_cycle_close = bool(c.close_time) and str(c.close_time)[:4] in ("2026", "2027")
    if c.yes_means and not in_cycle_close and not any(
        y in c.yes_means for y in ("2026", "2027")
    ):
        out.append("CHECK: neither rules text nor close date points to the 2026 cycle")
    return out


def build_row(
    um: UniverseMarket,
    kalshi: Sequence[ExternalContract],
    poly: Sequence[ExternalContract],
) -> MappingRow:
    m = um.market
    ex = um.exchange
    if ex is None:
        raise MappingValidationError(f"market {m.market_id} has {len(m.exchanges)} exchanges")
    notes: list[str] = []
    race = m.race
    if race is None or um.party_label is None:
        return MappingRow(
            sig_market_id=m.market_id, sig_exchange_id=ex.exchange_id, title=m.title,
            party=None, office=None, state=None, district=None,
            notes=f"UNPARSED TITLE: {um.parse_error}",
        )
    flags = flags_for(race)
    if um.party_label == "I":
        notes.append("Independent-party market (Party enum has no I; party left blank)")
    k = match_source(race, um.party_label, flags, kalshi)
    p = match_source(race, um.party_label, flags, poly)
    if k.contract is not None:
        notes += [f"kalshi: {w}" for w in contract_warnings(race, k.contract)]
    if p.contract is not None:
        notes += [f"poly: {w}" for w in contract_warnings(race, p.contract)]
    if k.note:
        notes.append(f"kalshi: {k.note}")
    if p.note:
        notes.append(f"poly: {p.note}")
    if flags.note:
        notes.append(f"flags: {flags.note}")
    return MappingRow(
        sig_market_id=m.market_id,
        sig_exchange_id=ex.exchange_id,
        title=m.title,
        party=m.party,
        office=race.office,
        state=race.state,
        district=race.district,
        kalshi_ticker=k.contract.external_id if k.contract else None,
        kalshi_semantics=k.contract.semantics if k.contract else None,
        kalshi_sign=k.sign if k.contract else 1,
        poly_market_id=(p.contract.market_id if p.contract else None),
        poly_token_id=p.contract.external_id if p.contract else None,
        poly_semantics=p.contract.semantics if p.contract else None,
        poly_sign=p.sign if p.contract else 1,
        third_party_flag=flags.third_party,
        rcv_flag=flags.rcv,
        runoff_flag=flags.runoff,
        fusion_flag=flags.fusion,
        status=MappingStatus.AUTO,
        notes="; ".join(notes),
    )


def _ext_ids(r: MappingRow) -> tuple[Any, ...]:
    return (r.kalshi_ticker, r.kalshi_sign, r.poly_token_id, r.poly_sign)


def build_table(
    universe: Universe,
    kalshi: Sequence[ExternalContract],
    poly: Sequence[ExternalContract],
    previous: MappingTable | None = None,
) -> MappingTable:
    """Build all rows. Human decisions in ``previous`` survive a rebuild only if the
    external ids and signs are unchanged; otherwise the row drops back to ``auto``."""
    rows: list[MappingRow] = []
    for um in universe.markets:
        row = build_row(um, kalshi, poly)
        old = previous.get(row.sig_exchange_id) if previous else None
        if old is not None and old.status is not MappingStatus.AUTO:
            if _ext_ids(old) == _ext_ids(row):
                row = row.model_copy(update={"status": old.status, "notes": old.notes})
            else:
                row = row.model_copy(update={"notes": (
                    f"WAS {old.status.value.upper()} but external match changed "
                    f"{_ext_ids(old)} -> {_ext_ids(row)}; re-review. " + row.notes
                )})
        rows.append(row)
    return MappingTable(rows)


# --------------------------------------------------------------------------------------
# Table (implements core.interfaces.MappingProvider)
# --------------------------------------------------------------------------------------


def _b(v: str) -> bool:
    s = v.strip().lower()
    if s in ("true", "1", "yes", "y"):
        return True
    if s in ("false", "0", "no", "n", ""):
        return False
    raise MappingValidationError(f"bad boolean {v!r}")


def _opt(v: str) -> str | None:
    s = v.strip()
    return s or None


def _sign(v: str) -> Sign:
    s = v.strip() or "1"
    if s in ("1", "+1"):
        return 1
    if s == "-1":
        return -1
    raise MappingValidationError(f"sign must be +1 or -1, got {v!r}")


def row_from_csv(d: Mapping[str, str]) -> MappingRow:
    missing = [c for c in CSV_COLUMNS if c not in d]
    if missing:
        raise MappingValidationError(f"missing columns: {missing}")
    party = _opt(d["party"])
    office = _opt(d["office"])
    k_sem = _opt(d["kalshi_semantics"])
    p_sem = _opt(d["poly_semantics"])
    dist = _opt(d["district"])
    return MappingRow(
        sig_market_id=d["sig_market_id"].strip(),
        sig_exchange_id=d["sig_exchange_id"].strip(),
        title=d["title"],
        party=Party(party) if party else None,
        office=Office(office) if office else None,
        state=_opt(d["state"]),
        district=int(dist) if dist is not None else None,
        kalshi_ticker=_opt(d["kalshi_ticker"]),
        kalshi_semantics=Semantics(k_sem) if k_sem else None,
        kalshi_sign=_sign(d["kalshi_sign"]),
        poly_market_id=_opt(d["poly_market_id"]),
        poly_token_id=_opt(d["poly_token_id"]),
        poly_semantics=Semantics(p_sem) if p_sem else None,
        poly_sign=_sign(d["poly_sign"]),
        third_party_flag=_b(d["third_party_flag"]),
        rcv_flag=_b(d["rcv_flag"]),
        runoff_flag=_b(d["runoff_flag"]),
        fusion_flag=_b(d["fusion_flag"]),
        status=MappingStatus(d["status"].strip()),
        notes=d["notes"],
    )


def row_to_csv(r: MappingRow) -> dict[str, str]:
    def s(v: Any) -> str:
        if v is None:
            return ""
        if isinstance(v, bool):
            return "true" if v else "false"
        if hasattr(v, "value"):
            return str(v.value)
        return str(v)

    return {c: s(getattr(r, c)) for c in CSV_COLUMNS}


def validate_rows(rows: Sequence[MappingRow]) -> None:
    errors: list[str] = []
    seen: set[str] = set()
    for r in rows:
        ex = r.sig_exchange_id
        if not ex:
            errors.append(f"row {r.title!r}: empty sig_exchange_id")
        if ex in seen:
            errors.append(f"duplicate sig_exchange_id {ex}")
        seen.add(ex)
        if r.kalshi_sign not in (1, -1) or r.poly_sign not in (1, -1):
            errors.append(f"{ex}: sign must be +-1")
        if r.kalshi_ticker is None and r.kalshi_sign != 1:
            errors.append(f"{ex}: kalshi_sign set without kalshi_ticker")
        if r.poly_token_id is None and r.poly_sign != 1:
            errors.append(f"{ex}: poly_sign set without poly_token_id")
        if r.kalshi_ticker is not None and r.kalshi_semantics is None:
            errors.append(f"{ex}: kalshi_ticker without kalshi_semantics")
        if r.poly_token_id is not None and r.poly_semantics is None:
            errors.append(f"{ex}: poly_token_id without poly_semantics")
        if (r.kalshi_sign == -1 or r.poly_sign == -1) and (r.third_party_flag or r.fusion_flag):
            errors.append(f"{ex}: inverted sign not allowed with third_party/fusion flag")
        if r.status is MappingStatus.VERIFIED:
            if r.kalshi_ticker is None and r.poly_token_id is None:
                errors.append(f"{ex}: verified row has no external id")
            if r.party is None or r.office is None or r.state is None:
                errors.append(f"{ex}: verified row has no parsed party/office/state")
        if r.office is Office.HOUSE and r.district is None:
            errors.append(f"{ex}: House row without district")
    if errors:
        raise MappingValidationError("; ".join(errors[:20]))


SelectionKeyword = Literal["top60+flagged"]


class MappingTable:
    """In-memory race map. Implements ``MappingProvider``."""

    def __init__(self, rows: Iterable[MappingRow]) -> None:
        rows = list(rows)
        validate_rows(rows)
        self._rows: dict[str, MappingRow] = {r.sig_exchange_id: r for r in rows}
        self._order: list[str] = [r.sig_exchange_id for r in rows]

    # --- MappingProvider ---------------------------------------------------------------
    def get(self, exchange_id: str) -> MappingRow | None:
        return self._rows.get(exchange_id)

    def is_verified(self, exchange_id: str) -> bool:
        r = self._rows.get(exchange_id)
        return r is not None and r.tradable

    def party(self, exchange_id: str) -> Party | None:
        r = self._rows.get(exchange_id)
        return r.party if r else None

    def rows(self) -> Sequence[MappingRow]:
        return [self._rows[e] for e in self._order]

    def upsert(self, row: MappingRow) -> bool:
        """Add a row (or replace the row with the same exchange id) IN PLACE, so every
        holder of this table (FV engine, risk manager, bots) sees it. Used by the
        new-market pipeline (bots/new_markets.py). Validates the whole table first and
        changes nothing if validation fails. Returns True if the row was new."""
        ex = row.sig_exchange_id
        is_new = ex not in self._rows
        candidate = [row if r.sig_exchange_id == ex else r for r in self.rows()]
        if is_new:
            candidate.append(row)
        validate_rows(candidate)
        self._rows[ex] = row
        if is_new:
            self._order.append(ex)
        return is_new

    # --- persistence -------------------------------------------------------------------
    @classmethod
    def load(cls, path: Path) -> MappingTable:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or list(reader.fieldnames) != CSV_COLUMNS:
                raise MappingValidationError(
                    f"unexpected columns {reader.fieldnames}; expected {CSV_COLUMNS}"
                )
            return cls(row_from_csv(d) for d in reader)

    def save(self, path: Path) -> None:
        validate_rows(self.rows())
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            w.writeheader()
            for r in self.rows():
                w.writerow(row_to_csv(r))
        tmp.replace(path)

    # --- approvals ---------------------------------------------------------------------
    def _set_status(
        self, exchange_ids: Iterable[str], status: MappingStatus, actor: str, now: datetime,
    ) -> tuple[list[str], list[str]]:
        changed: list[str] = []
        skipped: list[str] = []
        stamp = now.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        for ex in exchange_ids:
            r = self._rows.get(ex)
            if r is None:
                skipped.append(f"{ex}: unknown exchange id")
                continue
            if status is MappingStatus.VERIFIED:
                if r.kalshi_ticker is None and r.poly_token_id is None:
                    skipped.append(f"{ex}: no external id, cannot verify")
                    continue
                if r.party is None:
                    skipped.append(f"{ex}: no D/R party, cannot verify")
                    continue
            audit = f"[{status.value} by {actor} at {stamp}]"
            notes = f"{r.notes} {audit}".strip()
            self._rows[ex] = r.model_copy(update={"status": status, "notes": notes})
            changed.append(ex)
        validate_rows(self.rows())
        return changed, skipped

    def approve(
        self,
        selection: Iterable[str] | SelectionKeyword,
        *,
        review_order: ReviewOrder | None = None,
        exclude_rows: Iterable[int] = (),
        actor: str = "nate",
        now: datetime | None = None,
    ) -> tuple[list[str], list[str]]:
        """Mark rows ``verified``. ``selection`` is exchange ids or ``"top60+flagged"``
        (which needs the ``review_order`` the sheet was generated with). ``exclude_rows``
        are review-sheet row numbers Nate rejected; those become ``rejected``.

        Returns (changed exchange ids, skipped-with-reason).
        """
        now = now or datetime.now(UTC)
        excluded: set[str] = set()
        if exclude_rows:
            if review_order is None:
                raise ValueError("exclude_rows needs review_order")
            excluded = {review_order.exchange_for_row(n) for n in exclude_rows}
        if isinstance(selection, str):
            if selection != "top60+flagged":
                raise ValueError(f"unknown selection keyword {selection!r}")
            if review_order is None:
                raise ValueError("'top60+flagged' needs the review_order from the sheet")
            ids = review_order.top_n_plus_flagged(60)
        else:
            ids = list(selection)
        _rejected, rskipped = self._set_status(excluded, MappingStatus.REJECTED, actor, now)
        changed, skipped = self._set_status(
            [e for e in ids if e not in excluded], MappingStatus.VERIFIED, actor, now
        )
        return changed, skipped + rskipped

    def reject(
        self, exchange_ids: Iterable[str], *, actor: str = "nate", now: datetime | None = None
    ) -> tuple[list[str], list[str]]:
        now = now or datetime.now(UTC)
        return self._set_status(exchange_ids, MappingStatus.REJECTED, actor, now)

    def counts(self) -> dict[str, int]:
        rows = self.rows()
        return {
            "rows": len(rows),
            "kalshi_matched": sum(r.kalshi_ticker is not None for r in rows),
            "poly_matched": sum(r.poly_token_id is not None for r in rows),
            "both_matched": sum(
                r.kalshi_ticker is not None and r.poly_token_id is not None for r in rows
            ),
            "none_matched": sum(r.kalshi_ticker is None and r.poly_token_id is None for r in rows),
            "inverted": sum(r.kalshi_sign == -1 or r.poly_sign == -1 for r in rows),
            "candidate_semantics": sum(
                Semantics.CANDIDATE in (r.kalshi_semantics, r.poly_semantics) for r in rows
            ),
            "ambiguous": sum("AMBIGUOUS" in r.notes for r in rows),
            "verified": sum(r.status is MappingStatus.VERIFIED for r in rows),
            "rejected": sum(r.status is MappingStatus.REJECTED for r in rows),
        }


@dataclass(frozen=True, slots=True)
class ReviewOrder:
    """Row numbering exactly as shown on the review sheet (persisted next to the CSV),
    so 'approve top 60' refers to what Nate actually saw."""

    generated_at: str
    rows: tuple[str, ...]  # exchange ids, row 1 first
    flagged: frozenset[str]

    def exchange_for_row(self, n: int) -> str:
        if not 1 <= n <= len(self.rows):
            raise ValueError(f"row {n} out of range 1..{len(self.rows)}")
        return self.rows[n - 1]

    def top_n_plus_flagged(self, n: int) -> list[str]:
        top = list(self.rows[:n])
        rest = [e for e in self.rows[n:] if e in self.flagged]
        return top + rest

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "generated_at": self.generated_at,
            "rows": list(self.rows),
            "flagged": sorted(self.flagged),
        }, indent=1))

    @classmethod
    def load(cls, path: Path) -> ReviewOrder:
        d = json.loads(path.read_text())
        return cls(d["generated_at"], tuple(d["rows"]), frozenset(d["flagged"]))


# --------------------------------------------------------------------------------------
# Review sheet (plain English, for Nate)
# --------------------------------------------------------------------------------------

GAP_ALERT = 0.15  # a gap this large is more often a mapping error than an opportunity


@dataclass(frozen=True, slots=True)
class ReviewLine:
    row: MappingRow
    kalshi: ExternalContract | None
    poly: ExternalContract | None
    sig_bid: float | None
    sig_ask: float | None
    kalshi_p: float | None  # converted into this SIG exchange's YES terms
    poly_p: float | None

    @property
    def sig_mid(self) -> float | None:
        if self.sig_bid is None or self.sig_ask is None:
            return None
        return (self.sig_bid + self.sig_ask) / 2

    @property
    def sig_display(self) -> str:
        if self.sig_mid is not None:
            return _pct(self.sig_mid)
        if self.sig_bid is None and self.sig_ask is None:
            return "-"
        return f"bid {_pct(self.sig_bid)} / ask {_pct(self.sig_ask)}"

    @property
    def consensus(self) -> float | None:
        ps = [p for p in (self.kalshi_p, self.poly_p) if p is not None]
        return sum(ps) / len(ps) if ps else None

    @property
    def gap(self) -> float | None:
        if self.sig_mid is None or self.consensus is None:
            return None
        return self.sig_mid - self.consensus

    @property
    def flag_labels(self) -> list[str]:
        r = self.row
        out = []
        if r.third_party_flag:
            out.append("3rd-party")
        if r.rcv_flag:
            out.append("RCV")
        if r.runoff_flag:
            out.append("runoff")
        if r.fusion_flag:
            out.append("fusion")
        return out

    @property
    def flagged(self) -> bool:
        r = self.row
        return bool(
            self.flag_labels
            or r.kalshi_sign == -1
            or r.poly_sign == -1
            or Semantics.CANDIDATE in (r.kalshi_semantics, r.poly_semantics)
            or "AMBIGUOUS" in r.notes
            or "INFERRED" in r.notes
            or "CHECK:" in r.notes
            or r.party is None
            or (self.gap is not None and abs(self.gap) >= GAP_ALERT)
            or (
                self.kalshi_p is not None and self.poly_p is not None
                and abs(self.kalshi_p - self.poly_p) > 0.10
            )
        )

    def check_note(self) -> str:
        r = self.row
        msgs: list[str] = []
        if r.party is None:
            msgs.append("Independent or unparsed market: not tradable on day 1")
        if r.party is Party.DEM and "NO DEMOCRATIC NOMINEE" in r.notes:
            msgs.append("Democrats have NO candidate here: this should be near 0%")
        if r.kalshi_ticker is None and r.poly_token_id is None:
            msgs.append("no outside market found: stays untradable")
        if r.kalshi_sign == -1:
            msgs.append("Kalshi asks about the OTHER party; we flip it (1 - price)")
        if r.poly_sign == -1:
            msgs.append("Polymarket asks about the OTHER party; we flip it")
        for c in (self.kalshi, self.poly):
            if c is not None and c.semantics is Semantics.CANDIDATE:
                who = c.candidate or c.outcome_label or "?"
                ptxt = r.party.value if r.party else "Independent"
                msgs.append(f"candidate market: confirm {who} is the {ptxt} nominee")
        if "AMBIGUOUS" in r.notes:
            msgs.append("several possible outside markets: left unmatched")
        for part in r.notes.split("; "):
            if "CHECK:" in part:
                msgs.append(part.split("CHECK:", 1)[1].strip())
        if "INFERRED" in r.notes:
            msgs.append("outside party was inferred, not stated: confirm the candidate's party")
        if r.third_party_flag:
            msgs.append("viable independent/3rd party: D + R may not add to 100%")
        if r.rcv_flag:
            msgs.append("ranked-choice count")
        if r.runoff_flag:
            msgs.append("possible runoff (positions lock Nov 4)")
        if r.fusion_flag:
            msgs.append("fusion ballot lines: check both party markets")
        if self.gap is not None and abs(self.gap) >= GAP_ALERT:
            msgs.append("BIG gap: double-check it is the same race and party")
        if (
            self.kalshi_p is not None and self.poly_p is not None
            and abs(self.kalshi_p - self.poly_p) > 0.10
        ):
            msgs.append("Kalshi and Polymarket disagree by >10 pts")
        return "; ".join(msgs) or "looks normal"


def _signed(c: ExternalContract | None, sign: int) -> float | None:
    if c is None or c.mid is None:
        return None
    return c.mid if sign == 1 else 1 - c.mid


def review_lines(
    table: MappingTable,
    kalshi: Sequence[ExternalContract],
    poly: Sequence[ExternalContract],
    sig_quotes: Mapping[str, tuple[float | None, float | None]],
) -> list[ReviewLine]:
    """Sorted: largest |SIG - consensus| first, then rows without a gap."""
    kmap = {c.external_id: c for c in kalshi}
    pmap = {c.external_id: c for c in poly}
    lines: list[ReviewLine] = []
    for r in table.rows():
        kc = kmap.get(r.kalshi_ticker) if r.kalshi_ticker else None
        pc = pmap.get(r.poly_token_id) if r.poly_token_id else None
        lines.append(ReviewLine(
            row=r, kalshi=kc, poly=pc,
            sig_bid=sig_quotes.get(r.sig_exchange_id, (None, None))[0],
            sig_ask=sig_quotes.get(r.sig_exchange_id, (None, None))[1],
            kalshi_p=_signed(kc, r.kalshi_sign), poly_p=_signed(pc, r.poly_sign),
        ))

    def key(ln: ReviewLine) -> tuple[int, float, str]:
        has_ext = ln.row.kalshi_ticker is not None or ln.row.poly_token_id is not None
        if ln.gap is not None:
            return (0, -abs(ln.gap), ln.row.title)
        return (1 if has_ext else 2, 0.0, ln.row.title)

    return sorted(lines, key=key)


def _md(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def _pct(p: float | None) -> str:
    return "-" if p is None else f"{p * 100:.1f}"


def _race_label(r: MappingRow) -> str:
    if r.office is None or r.state is None:
        return "?"
    party = r.party.value if r.party else ("I" if "Independent" in r.title else "?")
    if r.office is Office.HOUSE:
        return f"{party} / House / {r.state}-{r.district:02d}" if r.district is not None else "?"
    if r.office is Office.CHAMBER:
        return f"{party} / control of {r.state}"
    return f"{party} / {r.office.value.title()} / {r.state}"


def render_review_sheet(
    lines: Sequence[ReviewLine],
    *,
    generated_at: datetime,
    universe_report: Mapping[str, Any],
    external_status: str,
    top_n: int = 60,
) -> str:
    total = len(lines)
    flagged = [(i, ln) for i, ln in enumerate(lines, 1) if ln.flagged]
    k_n = sum(ln.row.kalshi_ticker is not None for ln in lines)
    p_n = sum(ln.row.poly_token_id is not None for ln in lines)
    none_n = sum(ln.row.kalshi_ticker is None and ln.row.poly_token_id is None for ln in lines)
    gaps = sum(ln.gap is not None for ln in lines)
    verified = sum(ln.row.status is MappingStatus.VERIFIED for ln in lines)
    ts = generated_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    out: list[str] = [
        "# Mapping Review Sheet (2026-10-01)",
        "",
        f"*Generated {ts}. Re-run `scripts/build_mapping.py` to refresh prices; row numbers"
        " change on every run, so always approve against the latest sheet.*",
        "",
        "## What this is",
        "",
        "Every SIG contract has to be linked to the matching contract on Kalshi and"
        " Polymarket, so our bots know the 'outside' price. If a link is wrong, the bot would"
        " trade one race using another race's price. Nothing is tradable until you approve it.",
        "",
        "## What to do",
        "",
        f"1. Look over rows **1-{top_n}** (biggest price gaps first; these are where the"
        " sniper would trade) and every row in **Needs a closer look** below.",
        "2. For each row, check: same state, same office, same district, same party."
        " 'Flipped' means the outside market asks about the other party, so we use 1 - price.",
        f"3. Reply **\"approve top {top_n}\"** to approve rows 1-{top_n} plus all flagged rows"
        " that have an outside market, or list row numbers to reject, e.g."
        f" **\"approve top {top_n}, reject 4, 17\"**.",
        "",
        "Prices are shown as percent chance of YES for the SIG contract. 'Gap' = SIG"
        " minus the outside average (positive = SIG is more expensive than outside)."
        " SIG mid = halfway between SIG's best bid and best ask; where SIG shows only one"
        " side, both are listed and no gap is computed.",
        "",
        "## Summary",
        "",
        f"- SIG markets: **{universe_report.get('total_markets')}**"
        f" (parsed {universe_report.get('parsed')}; failures"
        f" {len(universe_report.get('parse_failures', []))})",
        f"- Matched to Kalshi: **{k_n}** / {total}; to Polymarket: **{p_n}** / {total};"
        f" no outside match: **{none_n}**",
        f"- Rows with a price gap computed: {gaps}; already verified: {verified}",
        f"- Flagged rows (need a closer look): **{len(flagged)}**",
        f"- Outside data: {external_status}",
        "",
        "## Needs a closer look",
        "",
    ]
    if not flagged:
        out.append("Nothing flagged.")
    for i, ln in flagged:
        out.append(f"- **#{i}** {_md(ln.row.title)}: {_md(ln.check_note())}")
    out += [
        "",
        "## All rows",
        "",
        "| # | SIG title | Ours (party/office/state) | Kalshi contract | Polymarket contract"
        " | Semantics (K/P) | Sign (K/P) | Flags | SIG mid | Kalshi | Poly | Gap | Check this |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, ln in enumerate(lines, 1):
        r = ln.row
        k = (f"{_md(ln.kalshi.display)} (`{r.kalshi_ticker}`)" if ln.kalshi
             else (f"`{r.kalshi_ticker}`" if r.kalshi_ticker else "-"))
        p = _md(ln.poly.display) if ln.poly else (f"`{r.poly_token_id}`" if r.poly_token_id
                                                   else "-")
        sem = f"{r.kalshi_semantics.value if r.kalshi_semantics else '-'}/" \
              f"{r.poly_semantics.value if r.poly_semantics else '-'}"
        sign = (f"{'flipped' if r.kalshi_sign == -1 else ('same' if r.kalshi_ticker else '-')}/"
                f"{'flipped' if r.poly_sign == -1 else ('same' if r.poly_token_id else '-')}")
        gap = "-" if ln.gap is None else f"{ln.gap * 100:+.1f}"
        status = "" if r.status is MappingStatus.AUTO else f" **[{r.status.value}]**"
        out.append(
            f"| {i} | {_md(r.title)}{status} | {_race_label(r)} | {k} | {p} | {sem} | {sign}"
            f" | {', '.join(ln.flag_labels) or '-'} | {ln.sig_display} | {_pct(ln.kalshi_p)}"
            f" | {_pct(ln.poly_p)} | {gap} | {_md(ln.check_note())} |"
        )
    out.append("")
    return "\n".join(out)
