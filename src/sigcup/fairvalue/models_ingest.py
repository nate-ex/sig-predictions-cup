"""Forecast-model ingest for FV v1 (file based, ToS-safe).

Nate downloads model outputs by hand (Silver Bulletin, The Argument / Split Ticket, ...)
and drops them into ``data/forecasts/``. Nothing here touches the network.

Supported input: ``*.csv`` files (UTF-8, header row). Column names are matched
case-insensitively after normalizing spaces/punctuation to ``_``.

Generic ("long") format, one row per race x party::

    race,state,office,district,party,probability,as_of[,model]
    TX Senate,TX,senate,,D,0.31,2026-10-01
    AZ-06,AZ,house,6,R,54%,2026-10-01T09:00:00-04:00

"Wide" format, one row per race with a Democratic and/or Republican column (what most
model tables look like)::

    race,dem_win_prob,rep_win_prob,as_of

- ``race`` alone is enough if it parses: ``AZ-06``, ``AZ-AL``, ``TX-Sen``, ``TX Senate``,
  ``Texas Governor``, ``Senate control``, ``US-HOUSE``. Otherwise ``state`` + ``office``
  (+ ``district`` for House) are required. A district implies House. If the filename
  contains ``house`` / ``senate`` / ``gov`` that office is the default.
- ``probability``: 0-1, or percent (``54%``, ``54``; a column is read as percent if its
  header says pct/percent or any value is > 1). ``<1%`` -> 0.005, ``>99%`` -> 0.995.
- ``as_of``: ISO date/datetime (naive = UTC). If missing: a ``YYYY-MM-DD`` /
  ``YYYYMMDD`` date in the filename, else the file's mtime (logged as a warning).
- ``model``: model name. If missing: the adapter's name (see below), else file stem.

Adapters. The public download formats of Silver Bulletin (paywalled, no documented
download as of 2026-10-01) and The Argument / Split Ticket ("Get the Data" button,
columns not publicly documented) could not be verified, so both adapters are header-alias
profiles over the generic/wide parser plus a default model name, selected by filename:

- ``silver*`` / ``sb_*`` -> model ``silver_bulletin``
- ``*split*`` / ``*argument*`` / ``st_*`` -> model ``split_ticket``
- anything else -> generic (model = ``model`` column or file stem)

If a real file does not parse, rename/add columns to the generic format above. Every
dropped row is logged with its reason (``ModelStore.errors``).

Safety: a race whose D and R probabilities from the same model sum to more than
``max_pair_sum`` (1.05) is dropped (column mix-up / bad parse) rather than traded on.
"""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import structlog

from sigcup.core.models import Office, Party
from sigcup.data.universe import CHAMBER_HOUSE, CHAMBER_SENATE, STATE_CODES, USPS_CODES

log = structlog.get_logger(__name__)

ModelKey = tuple[Office, str, int | None, Party]

ADAPTER_SILVER = "silver_bulletin"
ADAPTER_SPLIT = "split_ticket"
ADAPTER_GENERIC = "generic"


@dataclass(frozen=True, slots=True)
class ModelPoint:
    """One model's probability that ``party`` wins one race."""

    model: str
    office: Office
    state: str
    district: int | None
    party: Party
    p: float
    as_of: datetime
    source_file: str

    @property
    def key(self) -> ModelKey:
        return (self.office, self.state, self.district, self.party)


@dataclass(slots=True)
class ParseResult:
    points: list[ModelPoint] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# Field normalization
# --------------------------------------------------------------------------------------

_ALIASES: dict[str, tuple[str, ...]] = {
    "race": ("race", "seat", "contest", "race_id", "race_name", "name", "geography"),
    "state": ("state", "state_abbr", "state_code", "st", "state_name", "state_po"),
    "office": ("office", "race_type", "type", "chamber", "body"),
    "district": ("district", "cd", "district_number", "district_num", "dist"),
    "party": ("party", "party_code", "party_name"),
    "probability": (
        "probability", "prob", "win_prob", "win_probability", "p", "chance",
        "win_chance", "pct", "win_pct", "probability_pct",
    ),
    "dem": (
        "dem_win_prob", "d_win_prob", "dem_prob", "democratic_probability", "prob_dem",
        "dem_win", "dem_chance", "d_win_pct", "dem_win_pct", "dem_win_probability",
        "democratic_win_probability", "d_prob", "p_dem", "pdem", "d_win", "dem",
        "democrat", "democratic", "d", "dem_pct", "chance_dem", "democrats",
    ),
    "rep": (
        "rep_win_prob", "r_win_prob", "rep_prob", "republican_probability", "prob_rep",
        "rep_win", "rep_chance", "r_win_pct", "rep_win_pct", "rep_win_probability",
        "republican_win_probability", "r_prob", "p_rep", "prep", "r_win", "rep",
        "republican", "gop", "r", "rep_pct", "chance_rep", "republicans", "gop_win_prob",
    ),
    "as_of": (
        "as_of", "asof", "date", "forecast_date", "model_date", "updated", "updated_at",
        "timestamp", "run_date", "modeldate",
    ),
    "model": ("model", "forecaster", "model_name"),
}  # fmt: skip

_OFFICE_WORDS: dict[str, Office] = {
    "senate": Office.SENATE, "sen": Office.SENATE, "us_senate": Office.SENATE,
    "u_s_senate": Office.SENATE, "governor": Office.GOVERNOR, "gov": Office.GOVERNOR,
    "gubernatorial": Office.GOVERNOR, "house": Office.HOUSE, "us_house": Office.HOUSE,
    "u_s_house": Office.HOUSE, "chamber": Office.CHAMBER,
    "control": Office.CHAMBER,
}  # fmt: skip

_PARTY_WORDS: dict[str, Party] = {
    "d": Party.DEM, "dem": Party.DEM, "democrat": Party.DEM, "democratic": Party.DEM,
    "democrats": Party.DEM, "r": Party.REP, "rep": Party.REP, "republican": Party.REP,
    "republicans": Party.REP, "gop": Party.REP,
}  # fmt: skip

_STATE_NAMES_LOWER = {k.lower(): v for k, v in STATE_CODES.items()}


def norm_header(h: str) -> str:
    s = re.sub(r"[^0-9a-z]+", "_", h.strip().lower().replace("%", " pct "))
    return s.strip("_")


def _resolve_columns(headers: Sequence[str]) -> dict[str, str]:
    """canonical field -> actual header (first alias that exists wins)."""
    normed = {norm_header(h): h for h in headers if h is not None}
    out: dict[str, str] = {}
    for canon, aliases in _ALIASES.items():
        for a in aliases:
            if a in normed and normed[a] not in out.values():
                out[canon] = normed[a]
                break
    return out


def norm_state(v: str | None) -> str | None:
    if v is None:
        return None
    s = v.strip()
    if not s:
        return None
    u = s.upper().replace(".", "")
    if u in USPS_CODES:
        return u
    if u in (CHAMBER_HOUSE, CHAMBER_SENATE):
        return u
    return _STATE_NAMES_LOWER.get(s.lower())


def norm_office(v: str | None) -> Office | None:
    if v is None:
        return None
    s = norm_header(v)
    if not s:
        return None
    if s in _OFFICE_WORDS:
        return _OFFICE_WORDS[s]
    if "control" in s or "majority" in s:
        return Office.CHAMBER
    for word in ("senate", "governor", "house"):
        if word in s:
            return _OFFICE_WORDS[word]
    return None


def norm_party(v: str | None) -> Party | None:
    if v is None:
        return None
    return _PARTY_WORDS.get(norm_header(v))


def norm_district(v: str | None) -> int | str | None:
    """int, None (blank), or the string 'bad'."""
    if v is None:
        return None
    s = v.strip().upper()
    if not s:
        return None
    if s in ("AL", "AT-LARGE", "AT LARGE", "ATLARGE", "0", "00"):
        return 0
    m = re.fullmatch(r"(?:[A-Z]{2}[- ]?)?(\d{1,2})(?:\.0)?", s)
    if m:
        return int(m.group(1))
    return "bad"


_RE_HOUSE = re.compile(r"^([A-Z]{2})[- ]?(\d{1,2}|AL)$")
_RE_STATE_OFFICE = re.compile(r"^([A-Za-z .]+?)[- _]+(sen|senate|gov|governor)\b.*$", re.I)


def parse_race_label(label: str | None) -> tuple[Office, str, int | None] | None:
    """'AZ-06' / 'TX-Sen' / 'Texas Governor' / 'Senate control' -> race tuple."""
    if label is None:
        return None
    s = label.strip()
    if not s:
        return None
    u = s.upper()
    if u in (CHAMBER_HOUSE, "US HOUSE", "U.S. HOUSE", "HOUSE", "HOUSE CONTROL"):
        return (Office.CHAMBER, CHAMBER_HOUSE, None)
    if u in (CHAMBER_SENATE, "US SENATE", "U.S. SENATE", "SENATE", "SENATE CONTROL"):
        return (Office.CHAMBER, CHAMBER_SENATE, None)
    if "CONTROL" in u or "MAJORITY" in u:
        if "HOUSE" in u:
            return (Office.CHAMBER, CHAMBER_HOUSE, None)
        if "SENATE" in u:
            return (Office.CHAMBER, CHAMBER_SENATE, None)
    m = _RE_HOUSE.match(u)
    if m and m.group(1) in USPS_CODES:
        d = m.group(2)
        return (Office.HOUSE, m.group(1), 0 if d == "AL" else int(d))
    m2 = _RE_STATE_OFFICE.match(s)
    if m2:
        st = norm_state(m2.group(1))
        off = norm_office(m2.group(2))
        if st is not None and off in (Office.SENATE, Office.GOVERNOR):
            return (off, st, None)
    return None


_PCT_SPECIAL = re.compile(r"^\s*([<>])\s*(\d+(?:\.\d+)?)\s*%?\s*$")


def parse_probability(v: str | None, percent: bool) -> float | None:
    if v is None:
        return None
    s = v.strip()
    if not s or s.upper() in ("NA", "N/A", "NAN", "-", "—"):
        return None
    m = _PCT_SPECIAL.match(s)
    if m:
        return 0.005 if m.group(1) == "<" else 0.995
    is_pct = percent or s.endswith("%")
    try:
        x = float(s.rstrip("%").strip())
    except ValueError:
        return None
    if not math.isfinite(x):
        return None
    if is_pct:
        x /= 100.0
    if x < 0.0 or x > 1.0:
        return None
    return x


def _column_is_percent(header: str, values: Iterable[str | None]) -> bool:
    h = norm_header(header)
    if "pct" in h.split("_") or "percent" in h:
        return True
    for v in values:
        if v is None:
            continue
        s = v.strip()
        if s.endswith("%") or s.startswith(("<", ">")):
            continue  # self-describing values do not decide the column's scale
        s = s.strip()
        try:
            if float(s) > 1.0:
                return True
        except ValueError:
            continue
    return False


_RE_DATE_IN_NAME = re.compile(r"(20\d{2})-?(\d{2})-?(\d{2})")


def parse_as_of(v: str | None) -> datetime | None:
    if v is None:
        return None
    s = v.strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        for fmt in ("%m/%d/%Y", "%m/%d/%y", "%m/%d/%Y %H:%M", "%Y%m%d"):
            try:
                dt = datetime.strptime(s, fmt)
                break
            except ValueError:
                continue
        else:
            return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def date_from_filename(name: str) -> datetime | None:
    m = _RE_DATE_IN_NAME.search(name)
    if not m:
        return None
    try:
        return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=UTC)
    except ValueError:
        return None


def detect_adapter(filename: str) -> str:
    n = filename.lower()
    if n.startswith(("silver", "sb_", "sb-")):
        return ADAPTER_SILVER
    if "split" in n or "argument" in n or n.startswith(("st_", "st-")):
        return ADAPTER_SPLIT
    return ADAPTER_GENERIC


def office_from_filename(filename: str) -> Office | None:
    n = filename.lower()
    hits = [o for w, o in (("senate", Office.SENATE), ("gov", Office.GOVERNOR),
                           ("house", Office.HOUSE)) if w in n]  # fmt: skip
    return hits[0] if len(hits) == 1 else None


# --------------------------------------------------------------------------------------
# Row parsing
# --------------------------------------------------------------------------------------


def _get(row: Mapping[str, str | None], cols: Mapping[str, str], canon: str) -> str | None:
    h = cols.get(canon)
    if h is None:
        return None
    v = row.get(h)
    return v if isinstance(v, str) else None


def _race_of_row(
    row: Mapping[str, str | None], cols: Mapping[str, str], default_office: Office | None
) -> tuple[Office, str, int | None] | str:
    """Race tuple or an error string."""
    from_label = parse_race_label(_get(row, cols, "race"))
    state = norm_state(_get(row, cols, "state"))
    office = norm_office(_get(row, cols, "office"))
    dist = norm_district(_get(row, cols, "district"))
    if dist == "bad":
        return f"bad district {_get(row, cols, 'district')!r}"
    if state is None and from_label is None:
        # "AZ-06" in a state/district column, or "TX-Sen" without a race column
        from_label = parse_race_label(_get(row, cols, "state")) or parse_race_label(
            _get(row, cols, "district")
        )
    if state in (CHAMBER_HOUSE, CHAMBER_SENATE):
        return (Office.CHAMBER, state, None)
    if state is not None:
        if office is None and isinstance(dist, int):
            office = Office.HOUSE
        if office is None and from_label is not None and from_label[1] == state:
            return from_label
        if office is None:
            office = default_office
        if office is None:
            return "no office"
        if office is Office.CHAMBER:
            return "chamber row needs race/state US-HOUSE or US-SENATE"
        if office is Office.HOUSE:
            if not isinstance(dist, int):
                if from_label is not None and from_label[0] is Office.HOUSE:
                    return from_label
                return "house row without district"
            return (Office.HOUSE, state, dist)
        return (office, state, None)
    if from_label is not None:
        return from_label
    return "cannot identify race"


def parse_rows(
    rows: Sequence[Mapping[str, str | None]],
    headers: Sequence[str],
    *,
    source_file: str,
    default_model: str,
    default_as_of: datetime,
    default_office: Office | None = None,
    max_pair_sum: float = 1.05,
) -> ParseResult:
    out = ParseResult()
    cols = _resolve_columns(headers)
    long_fmt = "probability" in cols and "party" in cols
    wide_fmt = "dem" in cols or "rep" in cols
    if not long_fmt and not wide_fmt:
        out.errors.append(
            f"{source_file}: no probability columns (need party+probability, or "
            f"dem/rep probability columns); headers={list(headers)}"
        )
        return out
    pct = {
        canon: _column_is_percent(cols[canon], (r.get(cols[canon]) for r in rows))
        for canon in ("probability", "dem", "rep")
        if canon in cols
    }
    for i, row in enumerate(rows, start=2):  # line 1 is the header
        where = f"{source_file}:{i}"
        race = _race_of_row(row, cols, default_office)
        if isinstance(race, str):
            out.errors.append(f"{where}: {race}")
            continue
        as_of = parse_as_of(_get(row, cols, "as_of")) or default_as_of
        model = (_get(row, cols, "model") or "").strip() or default_model
        pairs: list[tuple[Party, float | None]] = []
        if long_fmt:
            party = norm_party(_get(row, cols, "party"))
            if party is None:
                continue  # third parties / independents: not modeled (silently skipped)
            pairs.append(
                (party, parse_probability(_get(row, cols, "probability"), pct["probability"]))
            )
        else:
            if "dem" in cols:
                pairs.append((Party.DEM, parse_probability(_get(row, cols, "dem"), pct["dem"])))
            if "rep" in cols:
                pairs.append((Party.REP, parse_probability(_get(row, cols, "rep"), pct["rep"])))
        got = False
        for party, p in pairs:
            if p is None:
                continue
            got = True
            out.points.append(
                ModelPoint(model, race[0], race[1], race[2], party, p, as_of, source_file)
            )
        if not got:
            out.errors.append(f"{where}: no valid probability")
    # Pair sanity: same model + race + as_of, D + R must not exceed max_pair_sum.
    by_race: dict[tuple[str, Office, str, int | None, datetime], dict[Party, float]] = {}
    for pt in out.points:
        by_race.setdefault((pt.model, pt.office, pt.state, pt.district, pt.as_of), {})[pt.party] = (
            pt.p
        )
    bad = {k for k, v in by_race.items() if len(v) == 2 and sum(v.values()) > max_pair_sum}
    if bad:
        for k in sorted(bad, key=str):
            out.errors.append(
                f"{source_file}: dropped {k[1].value} {k[2]} {k[3]} ({k[0]}): "
                f"D + R = {sum(by_race[k].values()):.3f} > {max_pair_sum}"
            )
        out.points = [
            pt
            for pt in out.points
            if (pt.model, pt.office, pt.state, pt.district, pt.as_of) not in bad
        ]
    return out


def parse_file(path: Path, max_pair_sum: float = 1.05) -> ParseResult:
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            headers = list(reader.fieldnames or [])
            rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        return ParseResult(errors=[f"{path.name}: unreadable ({exc.__class__.__name__}: {exc})"])
    adapter = detect_adapter(path.name)
    default_model = path.stem if adapter == ADAPTER_GENERIC else adapter
    as_of = date_from_filename(path.name)
    if as_of is None:
        as_of = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    return parse_rows(
        rows,
        headers,
        source_file=path.name,
        default_model=default_model,
        default_as_of=as_of,
        default_office=office_from_filename(path.name),
        max_pair_sum=max_pair_sum,
    )


# --------------------------------------------------------------------------------------
# Store (directory watcher)
# --------------------------------------------------------------------------------------


class ModelStore:
    """Latest point per (race, party, model) from every CSV in ``directory``.

    ``maybe_reload()`` re-parses everything when any file's (name, mtime, size) changes;
    the engine polls it. A missing directory simply means "no models".
    """

    def __init__(self, directory: Path | str | None, *, max_pair_sum: float = 1.05) -> None:
        self.directory = None if directory is None else Path(directory)
        self.max_pair_sum = max_pair_sum
        self._sig: tuple[tuple[str, int, int], ...] | None = None
        self._index: dict[ModelKey, dict[str, ModelPoint]] = {}
        self.errors: list[str] = []
        self.loaded_at: datetime | None = None

    @classmethod
    def from_points(cls, points: Iterable[ModelPoint]) -> ModelStore:
        """In-memory store (tests, backfills)."""
        st = cls(None)
        st._set_points(points)
        return st

    def _signature(self) -> tuple[tuple[str, int, int], ...]:
        if self.directory is None or not self.directory.is_dir():
            return ()
        sig: list[tuple[str, int, int]] = []
        for p in sorted(self.directory.glob("*.csv")):
            try:
                s = p.stat()
            except OSError:
                continue
            sig.append((p.name, s.st_mtime_ns, s.st_size))
        return tuple(sig)

    def maybe_reload(self, *, force: bool = False) -> bool:
        """Re-read files if anything changed. Returns True if the contents were reloaded."""
        if self.directory is None:
            return False
        sig = self._signature()
        if not force and sig == self._sig:
            return False
        self._sig = sig
        points: list[ModelPoint] = []
        errors: list[str] = []
        assert self.directory is not None
        for name, _, _ in sig:
            res = parse_file(self.directory / name, self.max_pair_sum)
            points.extend(res.points)
            errors.extend(res.errors)
        self._set_points(points)
        self.errors = errors
        self.loaded_at = datetime.now(UTC)
        log.info(
            "fairvalue.models_loaded",
            directory=str(self.directory),
            files=len(sig),
            points=len(points),
            keys=len(self._index),
            models=sorted(self.models()),
            errors=len(errors),
        )
        for e in errors[:50]:
            log.warning("fairvalue.models_row_dropped", detail=e)
        return True

    def _set_points(self, points: Iterable[ModelPoint]) -> None:
        idx: dict[ModelKey, dict[str, ModelPoint]] = {}
        for pt in points:
            slot = idx.setdefault(pt.key, {})
            held = slot.get(pt.model)
            if held is None or pt.as_of >= held.as_of:
                slot[pt.model] = pt
        self._index = idx

    def models(self) -> set[str]:
        return {m for slot in self._index.values() for m in slot}

    def __len__(self) -> int:
        return sum(len(s) for s in self._index.values())

    def points(
        self, office: Office, state: str, district: int | None, party: Party
    ) -> list[ModelPoint]:
        d = district if office is Office.HOUSE else None
        return list(self._index.get((office, state, d, party), {}).values())
