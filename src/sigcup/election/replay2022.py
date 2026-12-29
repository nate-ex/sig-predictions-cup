"""2022 midterm replay scaffold: DDHQ Votes Pro exports -> replay timeseries.

Status: READY FOR DATA. Nothing in the repo has 2022 vote-drop history yet; Nate is
buying DDHQ Votes Pro ($24.99, 10 CSV races/day). Once the CSVs are saved, the 2022
night runs through exactly the same machinery as 2020/2024 (``replay.run_replay`` and
``paper_replay``), because this module converts them into the NYT timeseries schema.

Expected input (VERIFY the column names on the first real export)
------------------------------------------------------------------
Directory: ``data/research/election_night/ddhq_2022/`` (gitignored research data),
one or more ``*.csv`` files, any number of races per file. Long format, one row per
candidate per vote drop (the shape ``ddhq.parse_votes_pro_csv`` already parses)::

    timestamp,state,office,district,candidate,party,votes,estimated_votes
    2022-11-09T01:12:00Z,PA,Senate,,John Fetterman,Democratic,412345,5400000
    2022-11-09T01:12:00Z,PA,Senate,,Mehmet Oz,Republican,398765,5400000
    2022-11-09T01:12:00Z,PA,Senate,,Erik Gerhardt,Libertarian,9876,5400000

- ``timestamp``: ISO-8601 with a zone (``Z`` or offset). Naive times are REJECTED here
  (a silent ET/UTC mix-up would shift every drop by 4-5 hours).
- ``office``: Senate / House / Governor (any spelling ``ddhq._OFFICE_MAP`` knows).
- ``district``: House only; blank, ``AL``, ``0`` or ``1`` = at-large.
- ``votes``: CUMULATIVE candidate total at that drop (default). If the export turns
  out to list per-drop increments, pass ``cumulative=False`` and they are summed.
- ``estimated_votes``: optional DDHQ expected final turnout at that drop; kept in the
  output column ``expected_votes`` for a future "real expected-vote" replay mode.
- Column names differ? Pass a ``VotesProColumns`` mapping (``ddhq.py``).

Output: ``data/research/election_night/ddhq_2022_timeseries.csv`` with the NYT schema
``year,state,office,district,special,ts,votes,d,r`` (+ ``expected_votes``), read by
``priors.load_nyt_timeseries`` / ``replay.load_replay_races(2022, path=...)``.

Commands (after the data lands)::

    python -m sigcup.election replay import-ddhq data/research/election_night/ddhq_2022
    python -m sigcup.election replay score --year 2022 \\
        --timeseries data/research/election_night/ddhq_2022_timeseries.csv

Late-count priors for the 2022 replay come from the 2020+2024 NYT pull (out of sample
by construction). Pre-election priors: 538 deluxe 2022-11-08 (House, Senate, Governor;
already in ``data/research/raw/538``).
"""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from sigcup.core.models import Office
from sigcup.election.ddhq import VotesProColumns, parse_votes_pro_csv
from sigcup.election.priors import REPO_ROOT
from sigcup.election.results import RaceResult

DDHQ_2022_DIR = REPO_ROOT / "data/research/election_night/ddhq_2022"
DDHQ_2022_TIMESERIES = REPO_ROOT / "data/research/election_night/ddhq_2022_timeseries.csv"
TIMESERIES_FIELDS = ("year", "state", "office", "district", "special", "ts", "votes", "d", "r",
                     "expected_votes")
_OFFICE_OUT = {Office.SENATE: "Senate", Office.HOUSE: "House", Office.GOVERNOR: "Governor"}


class VotesProFormatError(ValueError):
    """The export does not look like the expected Votes Pro long format."""


@dataclass
class ImportReport:
    files: int = 0
    rows_in: int = 0
    races: int = 0
    snapshots: int = 0
    dropped_naive_ts: int = 0
    dropped_non_monotonic: int = 0
    races_without_dr: list[str] = field(default_factory=list)


def check_header(header: Sequence[str], cols: VotesProColumns | None = None) -> list[str]:
    """Required columns missing from ``header`` (empty list = OK)."""
    c = cols or VotesProColumns()
    need = [c.timestamp, c.state, c.office, c.candidate, c.party, c.votes]
    have = {h.strip() for h in header}
    return [n for n in need if n not in have]


def _has_zone(raw: str) -> bool:
    try:
        return datetime.fromisoformat(raw.strip()).tzinfo is not None
    except ValueError:
        return False


def parse_export(
    text: str,
    cols: VotesProColumns | None = None,
    *,
    cumulative: bool = True,
    report: ImportReport | None = None,
) -> list[RaceResult]:
    """One Votes Pro CSV -> time-ordered ``RaceResult`` snapshots (cumulative)."""
    c = cols or VotesProColumns()
    rep = report or ImportReport()
    reader = csv.DictReader(io.StringIO(text))
    missing = check_header(reader.fieldnames or [], c)
    if missing:
        raise VotesProFormatError(
            f"missing columns {missing}; got {reader.fieldnames}. Map them with "
            "VotesProColumns(...) after checking a real export."
        )
    kept: list[dict[str, str]] = []
    for row in reader:
        rep.rows_in += 1
        ts = (row.get(c.timestamp) or "").strip()
        if not ts or not _has_zone(ts):
            rep.dropped_naive_ts += 1
            continue
        d = (row.get(c.district) or "").strip().upper()
        if d in ("AL", "0", "AT-LARGE", "AT LARGE"):
            row[c.district] = "1"
        kept.append(row)
    if not cumulative:
        kept = _cumulate(kept, c)
    buf = io.StringIO()
    if kept:
        w = csv.DictWriter(buf, fieldnames=list(kept[0].keys()))
        w.writeheader()
        w.writerows(kept)
    return parse_votes_pro_csv(buf.getvalue(), c) if kept else []


def _cumulate(rows: list[dict[str, str]], c: VotesProColumns) -> list[dict[str, str]]:
    """Per-drop increments -> cumulative totals per (race, candidate)."""
    def key(r: dict[str, str]) -> tuple[str, ...]:
        return (r.get(c.state, ""), r.get(c.office, ""), r.get(c.district, ""),
                r.get(c.candidate, ""))

    rows = sorted(rows, key=lambda r: (r.get(c.timestamp, ""),))
    run: dict[tuple[str, ...], float] = defaultdict(float)
    out = []
    for r in rows:
        run[key(r)] += float(r.get(c.votes) or 0)
        out.append({**r, c.votes: str(int(run[key(r)]))})
    return out


def to_timeseries_rows(results: Iterable[RaceResult], year: int,
                       report: ImportReport | None = None) -> list[dict[str, str]]:
    """RaceResults -> NYT-schema rows. Drops snapshots whose total falls (a corrected
    or re-ordered drop) so the series is monotonic, as the replay expects."""
    rep = report or ImportReport()
    by_race: dict[tuple[Office, str, int | None], list[RaceResult]] = defaultdict(list)
    for r in results:
        if r.race.office in _OFFICE_OUT:
            by_race[(r.race.office, r.race.state, r.race.district)].append(r)
    out: list[dict[str, str]] = []
    for (office, st, dist), snaps in sorted(by_race.items(),
                                            key=lambda kv: (kv[0][1], kv[0][0].value,
                                                            kv[0][2] or 0)):
        snaps.sort(key=lambda r: (r.timestamp, r.total_votes))
        label = snaps[0].race.label
        if not any(s.d_votes > 0 for s in snaps) or not any(s.r_votes > 0 for s in snaps):
            rep.races_without_dr.append(label)
        rep.races += 1
        last = -1
        for s in snaps:
            if s.total_votes < last:
                rep.dropped_non_monotonic += 1
                continue
            last = s.total_votes
            rep.snapshots += 1
            out.append({
                "year": str(year),
                "state": st,
                "office": _OFFICE_OUT[office],
                "district": str(dist or 0),
                "special": "False",
                "ts": s.timestamp.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "votes": str(s.total_votes),
                "d": str(float(s.d_votes)),
                "r": str(float(s.r_votes)),
                "expected_votes": str(s.expected_total_votes or ""),
            })
    return out


def write_timeseries(rows: Sequence[dict[str, str]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(TIMESERIES_FIELDS))
        w.writeheader()
        w.writerows(rows)
    return path


def import_votes_pro_dir(
    src: Path = DDHQ_2022_DIR,
    out: Path = DDHQ_2022_TIMESERIES,
    *,
    year: int = 2022,
    cols: VotesProColumns | None = None,
    cumulative: bool = True,
) -> ImportReport:
    """Convert every ``*.csv`` under ``src`` and write the replay timeseries."""
    rep = ImportReport()
    results: list[RaceResult] = []
    files = sorted(src.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no Votes Pro CSVs in {src}")
    for f in files:
        rep.files += 1
        results.extend(parse_export(f.read_text(encoding="utf-8-sig"), cols,
                                    cumulative=cumulative, report=rep))
    write_timeseries(to_timeseries_rows(results, year, rep), out)
    return rep
