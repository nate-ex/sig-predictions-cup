"""Late-count priors: how the not-yet-counted vote differs from the counted vote.

Definition (the one number the model needs)
-------------------------------------------
``lean_d`` (points) = expected D-minus-R margin of the REMAINING ballots minus the
D-minus-R margin of the ballots counted so far, given the share already counted.
If a fraction ``c`` of the final vote is counted at margin ``m``, the projected final
margin is ``m + (1 - c) * lean_d``. Positive = late vote is bluer ("blue shift").

It depends on the state (counting order, mail rules) and on how far along the count
is (early in the night the remaining vote is mostly Election-Day in some states and
mostly mail in others), so the table is keyed by (state, counted-share bucket).
``state == "*"`` rows are the national fallback.

Data
----
Built by :func:`build_priors` from ``data/research/election_night/nyt_timeseries.csv``
(2020 + 2024 race-level vote-count timeseries; a one-off pull used for research and
back-testing; never scrape NYT live). For each race and bucket we take the snapshot
closest to the bucket midpoint and compute ``(final - m) / (1 - c)``. Races in one
state-year share a counting process, so we take a per-state-year median first, then
average years, then shrink toward the national bucket median (weight = number of
state-years vs ``shrink_k``). Spread = max(within-state RMS deviation (tail-aware, not robust),
between-year gap, floor); national rows add the between-state spread in
quadrature. Rebuild from DDHQ Votes Pro vote-drop history once purchased.

``year_weights`` down-weights unusual cycles: the production table uses 2024 x2 and
2020 x1, because 2020's COVID-era mail voting produced counting orders (e.g. CA and
AZ red-late, PA/MI/WI huge blue-late) that the 2024 replay shows do not carry over.

``exclude_years`` lets the replay build out-of-sample priors (e.g. score 2024 with
priors from 2020 only), so replay scores are not flattered by look-ahead.
"""

from __future__ import annotations

import csv
import math
import statistics
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PRIORS_PATH = REPO_ROOT / "data/election/late_count_priors.csv"
NYT_TIMESERIES = REPO_ROOT / "data/research/election_night/nyt_timeseries.csv"
BUCKETS: tuple[tuple[float, float], ...] = (
    # Fine buckets at the start: the first few % of the vote are wildly
    # unrepresentative, and the bucket SD must be measured where it applies.
    (0.0, 0.05),
    (0.05, 0.12),
    (0.12, 0.25),
    (0.25, 0.5),
    (0.5, 0.7),
    (0.7, 0.85),
    (0.85, 0.95),
    (0.95, 1.0001),
)
PRIOR_COLUMNS = [
    "state", "count_lo", "count_hi", "lean_d", "lean_sd", "n_races", "n_state_years",
    "years", "manual_adj_d", "source", "note",
]  # fmt: skip
LEAN_CLIP = 40.0
SD_FLOOR = 2.0


@dataclass(frozen=True, slots=True)
class LateCountPrior:
    state: str
    count_lo: float
    count_hi: float
    lean_d: float
    lean_sd: float
    n_races: int = 0
    n_state_years: int = 0
    years: str = ""
    manual_adj_d: float = 0.0
    source: str = ""
    note: str = ""

    @property
    def effective_lean(self) -> float:
        return self.lean_d + self.manual_adj_d


class LateCountPriors:
    """Lookup table: (state, counted share) -> LateCountPrior (state row, else '*')."""

    def __init__(self, rows: Iterable[LateCountPrior]) -> None:
        self._by_state: dict[str, list[LateCountPrior]] = defaultdict(list)
        for r in rows:
            self._by_state[r.state.upper()].append(r)
        for v in self._by_state.values():
            v.sort(key=lambda r: r.count_lo)
        if "*" not in self._by_state:
            raise ValueError("late-count priors need national '*' fallback rows")

    def states(self) -> list[str]:
        return sorted(s for s in self._by_state if s != "*")

    def lookup(self, state: str, counted: float) -> LateCountPrior:
        c = min(max(counted, 0.0), 1.0)
        for key in (state.upper(), "*"):
            rows = self._by_state.get(key)
            if not rows:
                continue
            i = bisect_right([r.count_lo for r in rows], c) - 1
            if i >= 0 and rows[i].count_lo <= c < rows[i].count_hi + 1e-9:
                return rows[i]
        rows = self._by_state["*"]
        return rows[-1] if c >= rows[-1].count_lo else rows[0]

    @classmethod
    def load(cls, path: Path = DEFAULT_PRIORS_PATH) -> LateCountPriors:
        with path.open(newline="") as fh:
            rows = [
                LateCountPrior(
                    state=r["state"],
                    count_lo=float(r["count_lo"]),
                    count_hi=float(r["count_hi"]),
                    lean_d=float(r["lean_d"]),
                    lean_sd=float(r["lean_sd"]),
                    n_races=int(r.get("n_races") or 0),
                    n_state_years=int(r.get("n_state_years") or 0),
                    years=r.get("years", ""),
                    manual_adj_d=float(r.get("manual_adj_d") or 0.0),
                    source=r.get("source", ""),
                    note=r.get("note", ""),
                )
                for r in csv.DictReader(fh)
            ]
        return cls(rows)

    def rows(self) -> list[LateCountPrior]:
        return [r for v in self._by_state.values() for r in v]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=PRIOR_COLUMNS)
            w.writeheader()
            for r in sorted(self.rows(), key=lambda r: (r.state != "*", r.state, r.count_lo)):
                w.writerow(
                    {
                        "state": r.state,
                        "count_lo": r.count_lo,
                        "count_hi": r.count_hi,
                        "lean_d": round(r.lean_d, 2),
                        "lean_sd": round(r.lean_sd, 2),
                        "n_races": r.n_races,
                        "n_state_years": r.n_state_years,
                        "years": r.years,
                        "manual_adj_d": r.manual_adj_d,
                        "source": r.source,
                        "note": r.note,
                    }
                )


# --------------------------------------------------------------------------------------
# Builder (offline; stdlib only)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Snapshot:
    ts: str  # ISO UTC
    votes: int
    d: float
    r: float


RaceId = tuple[int, str, str, int, bool]  # year, state, office, district, special


def load_nyt_timeseries(
    path: Path = NYT_TIMESERIES,
    *,
    years: Sequence[int] | None = None,
    include_president: bool = True,
) -> dict[RaceId, list[Snapshot]]:
    """Race -> time-sorted snapshots with votes > 0. NYT's 2024 presidential series
    stops at ~10:38 UTC Nov 6 (no late count), so it is always excluded."""
    out: dict[RaceId, list[Snapshot]] = defaultdict(list)
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            y = int(row["year"])
            if years is not None and y not in years:
                continue
            if row["office"] == "President" and (y == 2024 or not include_president):
                continue
            v = int(float(row["votes"] or 0))
            if v <= 0:
                continue
            rid: RaceId = (
                y,
                row["state"],
                row["office"],
                int(float(row["district"] or 0)),
                row["special"].strip().lower() == "true",
            )
            out[rid].append(Snapshot(row["ts"], v, float(row["d"] or 0), float(row["r"] or 0)))
    for k in out:
        # Same-timestamp duplicates: keep the larger count. ISO strings sort correctly
        # once normalized to the same 'Z' form.
        snaps = sorted(out[k], key=lambda s: (_norm_ts(s.ts), s.votes))
        dedup: dict[str, Snapshot] = {}
        for s in snaps:
            dedup[_norm_ts(s.ts)] = s
        out[k] = list(dedup.values())
    return dict(out)


def _norm_ts(ts: str) -> str:
    t = ts.replace("Z", "")
    if "." not in t:
        t += ".000"
    return t[:23]


def _margin(d: float, r: float) -> float | None:
    return 100.0 * (d - r) / (d + r) if d + r > 0 else None


def _rms_dev(xs: Sequence[float]) -> float:
    """RMS deviation from the median. Deliberately NOT robust: the tails (one odd
    vote drop) are exactly the risk we are pricing."""
    if len(xs) < 2:
        return float("nan")
    med = statistics.median(xs)
    return math.sqrt(statistics.fmean((x - med) ** 2 for x in xs))


def _robust_sd(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    med = statistics.median(xs)
    mad = statistics.median(abs(x - med) for x in xs)
    return 1.4826 * mad


def race_leans(snaps: Sequence[Snapshot]) -> dict[int, float]:
    """Bucket index -> lean_d for one race (snapshot nearest each bucket midpoint)."""
    fin = snaps[-1]
    m_f = _margin(fin.d, fin.r)
    if m_f is None or fin.d <= 0 or fin.r <= 0 or fin.votes <= 0:
        return {}
    out: dict[int, float] = {}
    for bi, (lo, hi) in enumerate(BUCKETS):
        mid = (lo + min(hi, 1.0)) / 2
        best: tuple[float, Snapshot] | None = None
        for s in snaps[:-1]:
            c = s.votes / fin.votes
            if lo <= c < hi and c < 0.999:
                dist = abs(c - mid)
                if best is None or dist < best[0]:
                    best = (dist, s)
        if best is None:
            continue
        s = best[1]
        m = _margin(s.d, s.r)
        if m is None:
            continue
        c = s.votes / fin.votes
        lean = (m_f - m) / max(1.0 - c, 0.02)
        out[bi] = max(-LEAN_CLIP, min(LEAN_CLIP, lean))
    return out


def build_priors(
    series: dict[RaceId, list[Snapshot]],
    *,
    exclude_years: Iterable[int] = (),
    year_weights: Mapping[int, float] | None = None,
    shrink_k: float = 1.0,
    source: str = "nyt_timeseries (research one-off pull); research report §5",
) -> LateCountPriors:
    excl = set(exclude_years)
    # (state, year, bucket) -> leans of races
    cell: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    for (year, state, _office, _d, _sp), snaps in series.items():
        if year in excl or len(snaps) < 2:
            continue
        for bi, lean in race_leans(snaps).items():
            cell[(state, year, bi)].append(lean)

    rows: list[LateCountPrior] = []
    nat: dict[int, tuple[float, float]] = {}
    for bi, (lo, hi) in enumerate(BUCKETS):
        sy_meds = [statistics.median(v) for (s, y, b), v in cell.items() if b == bi]
        all_l = [x for (s, y, b), v in cell.items() if b == bi for x in v]
        if not sy_meds:
            nat[bi] = (0.0, 10.0)
        else:
            between = _robust_sd(sy_meds) if len(sy_meds) > 1 else 10.0
            cells = [v for (s, y, b), v in cell.items() if b == bi and len(v) >= 2]
            pooled_within = (
                math.sqrt(statistics.fmean(_rms_dev(v) ** 2 for v in cells)) if cells else 10.0
            )
            sd = max(math.hypot(between, pooled_within), SD_FLOOR)
            nat[bi] = (statistics.median(sy_meds), sd)
        yrs = sorted({y for (s, y, b) in cell if b == bi})
        rows.append(
            LateCountPrior(
                state="*",
                count_lo=lo,
                count_hi=min(hi, 1.0),
                lean_d=nat[bi][0],
                lean_sd=nat[bi][1],
                n_races=len(all_l),
                n_state_years=len(sy_meds),
                years="+".join(map(str, yrs)),
                source=source,
                note="national fallback: median of state-year medians; SD across state-years",
            )
        )

    states = sorted({s for (s, _, _) in cell})
    for st in states:
        for bi, (lo, hi) in enumerate(BUCKETS):
            per_year = {y: v for (s, y, b), v in cell.items() if s == st and b == bi}
            if not per_year:
                continue
            year_meds = {y: statistics.median(v) for y, v in per_year.items()}
            yw = {y: (year_weights or {}).get(y, 1.0) for y in year_meds}
            est = sum(yw[y] * m for y, m in year_meds.items()) / sum(yw.values())
            n_sy = len(year_meds)
            nat_l, nat_sd = nat[bi]
            lean = (n_sy * est + shrink_k * nat_l) / (n_sy + shrink_k)
            within = [_rms_dev(v) ** 2 for v in per_year.values() if len(v) >= 3]
            within_sd = math.sqrt(statistics.fmean(within)) if within else nat_sd
            between = (
                abs(max(year_meds.values()) - min(year_meds.values())) / math.sqrt(2)
                if n_sy > 1
                else nat_sd
            )
            sd = max(within_sd, between, SD_FLOOR)
            rows.append(
                LateCountPrior(
                    state=st,
                    count_lo=lo,
                    count_hi=min(hi, 1.0),
                    lean_d=lean,
                    lean_sd=sd,
                    n_races=sum(len(v) for v in per_year.values()),
                    n_state_years=n_sy,
                    years="+".join(map(str, sorted(year_meds))),
                    source=source,
                    note=" ".join(f"{y}:{m:+.1f}" for y, m in sorted(year_meds.items())),
                )
            )
    return LateCountPriors(rows)
