"""Early-results national swing estimator.

Idea: the first counties to finish (IN and KY close at 6 PM ET, then FL, GA, VA, NC at
7-7:30) tell us whether the whole country is running bluer or redder than expected,
hours before the slow states count. We measure the *surprise* in each finished unit
(observed margin minus what we expected there before results) and pool it into one
national factor, which then moves the pre-election priors of every race that has not
counted much yet.

Units
-----
A unit is a county (2026 plan: baseline = 2024 presidential county margins from
``data/research/polls/538_2024_archive/county_pres_2024_tonmcg.csv``, shifted to this
race's expected statewide margin) or a whole statewide race (what the 2020/2024 replays
use, since our historical timeseries are race-level only).

Pooling (two levels, because counties in one state share a state-specific error):
1. within a state: weighted mean of county surprises; county idiosyncratic SD
   ``tau_unit`` (default 6 pts) plus each county's own measurement SD;
2. across states: inverse-variance mean with a state-level idiosyncratic SD
   ``tau_state`` (default 3 pts: education + region + state effects in the research
   report §2).
Then :func:`apply_to_prior` treats the estimate as a noisy reading of the national
component (prior SD 2.75 pts at election eve, research report §2) and updates a race
prior's mean and SD.

Rules: only use official/public counts (DDHQ, state sites, AP). Never use exit polls
or leaks before poll close (MNPI).
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from sigcup.election.results import RaceResult

EARLY_STATES: tuple[str, ...] = ("IN", "KY", "FL", "GA", "VA", "NC")
NATIONAL_SD_EVE = 2.75  # research report §2, FV v2 parameters
TONMCG_2024 = (
    Path(__file__).resolve().parents[3]
    / "data/research/polls/538_2024_archive/county_pres_2024_tonmcg.csv"
)


@dataclass(frozen=True, slots=True)
class SwingObservation:
    unit: str  # county FIPS or race label
    state: str
    expected_margin_d: float
    observed_margin_d: float  # projected FINAL margin of the unit (late-count adjusted)
    obs_sd: float  # measurement SD of observed_margin_d (late count, expected-vote error)
    weight: float = 1.0  # relative size, e.g. expected votes

    @property
    def surprise(self) -> float:
        return self.observed_margin_d - self.expected_margin_d


class SwingEstimate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    swing_d: float  # raw pooled surprise, points D (not shrunk)
    se: float
    n_units: int
    n_states: int
    by_state: dict[str, float] = Field(default_factory=dict)
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    method: str = "two-level inverse-variance"


def estimate_swing(
    obs: Sequence[SwingObservation],
    *,
    tau_unit: float = 6.0,
    tau_state: float = 3.0,
    min_states: int = 1,
) -> SwingEstimate | None:
    """Pool unit surprises into one national swing estimate (None if too little data).

    For state-level units pass ``tau_unit=0``: the state term then carries all the
    idiosyncratic variance.
    """
    by_state: dict[str, list[SwingObservation]] = defaultdict(list)
    for o in obs:
        if math.isfinite(o.surprise) and o.obs_sd >= 0 and o.weight > 0:
            by_state[o.state].append(o)
    if len(by_state) < min_states or not by_state:
        return None
    s_est: dict[str, tuple[float, float]] = {}
    for st, units in by_state.items():
        ws = [u.weight / (u.obs_sd**2 + tau_unit**2 + 1e-9) for u in units]
        tw = sum(ws)
        mean = sum(w * u.surprise for w, u in zip(ws, units, strict=True)) / tw
        var = sum(w * w * (u.obs_sd**2 + tau_unit**2) for w, u in zip(ws, units, strict=True)) / (
            tw * tw
        )
        s_est[st] = (mean, var)
    big_w = {st: 1.0 / (v + tau_state**2) for st, (_, v) in s_est.items()}
    tot = sum(big_w.values())
    swing = sum(big_w[st] * m for st, (m, _) in s_est.items()) / tot
    return SwingEstimate(
        swing_d=swing,
        se=math.sqrt(1.0 / tot),
        n_units=sum(len(v) for v in by_state.values()),
        n_states=len(by_state),
        by_state={st: round(m, 2) for st, (m, _) in s_est.items()},
    )


def posterior_national(
    est: SwingEstimate | None, *, prior_sd: float = NATIONAL_SD_EVE
) -> tuple[float, float]:
    """(mean, sd) of the national component after seeing the estimate."""
    if est is None:
        return 0.0, prior_sd
    pv, ov = prior_sd**2, est.se**2
    return est.swing_d * pv / (pv + ov), math.sqrt(pv * ov / (pv + ov))


def apply_to_prior(
    mu: float,
    sd: float,
    est: SwingEstimate | None,
    *,
    loading: float = 1.0,
    national_sd: float = NATIONAL_SD_EVE,
) -> tuple[float, float]:
    """Shift a race prior (D margin mean/SD) by the national factor.

    The prior's variance contains ``loading**2 * national_sd**2`` of national error;
    that part is replaced by the posterior variance of the national component.
    """
    if est is None or loading == 0:
        return mu, sd
    m, v_sd = posterior_national(est, prior_sd=national_sd)
    var = sd**2 - (loading * national_sd) ** 2 + (loading * v_sd) ** 2
    return mu + loading * m, math.sqrt(max(var, (0.5 * sd) ** 2))


# --------------------------------------------------------------------------------------
# County baselines (the 2026 plan)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CountyBaseline:
    fips: str
    state: str  # USPS
    name: str
    baseline_margin_d: float  # e.g. 2024 presidential, two-party, points
    baseline_votes: int


def load_tonmcg_baseline(path: Path = TONMCG_2024) -> dict[str, CountyBaseline]:
    """2024 presidential county results (tonmcg via 538 archive) -> baselines by FIPS."""
    from sigcup.data.universe import STATE_CODES

    out: dict[str, CountyBaseline] = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            d, rep = float(r["votes_dem"]), float(r["votes_gop"])
            if d + rep <= 0:
                continue
            st = STATE_CODES.get(r["state_name"], r["state_name"])
            fips = r["county_fips"].zfill(5)
            out[fips] = CountyBaseline(
                fips=fips,
                state=st,
                name=r["county_name"],
                baseline_margin_d=100.0 * (d - rep) / (d + rep),
                baseline_votes=int(float(r["total_votes"])),
            )
    return out


def state_baseline_margin(baselines: Iterable[CountyBaseline], state: str) -> float | None:
    rows = [b for b in baselines if b.state == state]
    tot = sum(b.baseline_votes for b in rows)
    if not tot:
        return None
    return sum(b.baseline_margin_d * b.baseline_votes for b in rows) / tot


def observations_from_counties(
    result: RaceResult,
    baselines: Mapping[str, CountyBaseline],
    *,
    race_expected_margin_d: float,
    min_counted: float = 0.95,
    late_lean_sd: float = 10.0,
) -> list[SwingObservation]:
    """Finished counties of one race -> surprises vs a uniform-swing expectation.

    Expected county margin = county baseline + (race's expected statewide margin -
    the state's baseline margin). Counties count as finished when their expected-vote
    share (or, failing that, precinct %) is at least ``min_counted``; the remaining
    sliver adds ``(1 - c) * late_lean_sd`` of measurement noise.
    """
    st = result.race.state
    base_state = state_baseline_margin(baselines.values(), st)
    if base_state is None:
        return []
    shift = race_expected_margin_d - base_state
    out: list[SwingObservation] = []
    for c in result.counties:
        b = baselines.get((c.fips or "").zfill(5)) if c.fips else None
        if b is None or c.margin_d is None:
            continue
        pct = c.expected_vote_pct if c.expected_vote_pct is not None else c.reporting_pct
        if pct is None or pct / 100.0 < min_counted:
            continue
        frac = pct / 100.0
        out.append(
            SwingObservation(
                unit=b.fips,
                state=st,
                expected_margin_d=b.baseline_margin_d + shift,
                observed_margin_d=c.margin_d,
                obs_sd=(1.0 - frac) * late_lean_sd + 0.5,
                weight=max(b.baseline_votes, 1)
                ** 0.5,  # sqrt: big counties count more, not linearly
            )
        )
    return out
