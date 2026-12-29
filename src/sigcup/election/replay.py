"""Election-night replays: stream a historical night through the live model and score it.

Data: ``data/research/election_night/nyt_timeseries.csv`` (race-level vote counts,
2020 and 2024; a one-off research pull, used ONLY for back-testing; never scrape NYT
live). There is no 2022 timeseries in the repo, so the "2022" rehearsal is replaced by
2020 until we buy DDHQ Votes Pro vote-drop history (see the design doc).

Honesty rules for scoring
-------------------------
- Late-count priors are built WITHOUT the replayed year (2024 is scored with priors
  from 2020 only and vice versa).
- The live "expected total vote" is simulated as the final total times a per-race
  persistent error exp(N(0, ev_noise)) (default 5%), because we have no archived
  expected-vote estimates. Real early-night estimates are worse; treat the replay's
  late-night sharpness as optimistic.
- Pre-election priors: 2020 = 538 deluxe final forecast (House, Senate) and poll
  averages (Governor); 2024 = poll averages (Senate, Governor); House 2024 has no
  prior (flat). Truth = eventual winner (GA 2020 Senate regular -> D after runoff).
"""

from __future__ import annotations

import csv
import math
import random
import statistics
import time
import zlib
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from sigcup.core.models import Office, RaceKey
from sigcup.election import national
from sigcup.election.model import ModelConfig, PreElectionPrior, RaceModel, RaceProjection
from sigcup.election.priors import (
    NYT_TIMESERIES,
    REPO_ROOT,
    LateCountPriors,
    RaceId,
    Snapshot,
    build_priors,
    load_nyt_timeseries,
)
from sigcup.election.results import RaceResult, SnapshotGuard, race_key

ET = ZoneInfo("America/New_York")
RESEARCH = REPO_ROOT / "data/research"
ELECTION_DAY = {
    2020: datetime(2020, 11, 3, tzinfo=ET),
    2022: datetime(2022, 11, 8, tzinfo=ET),  # needs DDHQ Votes Pro data (replay2022.py)
    2024: datetime(2024, 11, 5, tzinfo=ET),
}
TRUTH_OVERRIDES: dict[tuple[int, str, str, int], str] = {
    (2020, "GA", "Senate", 0): "D",  # Perdue led round 1 (49.7%), Ossoff won the Jan runoff
}
_OFFICES = {"Senate": Office.SENATE, "House": Office.HOUSE, "Governor": Office.GOVERNOR}


# --------------------------------------------------------------------------------------
# Clocks
# --------------------------------------------------------------------------------------


class TimeWarpClock:
    """Simulated time running ``speed`` x faster than wall time from ``sim_start``."""

    def __init__(
        self,
        sim_start: datetime,
        speed: float = 60.0,
        *,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if speed <= 0:
            raise ValueError("speed must be > 0")
        self.sim_start = sim_start
        self.speed = speed
        self._mono = monotonic
        self._t0 = monotonic()

    def now(self) -> datetime:
        return self.sim_start + timedelta(seconds=(self._mono() - self._t0) * self.speed)


class SteppedClock:
    """Manually advanced simulated time (offline scoring and tests)."""

    def __init__(self, start: datetime) -> None:
        self._now = start

    def now(self) -> datetime:
        return self._now

    def set(self, when: datetime) -> None:
        self._now = when


# --------------------------------------------------------------------------------------
# Replay data
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReplayRace:
    rid: RaceId
    race: RaceKey
    snaps: tuple[Snapshot, ...]
    times: tuple[datetime, ...]
    final_votes: int
    final_margin_d: float
    expected_total: int  # simulated live estimate of final_votes
    winner: str
    accepted: tuple[int, ...] = ()  # SnapshotGuard: index the model uses after snapshot i
    suspect: tuple[bool, ...] = ()

    def use(self, i: int | None) -> int | None:
        """Guarded index for raw snapshot index i."""
        if i is None or not self.accepted:
            return i
        return self.accepted[i]

    def at(self, t: datetime) -> int | None:
        """Index of the latest snapshot at or before t (None if none yet)."""
        lo, hi = 0, len(self.times)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.times[mid] <= t:
                lo = mid + 1
            else:
                hi = mid
        return lo - 1 if lo > 0 else None

    def result(self, i: int, source: str) -> RaceResult:
        s = self.snaps[i]
        d, r = round(s.d), round(s.r)
        other = max(0, s.votes - d - r)
        return RaceResult(
            race=self.race,
            timestamp=self.times[i],
            received_at=self.times[i],
            source=source,
            total_votes=s.votes,
            votes_by_party={"D": d, "R": r, "O": other},
            expected_total_votes=self.expected_total,
            expected_vote_pct=min(100.0, 100.0 * s.votes / self.expected_total),
        )


def _ts(raw: str) -> datetime:
    return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(UTC)


def _ev_factor(rid: RaceId, ev_noise: float, seed: int) -> float:
    rng = random.Random(zlib.crc32(repr((rid, seed)).encode()))
    return math.exp(rng.gauss(0.0, ev_noise))


def load_replay_races(
    year: int,
    *,
    path: Path = NYT_TIMESERIES,
    ev_noise: float = 0.05,
    seed: int = 1,
    guard: bool = True,
) -> list[ReplayRace]:
    """Replay races; with ``guard`` each race runs through its own SnapshotGuard."""
    series = load_nyt_timeseries(path, years=[year], include_president=False)
    non_special = {(y, s, o, d) for (y, s, o, d, sp) in series if not sp}
    out: list[ReplayRace] = []
    for rid, snaps in series.items():
        y, st, off, dist, special = rid
        if special and (y, st, off, dist) in non_special:
            continue  # e.g. GA 2020 jungle special; RaceKey can't hold two races
        if off not in _OFFICES or len(snaps) < 2:
            continue
        fin = snaps[-1]
        if fin.d <= 0 or fin.r <= 0:
            continue  # no D-vs-R contest (CA top-two same party, uncontested)
        m_f = 100.0 * (fin.d - fin.r) / (fin.d + fin.r)
        winner = TRUTH_OVERRIDES.get((y, st, off, dist), "D" if m_f > 0 else "R")
        exp_total = max(1, round(fin.votes * _ev_factor(rid, ev_noise, seed)))
        g = SnapshotGuard() if guard else None
        out.append(
            _guarded(
                ReplayRace(
                    rid=rid,
                    race=race_key(_OFFICES[off], st, dist or None),
                    snaps=tuple(snaps),
                    times=tuple(_ts(s.ts) for s in snaps),
                    final_votes=fin.votes,
                    final_margin_d=m_f,
                    expected_total=exp_total,
                    winner=winner,
                ),
                g,
            )
        )
    out.sort(key=lambda r: r.race.label)
    return out


def _guarded(rr: ReplayRace, guard: SnapshotGuard | None) -> ReplayRace:
    if guard is None:
        return rr
    acc: list[int] = []
    sus: list[bool] = []
    for i in range(len(rr.snaps)):
        use, suspect, _ = guard.update(rr.result(i, "guard"))
        acc.append(i if use is None else _match(rr, use, i))
        sus.append(suspect)
    return replace(rr, accepted=tuple(acc), suspect=tuple(sus))


def _match(rr: ReplayRace, use: RaceResult, i: int) -> int:
    for j in range(i, -1, -1):
        if rr.times[j] == use.timestamp and rr.snaps[j].votes == use.total_votes:
            return j
    return i


class NytReplaySource:
    """``ResultsSource`` that serves historical snapshots as the clock passes them."""

    poll_interval_s = 1.0

    def __init__(self, races: Sequence[ReplayRace], clock: TimeWarpClock | SteppedClock, year: int):
        self.races = list(races)
        self.clock = clock
        self.name = f"replay:nyt{year}"
        self._served: dict[RaceKey, int] = {}

    async def fetch(self) -> list[RaceResult]:
        t = self.clock.now()
        out = []
        for rr in self.races:
            i = rr.at(t)
            if i is None or self._served.get(rr.race) == i:
                continue
            self._served[rr.race] = i
            out.append(rr.result(i, self.name))
        return out


# --------------------------------------------------------------------------------------
# Pre-election priors and swing units
# --------------------------------------------------------------------------------------


def _two_party(d: float, r: float) -> float:
    return 100.0 * (d - r) / (d + r) if d + r > 0 else 0.0


def load_pre_election_priors(
    year: int, research: Path = RESEARCH
) -> dict[RaceKey, PreElectionPrior]:
    out: dict[RaceKey, PreElectionPrior] = {}
    if year in (2020, 2022):  # 538 deluxe final forecasts (2022 adds governors)
        eve = ELECTION_DAY[year].date().isoformat()
        for fname, office in (
            ("us_house_elections.csv", Office.HOUSE),
            ("us_senate_elections.csv", Office.SENATE),
            ("governors_elections.csv", Office.GOVERNOR),
        ):
            fpath = research / "raw/538" / fname
            if not fpath.exists():
                continue
            acc: dict[RaceKey, dict[str, float]] = defaultdict(dict)
            with fpath.open(newline="") as fh:
                for r in csv.DictReader(fh):
                    if (
                        r["year"] != str(year)
                        or r["forecast_type"] != "deluxe"
                        or r["forecast_date"] != eve
                        or r.get("special", "False") in ("True", "true")
                    ):
                        continue
                    dist = int(float(r.get("district") or 0)) if office is Office.HOUSE else None
                    k = race_key(office, r["state"], dist)
                    p = r["party"]
                    if p in ("D", "R") and r["projected_voteshare"]:
                        acc[k][p] = acc[k].get(p, 0.0) + float(r["projected_voteshare"])
            for k, v in acc.items():
                if "D" in v and "R" in v:
                    sd = 6.0 if office is Office.HOUSE else 5.0
                    out[k] = PreElectionPrior(
                        _two_party(v["D"], v["R"]), sd, f"538 deluxe {eve}"
                    )
    with (research / "polls/race_level_errors.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["cycle"]) != year or r["kind"] not in ("Senate", "Governor"):
                continue
            office = Office.SENATE if r["kind"] == "Senate" else Office.GOVERNOR
            k = race_key(office, r["state"])
            if k in out:
                continue
            n = int(float(r["n_polls"] or 1))
            out[k] = PreElectionPrior(
                float(r["poll_margin"]), 5.5 if n >= 3 else 7.5, f"poll average n={n}"
            )
    return out


def load_president_units(year: int, research: Path = RESEARCH) -> dict[str, tuple[float, int]]:
    """State -> (pre-election poll margin, final total votes) for presidential units."""
    polls: dict[str, float] = {}
    with (research / "polls/race_level_errors.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["cycle"]) == year and r["kind"] == "PresState":
                polls[r["state"]] = float(r["poll_margin"])
    totals: dict[str, int] = {}
    with (research / "polls/medsl/1976-2024-president.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["year"]) == year:
                totals[r["state_po"]] = int(r["totalvotes"])
    return {s: (polls[s], totals[s]) for s in polls if s in totals}


# --------------------------------------------------------------------------------------
# National swing timeline
# --------------------------------------------------------------------------------------


@dataclass
class SwingTimeline:
    """Swing estimates on a time grid. ``at(t, exclude=label)`` is leave-one-out: a
    race that is itself a swing unit must not get its own count back through the
    national factor (that would double-count it)."""

    times: list[datetime] = field(default_factory=list)
    obs: list[list[national.SwingObservation]] = field(default_factory=list)
    _cache: dict[tuple[int, str | None], national.SwingEstimate | None] = field(
        default_factory=dict
    )

    def at(self, t: datetime, exclude: str | None = None) -> national.SwingEstimate | None:
        i = _idx(self.times, t)
        if i is None:
            return None
        units = self.obs[i]
        if exclude is not None and not any(o.unit == exclude for o in units):
            exclude = None
        key = (i, exclude)
        if key not in self._cache:
            use = [o for o in units if o.unit != exclude]
            self._cache[key] = national.estimate_swing(use, tau_unit=0.0) if use else None
        return self._cache[key]

    @property
    def estimates(self) -> list[national.SwingEstimate | None]:
        return [self.at(t) for t in self.times]


def build_swing_timeline(
    year: int,
    model: RaceModel,
    races: Sequence[ReplayRace],
    priors: dict[RaceKey, PreElectionPrior],
    grid: Sequence[datetime],
    *,
    min_counted: float = 0.9,
    ev_noise: float = 0.05,
    seed: int = 1,
    states: Sequence[str] = national.EARLY_STATES,
    path: Path = NYT_TIMESERIES,
) -> SwingTimeline:
    """Swing estimate on a time grid from early-state statewide units (President +
    Senate + Governor) once each is >= ``min_counted`` counted."""
    units: list[tuple[str, str, float, list[datetime], list[Snapshot], int]] = []
    pres = load_president_units(year)
    series = load_nyt_timeseries(path, years=[year], include_president=False)
    pres_series = _president_series(year, path)
    for st in states:
        if st in pres and st in pres_series:
            exp_m, tot = pres[st]
            sn = pres_series[st]
            units.append(
                (f"{st}-Pres", st, exp_m, [_ts(s.ts) for s in sn], sn,
                 round(tot * _ev_factor((year, st, "President", 0, False), ev_noise, seed)))
            )  # fmt: skip
    for rr in races:
        if rr.race.state in states and rr.race.office in (Office.SENATE, Office.GOVERNOR):
            p = priors.get(rr.race)
            if p is not None and rr.rid in series:
                units.append(
                    (rr.race.label, rr.race.state, p.margin_d,
                     list(rr.times), list(rr.snaps), rr.expected_total)
                )  # fmt: skip
    tl = SwingTimeline()
    for t in grid:
        obs: list[national.SwingObservation] = []
        for label, st, exp_m, times, snaps, exp_tot in units:
            i = _idx(times, t)
            if i is None:
                continue
            s = snaps[i]
            c = min(1.0, s.votes / exp_tot)
            if c < min_counted or s.d + s.r <= 0:
                continue
            mu_c, sd_c, _ = model.count_estimate(st, c, _two_party(s.d, s.r), model.cfg.ev_sd)
            obs.append(national.SwingObservation(label, st, exp_m, mu_c, sd_c))
        tl.times.append(t)
        tl.obs.append(obs)
    return tl


def _idx(times: Sequence[datetime], t: datetime) -> int | None:
    lo, hi = 0, len(times)
    while lo < hi:
        mid = (lo + hi) // 2
        if times[mid] <= t:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1 if lo > 0 else None


def _president_series(year: int, path: Path = NYT_TIMESERIES) -> dict[str, list[Snapshot]]:
    out: dict[str, list[Snapshot]] = defaultdict(list)
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["year"]) == year and r["office"] == "President":
                v = int(float(r["votes"] or 0))
                if v > 0:
                    out[r["state"]].append(Snapshot(r["ts"], v, float(r["d"]), float(r["r"])))
    return {k: sorted(v, key=lambda s: _ts(s.ts)) for k, v in out.items()}


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------


def checkpoints(year: int) -> list[tuple[str, datetime]]:
    d0 = ELECTION_DAY[year]
    out = [(f"{h:02d}:00 ET", d0.replace(hour=h)) for h in range(19, 24)]
    nxt = d0 + timedelta(days=1)
    out += [(f"+1d {h:02d}:00 ET", nxt.replace(hour=h)) for h in range(0, 13)]
    out += [("+3d 12:00 ET", (d0 + timedelta(days=3)).replace(hour=12))]
    out += [("+7d 12:00 ET", (d0 + timedelta(days=7)).replace(hour=12))]
    return [(lab, t.astimezone(UTC)) for lab, t in out]


@dataclass
class VariantScore:
    name: str
    brier_all: dict[str, float] = field(default_factory=dict)
    brier_close: dict[str, float] = field(default_factory=dict)
    n_all: dict[str, int] = field(default_factory=dict)
    n_close: dict[str, int] = field(default_factory=dict)


@dataclass
class ReplayReport:
    year: int
    n_races: int
    n_close: int
    variants: list[VariantScore]
    checkpoint_labels: list[str]
    hi_conf: dict[str, tuple[int, float]]  # window -> (n, win rate) for p_fav >= 0.95
    t95: dict[str, float | int | None]
    wrong95: list[str]
    wrong_at_noon: list[str]
    swing_path: list[tuple[str, float | None, float | None, int]]
    runoff_notes: list[str]
    params: dict[str, str]


def _res(rr: ReplayRace, i: int | None) -> RaceResult | None:
    j = rr.use(i)
    return rr.result(j, "replay") if j is not None else None


def _zero_lean(p: LateCountPriors) -> LateCountPriors:
    return LateCountPriors(replace(r, lean_d=0.0, manual_adj_d=0.0) for r in p.rows())


def run_replay(
    year: int,
    *,
    ev_noise: float = 0.05,
    seed: int = 1,
    cfg: ModelConfig | None = None,
    out_of_sample: bool = True,
    timeseries: Path = NYT_TIMESERIES,
) -> ReplayReport:
    """``timeseries``: the replayed night's snapshots (NYT schema). Late-count priors are
    always built from the NYT 2020/2024 pull (minus ``year`` when out of sample)."""
    races = load_replay_races(year, path=timeseries, ev_noise=ev_noise, seed=seed)
    all_series = load_nyt_timeseries()
    lc = build_priors(all_series, exclude_years=[year] if out_of_sample else [])
    pre = load_pre_election_priors(year)
    cfg = cfg or ModelConfig()
    full = RaceModel(lc, cfg)
    nolean = RaceModel(_zero_lean(lc), cfg)
    d0 = ELECTION_DAY[year]
    grid_start = d0.replace(hour=18).astimezone(UTC)
    grid = [grid_start + timedelta(minutes=10 * i) for i in range(6 * 24 * 8)]
    swing = build_swing_timeline(year, full, races, pre, grid, ev_noise=ev_noise, seed=seed,
                                 path=timeseries)

    variants: dict[str, Callable[[ReplayRace, int | None, datetime], RaceProjection]] = {
        "full model": lambda rr, i, t: full.project(
            rr.race, _res(rr, i), pre.get(rr.race), swing.at(t, rr.race.label)
        ),
        "no national factor": lambda rr, i, t: full.project(
            rr.race, _res(rr, i), pre.get(rr.race), None
        ),
        "no late-count lean": lambda rr, i, t: nolean.project(
            rr.race, _res(rr, i), pre.get(rr.race), swing.at(t, rr.race.label)
        ),
        "no feed guard": lambda rr, i, t: full.project(
            rr.race,
            rr.result(i, "r") if i is not None else None,
            pre.get(rr.race),
            swing.at(t, rr.race.label),
        ),
        "prior only": lambda rr, i, t: full.project(
            rr.race, None, pre.get(rr.race), swing.at(t, rr.race.label)
        ),
    }
    cps = checkpoints(year)
    close = {rr.race for rr in races if abs(rr.final_margin_d) < 10}
    scores = []
    for name, fn in variants.items():
        vs = VariantScore(name)
        for lab, t in cps:
            b_all: list[float] = []
            b_close: list[float] = []
            for rr in races:
                p = fn(rr, rr.at(t), t).p_d
                y = 1.0 if rr.winner == "D" else 0.0
                b = (p - y) ** 2
                b_all.append(b)
                if rr.race in close:
                    b_close.append(b)
            vs.brier_all[lab] = statistics.fmean(b_all)
            vs.brier_close[lab] = statistics.fmean(b_close) if b_close else float("nan")
            vs.n_all[lab], vs.n_close[lab] = len(b_all), len(b_close)
        scores.append(vs)

    # High-confidence calibration and time-to-95 (full model, every snapshot)
    poll_close = d0.replace(hour=19).astimezone(UTC)
    noon = (d0 + timedelta(days=1)).replace(hour=12).astimezone(UTC)
    midnight = (d0 + timedelta(days=1)).replace(hour=0).astimezone(UTC)
    windows = {"19-24 ET": (poll_close, midnight), "00-12 ET (to cutoff)": (midnight, noon)}
    hi: dict[str, list[int]] = {k: [] for k in windows}
    settle_h: list[float] = []
    never = 0
    wrong95: list[str] = []
    wrong_noon: list[str] = []
    runoff_notes: list[str] = []
    for rr in races:
        y_d = rr.winner == "D"
        first_settle: datetime | None = None
        max_wrong = 0.0
        last_runoff: str | None = None
        for i, t in enumerate(rr.times):
            if t < poll_close:
                continue
            pr = full.project(
                rr.race,
                _res(rr, i),
                pre.get(rr.race),
                swing.at(t, rr.race.label),
                suspect=rr.suspect[i],
            )
            p_w = pr.p_d if y_d else 1.0 - pr.p_d
            max_wrong = max(max_wrong, 1.0 - p_w)
            if p_w >= 0.95:
                if first_settle is None:
                    first_settle = t
            else:
                first_settle = None
            for k, (w_lo, w_hi) in windows.items():
                if w_lo <= t < w_hi and max(pr.p_d, 1 - pr.p_d) >= 0.95:
                    hi[k].append(1 if (pr.p_d >= 0.5) == y_d else 0)
            if pr.method == "runoff" and t <= noon:
                last_runoff = (
                    f"{rr.race.label}: P(runoff)={pr.p_no_winner_on_night:.2f} P(D)={pr.p_d:.2f}"
                )
        if last_runoff is not None:
            runoff_notes.append(last_runoff)
        if max_wrong >= 0.95:
            wrong95.append(
                f"{rr.race.label} (final D margin {rr.final_margin_d:+.1f}, "
                f"peak wrong-side p {max_wrong:.3f})"
            )
        i_noon = rr.at(noon)
        pn = full.project(
            rr.race, _res(rr, i_noon), pre.get(rr.race), swing.at(noon, rr.race.label)
        )
        if (pn.p_d >= 0.5) != y_d and abs(rr.final_margin_d) < 10:
            wrong_noon.append(
                f"{rr.race.label}: P(D) at noon {pn.p_d:.2f}, counted {pn.counted_fraction:.0%}, "
                f"margin then {pn.current_margin_d or 0:+.1f} -> final {rr.final_margin_d:+.1f}"
            )
        if first_settle is None:
            never += 1
        elif rr.race in close:
            settle_h.append((first_settle - poll_close).total_seconds() / 3600.0)

    def pct(xs: list[float], q: float) -> float | None:
        if not xs:
            return None
        xs = sorted(xs)
        return round(xs[min(len(xs) - 1, int(q * len(xs)))], 2)

    t95: dict[str, float | int | None] = {
        "close_races_settled": len(settle_h),
        "close_races_total": len(close),
        "median_h_after_19ET": pct(settle_h, 0.5),
        "p75_h": pct(settle_h, 0.75),
        "p90_h": pct(settle_h, 0.9),
        "share_close_settled_by_noon_cutoff": round(
            sum(h <= 17 for h in settle_h) / max(1, len(close)), 3
        ),
        "races_never_settled_95": never,
    }
    swing_path = []
    for lab, t in cps[:18]:
        e = swing.at(t)
        swing_path.append(
            (lab, e.swing_d if e else None, e.se if e else None, e.n_states if e else 0)
        )
    return ReplayReport(
        year=year,
        n_races=len(races),
        n_close=len(close),
        variants=scores,
        checkpoint_labels=[lab for lab, _ in cps],
        hi_conf={k: (len(v), (sum(v) / len(v)) if v else float("nan")) for k, v in hi.items()},
        t95=t95,
        wrong95=wrong95,
        wrong_at_noon=wrong_noon,
        swing_path=swing_path,
        runoff_notes=runoff_notes,
        params={
            "ev_noise": str(ev_noise),
            "seed": str(seed),
            "late_count_priors": "out-of-sample (other year only)"
            if out_of_sample
            else "in-sample",
            "tail_weight": str(cfg.tail_weight),
            "sd_floor": str(cfg.sd_floor),
        },
    )


def render_report(rep: ReplayReport, today: str) -> str:
    L: list[str] = []
    L.append(f"# Election-night replay: {rep.year} (generated {today})\n")
    L.append(
        "*Generated by `python -m sigcup.election replay score --year "
        f"{rep.year}`. Data: one-off NYT results pull (research/back-test only). "
        "Truth = eventual winner. Brier = mean squared error of P(D wins); lower is "
        "better, 0.25 = coin flip.*\n"
    )
    L.append("## Setup\n")
    L.append(f"- Races scored: {rep.n_races} (House, Senate, Governor with both a D and an R); "
             f"close races (|final margin| < 10): {rep.n_close}.")  # fmt: skip
    for k, v in rep.params.items():
        L.append(f"- {k}: {v}")
    L.append("")
    L.append("## Brier by checkpoint (close races)\n")
    head = "| Checkpoint | " + " | ".join(v.name for v in rep.variants) + " |"
    L.append(head)
    L.append("|" + "---|" * (len(rep.variants) + 1))
    for lab in rep.checkpoint_labels:
        L.append(
            f"| {lab} | " + " | ".join(f"{v.brier_close[lab]:.4f}" for v in rep.variants) + " |"
        )
    L.append("\n## Brier by checkpoint (all races)\n")
    L.append(head)
    L.append("|" + "---|" * (len(rep.variants) + 1))
    for lab in rep.checkpoint_labels:
        L.append(f"| {lab} | " + " | ".join(f"{v.brier_all[lab]:.4f}" for v in rep.variants) + " |")
    L.append("\n## High-confidence calibration (full model, every vote update)\n")
    L.append("| Window | updates with P(favorite) >= 95% | favorite actually won |")
    L.append("|---|---|---|")
    for k, (n, wr) in rep.hi_conf.items():
        L.append(f"| {k} | {n} | {wr:.4f} |")
    L.append("\n## Time to settle at 95% (close races; stays >= 95% on the right side)\n")
    for k, val in rep.t95.items():
        L.append(f"- {k}: {val}")
    L.append(
        "- Official call times: NOT AVAILABLE in our data (no AP/DDHQ call timestamps). "
        "DDHQ's API exposes `call_times`; compare once we have them."
    )
    L.append(
        "\n## Wrong-side 95% (races where the eventual loser ever had P >= 95% after 7 PM ET)\n"
    )
    L.extend(f"- {w}" for w in rep.wrong95) if rep.wrong95 else L.append("- none")
    L.append("\n## Close races on the wrong side at the Nov-4-equivalent noon cutoff\n")
    L.extend(f"- {w}" for w in rep.wrong_at_noon) if rep.wrong_at_noon else L.append("- none")
    L.append("\n## National swing factor (early-state units vs pre-election polls)\n")
    L.append("| Checkpoint | swing (pts D) | SE | states |")
    L.append("|---|---|---|---|")
    for lab, s, se, n in rep.swing_path:
        L.append(
            f"| {lab} | {'' if s is None else f'{s:+.2f}'} | "
            f"{'' if se is None else f'{se:.2f}'} | {n} |"
        )
    if rep.runoff_notes:
        L.append("\n## Runoff races (last update before the noon cutoff)\n")
        L.extend(f"- {n}" for n in rep.runoff_notes)
    L.append("")
    return "\n".join(L)


def write_report(
    rep: ReplayReport, out_dir: Path = REPO_ROOT / "reports", today: str | None = None
) -> Path:
    today = today or datetime.now(ET).date().isoformat()
    p = out_dir / f"election-replay-{rep.year}-{today}.md"
    p.write_text(render_report(rep, today))
    return p
