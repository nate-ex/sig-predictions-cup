"""Live race model: projected FINAL margin and P(win) from a partial count.

For one race at counted share ``c`` (of the expected final vote) and current D margin
``m`` (two-party, points):

    count estimate   mu_c  = m + (1 - c) * lean            (lean: priors.py table)
                     var_c = ((1 - c) * lean_sd)^2               late-vote lean noise
                           + (c * ev_sd)^2 * (lean^2 + lean_sd^2) expected-vote error
                           + sd_floor^2
    pre-election     mu_p, sd_p  (market/model prior, moved by the national factor)
    combined         precision-weighted mean of the two; SD shrinks as c -> 1
    P(D wins)        (1 - w) * Phi(mu / sd) + w * Phi(mu / (k * sd))   fat-tail mix

The fat-tail mixture exists because 538's live model was over-confident from
midnight to 6 AM in 2018 (its 95%+ bucket won only 97.4%; research report §5).

Special cases
-------------
- **Runoff states** (GA: majority of ALL votes required, runoff Dec 1 2026; VT
  Governor: legislature picks): P(no winner on the night) = P(|margin| < threshold)
  where the threshold comes from the third-party share. SIG settles the market on the
  eventual winner but positions LOCK at Nov 4 noon, so the tradeable fair value is
  P(majority win) + P(runoff) * P(win runoff). Runoff win prob defaults to
  Phi((mu + runoff_lean) / runoff_sd) with a wide SD (GA 2020: both D candidates
  trailed round one and won the runoffs).
- **RCV** (ME federal, AK): ``rcv.simulate_rcv`` on projected first-round shares.
- **Real three-way** races (flagged third_party with candidate-level votes):
  ``rcv.simulate_plurality``.
- **No count yet**: prior only (method ``prior``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from statistics import NormalDist
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sigcup.core.models import Office, RaceKey
from sigcup.data.race_flags import RaceFlags, flags_for
from sigcup.election import national
from sigcup.election.priors import LateCountPriors
from sigcup.election.rcv import TransferAssumptions, simulate_plurality, simulate_rcv
from sigcup.election.results import RaceResult

_N = NormalDist()

# State -> share of all votes needed to win outright, by office. GA: majority for
# Senate and Governor (and House). VT Governor: >50% or the legislature decides; v0
# reuses the runoff machinery for that (legislature ~ "runoff" with runoff_sd).
MAJORITY_RULES: dict[tuple[str, Office], float] = {
    ("GA", Office.SENATE): 50.0,
    ("GA", Office.GOVERNOR): 50.0,
    ("GA", Office.HOUSE): 50.0,
    ("VT", Office.GOVERNOR): 50.0,
}


@dataclass(frozen=True, slots=True)
class PreElectionPrior:
    """Pre-election belief about the final D margin (points) for one race."""

    margin_d: float
    sd: float
    source: str = ""
    national_loading: float = 1.0  # how much of the national factor this race carries

    @classmethod
    def from_probability(cls, p_d: float, sd: float = 5.5, source: str = "") -> PreElectionPrior:
        """Invert a win probability (e.g. our FV) into a margin at a given SD."""
        p = min(max(p_d, 0.002), 0.998)
        return cls(margin_d=sd * _N.inv_cdf(p), sd=sd, source=source)


@dataclass(frozen=True)
class ModelConfig:
    sd_floor: float = 0.6  # points; residual noise even at 100% counted (canvass, recounts)
    ev_sd: float = 0.05  # relative error of the expected-total-vote estimate
    ev_sd_no_estimate: float = 0.15  # when counted share comes from precincts %
    precinct_discount: float = 0.85  # c ~= precincts% * this when no vote estimate
    overshoot_cap: float = 0.97  # counted share when votes >= the expected total
    flat_prior_sd: float = 15.0  # used when we have no pre-election prior
    tail_weight: float = 0.10
    tail_scale: float = 2.0
    p_clip: float = 0.002
    min_votes: int = 500  # below this, the count is ignored
    runoff_sd: float = 6.0
    runoff_lean_d: float = 0.0
    other_share_sd: float = 0.004
    rcv_transfers: TransferAssumptions = field(default_factory=TransferAssumptions)
    rcv_sims: int = 3000


class RaceProjection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    race: RaceKey
    as_of: datetime | None  # source timestamp of the count used (None = prior only)
    method: str  # prior | count | runoff | rcv | plurality
    counted_fraction: float
    current_margin_d: float | None
    projected_margin_d: float
    sd: float
    p_win: dict[str, float]  # party -> P(eventually wins the seat); sums to ~1
    p_no_winner_on_night: float = 0.0  # runoff (GA) / legislature (VT) probability
    count_weight: float = 0.0  # weight of the count vs the prior in the combined mean
    lean_used: float = 0.0
    suspect: bool = False  # feed snapshot quarantined by SnapshotGuard: take no new risk
    notes: list[str] = Field(default_factory=list)

    @property
    def p_d(self) -> float:
        return self.p_win.get("D", 0.0)

    @property
    def p_r(self) -> float:
        return self.p_win.get("R", 0.0)


def fat_tail_cdf(z_mu: float, sd: float, cfg: ModelConfig) -> float:
    if sd <= 0:
        return 1.0 if z_mu > 0 else 0.0
    a = _N.cdf(z_mu / sd)
    b = _N.cdf(z_mu / (cfg.tail_scale * sd))
    return (1.0 - cfg.tail_weight) * a + cfg.tail_weight * b


def _clip(p: float, cfg: ModelConfig) -> float:
    return min(max(p, cfg.p_clip), 1.0 - cfg.p_clip)


class RaceModel:
    """Stateless projector; give it a count, a prior, and (optionally) a national
    swing estimate. Thread-safe and cheap: re-run on every new snapshot."""

    def __init__(
        self,
        priors: LateCountPriors,
        cfg: ModelConfig | None = None,
        *,
        flags: Mapping[RaceKey, RaceFlags] | None = None,
    ) -> None:
        self.priors = priors
        self.cfg = cfg or ModelConfig()
        self._flags = dict(flags or {})

    def flags(self, race: RaceKey) -> RaceFlags:
        return self._flags.get(race) or flags_for(race)

    # ---------------------------------------------------------------- core 2-party
    def _prior(
        self, prior: PreElectionPrior | None, swing: national.SwingEstimate | None
    ) -> tuple[float, float, str]:
        if prior is None:
            return 0.0, self.cfg.flat_prior_sd, "flat prior"
        mu, sd = national.apply_to_prior(
            prior.margin_d, prior.sd, swing, loading=prior.national_loading
        )
        return mu, sd, prior.source

    def counted_share(self, res: RaceResult) -> tuple[float, float, list[str]]:
        """(c, expected-vote relative SD, notes)."""
        c = res.counted_fraction
        if c is not None and res.exceeds_expected:
            return (
                min(c, self.cfg.overshoot_cap),
                self.cfg.ev_sd_no_estimate,
                ["count >= expected total: estimate stale, counted share capped"],
            )
        if c is not None:
            return c, self.cfg.ev_sd, []
        if res.reporting_pct is not None:
            return (
                min(1.0, res.reporting_pct / 100.0 * self.cfg.precinct_discount),
                self.cfg.ev_sd_no_estimate,
                ["counted share estimated from precincts %"],
            )
        return 0.0, self.cfg.ev_sd_no_estimate, ["no counted-share info: prior only"]

    def count_estimate(
        self, state: str, c: float, margin_d: float, ev_sd: float
    ) -> tuple[float, float, float]:
        """Count-only projection of the final margin: (mu_c, sd_c, lean used)."""
        lp = self.priors.lookup(state, c)
        lean, lsd = lp.effective_lean, lp.lean_sd
        r = 1.0 - c
        mu_c = margin_d + r * lean
        var_c = (r * lsd) ** 2 + (c * ev_sd) ** 2 * (lean**2 + lsd**2) + self.cfg.sd_floor**2
        if c >= 0.999:
            var_c = self.cfg.sd_floor**2
        return mu_c, math.sqrt(var_c), lean

    def margin_distribution(
        self,
        res: RaceResult | None,
        prior: PreElectionPrior | None,
        swing: national.SwingEstimate | None = None,
    ) -> tuple[float, float, float, float, float, list[str]]:
        """(mu, sd, c, count_weight, lean, notes) for the final D margin."""
        cfg = self.cfg
        mu_p, sd_p, psrc = self._prior(prior, swing)
        notes = [f"prior: {psrc}"]
        m = res.margin_d if res is not None else None
        if res is None or m is None or (res.d_votes + res.r_votes) < cfg.min_votes:
            return mu_p, sd_p, 0.0, 0.0, 0.0, [*notes, "no usable count"]
        c, ev_sd, n2 = self.counted_share(res)
        notes += n2
        if c <= 0:
            return mu_p, sd_p, 0.0, 0.0, 0.0, notes
        mu_c, sd_c, lean = self.count_estimate(res.race.state, c, m, ev_sd)
        var_c = sd_c**2
        wp, wc = 1.0 / sd_p**2, 1.0 / var_c
        mu = (mu_p * wp + mu_c * wc) / (wp + wc)
        sd = math.sqrt(1.0 / (wp + wc))
        return mu, sd, c, wc / (wp + wc), lean, notes

    # ---------------------------------------------------------------- public
    def project(
        self,
        race: RaceKey,
        res: RaceResult | None,
        prior: PreElectionPrior | None = None,
        swing: national.SwingEstimate | None = None,
        *,
        suspect: bool = False,
    ) -> RaceProjection:
        cfg = self.cfg
        fl = self.flags(race)
        mu, sd, c, w, lean, notes = self.margin_distribution(res, prior, swing)
        as_of = res.timestamp if res is not None else None
        cur = res.margin_d if res is not None else None
        base: dict[str, Any] = {
            "race": race,
            "as_of": as_of,
            "counted_fraction": c,
            "current_margin_d": cur,
            "projected_margin_d": mu,
            "sd": sd,
            "count_weight": w,
            "lean_used": lean,
            "suspect": suspect,
        }
        if suspect:
            notes = [*notes, "SUSPECT feed update quarantined; using last good snapshot"]

        if fl.rcv and res is not None and len(res.votes_by_candidate) >= 3:
            return self._rcv(base, res, mu, sd, notes)
        if fl.third_party and res is not None and _has_real_third(res):
            return self._plurality(base, res, mu, sd, notes)

        threshold = MAJORITY_RULES.get((race.state, race.office))
        if threshold is not None:
            return self._runoff(base, res, mu, sd, notes, threshold)

        p_d = _clip(fat_tail_cdf(mu, sd, cfg), cfg)
        if fl.rcv:
            notes.append("RCV race without candidate-level count: two-party approximation")
        if fl.third_party:
            notes.append("third-party race modeled two-party (no candidate-level votes)")
        return RaceProjection(
            **base,
            method="count" if w > 0 else "prior",
            p_win={"D": p_d, "R": 1.0 - p_d},
            notes=notes,
        )

    def _runoff(
        self,
        base: dict[str, Any],
        res: RaceResult | None,
        mu: float,
        sd: float,
        notes: list[str],
        threshold_pct: float,
    ) -> RaceProjection:
        cfg = self.cfg
        o = res.other_share if res is not None and res.total_votes > 0 else 0.02
        need = threshold_pct / 100.0
        # D share of all votes = (1 - o) * (1 + M/100) / 2 > need  <=>  M > t
        t = 100.0 * (2.0 * need / (1.0 - o) - 1.0)
        dt_do = 200.0 * need / (1.0 - o) ** 2
        sd_eff = math.sqrt(sd**2 + (dt_do * cfg.other_share_sd) ** 2)
        p_d_maj = fat_tail_cdf(mu - t, sd_eff, cfg)
        p_r_maj = fat_tail_cdf(-mu - t, sd_eff, cfg)
        p_run = max(0.0, 1.0 - p_d_maj - p_r_maj)
        q_d = _N.cdf((mu + cfg.runoff_lean_d) / cfg.runoff_sd)
        p_d = _clip(p_d_maj + p_run * q_d, cfg)
        notes = [
            *notes,
            f"majority rule {threshold_pct:.0f}%: other share {o:.3f}, threshold M>{t:.2f}",
            f"P(runoff)={p_run:.3f}; runoff P(D)={q_d:.3f} (sd {cfg.runoff_sd})",
            "SIG: positions lock Nov 4 noon; runoff settles after Dec 1 (admin)",
        ]
        return RaceProjection(
            **base,
            method="runoff",
            p_win={"D": p_d, "R": 1.0 - p_d},
            p_no_winner_on_night=p_run,
            notes=notes,
        )

    def _shares(
        self, res: RaceResult, mu: float, sd: float
    ) -> tuple[dict[str, float], dict[str, str], float]:
        """Projected candidate shares: move D vs R candidates by the projected
        two-party margin change; other candidates keep their current share."""
        tot = sum(res.votes_by_candidate.values()) or 1
        shares = {c: v / tot for c, v in res.votes_by_candidate.items()}
        party = dict(res.candidate_party)
        cur = res.margin_d or 0.0
        tp = (res.d_votes + res.r_votes) / tot
        delta = (mu - cur) / 100.0 * tp / 2.0  # share moved from R to D
        d_tot = sum(s for c, s in shares.items() if party.get(c) == "D")
        r_tot = sum(s for c, s in shares.items() if party.get(c) == "R")
        for c in shares:
            if party.get(c) == "D" and d_tot > 0:
                shares[c] += delta * shares[c] / d_tot
            elif party.get(c) == "R" and r_tot > 0:
                shares[c] -= delta * shares[c] / r_tot
        # Independent per-candidate noise of s gives a D-R SD of s*sqrt(2); scale so
        # the D-R share SD matches the projection's margin SD (sd/100 * tp).
        share_sd = max(0.005, sd / 100.0 * tp / math.sqrt(2.0))
        return shares, party, share_sd

    def _rcv(
        self, base: dict[str, Any], res: RaceResult, mu: float, sd: float, notes: list[str]
    ) -> RaceProjection:
        shares, party, ssd = self._shares(res, mu, sd)
        out = simulate_rcv(
            shares, party, share_sd=ssd, transfers=self.cfg.rcv_transfers, n_sims=self.cfg.rcv_sims
        )
        pw = {k: _clip(v, self.cfg) if 0 < v < 1 else v for k, v in out.p_win_party.items()}
        return RaceProjection(
            **base,
            method="rcv",
            p_win=pw,
            notes=[
                *notes,
                f"RCV MC: P(decided in round 1)={out.p_decided_round1:.2f}; {out.assumptions}",
                "official RCV tabulation ~1-2 weeks later; SIG locks Nov 4 noon",
            ],
        )

    def _plurality(
        self, base: dict[str, Any], res: RaceResult, mu: float, sd: float, notes: list[str]
    ) -> RaceProjection:
        shares, party, ssd = self._shares(res, mu, sd)
        out = simulate_plurality(shares, party, share_sd=ssd, n_sims=self.cfg.rcv_sims)
        return RaceProjection(
            **base,
            method="plurality",
            p_win=dict(out.p_win_party),
            notes=[*notes, "three-way plurality MC (SIG: independent win => D and R both NO)"],
        )


def _has_real_third(res: RaceResult) -> bool:
    """A non-D/R candidate with >= 5% of the vote."""
    tot = sum(res.votes_by_candidate.values())
    if tot <= 0:
        return False
    return any(
        res.candidate_party.get(c) not in ("D", "R") and v / tot >= 0.05
        for c, v in res.votes_by_candidate.items()
    )
