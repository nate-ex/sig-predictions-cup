"""Fair-value confidence score (0..1). Pure functions, no I/O.

The score is a product of independent factors, each in [0, 1]:

    confidence = f_agree * f_spread * f_stale * f_mapping * f_shift * f_sources * f_model

(``f_model`` is 1.0 when no forecast model covers the exchange: FV v1, see
``model_factor``),

and then two hard ceilings:

- if the two external sources disagree by more than ``disagree_block`` (0.10), the score
  is capped at ``blocked_ceiling`` (0.49) so the risk manager (which blocks < 0.5) and
  the sniper ("skip if sources disagree by > 0.10") agree;
- the result is clamped into [0, 1].

Every factor uses the same "free zone then linear decay" shape (see ``_ramp``): no
penalty up to a free threshold, then a straight line down to a floor.

Design targets (asserted in tests):
- two tight (spread <= 0.02), agreeing (<= 0.02), fresh (<= 30 s) sources on a verified
  party-semantics row with no flags -> 1.0 (>= 0.85 required);
- sources disagreeing by > 0.10 -> < 0.5 (trading blocked);
- a single tight, fresh, verified source -> 0.75 (in [0.5, 0.75]); a single source with
  a wide/last-trade-only quote falls below 0.5 and is blocked.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from sigcup.core.models import MappingRow, MappingStatus, Semantics


class ConfidenceParams(BaseModel):
    """All confidence knobs. Frozen: change by constructing a new instance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Source agreement |K - P| (both sources present). 1.0 up to free, linear to 0 at zero.
    # free=0.02, zero=0.18 puts the 0.5 crossing exactly at 0.10.
    disagree_free: float = 0.02
    disagree_zero: float = 0.18
    # Hard rule: disagreement above this caps confidence at ``blocked_ceiling``.
    disagree_block: float = 0.10
    blocked_ceiling: float = 0.49

    # Weighted effective spread of the sources used (last-trade sources count at the
    # fallback spread proxy, >= 0.08). 1.0 up to free, linear to min_factor at full.
    spread_free: float = 0.02
    spread_full: float = 0.10
    spread_min_factor: float = 0.5

    # Age (s) of the newest input used, at computation time.
    stale_free_s: float = 30.0
    stale_full_s: float = 600.0
    stale_min_factor: float = 0.5

    # Only one external source usable for this exchange.
    single_source_factor: float = 0.75

    # Mapping certainty.
    status_verified: float = 1.0
    status_auto: float = 0.85
    status_rejected: float = 0.0
    semantics_candidate: float = 0.9  # candidate-based contract, converted via party
    semantics_unknown: float = 0.85  # semantics column empty for a used source
    candidate_with_fusion: float = 0.7  # extra factor: candidate semantics + fusion flag
    flag_third_party: float = 0.9
    flag_rcv: float = 0.9
    flag_runoff: float = 0.95
    flag_fusion: float = 0.9

    # Race-consistency projection: how far the projection moved this leg's p.
    # Large moves mean the two legs' external prices are inconsistent (often a mapping
    # error). 1.0 up to free, linear to 0 at zero (0.11 shift -> 0.5).
    shift_free: float = 0.02
    shift_zero: float = 0.20

    # FV v1: forecast model vs market (|model - market| for this leg, pre-stretch).
    # Agreement within ``model_agree_within`` (fresh model) -> x ``model_agree_boost``;
    # agreement fades linearly to x1.0 at ``model_disagree_start``; beyond it the factor
    # drops from ``model_disagree_start_factor`` linearly to ``model_disagree_floor`` at
    # ``model_disagree_full``. The K/P ``blocked_ceiling`` still applies after the boost.
    model_agree_within: float = 0.03
    model_agree_boost: float = 1.10
    model_disagree_start: float = 0.10
    model_disagree_start_factor: float = 0.85
    model_disagree_full: float = 0.25
    model_disagree_floor: float = 0.5


@dataclass(frozen=True, slots=True)
class ConfidenceInputs:
    n_sources: int
    disagreement: float | None  # |K - P| in SIG YES terms, None if < 2 sources
    effective_spread: float  # weight-averaged effective spread of the sources used
    newest_age_s: float  # age of the newest input used
    mapping_factor: float  # from ``mapping_factor`` (already min'ed with partner if coupled)
    projection_shift: float = 0.0  # |p_after - p_before| from race consistency
    model_gap: float | None = None  # |model - market| (None: no forecast model)
    model_fresh: bool = False  # at least one model point is fresh (boost only then)


def _ramp(x: float, free: float, full: float, floor: float) -> float:
    """1.0 for x <= free, linear down to ``floor`` at x >= full."""
    if x <= free:
        return 1.0
    if x >= full or full <= free:
        return floor
    return 1.0 - (1.0 - floor) * (x - free) / (full - free)


def mapping_factor(
    row: MappingRow,
    used_semantics: Iterable[Semantics | None],
    params: ConfidenceParams,
) -> float:
    """Certainty that the mapped external contracts mean the same thing as this exchange.

    ``used_semantics``: semantics of each external source actually used (the worst one
    counts; an unused candidate-based contract does not penalize).
    """
    status = {
        MappingStatus.VERIFIED: params.status_verified,
        MappingStatus.AUTO: params.status_auto,
        MappingStatus.REJECTED: params.status_rejected,
    }[row.status]
    sem = 1.0
    any_candidate = False
    for s in used_semantics:
        if s is Semantics.CANDIDATE:
            any_candidate = True
            sem = min(sem, params.semantics_candidate)
        elif s is None:
            sem = min(sem, params.semantics_unknown)
    flags = 1.0
    if row.third_party_flag:
        flags *= params.flag_third_party
    if row.rcv_flag:
        flags *= params.flag_rcv
    if row.runoff_flag:
        flags *= params.flag_runoff
    if row.fusion_flag:
        flags *= params.flag_fusion
        if any_candidate:
            flags *= params.candidate_with_fusion
    return status * sem * flags


def model_factor(gap: float | None, fresh: bool, params: ConfidenceParams) -> float:
    """Confidence multiplier from forecast-model agreement (1.0 without a model)."""
    if gap is None or gap != gap:  # None or NaN
        return 1.0
    g = abs(gap)
    if g > params.model_disagree_start:
        span = params.model_disagree_full - params.model_disagree_start
        frac = min(1.0, (g - params.model_disagree_start) / span) if span > 0 else 1.0
        start, floor = params.model_disagree_start_factor, params.model_disagree_floor
        return start - (start - floor) * frac
    if not fresh:
        return 1.0
    if g <= params.model_agree_within:
        return params.model_agree_boost
    span = params.model_disagree_start - params.model_agree_within
    frac = (g - params.model_agree_within) / span if span > 0 else 1.0
    return params.model_agree_boost - (params.model_agree_boost - 1.0) * frac


def confidence_breakdown(inputs: ConfidenceInputs, params: ConfidenceParams) -> dict[str, float]:
    """Each factor plus the final ``confidence`` (for logs and Nate's review sheet)."""
    if inputs.n_sources <= 0:
        return {"confidence": 0.0}
    f_agree = (
        1.0
        if inputs.disagreement is None
        else _ramp(inputs.disagreement, params.disagree_free, params.disagree_zero, 0.0)
    )
    f_spread = _ramp(
        inputs.effective_spread, params.spread_free, params.spread_full, params.spread_min_factor
    )
    f_stale = _ramp(
        max(0.0, inputs.newest_age_s),
        params.stale_free_s,
        params.stale_full_s,
        params.stale_min_factor,
    )
    f_shift = _ramp(abs(inputs.projection_shift), params.shift_free, params.shift_zero, 0.0)
    f_sources = params.single_source_factor if inputs.n_sources == 1 else 1.0
    f_mapping = max(0.0, min(1.0, inputs.mapping_factor))
    f_model = model_factor(inputs.model_gap, inputs.model_fresh, params)
    conf = f_agree * f_spread * f_stale * f_mapping * f_shift * f_sources * f_model
    if inputs.disagreement is not None and inputs.disagreement > params.disagree_block:
        conf = min(conf, params.blocked_ceiling)
    conf = max(0.0, min(1.0, conf))
    out = {
        "agree": f_agree,
        "spread": f_spread,
        "stale": f_stale,
        "mapping": f_mapping,
        "shift": f_shift,
        "sources": f_sources,
        "confidence": conf,
    }
    if inputs.model_gap is not None:
        out["model"] = f_model
    return out


def compute_confidence(inputs: ConfidenceInputs, params: ConfidenceParams) -> float:
    return confidence_breakdown(inputs, params)["confidence"]
