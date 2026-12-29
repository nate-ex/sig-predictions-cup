"""Fair value v1: Kalshi/Polymarket consensus + forecast models + calibration stretch.

(v0 = steps 1-3 and 5; FV v1 adds step 4. With ``stretch_k = 1`` and no model files the
output is exactly v0.)

Pure functions only (no I/O, no clock): ``FairValueEngine`` in ``engine.py`` feeds them.

Pipeline for one race (or one stand-alone exchange):

1. ``estimate_source``: one external quote -> one price estimate in the SIG exchange's
   YES terms. Sanitize in the external contract's own terms (bid <= 0 / ask >= 1 mean
   "no order", crossed books are discarded), then apply ``sign`` (-1: p -> 1 - p,
   bid' = 1 - ask, ask' = 1 - bid). Use the mid if bid & ask exist, spread <= 0.08 and
   the market traded in the last 24 h; else the last trade at ``last_trade_weight``;
   else the source is unusable. Quotes observed more than ``max_source_age_s`` ago are
   unusable.
2. ``blend_leg``: raw weight = mode_factor * liquidity / max(spread, spread_floor)^2.
   Liquidity = floor + (1 - floor) * min(1, log1p(vol24h) / log1p(ref)) -- concave, so
   a 100x volume gap moves weight by at most 4x and spreads dominate. Normalize, then cap
   the Kalshi share into [0.40, 0.60] when both venues are usable (60/40 either way).
3. ``project_pair``: race consistency between the D and R legs. Weighted least squares
   projection onto P(D) + P(R) = target, weights = each leg's precision (sum of raw
   weights, i.e. inverse-variance proxy). The leg we know less about moves more:

       r  = target - a - b
       a' = a + r * var_a / (var_a + var_b),   b' = b + r * var_b / (var_a + var_b)

   With a, b in [0, 1] and target = 1 the result stays inside [0, 1]; for target < 1
   (third-party price known) we clamp and give the remainder to the other leg.
   Modes: SUM_TO_ONE (normal two-party race), AT_MOST_ONE (third_party_flag / rcv_flag:
   only enforce P(D) + P(R) <= 1, or == 1 - third if a third-party price is supplied),
   INDEPENDENT (fusion: both can be YES; single-party races; anything ambiguous).
4. FV v1 (``apply_v1``), per leg, BEFORE the projection:
   a. forecast models (``models_ingest``): average of usable models in log-odds; blend
      with the market in log-odds at 50/50 (>= 2 fresh models) or 70/30 toward the
      market (one model, or stale > 48 h); models older than 7 days are ignored;
   b. calibration stretch p' = logistic(k * logit(p)), k = 1.25, only for p in
      [0.03, 0.97], output clamped into [0.005, 0.995]; k capped at 1.15 when
      |model - market| > 0.10.
   The projection (step 3) then runs on the stretched values.
5. Confidence (``confidence.py``; model agreement boosts, disagreement > 0.10
   penalizes) and ``FairValue`` assembly. Build details (pre/post stretch, model) are
   returned as ``FvDetail`` by ``compute_race_detailed``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

from sigcup.core.models import (
    ExternalQuote,
    FairValue,
    FairValueSource,
    MappingRow,
    MappingStatus,
    Office,
    Party,
    Semantics,
    Source,
)
from sigcup.fairvalue.calibration import logit_blend, logit_mean, stretch
from sigcup.fairvalue.confidence import (
    ConfidenceInputs,
    ConfidenceParams,
    compute_confidence,
    mapping_factor,
)
from sigcup.fairvalue.models_ingest import ModelPoint

QuoteKey = tuple[Source, str]
RaceId = tuple[Office, str, int | None]


class BlendParams(BaseModel):
    """All blend knobs. Frozen: change by constructing a new instance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_mid_spread: float = 0.08  # spec: use the mid only if spread <= 0.08
    traded_within_s: float = 24 * 3600.0  # spec: ... and traded in the last 24 h
    last_trade_weight: float = 0.25  # weight multiplier when falling back to last trade
    spread_floor: float = 0.01  # min spread in 1/spread^2 (1c = Kalshi tick)
    fallback_spread_proxy: float = 0.08  # spread charged to last-trade estimates (min)
    liq_ref_volume: float = 50_000.0  # 24h volume at which liquidity factor saturates
    liq_floor: float = 0.25  # liquidity factor at zero volume
    liq_unknown: float = 0.5  # liquidity factor when volume_24h is unknown
    venue_share_min: float = 0.40  # Kalshi share cap (Polymarket = 1 - Kalshi)
    venue_share_max: float = 0.60
    cap_includes_last_trade: bool = False  # apply the 60/40 cap even if a source is a fallback
    # Tight two-sided book that has NOT traded in 24 h: use its mid at this weight
    # factor rather than a possibly stale/garbage last trade (deviation from the literal
    # spec, which would fall back to the last trade; see decisions log).
    untraded_mid_weight: float = 0.5
    # A last trade further than this outside the current book is ignored as bad data.
    last_trade_band: float = 0.05
    # A source with at least this blended weight sets the staleness clock (oldest wins).
    staleness_min_weight: float = 0.2
    max_source_age_s: float = 600.0  # drop quotes observed longer ago (10 min = slow limit)
    edge_prices_are_missing: bool = True  # bid <= 0 / ask >= 1 mean "no order"

    # ---- FV v1 (research-historical-analysis §1; approved by Nate ~16:00 ET 10-01) ----
    # Calibration stretch p' = logistic(k * logit(p)), applied after the market/model
    # blend and before the race projection. k = 1.0 reproduces v0 exactly.
    stretch_k: float = 1.25
    stretch_lo: float = 0.03  # only inputs in [lo, hi] are stretched
    stretch_hi: float = 0.97
    stretch_out_lo: float = 0.005  # stretched outputs clamped into [out_lo, out_hi]
    stretch_out_hi: float = 0.995
    # When |model - market| > threshold, k is capped (disagreement = warning about data).
    stretch_disagree_threshold: float = 0.10
    stretch_k_disagree_cap: float = 1.15
    # Forecast-model blend vs market, in log-odds space.
    model_weight_full: float = 0.5  # >= model_min_full fresh models: 50/50
    model_weight_reduced: float = 0.3  # one model, or all models stale: 70/30 to market
    model_min_full: int = 2
    model_fresh_s: float = 48 * 3600.0  # older than this = stale (reduced weight)
    model_max_age_s: float = 7 * 24 * 3600.0  # older than this = ignored entirely
    # In a SUM_TO_ONE race, a leg without its own model number uses 1 - partner's.
    model_complement: bool = True


@dataclass(frozen=True, slots=True)
class SourceEstimate:
    """One usable external source, already in the SIG exchange's YES terms."""

    source: Source
    external_id: str
    p: float
    spread: float | None  # actual spread in SIG terms (None if no two-sided book)
    effective_spread: float  # spread used for weighting / confidence
    used_last_trade: bool
    liquidity: float
    raw_weight: float
    observed_at: datetime
    age_s: float
    semantics: Semantics | None


@dataclass(frozen=True, slots=True)
class LegBlend:
    """Blended (pre-projection) estimate for one SIG exchange."""

    row: MappingRow
    p: float
    precision: float  # sum of raw weights (inverse-variance proxy)
    sources: tuple[SourceEstimate, ...]
    weights: tuple[float, ...]  # normalized, after the venue cap, aligned with sources
    disagreement: float | None
    effective_spread: float  # weight-averaged
    newest_ts: datetime
    newest_age_s: float


class ModelSource(Protocol):
    """Forecast-model lookup (``models_ingest.ModelStore`` implements it)."""

    def points(
        self, office: Office, state: str, district: int | None, party: Party
    ) -> Sequence[ModelPoint]: ...


@dataclass(frozen=True, slots=True)
class ModelConsensus:
    """Forecast models usable for one exchange, averaged in log-odds space."""

    p: float  # in this SIG exchange's YES terms
    weight: float  # model weight vs the market (0.5 or 0.3)
    n_models: int
    n_fresh: int
    oldest_age_s: float
    models: tuple[tuple[str, float, float], ...]  # (model, p, age_s)
    complement: bool = False  # derived as 1 - partner leg's model


@dataclass(frozen=True, slots=True)
class FvDetail:
    """How one FV v1 number was built (for logs, dashboard, attribution).

    Not part of ``FairValue`` (core contract unchanged); available from
    ``FairValueEngine.detail(exchange_id)``.
    """

    exchange_id: str
    p_market: float  # Kalshi/Polymarket blend (v0 pre-projection value)
    p_model: float | None
    model_weight: float
    p_blend: float  # after the model blend (== p_market without models)
    stretch_k: float  # k actually used (after the disagreement cap)
    p_stretched: float  # after the stretch, before the race projection
    p_final: float  # after the race projection (== FairValue.p)
    model_gap: float | None  # |p_model - p_market|
    models: tuple[tuple[str, float, float], ...] = ()
    model_complement: bool = False


class RaceMode(StrEnum):
    SUM_TO_ONE = "sum_to_one"
    AT_MOST_ONE = "at_most_one"
    INDEPENDENT = "independent"


# --------------------------------------------------------------------------------------
# Step 1: per-source estimate
# --------------------------------------------------------------------------------------


def _valid_prob(x: float | None) -> float | None:
    if x is None or math.isnan(x) or x < 0.0 or x > 1.0:
        return None
    return x


def to_sig_terms(
    bid: float | None, ask: float | None, last: float | None, sign: Literal[1, -1]
) -> tuple[float | None, float | None, float | None]:
    """Convert an external (bid, ask, last) into the SIG exchange's YES terms."""
    if sign == 1:
        return bid, ask, last
    return (
        None if ask is None else 1.0 - ask,
        None if bid is None else 1.0 - bid,
        None if last is None else 1.0 - last,
    )


def liquidity_factor(volume_24h: float | None, params: BlendParams) -> float:
    if volume_24h is None or math.isnan(volume_24h):
        return params.liq_unknown
    v = max(0.0, volume_24h)
    frac = min(1.0, math.log1p(v) / math.log1p(params.liq_ref_volume))
    return params.liq_floor + (1.0 - params.liq_floor) * frac


def traded_recently(quote: ExternalQuote, now: datetime, params: BlendParams) -> bool:
    if quote.last_trade_ts is not None:
        return (now - quote.last_trade_ts).total_seconds() <= params.traded_within_s
    return quote.volume_24h is not None and quote.volume_24h > 0


def estimate_source(
    quote: ExternalQuote,
    sign: Literal[1, -1],
    semantics: Semantics | None,
    now: datetime,
    params: BlendParams,
) -> SourceEstimate | None:
    age_s = (now - quote.ts).total_seconds()
    if age_s > params.max_source_age_s:
        return None
    bid = _valid_prob(quote.bid)
    ask = _valid_prob(quote.ask)
    last = _valid_prob(quote.last)
    if params.edge_prices_are_missing:
        bid = None if bid is not None and bid <= 0.0 else bid
        ask = None if ask is not None and ask >= 1.0 else ask
    if bid is not None and ask is not None and bid > ask:  # crossed: not a real book
        bid = ask = None
    bid, ask, last = to_sig_terms(bid, ask, last, sign)
    spread = None if bid is None or ask is None else ask - bid

    if last is not None and (
        (bid is not None and last < bid - params.last_trade_band)
        or (ask is not None and last > ask + params.last_trade_band)
    ):
        last = None  # e.g. Polymarket reporting 0.045 on a 0.958/0.961 book
    tight = (
        bid is not None
        and ask is not None
        and spread is not None
        and spread <= params.max_mid_spread + 1e-12
    )
    if tight and bid is not None and ask is not None and spread is not None:
        p = (bid + ask) / 2.0
        eff = max(spread, params.spread_floor)
        mode_factor = 1.0 if traded_recently(quote, now, params) else params.untraded_mid_weight
        used_last = False
    elif last is not None:
        p = last
        eff = max(spread if spread is not None else 0.0, params.fallback_spread_proxy)
        mode_factor = params.last_trade_weight
        used_last = True
    else:
        return None

    liq = liquidity_factor(quote.volume_24h, params)
    return SourceEstimate(
        source=quote.source,
        external_id=quote.external_id,
        p=min(1.0, max(0.0, p)),
        spread=spread,
        effective_spread=eff,
        used_last_trade=used_last,
        liquidity=liq,
        raw_weight=mode_factor * liq / (eff * eff),
        observed_at=quote.ts,
        age_s=max(0.0, age_s),
        semantics=semantics,
    )


# --------------------------------------------------------------------------------------
# Step 2: blend within one exchange
# --------------------------------------------------------------------------------------


def venue_weights(estimates: Sequence[SourceEstimate], params: BlendParams) -> list[float]:
    """Normalized weights, with the Kalshi share capped into [min, max] when both venues
    are usable (and, unless ``cap_includes_last_trade``, both are mid-based)."""
    total = sum(e.raw_weight for e in estimates)
    if total <= 0:
        return [1.0 / len(estimates)] * len(estimates)
    w = [e.raw_weight / total for e in estimates]
    venues = [e.source for e in estimates]
    if len(estimates) == 2 and set(venues) == {Source.KALSHI, Source.POLYMARKET}:
        if params.cap_includes_last_trade or not any(e.used_last_trade for e in estimates):
            ik = venues.index(Source.KALSHI)
            k = min(params.venue_share_max, max(params.venue_share_min, w[ik]))
            w = [k, 1.0 - k] if ik == 0 else [1.0 - k, k]
    return w


def blend_leg(
    row: MappingRow, estimates: Sequence[SourceEstimate], params: BlendParams
) -> LegBlend | None:
    if not estimates:
        return None
    w = venue_weights(estimates, params)
    p = sum(wi * e.p for wi, e in zip(w, estimates, strict=True))
    by_venue = {e.source: e.p for e in estimates}
    disagreement = (
        abs(by_venue[Source.KALSHI] - by_venue[Source.POLYMARKET])
        if Source.KALSHI in by_venue and Source.POLYMARKET in by_venue
        else None
    )
    # Staleness is set by the OLDEST source that carries material weight: a value
    # mostly built from a 9-minute-old quote must not look fresh because a minor
    # source just ticked. (Field names kept for compatibility.)
    material = [
        e for wi, e in zip(w, estimates, strict=True) if wi >= params.staleness_min_weight
    ] or list(estimates)
    newest = min(material, key=lambda e: e.observed_at)
    return LegBlend(
        row=row,
        p=min(1.0, max(0.0, p)),
        precision=sum(e.raw_weight for e in estimates),
        sources=tuple(estimates),
        weights=tuple(w),
        disagreement=disagreement,
        effective_spread=sum(wi * e.effective_spread for wi, e in zip(w, estimates, strict=True)),
        newest_ts=newest.observed_at,
        newest_age_s=newest.age_s,
    )


def row_estimates(
    row: MappingRow,
    quotes: Mapping[QuoteKey, ExternalQuote],
    now: datetime,
    params: BlendParams,
) -> list[SourceEstimate]:
    out: list[SourceEstimate] = []
    if row.kalshi_ticker:
        q = quotes.get((Source.KALSHI, row.kalshi_ticker))
        if q is not None:
            e = estimate_source(q, row.kalshi_sign, row.kalshi_semantics, now, params)
            if e is not None:
                out.append(e)
    if row.poly_token_id:
        q = quotes.get((Source.POLYMARKET, row.poly_token_id))
        if q is not None:
            e = estimate_source(q, row.poly_sign, row.poly_semantics, now, params)
            if e is not None:
                out.append(e)
    return out


def quote_keys(row: MappingRow) -> list[QuoteKey]:
    keys: list[QuoteKey] = []
    if row.kalshi_ticker:
        keys.append((Source.KALSHI, row.kalshi_ticker))
    if row.poly_token_id:
        keys.append((Source.POLYMARKET, row.poly_token_id))
    return keys


# --------------------------------------------------------------------------------------
# Step 3: race consistency
# --------------------------------------------------------------------------------------


def race_id(row: MappingRow) -> RaceId | None:
    if row.office is None or row.state is None:
        return None
    return (row.office, row.state, row.district)


def race_mode(rows: Sequence[MappingRow]) -> RaceMode:
    """Which consistency constraint applies to a race's rows (rejected rows excluded)."""
    rows = [r for r in rows if r.status is not MappingStatus.REJECTED]
    if len(rows) != 2 or {r.party for r in rows} != {Party.DEM, Party.REP}:
        return RaceMode.INDEPENDENT
    if any(r.fusion_flag for r in rows):
        return RaceMode.INDEPENDENT
    if any(r.third_party_flag or r.rcv_flag for r in rows):
        return RaceMode.AT_MOST_ONE
    return RaceMode.SUM_TO_ONE


def _clamp01(x: float) -> float:
    return min(1.0, max(0.0, x))


def project_pair(
    a: float,
    var_a: float,
    b: float,
    var_b: float,
    mode: RaceMode,
    third_party_p: float | None = None,
) -> tuple[float, float]:
    """Project (a, b) = (P(D), P(R)) onto the race constraint. See module docstring."""
    a, b = _clamp01(a), _clamp01(b)
    if mode is RaceMode.INDEPENDENT:
        return a, b
    if mode is RaceMode.AT_MOST_ONE and third_party_p is None:
        if a + b <= 1.0:
            return a, b
        target = 1.0
    elif mode is RaceMode.AT_MOST_ONE:
        target = 1.0 - _clamp01(third_party_p or 0.0)
    else:
        target = 1.0
    if math.isfinite(var_a) and var_a > 0 and math.isfinite(var_b) and var_b > 0:
        va, vb = var_a, var_b
    else:
        va = vb = 1.0  # no usable variance info: split the residual evenly
    r = target - a - b
    pa = a + r * va / (va + vb)
    pb = b + r * vb / (va + vb)
    if pa < 0.0:
        pa, pb = 0.0, target
    elif pb < 0.0:
        pa, pb = target, 0.0
    return _clamp01(pa), _clamp01(pb)


# --------------------------------------------------------------------------------------
# Step 4: FV v1 adjustments (forecast-model blend + calibration stretch)
# --------------------------------------------------------------------------------------


def model_consensus(
    row: MappingRow,
    models: ModelSource | None,
    now: datetime,
    params: BlendParams,
) -> ModelConsensus | None:
    """Usable model points for this row's (race, party), in the row's YES terms.

    Points older than ``model_max_age_s`` are ignored. If at least ``model_min_full``
    points are fresh (<= ``model_fresh_s``), only the fresh ones are averaged and get the
    full weight; otherwise all usable points are averaged at the reduced weight.
    """
    if models is None or row.office is None or row.state is None or row.party is None:
        return None
    pts = models.points(row.office, row.state, row.district, row.party)
    usable: list[tuple[ModelPoint, float]] = []
    for pt in pts:
        age = (now - pt.as_of).total_seconds()
        if age <= params.model_max_age_s and math.isfinite(pt.p) and 0.0 <= pt.p <= 1.0:
            usable.append((pt, max(0.0, age)))
    if not usable:
        return None
    fresh = [(pt, a) for pt, a in usable if a <= params.model_fresh_s]
    if len(fresh) >= params.model_min_full:
        chosen, weight = fresh, params.model_weight_full
    else:
        chosen, weight = usable, params.model_weight_reduced
    chosen = sorted(chosen, key=lambda t: t[0].model)
    return ModelConsensus(
        p=logit_mean([pt.p for pt, _ in chosen]),
        weight=weight,
        n_models=len(chosen),
        n_fresh=len(fresh),
        oldest_age_s=max(a for _, a in chosen),
        models=tuple((pt.model, pt.p, a) for pt, a in chosen),
    )


def complement_consensus(c: ModelConsensus) -> ModelConsensus:
    return ModelConsensus(
        p=1.0 - c.p,
        weight=c.weight,
        n_models=c.n_models,
        n_fresh=c.n_fresh,
        oldest_age_s=c.oldest_age_s,
        models=tuple((m, 1.0 - p, a) for m, p, a in c.models),
        complement=True,
    )


@dataclass(frozen=True, slots=True)
class LegV1:
    """Pre-projection v1 value of one leg."""

    p_market: float
    model: ModelConsensus | None
    p_blend: float
    k: float
    p_stretched: float

    @property
    def model_gap(self) -> float | None:
        return None if self.model is None else abs(self.model.p - self.p_market)


def apply_v1(p_market: float, model: ModelConsensus | None, params: BlendParams) -> LegV1:
    """Market blend -> (model blend in log-odds) -> calibration stretch."""
    p_blend = p_market if model is None else logit_blend(p_market, model.p, model.weight)
    k = params.stretch_k
    if model is not None and abs(model.p - p_market) > params.stretch_disagree_threshold:
        k = min(k, params.stretch_k_disagree_cap)
    p_str = stretch(
        p_blend,
        k,
        lo=params.stretch_lo,
        hi=params.stretch_hi,
        out_lo=params.stretch_out_lo,
        out_hi=params.stretch_out_hi,
    )
    return LegV1(p_market=p_market, model=model, p_blend=p_blend, k=k, p_stretched=p_str)


# --------------------------------------------------------------------------------------
# Step 5: assemble FairValues for one race
# --------------------------------------------------------------------------------------


def _fair_value(
    leg: LegBlend,
    v1: LegV1,
    p: float,
    mapping_f: float,
    now: datetime,
    cparams: ConfidenceParams,
) -> tuple[FairValue, FvDetail]:
    m = v1.model
    conf = compute_confidence(
        ConfidenceInputs(
            n_sources=len(leg.sources),
            disagreement=leg.disagreement,
            effective_spread=leg.effective_spread,
            newest_age_s=leg.newest_age_s,
            mapping_factor=mapping_f,
            # Measured from the stretched pre-projection value: the stretch itself is
            # not a race inconsistency. (k = 1, no model: identical to v0.)
            projection_shift=abs(p - v1.p_stretched),
            model_gap=v1.model_gap,
            model_fresh=m is not None and m.n_fresh > 0,
        ),
        cparams,
    )
    fv = FairValue(
        exchange_id=leg.row.sig_exchange_id,
        p=p,
        confidence=conf,
        sources=[
            FairValueSource(
                source=e.source,
                external_id=e.external_id,
                p=e.p,
                weight=w,
                spread=e.spread,
                age_s=e.age_s,
                used_last_trade=e.used_last_trade,
            )
            for e, w in zip(leg.sources, leg.weights, strict=True)
        ],
        source_disagreement=leg.disagreement,
        ts=now,
        input_ts=leg.newest_ts,
    )
    detail = FvDetail(
        exchange_id=leg.row.sig_exchange_id,
        p_market=v1.p_market,
        p_model=None if m is None else m.p,
        model_weight=0.0 if m is None else m.weight,
        p_blend=v1.p_blend,
        stretch_k=v1.k,
        p_stretched=v1.p_stretched,
        p_final=p,
        model_gap=v1.model_gap,
        models=() if m is None else m.models,
        model_complement=m is not None and m.complement,
    )
    return fv, detail


def _leg_mapping_factor(leg: LegBlend, cparams: ConfidenceParams) -> float:
    return mapping_factor(leg.row, (e.semantics for e in leg.sources), cparams)


def compute_race(
    rows: Sequence[MappingRow],
    quotes: Mapping[QuoteKey, ExternalQuote],
    now: datetime,
    bparams: BlendParams,
    cparams: ConfidenceParams,
    third_party_p: float | None = None,
    models: ModelSource | None = None,
) -> dict[str, FairValue]:
    """Fair values for every non-rejected row of one race (or one stand-alone row)."""
    return compute_race_detailed(
        rows, quotes, now, bparams, cparams, third_party_p=third_party_p, models=models
    )[0]


def compute_race_detailed(
    rows: Sequence[MappingRow],
    quotes: Mapping[QuoteKey, ExternalQuote],
    now: datetime,
    bparams: BlendParams,
    cparams: ConfidenceParams,
    third_party_p: float | None = None,
    models: ModelSource | None = None,
) -> tuple[dict[str, FairValue], dict[str, FvDetail]]:
    """Fair values (+ v1 build details) for every non-rejected row of one race.

    Rows with no usable market source get no entry (a model alone never creates a fair
    value). Rejected rows are skipped entirely (their external ids are known-wrong and
    must not influence the partner leg either). ``input_ts`` of each FV is the newest
    observation among that leg's OWN market sources (model files never make an FV look
    fresh).
    """
    live = [r for r in rows if r.status is not MappingStatus.REJECTED]
    legs: dict[str, LegBlend] = {}
    for row in live:
        leg = blend_leg(row, row_estimates(row, quotes, now, bparams), bparams)
        if leg is not None:
            legs[row.sig_exchange_id] = leg

    mode = race_mode(live)
    cons: dict[str, ModelConsensus | None] = {
        r.sig_exchange_id: model_consensus(r, models, now, bparams) for r in live
    }
    if mode is RaceMode.SUM_TO_ONE and bparams.model_complement and len(live) == 2:
        a, b = live
        ca, cb = cons[a.sig_exchange_id], cons[b.sig_exchange_id]
        if ca is None and cb is not None:
            cons[a.sig_exchange_id] = complement_consensus(cb)
        elif cb is None and ca is not None:
            cons[b.sig_exchange_id] = complement_consensus(ca)
    v1 = {eid: apply_v1(leg.p, cons.get(eid), bparams) for eid, leg in legs.items()}

    out: dict[str, FairValue] = {}
    details: dict[str, FvDetail] = {}
    # Never let an unverified (AUTO) partner leg move a VERIFIED leg's fair value through
    # the projection (guardrail 4: no trading on unverified data). A wrong-sign AUTO
    # partner could otherwise drag a tradable FV several cents while confidence stays
    # above the sniper's 0.7 bar. Mixed pairs are blended independently.
    mixed = len({leg.row.status for leg in legs.values()}) > 1
    if mode is not RaceMode.INDEPENDENT and len(legs) == 2 and not mixed:
        d = next(leg for leg in legs.values() if leg.row.party is Party.DEM)
        r = next(leg for leg in legs.values() if leg.row.party is Party.REP)
        vd, vr = v1[d.row.sig_exchange_id], v1[r.row.sig_exchange_id]
        pd, pr = project_pair(
            vd.p_stretched, 1.0 / d.precision, vr.p_stretched, 1.0 / r.precision, mode,
            third_party_p,
        )  # fmt: skip
        # A coupled leg is only as certain as the weaker mapping of the pair.
        mf = min(_leg_mapping_factor(d, cparams), _leg_mapping_factor(r, cparams))
        for leg, v, p in ((d, vd, pd), (r, vr, pr)):
            fv, det = _fair_value(leg, v, p, mf, now, cparams)
            out[leg.row.sig_exchange_id] = fv
            details[leg.row.sig_exchange_id] = det
        return out, details

    for eid, leg in legs.items():
        v = v1[eid]
        fv, det = _fair_value(
            leg, v, v.p_stretched, _leg_mapping_factor(leg, cparams), now, cparams
        )
        out[eid] = fv
        details[eid] = det
    return out, details


def group_by_race(rows: Iterable[MappingRow]) -> list[list[MappingRow]]:
    """Partition rows into race groups; rows without a race id stand alone."""
    races: dict[RaceId, list[MappingRow]] = {}
    alone: list[list[MappingRow]] = []
    for row in rows:
        rid = race_id(row)
        if rid is None:
            alone.append([row])
        else:
            races.setdefault(rid, []).append(row)
    return [*races.values(), *alone]
