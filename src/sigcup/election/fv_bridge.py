"""Election-night fair-value bridge: ``RaceProjection`` -> ``FairValue`` per SIG exchange.

The race model (``model.py``) says "P(D wins the seat) = 0.83". The risk manager and the
bots only understand ``FairValue`` per SIG ``exchange_id``. This module converts one into
the other and blends it with the market-based FV v0 (Kalshi/Polymarket, from
``fairvalue/engine.py``) so the results model takes over as the count grows.

Everything here is a pure function of its inputs (projection, results-feed quality,
market FV, ``now``, params): same inputs, same output. No clocks are read, no I/O.

Blend policy (per exchange)
---------------------------
1. ``p_results`` = the projection's P(win) for the exchange's party (YES = "party X
   wins the seat"). An independent/third-party win (plurality/RCV ``p_win`` key ``I``/
   ``O``) is already excluded from both D and R.
2. Results weight ``w`` from the counted share ``c`` of the expected final vote::

       w = w_max * smoothstep((c - c_start) / (c_full - c_start))

   so ``w = 0`` until 10% is counted and ``w = w_max`` (1.0) from 80% counted. If the
   market FV is missing, stale, or low-confidence, ``w = 1`` as soon as a usable count
   exists (the count is then the only fresh input).
3. ``p = logistic((1 - w) * logit(p_market) + w * logit(p_results))``
   (``fairvalue.calibration.logit_blend``).
4. The results component is DROPPED (``w = 0``) when the projection is prior-only, when
   its feed has not been confirmed alive for ``results_max_age_s``, or when the
   exchange's party is unknown. No market FV either -> no FV at all (no trading).

Confidence (``< 0.5`` blocks new risk in the risk manager)
---------------------------------------------------------
- results confidence ramps ``conf_results_lo -> conf_results_hi`` with ``c``;
  combined = ``(1 - w) * conf_market + w * conf_results``.
- **suspect** feed snapshot (``SnapshotGuard``) -> confidence 0 (design rule: no new
  risk on a suspect race). The FV is still published so protective pulls can see it.
- **single source** and ``max(p, 1 - p) >= single_source_extreme_p`` (0.95) -> capped at
  ``single_source_conf_cap`` (0.49): no new risk on a one-feed 95%+ call until a second
  source agrees (the 2024 IL-13 glitch produced a wrong-side 99.8% from one feed).
- runoff / RCV / plurality projections, and rows flagged runoff/RCV/third-party/fusion
  that the model priced two-party -> capped at ``special_conf_cap`` (0.6), which the
  bots' ``confidence_factor`` turns into small size.

Staleness
---------
``FairValue.input_ts`` = the OLDEST freshness time among components with weight
>= ``ts_min_weight``. Results freshness is ``ResultsQuality.feed_checked_at`` (the last
time the feed was confirmed delivering for this race, NOT the vote timestamp: a race
can legitimately sit unchanged for an hour). A dead feed therefore ages the FV and the
risk manager's 60 s fast-strategy check blocks it.

``FairValue.sources`` lists only the market sources (their weights scaled by ``1 - w``);
``core.models.Source`` has no results member yet. The full breakdown is in
``ElectionFvDetail`` (``ElectionFvBridge.detail``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from sigcup.core.interfaces import FairValueProvider, MappingProvider
from sigcup.core.models import FairValue, MappingRow, Office, RaceKey
from sigcup.election.model import RaceProjection
from sigcup.election.results import ResultsHub
from sigcup.fairvalue.calibration import logit_blend

SPECIAL_METHODS = frozenset({"runoff", "rcv", "plurality"})


class BridgeParams(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    c_start: float = 0.10  # counted share where the results weight starts ramping
    c_full: float = 0.80  # counted share where it reaches w_max
    w_max: float = 1.0  # results weight once c >= c_full (market FV present)
    market_max_age_s: float = 600.0  # older market FV is ignored (FV v0 slow class)
    market_min_confidence: float = 0.5  # weaker market FV is ignored
    results_max_age_s: float = 120.0  # feed not confirmed alive for this long -> dropped
    conf_results_lo: float = 0.55  # results confidence at c_start
    conf_results_hi: float = 0.95  # ... at c_full
    single_source_extreme_p: float = 0.95
    single_source_conf_cap: float = 0.49  # < risk min_confidence 0.5: blocks new risk
    special_conf_cap: float = 0.60  # runoff / RCV / plurality / flagged rows
    ts_min_weight: float = 0.05  # components below this weight don't set input_ts
    p_clip: float = 0.002


@dataclass(frozen=True, slots=True)
class ResultsQuality:
    """Feed-side facts about the snapshot behind a projection."""

    feed_checked_at: datetime  # last time a source was confirmed delivering this race
    n_sources: int = 1  # independent sources that agree with the snapshot used
    suspect: bool = False  # SnapshotGuard / ResultsHub quarantine


@dataclass(frozen=True, slots=True)
class ElectionFvDetail:
    """How one bridged fair value was built (dashboard, logs, bots)."""

    fair_value: FairValue
    race: RaceKey
    party: str
    p_results: float | None
    p_market: float | None
    w_results: float
    conf_results: float | None
    conf_market: float | None
    method: str  # projection method, or "market" if the results part was dropped
    counted_fraction: float
    suspect: bool
    n_sources: int
    flags: tuple[str, ...] = ()

    @property
    def exchange_id(self) -> str:
        return self.fair_value.exchange_id

    @property
    def tradable_results(self) -> bool:
        """True if the results model contributed (a count-driven FV)."""
        return self.w_results > 0.0


def smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def results_weight(c: float, params: BridgeParams) -> float:
    span = max(1e-9, params.c_full - params.c_start)
    return params.w_max * smoothstep((c - params.c_start) / span)


def results_confidence(c: float, params: BridgeParams) -> float:
    span = max(1e-9, params.c_full - params.c_start)
    x = min(1.0, max(0.0, (c - params.c_start) / span))
    return params.conf_results_lo + (params.conf_results_hi - params.conf_results_lo) * x


def row_race(row: MappingRow) -> RaceKey | None:
    """RaceKey of a mapping row (None for chamber rows or incomplete rows)."""
    if row.office is None or row.state is None or row.office is Office.CHAMBER:
        return None
    if row.office is Office.HOUSE:
        if row.district is None:
            return None
        return RaceKey(office=row.office, state=row.state, district=row.district)
    return RaceKey(office=row.office, state=row.state)


def _market_usable(fv: FairValue | None, now: datetime, params: BridgeParams) -> bool:
    return (
        fv is not None
        and math.isfinite(fv.p)
        and 0.0 <= fv.p <= 1.0
        and math.isfinite(fv.confidence)
        and fv.confidence >= params.market_min_confidence
        and fv.age_s(now) <= params.market_max_age_s
    )


def bridge_exchange(
    row: MappingRow,
    proj: RaceProjection | None,
    quality: ResultsQuality | None,
    market: FairValue | None,
    now: datetime,
    params: BridgeParams | None = None,
) -> ElectionFvDetail | None:
    """Bridged fair value for one SIG exchange (None = no usable input at all)."""
    params = params or BridgeParams()
    race = row_race(row)
    flags: list[str] = []
    m_ok = _market_usable(market, now, params)
    if market is not None and not m_ok:
        flags.append("market FV ignored (stale, low confidence or invalid)")
    party = row.party.value if row.party is not None else None

    # ---- results component
    p_r: float | None = None
    conf_r: float | None = None
    c = proj.counted_fraction if proj is not None else 0.0
    suspect = bool((proj is not None and proj.suspect) or (quality is not None and quality.suspect))
    n_src = quality.n_sources if quality is not None else 0
    r_ok = False
    if race is None:
        flags.append("no race key (chamber or incomplete row): results model n/a")
    elif proj is None or quality is None:
        flags.append("no projection")
    elif proj.race != race:
        flags.append(f"projection race {proj.race.label} != row race {race.label}")
    elif party is None:
        flags.append("party unknown")
    elif proj.method == "prior" or c <= 0.0:
        flags.append("no usable count yet")
    elif (now - quality.feed_checked_at).total_seconds() > params.results_max_age_s:
        flags.append("results feed stale")
    else:
        p_r = min(1.0 - params.p_clip, max(params.p_clip, proj.p_win.get(party, 0.0)))
        conf_r = results_confidence(c, params)
        r_ok = True

    if not r_ok and not m_ok:
        if suspect and race is not None and proj is not None and party is not None:
            # Still publish (confidence 0) so protective pulls see the race is suspect.
            p_last = proj.p_win.get(party, 0.0)
            fv = FairValue(exchange_id=row.sig_exchange_id, p=p_last, confidence=0.0,
                           ts=now, input_ts=quality.feed_checked_at if quality else now)
            return ElectionFvDetail(fv, race, party, p_last, None, 0.0, None, None,
                                    proj.method, c, True, n_src,
                                    (*flags, "SUSPECT: confidence 0"))
        return None

    # ---- weight
    if r_ok and m_ok:
        w = results_weight(c, params)
    elif r_ok:
        w = 1.0
        flags.append("market FV unavailable: results only")
    else:
        w = 0.0
    assert market is not None or w == 1.0
    p_m = market.p if (m_ok and market is not None) else None
    conf_m = market.confidence if (m_ok and market is not None) else None

    if w >= 1.0 or p_m is None:
        p = p_r if p_r is not None else 0.5
    elif w <= 0.0 or p_r is None:
        p = p_m
    else:
        p = logit_blend(p_m, p_r, w)

    conf = (1.0 - w) * (conf_m or 0.0) + w * (conf_r or 0.0)

    # ---- caps
    method = proj.method if (r_ok and proj is not None) else "market"
    if r_ok and w > 0.0:
        special_row = row.runoff_flag or row.rcv_flag or row.third_party_flag or row.fusion_flag
        if method in SPECIAL_METHODS or special_row:
            if conf > params.special_conf_cap:
                conf = params.special_conf_cap
            flags.append(f"special race ({method}; flags runoff={row.runoff_flag} "
                         f"rcv={row.rcv_flag} 3p={row.third_party_flag} "
                         f"fusion={row.fusion_flag}): confidence capped")
        if n_src < 2 and max(p, 1.0 - p) >= params.single_source_extreme_p:
            if conf > params.single_source_conf_cap:
                conf = params.single_source_conf_cap
            flags.append("single-source count at >=95%: no new risk until a 2nd source agrees")
    if suspect:
        conf = 0.0
        flags.append("SUSPECT feed snapshot: confidence 0 (no new risk)")

    # ---- staleness: oldest input with real weight
    stamps: list[datetime] = []
    if r_ok and w >= params.ts_min_weight and quality is not None:
        stamps.append(quality.feed_checked_at)
    if p_m is not None and market is not None and (1.0 - w) >= params.ts_min_weight:
        stamps.append(market.input_ts)
    if not stamps:  # only if ts_min_weight > 0.5 (misconfigured): be conservative
        if r_ok and quality is not None:
            stamps.append(quality.feed_checked_at)
        if market is not None and p_m is not None:
            stamps.append(market.input_ts)
    input_ts = min(stamps)

    sources = []
    if p_m is not None and market is not None and w < 1.0:
        sources = [s.model_copy(update={"weight": s.weight * (1.0 - w)}) for s in market.sources]
    fv = FairValue(
        exchange_id=row.sig_exchange_id,
        p=min(1.0, max(0.0, p)),
        confidence=min(1.0, max(0.0, conf)),
        sources=sources,
        source_disagreement=market.source_disagreement if (market is not None and m_ok) else None,
        ts=now,
        input_ts=input_ts,
    )
    return ElectionFvDetail(
        fair_value=fv,
        race=race if race is not None else RaceKey(office=Office.CHAMBER, state=row.state or "?"),
        party=party or "?",
        p_results=p_r,
        p_market=p_m,
        w_results=w,
        conf_results=conf_r,
        conf_market=conf_m,
        method=method,
        counted_fraction=c,
        suspect=suspect,
        n_sources=n_src,
        flags=tuple(flags),
    )


def quality_from_hub(
    hub: ResultsHub,
    race: RaceKey,
    *,
    used_source: str | None = None,
    agree_votes_frac: float = 0.05,
    agree_margin_pts: float = 2.0,
) -> ResultsQuality | None:
    """Derive ``ResultsQuality`` for a race from a live ``ResultsHub``.

    ``n_sources`` counts sources whose latest snapshot agrees with the best one (total
    votes within 5%, two-party margin within 2 pts). ``feed_checked_at`` is the newest
    successful poll among those sources."""
    best = hub.best(race, prefer=[used_source] if used_source else ())
    if best is None:
        return None
    agree = 0
    checked: list[datetime] = []
    for (rk, src), r in hub.latest.items():
        if rk != race:
            continue
        if hub.suspect.get((rk, src)):
            continue
        tv = max(1, best.total_votes)
        mb, mr = best.margin_d, r.margin_d
        if abs(r.total_votes - best.total_votes) / tv <= agree_votes_frac and (
            mb is None or mr is None or abs(mb - mr) <= agree_margin_pts
        ):
            agree += 1
            h = hub.health.get(src)
            checked.append(h.last_ok if h is not None and h.last_ok else r.received_at)
    if not checked:
        h = hub.health.get(best.source)
        checked.append(h.last_ok if h is not None and h.last_ok else best.received_at)
    return ResultsQuality(
        feed_checked_at=max(checked),
        n_sources=max(1, agree),
        suspect=hub.is_suspect(race),
    )


@dataclass
class ElectionFvBridge:
    """Overlay ``FairValueProvider``: bridged FV for races with a projection, the
    market FV (``fallback``) for everything else.

    Push model: call ``update(projection, quality)`` on every new projection (and
    ``refresh()`` when market FVs move). ``get`` returns the latest computed value; it
    never recomputes, so the risk manager sees exactly what the bot saw."""

    mapping: MappingProvider
    fallback: FairValueProvider | None
    now: Callable[[], datetime]
    params: BridgeParams = field(default_factory=BridgeParams)
    tradable_only: bool = True  # guardrail 4: only verified rows get a bridged FV
    _proj: dict[RaceKey, tuple[RaceProjection, ResultsQuality]] = field(default_factory=dict)
    _by_race: dict[RaceKey, list[MappingRow]] = field(default_factory=dict)
    _detail: dict[str, ElectionFvDetail] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.reload_mapping()

    def reload_mapping(self) -> None:
        self._by_race = {}
        for row in self.mapping.rows():
            if self.tradable_only and not row.tradable:
                continue
            rk = row_race(row)
            if rk is not None:
                self._by_race.setdefault(rk, []).append(row)
        live = {r.sig_exchange_id for rows in self._by_race.values() for r in rows}
        self._detail = {k: v for k, v in self._detail.items() if k in live}

    def races(self) -> list[RaceKey]:
        return sorted(self._by_race, key=lambda r: r.label)

    def rows_for(self, race: RaceKey) -> Sequence[MappingRow]:
        return self._by_race.get(race, ())

    def update(self, proj: RaceProjection, quality: ResultsQuality) -> list[ElectionFvDetail]:
        self._proj[proj.race] = (proj, quality)
        return self._recompute(proj.race)

    def refresh(self, races: Iterable[RaceKey] | None = None) -> list[ElectionFvDetail]:
        out: list[ElectionFvDetail] = []
        for rk in list(races) if races is not None else list(self._by_race):
            out.extend(self._recompute(rk))
        return out

    def _recompute(self, race: RaceKey) -> list[ElectionFvDetail]:
        now = self.now()
        pq = self._proj.get(race)
        out: list[ElectionFvDetail] = []
        for row in self._by_race.get(race, ()):
            mkt = self.fallback.get(row.sig_exchange_id) if self.fallback is not None else None
            d = bridge_exchange(row, pq[0] if pq else None, pq[1] if pq else None, mkt, now,
                                self.params)
            if d is None:
                self._detail.pop(row.sig_exchange_id, None)
                continue
            self._detail[row.sig_exchange_id] = d
            out.append(d)
        return out

    # FairValueProvider
    def get(self, exchange_id: str) -> FairValue | None:
        d = self._detail.get(exchange_id)
        if d is not None:
            return d.fair_value
        return self.fallback.get(exchange_id) if self.fallback is not None else None

    def detail(self, exchange_id: str) -> ElectionFvDetail | None:
        return self._detail.get(exchange_id)

    def details(self) -> Mapping[str, ElectionFvDetail]:
        return dict(self._detail)
