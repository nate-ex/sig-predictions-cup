from __future__ import annotations

import random
from itertools import pairwise

import pytest

from sigcup.core.models import MappingStatus, Party, Semantics
from sigcup.fairvalue.blend import BlendParams, compute_race
from sigcup.fairvalue.confidence import (
    ConfidenceInputs,
    ConfidenceParams,
    compute_confidence,
    confidence_breakdown,
    mapping_factor,
)

from .helpers import NOW, kq, pq, quotes_map, row

CP = ConfidenceParams()
BP = BlendParams(stretch_k=1.0)  # v0 numbers (FV v1 stretch tested in test_v1.py)


def inputs(**kw: float | int | None) -> ConfidenceInputs:
    base: dict[str, float | int | None] = {
        "n_sources": 2,
        "disagreement": 0.01,
        "effective_spread": 0.02,
        "newest_age_s": 2.0,
        "mapping_factor": 1.0,
        "projection_shift": 0.0,
    }
    base.update(kw)
    return ConfidenceInputs(**base)  # type: ignore[arg-type]


def test_two_tight_agreeing_fresh_verified_sources_high() -> None:
    assert compute_confidence(inputs(), CP) >= 0.85
    r = row("1", kalshi="K", poly="P")
    fv = compute_race([r], quotes_map([kq("K", 0.49, 0.51), pq("P", 0.495, 0.515)]), NOW, BP, CP)
    assert fv["1"].confidence >= 0.85


def test_two_sources_moderate_still_high() -> None:
    assert compute_confidence(inputs(disagreement=0.03, effective_spread=0.03), CP) >= 0.85


def test_disagreement_over_10c_blocks() -> None:
    rng = random.Random(11)
    for _ in range(500):
        d = rng.uniform(0.1001, 1.0)
        assert compute_confidence(inputs(disagreement=d), CP) < 0.5
    r = row("1", kalshi="K", poly="P")
    fv = compute_race([r], quotes_map([kq("K", 0.49, 0.51), pq("P", 0.61, 0.63)]), NOW, BP, CP)
    assert fv["1"].confidence < 0.5


def test_single_source_between_half_and_three_quarters() -> None:
    rng = random.Random(5)
    for _ in range(500):
        c = compute_confidence(
            inputs(
                n_sources=1,
                disagreement=None,
                effective_spread=rng.uniform(0.0, 0.04),
                newest_age_s=rng.uniform(0, 30),
            ),
            CP,
        )
        assert 0.5 <= c <= 0.75
    r = row("1", kalshi="K")
    fv = compute_race([r], quotes_map([kq("K", 0.49, 0.51)]), NOW, BP, CP)
    assert 0.5 <= fv["1"].confidence <= 0.75


def test_single_last_trade_source_is_blocked() -> None:
    r = row("1", kalshi="K")
    fv = compute_race([r], quotes_map([kq("K", None, None, last=0.5)]), NOW, BP, CP)
    assert fv["1"].confidence < 0.5


def test_monotonic_in_disagreement() -> None:
    xs = [i / 200 for i in range(0, 101)]
    cs = [compute_confidence(inputs(disagreement=x), CP) for x in xs]
    assert all(a >= b for a, b in pairwise(cs))
    assert cs[0] > cs[-1]


def test_monotonic_in_staleness() -> None:
    ages = [i * 10.0 for i in range(0, 120)]
    cs = [compute_confidence(inputs(newest_age_s=a), CP) for a in ages]
    assert all(a >= b for a, b in pairwise(cs))
    assert cs[0] > cs[-1]


def test_monotonic_in_spread_and_shift() -> None:
    for key in ("effective_spread", "projection_shift"):
        xs = [i / 100 for i in range(0, 40)]
        cs = [compute_confidence(inputs(**{key: x}), CP) for x in xs]
        assert all(a >= b for a, b in pairwise(cs)), key
        assert cs[0] > cs[-1], key


def test_property_monotone_random_pairs() -> None:
    rng = random.Random(99)
    for _ in range(1000):
        base = inputs(
            disagreement=rng.uniform(0, 0.3),
            effective_spread=rng.uniform(0, 0.2),
            newest_age_s=rng.uniform(0, 900),
            mapping_factor=rng.uniform(0, 1),
            projection_shift=rng.uniform(0, 0.3),
        )
        c0 = compute_confidence(base, CP)
        assert 0.0 <= c0 <= 1.0
        worse = ConfidenceInputs(
            n_sources=2,
            disagreement=(base.disagreement or 0) + rng.uniform(0, 0.1),
            effective_spread=base.effective_spread + rng.uniform(0, 0.1),
            newest_age_s=base.newest_age_s + rng.uniform(0, 300),
            mapping_factor=base.mapping_factor * rng.uniform(0, 1),
            projection_shift=base.projection_shift + rng.uniform(0, 0.1),
        )
        assert compute_confidence(worse, CP) <= c0 + 1e-12


def test_no_sources_zero() -> None:
    assert compute_confidence(inputs(n_sources=0), CP) == 0.0


def test_breakdown_has_all_factors() -> None:
    b = confidence_breakdown(inputs(), CP)
    assert set(b) == {"agree", "spread", "stale", "mapping", "shift", "sources", "confidence"}


def test_mapping_factor_ordering() -> None:
    verified = mapping_factor(row("1", kalshi="K"), [Semantics.PARTY], CP)
    auto = mapping_factor(row("1", kalshi="K", status=MappingStatus.AUTO), [Semantics.PARTY], CP)
    rejected = mapping_factor(
        row("1", kalshi="K", status=MappingStatus.REJECTED), [Semantics.PARTY], CP
    )
    candidate = mapping_factor(row("1", kalshi="K"), [Semantics.CANDIDATE], CP)
    unknown = mapping_factor(row("1", kalshi="K"), [None], CP)
    flagged = mapping_factor(row("1", kalshi="K", third_party=True), [Semantics.PARTY], CP)
    fusion = mapping_factor(row("1", kalshi="K", fusion=True), [Semantics.PARTY], CP)
    fusion_cand = mapping_factor(row("1", kalshi="K", fusion=True), [Semantics.CANDIDATE], CP)
    assert verified == 1.0
    assert verified > auto > rejected == 0.0
    assert verified > candidate and verified > unknown and verified > flagged
    assert fusion > fusion_cand
    assert fusion_cand < candidate


def test_only_used_semantics_count() -> None:
    r = row("1", kalshi="K", poly="P", poly_semantics=Semantics.CANDIDATE)
    only_kalshi = compute_race([r], quotes_map([kq("K", 0.49, 0.51)]), NOW, BP, CP)
    assert only_kalshi["1"].confidence == pytest.approx(CP.single_source_factor)


def test_coupled_leg_inherits_weaker_mapping() -> None:
    d = row("1", Party.DEM, kalshi="KD", poly="PD", status=MappingStatus.AUTO)
    r = row("2", Party.REP, kalshi="KR", poly="PR", status=MappingStatus.AUTO,
            third_party=True)
    qs = quotes_map(
        [kq("KD", 0.59, 0.61), pq("PD", 0.59, 0.61), kq("KR", 0.49, 0.51), pq("PR", 0.49, 0.51)]
    )
    fvs = compute_race([d, r], qs, NOW, BP, CP)
    # D (no flags) is coupled to R (third-party flag): it inherits R's weaker mapping.
    assert fvs["1"].confidence < CP.status_auto


def test_unverified_partner_does_not_move_verified_leg() -> None:
    """Review fix: a VERIFIED leg is never projected against an AUTO partner."""
    d = row("1", Party.DEM, kalshi="KD", poly="PD")
    r = row("2", Party.REP, kalshi="KR", poly="PR", status=MappingStatus.AUTO)
    # R's (unverified, here wrong-sign-looking) prices would drag D from 0.55 to ~0.50.
    qs = quotes_map(
        [kq("KD", 0.54, 0.56), pq("PD", 0.54, 0.56), kq("KR", 0.54, 0.56), pq("PR", 0.54, 0.56)]
    )
    fvs = compute_race([d, r], qs, NOW, BP, CP)
    assert fvs["1"].p == pytest.approx(0.55)
    assert fvs["1"].confidence >= 0.85


def test_large_projection_shift_lowers_confidence() -> None:
    d = row("1", Party.DEM, kalshi="KD", poly="PD")
    r = row("2", Party.REP, kalshi="KR", poly="PR")
    consistent = quotes_map(
        [kq("KD", 0.49, 0.51), pq("PD", 0.49, 0.51), kq("KR", 0.49, 0.51), pq("PR", 0.49, 0.51)]
    )
    broken = quotes_map(
        [kq("KD", 0.69, 0.71), pq("PD", 0.69, 0.71), kq("KR", 0.69, 0.71), pq("PR", 0.69, 0.71)]
    )
    c_ok = compute_race([d, r], consistent, NOW, BP, CP)["1"].confidence
    c_bad = compute_race([d, r], broken, NOW, BP, CP)["1"].confidence
    assert c_ok >= 0.85
    assert c_bad < 0.5
