from __future__ import annotations

import math
import random

import pytest

from sigcup.core.models import MappingStatus, Party, Semantics, Source
from sigcup.fairvalue.blend import (
    BlendParams,
    RaceMode,
    blend_leg,
    compute_race,
    estimate_source,
    group_by_race,
    liquidity_factor,
    project_pair,
    race_mode,
    to_sig_terms,
    venue_weights,
)
from sigcup.fairvalue.confidence import ConfidenceParams

from .helpers import NOW, kq, pq, quotes_map, row

BP = BlendParams(stretch_k=1.0)  # v0 numbers (FV v1 stretch tested in test_v1.py)
CP = ConfidenceParams()


# ---------------------------------------------------------------- sign inversion


def test_sign_inversion_swaps_bid_and_ask() -> None:
    assert to_sig_terms(0.40, 0.44, 0.42, -1) == pytest.approx((0.56, 0.60, 0.58))
    assert to_sig_terms(0.40, 0.44, 0.42, 1) == (0.40, 0.44, 0.42)
    assert to_sig_terms(None, 0.44, None, -1) == (pytest.approx(0.56), None, None)


def test_estimate_inverted_source_mid_and_spread() -> None:
    e = estimate_source(kq("K", 0.40, 0.44), -1, Semantics.PARTY, NOW, BP)
    assert e is not None
    assert e.p == pytest.approx(0.58)
    assert e.spread == pytest.approx(0.04)
    assert not e.used_last_trade


def test_inverted_row_end_to_end() -> None:
    r = row("1", kalshi="K", kalshi_sign=-1)
    fvs = compute_race([r], quotes_map([kq("K", 0.30, 0.32)]), NOW, BP, CP)
    assert fvs["1"].p == pytest.approx(0.69)
    assert fvs["1"].sources[0].p == pytest.approx(0.69)


def test_sanitize_in_external_terms_before_inversion() -> None:
    # Kalshi yes_bid=0 means "no bid": must not become an ask of 1.0 that looks real.
    e = estimate_source(kq("K", 0.0, 0.05, last=0.03), -1, Semantics.PARTY, NOW, BP)
    assert e is not None and e.used_last_trade
    assert e.p == pytest.approx(0.97)


def test_crossed_book_ignored() -> None:
    e = estimate_source(kq("K", 0.50, 0.45, last=0.47), 1, Semantics.PARTY, NOW, BP)
    assert e is not None and e.used_last_trade and e.p == pytest.approx(0.47)


# ---------------------------------------------------------------- mid vs last trade


def test_mid_used_when_tight_and_traded() -> None:
    e = estimate_source(kq("K", 0.50, 0.54, last=0.10), 1, None, NOW, BP)
    assert e is not None and not e.used_last_trade and e.p == pytest.approx(0.52)


def test_wide_spread_falls_back_to_last() -> None:
    e = estimate_source(kq("K", 0.40, 0.50, last=0.47), 1, None, NOW, BP)
    assert e is not None and e.used_last_trade and e.p == pytest.approx(0.47)


def test_spread_exactly_at_threshold_uses_mid() -> None:
    e = estimate_source(kq("K", 0.40, 0.48, last=0.10), 1, None, NOW, BP)
    assert e is not None and not e.used_last_trade


def test_not_traded_in_24h_tight_book_uses_mid_at_reduced_weight() -> None:
    e = estimate_source(kq("K", 0.50, 0.52, last=0.49, traded_ago_s=25 * 3600), 1, None, NOW, BP)
    fresh = estimate_source(kq("K", 0.50, 0.52, last=0.49), 1, None, NOW, BP)
    assert e is not None and fresh is not None and not e.used_last_trade
    assert e.p == pytest.approx(0.51)
    assert e.raw_weight == pytest.approx(fresh.raw_weight * BP.untraded_mid_weight)


def test_wide_book_falls_back_to_last_trade() -> None:
    e = estimate_source(kq("K", 0.40, 0.60, last=0.49), 1, None, NOW, BP)
    assert e is not None and e.used_last_trade and e.p == pytest.approx(0.49)


def test_unknown_trade_time_uses_volume() -> None:
    traded = estimate_source(kq("K", 0.5, 0.52, last=0.4, traded_ago_s=None), 1, None, NOW, BP)
    assert traded is not None and not traded.used_last_trade
    quiet = estimate_source(
        kq("K", 0.5, 0.52, last=0.4, traded_ago_s=None, vol=0.0), 1, None, NOW, BP
    )
    assert quiet is not None and not quiet.used_last_trade
    assert quiet.raw_weight < traded.raw_weight


def test_neither_mid_nor_last_is_unusable() -> None:
    assert estimate_source(kq("K", 0.3, 0.6, last=None), 1, None, NOW, BP) is None
    assert estimate_source(kq("K", None, None, last=None), 1, None, NOW, BP) is None


def test_last_trade_fallback_weight() -> None:
    mid = estimate_source(kq("K", 0.50, 0.58, last=0.5), 1, None, NOW, BP)
    last = estimate_source(kq("K", 0.40, 0.60, last=0.5), 1, None, NOW, BP)
    assert mid is not None and last is not None
    # Same effective spread (0.08 proxy) and liquidity: weight differs only by the factor.
    assert last.effective_spread == pytest.approx(0.20)
    no_book = estimate_source(kq("K", None, None, last=0.5), 1, None, NOW, BP)
    assert no_book is not None
    assert no_book.raw_weight == pytest.approx(mid.raw_weight * BP.last_trade_weight)


# ---------------------------------------------------------------- staleness of inputs


def test_too_old_quote_dropped() -> None:
    assert estimate_source(kq("K", 0.5, 0.52, age_s=601), 1, None, NOW, BP) is None
    assert estimate_source(kq("K", 0.5, 0.52, age_s=599), 1, None, NOW, BP) is not None


def test_input_ts_is_oldest_material_input_not_computation_time() -> None:
    r = row("1", kalshi="K", poly="P")
    qs = quotes_map([kq("K", 0.50, 0.52, age_s=40), pq("P", 0.50, 0.52, age_s=5)])
    fv = compute_race([r], qs, NOW, BP, CP)["1"]
    assert fv.ts == NOW
    assert fv.age_s(NOW) == pytest.approx(40)  # both carry weight: the older one counts
    # Newer source dropped as unusable -> input_ts falls back to the older one.
    qs = quotes_map([kq("K", 0.50, 0.52, age_s=40), pq("P", 0.2, 0.6, last=None, age_s=5)])
    fv = compute_race([r], qs, NOW, BP, CP)["1"]
    assert fv.age_s(NOW) == pytest.approx(40)


def test_recomputing_old_quotes_does_not_refresh_input_ts() -> None:
    from datetime import timedelta

    r = row("1", kalshi="K")
    qs = quotes_map([kq("K", 0.50, 0.52, age_s=0)])
    later = NOW + timedelta(seconds=120)
    fv = compute_race([r], qs, later, BP, CP)["1"]
    assert fv.age_s(later) == pytest.approx(120)
    assert fv.ts == later


# ---------------------------------------------------------------- weights and cap


def test_liquidity_factor_concave_and_bounded() -> None:
    vals = [liquidity_factor(v, BP) for v in (0, 10, 100, 1_000, 10_000, 50_000, 1e7)]
    assert vals[0] == BP.liq_floor
    assert vals == sorted(vals)
    assert vals[-1] == 1.0
    assert liquidity_factor(None, BP) == BP.liq_unknown


def test_inverse_spread_squared_weighting_single_venue_pair() -> None:
    a = estimate_source(kq("A", 0.49, 0.51), 1, None, NOW, BP)
    b = estimate_source(kq("B", 0.48, 0.52), 1, None, NOW, BP)
    assert a is not None and b is not None
    assert a.raw_weight / b.raw_weight == pytest.approx(4.0)


def test_venue_cap_60_40() -> None:
    k = estimate_source(kq("K", 0.495, 0.505), 1, None, NOW, BP)  # very tight
    p = estimate_source(pq("P", 0.46, 0.54), 1, None, NOW, BP)  # wide
    assert k is not None and p is not None
    assert venue_weights([k, p], BP) == pytest.approx([0.6, 0.4])
    assert venue_weights([p, k], BP) == pytest.approx([0.4, 0.6])
    # Within the band: untouched.
    k2 = estimate_source(kq("K", 0.49, 0.51), 1, None, NOW, BP)
    p2 = estimate_source(pq("P", 0.49, 0.51), 1, None, NOW, BP)
    assert k2 is not None and p2 is not None
    assert venue_weights([k2, p2], BP) == pytest.approx([0.5, 0.5])


def test_venue_cap_property() -> None:
    rng = random.Random(7)
    for _ in range(500):
        sk, sp = rng.uniform(0.001, 0.08), rng.uniform(0.001, 0.08)
        k = estimate_source(
            kq("K", 0.5 - sk / 2, 0.5 + sk / 2, vol=rng.uniform(0, 1e6)), 1, None, NOW, BP
        )
        p = estimate_source(
            pq("P", 0.5 - sp / 2, 0.5 + sp / 2, vol=rng.uniform(0, 1e6)), 1, None, NOW, BP
        )
        assert k is not None and p is not None
        w = venue_weights([k, p], BP)
        assert sum(w) == pytest.approx(1.0)
        assert 0.4 - 1e-12 <= w[0] <= 0.6 + 1e-12


def test_cap_can_exclude_last_trade_sources() -> None:
    params = BlendParams(cap_includes_last_trade=False)
    k = estimate_source(kq("K", 0.495, 0.505), 1, None, NOW, params)
    p = estimate_source(pq("P", None, None, last=0.5), 1, None, NOW, params)
    assert k is not None and p is not None
    w = venue_weights([k, p], params)
    assert w[0] > 0.9
    assert venue_weights([k, p], BlendParams(cap_includes_last_trade=True))[0] == pytest.approx(0.6)


def test_blend_leg_mean_and_disagreement() -> None:
    r = row("1", kalshi="K", poly="P")
    k = estimate_source(kq("K", 0.49, 0.51), 1, None, NOW, BP)
    p = estimate_source(pq("P", 0.53, 0.55), 1, None, NOW, BP)
    assert k is not None and p is not None
    leg = blend_leg(r, [k, p], BP)
    assert leg is not None
    assert leg.p == pytest.approx(0.52)  # equal spreads/liquidity -> 50/50
    assert leg.disagreement == pytest.approx(0.04)
    assert blend_leg(r, [], BP) is None


# ---------------------------------------------------------------- race consistency


def test_project_sums_to_one_and_respects_weights() -> None:
    a, b = project_pair(0.55, 1.0, 0.50, 1.0, RaceMode.SUM_TO_ONE)
    assert a + b == pytest.approx(1.0)
    assert (a, b) == pytest.approx((0.525, 0.475))
    # D leg very precise (small variance): R absorbs almost the whole residual.
    a, b = project_pair(0.55, 0.01, 0.50, 1.0, RaceMode.SUM_TO_ONE)
    assert a + b == pytest.approx(1.0)
    assert a == pytest.approx(0.55 - 0.05 * 0.01 / 1.01)


def test_projection_property() -> None:
    rng = random.Random(42)
    for _ in range(2000):
        a, b = rng.random(), rng.random()
        va, vb = rng.uniform(1e-4, 10), rng.uniform(1e-4, 10)
        pa, pb = project_pair(a, va, b, vb, RaceMode.SUM_TO_ONE)
        assert pa + pb == pytest.approx(1.0)
        assert 0.0 <= pa <= 1.0 and 0.0 <= pb <= 1.0
        # Each leg moves in the direction of the residual, the less certain leg more.
        r = 1 - a - b
        if abs(r) > 1e-9:
            assert math.copysign(1, pa - a) == math.copysign(1, r) or abs(pa - a) < 1e-12
            if va > vb:
                assert abs(pa - a) >= abs(pb - b) - 1e-12
        # Idempotent.
        assert project_pair(pa, va, pb, vb, RaceMode.SUM_TO_ONE) == pytest.approx((pa, pb))


def test_projection_clamps_inputs() -> None:
    pa, pb = project_pair(1.2, 1.0, -0.1, 1.0, RaceMode.SUM_TO_ONE)
    assert (pa, pb) == pytest.approx((1.0, 0.0))
    pa, pb = project_pair(0.02, 100.0, 0.9, 0.01, RaceMode.AT_MOST_ONE, third_party_p=0.15)
    assert pa >= 0 and pb >= 0 and pa + pb == pytest.approx(0.85)


def test_third_party_only_enforces_upper_bound() -> None:
    assert project_pair(0.40, 1, 0.45, 1, RaceMode.AT_MOST_ONE) == (0.40, 0.45)
    a, b = project_pair(0.55, 1, 0.50, 1, RaceMode.AT_MOST_ONE)
    assert a + b == pytest.approx(1.0)
    a, b = project_pair(0.40, 1, 0.45, 1, RaceMode.AT_MOST_ONE, third_party_p=0.20)
    assert a + b == pytest.approx(0.80)


def test_fusion_independent_clamp_only() -> None:
    assert project_pair(0.7, 1, 0.6, 1, RaceMode.INDEPENDENT) == (0.7, 0.6)
    assert project_pair(1.3, 1, -0.2, 1, RaceMode.INDEPENDENT) == (1.0, 0.0)


def test_race_mode_selection() -> None:
    d, r = row("1", Party.DEM, kalshi="KD"), row("2", Party.REP, kalshi="KR")
    assert race_mode([d, r]) is RaceMode.SUM_TO_ONE
    assert race_mode([d]) is RaceMode.INDEPENDENT
    assert race_mode([d, row("2", Party.REP, third_party=True)]) is RaceMode.AT_MOST_ONE
    assert race_mode([d, row("2", Party.REP, rcv=True)]) is RaceMode.AT_MOST_ONE
    assert race_mode([d, row("2", Party.REP, fusion=True)]) is RaceMode.INDEPENDENT
    assert race_mode([d, row("2", Party.DEM)]) is RaceMode.INDEPENDENT
    rejected = row("2", Party.REP, status=MappingStatus.REJECTED)
    assert race_mode([d, rejected]) is RaceMode.INDEPENDENT


def test_compute_race_projects_both_legs() -> None:
    d = row("1", Party.DEM, kalshi="KD", poly="PD")
    r = row("2", Party.REP, kalshi="KR", poly="PR")
    qs = quotes_map(
        [kq("KD", 0.54, 0.56), pq("PD", 0.54, 0.56), kq("KR", 0.48, 0.50), pq("PR", 0.48, 0.50)]
    )
    fvs = compute_race([d, r], qs, NOW, BP, CP)
    assert fvs["1"].p + fvs["2"].p == pytest.approx(1.0)
    assert fvs["1"].p == pytest.approx(0.53)


def test_compute_race_third_party_leaves_low_sum() -> None:
    d = row("1", Party.DEM, kalshi="KD", third_party=True)
    r = row("2", Party.REP, kalshi="KR", third_party=True)
    qs = quotes_map([kq("KD", 0.29, 0.31), kq("KR", 0.49, 0.51)])
    fvs = compute_race([d, r], qs, NOW, BP, CP)
    assert fvs["1"].p == pytest.approx(0.30) and fvs["2"].p == pytest.approx(0.50)


def test_compute_race_fusion_both_high() -> None:
    d = row("1", Party.DEM, kalshi="KD", fusion=True)
    r = row("2", Party.REP, kalshi="KR", fusion=True)
    qs = quotes_map([kq("KD", 0.69, 0.71), kq("KR", 0.59, 0.61)])
    fvs = compute_race([d, r], qs, NOW, BP, CP)
    assert fvs["1"].p == pytest.approx(0.70) and fvs["2"].p == pytest.approx(0.60)


def test_single_party_race_no_projection() -> None:
    d = row("1", Party.DEM, kalshi="KD")
    fvs = compute_race([d], quotes_map([kq("KD", 0.69, 0.71)]), NOW, BP, CP)
    assert fvs["1"].p == pytest.approx(0.70)


def test_one_leg_without_sources_no_projection() -> None:
    d = row("1", Party.DEM, kalshi="KD")
    r = row("2", Party.REP, kalshi="KR")
    fvs = compute_race([d, r], quotes_map([kq("KD", 0.69, 0.71)]), NOW, BP, CP)
    assert set(fvs) == {"1"} and fvs["1"].p == pytest.approx(0.70)


def test_rejected_rows_skipped_and_do_not_couple() -> None:
    d = row("1", Party.DEM, kalshi="KD")
    r = row("2", Party.REP, kalshi="KR", status=MappingStatus.REJECTED)
    qs = quotes_map([kq("KD", 0.69, 0.71), kq("KR", 0.69, 0.71)])
    fvs = compute_race([d, r], qs, NOW, BP, CP)
    assert set(fvs) == {"1"} and fvs["1"].p == pytest.approx(0.70)


def test_auto_rows_get_fair_values() -> None:
    d = row("1", Party.DEM, kalshi="KD", status=MappingStatus.AUTO)
    fvs = compute_race([d], quotes_map([kq("KD", 0.69, 0.71)]), NOW, BP, CP)
    assert "1" in fvs


def test_fair_value_fields() -> None:
    r = row("1", kalshi="K", poly="P")
    fv = compute_race([r], quotes_map([kq("K", 0.49, 0.51), pq("P", 0.52, 0.54)]), NOW, BP, CP)["1"]
    assert fv.source_disagreement == pytest.approx(0.03)
    assert {s.source for s in fv.sources} == {Source.KALSHI, Source.POLYMARKET}
    assert sum(s.weight for s in fv.sources) == pytest.approx(1.0)
    assert 0.0 <= fv.confidence <= 1.0


def test_group_by_race() -> None:
    rows = [
        row("1", Party.DEM, state="TX"),
        row("2", Party.REP, state="TX"),
        row("3", Party.DEM, state="GA"),
        row("4", None, office=None),
    ]
    groups = sorted(sorted(r.sig_exchange_id for r in g) for g in group_by_race(rows))
    assert groups == [["1", "2"], ["3"], ["4"]]


def test_blended_p_always_in_unit_interval_property() -> None:
    rng = random.Random(3)
    for _ in range(1000):
        b1 = rng.random()
        a1 = min(1.0, b1 + rng.uniform(0, 0.2))
        b2 = rng.random()
        a2 = min(1.0, b2 + rng.uniform(0, 0.2))
        d = row("1", Party.DEM, kalshi="KD", kalshi_sign=rng.choice([1, -1]), poly="PD")
        r = row("2", Party.REP, kalshi="KR", poly="PR", poly_sign=rng.choice([1, -1]))
        qs = quotes_map(
            [
                kq("KD", b1, a1, last=rng.random()),
                pq("PD", b2, a2, last=rng.random()),
                kq("KR", 1 - a1, 1 - b1, last=rng.random()),
                pq("PR", b1, a1),
            ]
        )
        for fv in compute_race([d, r], qs, NOW, BP, CP).values():
            assert 0.0 <= fv.p <= 1.0
            assert 0.0 <= fv.confidence <= 1.0


def test_staleness_follows_oldest_material_source() -> None:
    k = estimate_source(kq("K", 0.49, 0.51, age_s=1), 1, None, NOW, BP)
    p = estimate_source(pq("P", 0.49, 0.51, age_s=540), 1, None, NOW, BP)
    assert k is not None and p is not None
    leg = blend_leg(row("1", kalshi="K", poly="P"), [k, p], BP)
    assert leg is not None
    assert leg.newest_age_s == pytest.approx(540)  # 9-minute-old quote sets staleness


def test_tight_untraded_book_uses_mid_at_reduced_weight() -> None:
    traded = estimate_source(kq("K", 0.933, 0.957), 1, None, NOW, BP)
    untraded = estimate_source(kq("K", 0.933, 0.957, traded_ago_s=None, vol=0.0, last=0.957),
                               1, None, NOW, BP)
    assert traded is not None and untraded is not None
    assert untraded.p == pytest.approx(0.945) and not untraded.used_last_trade
    assert untraded.raw_weight < traded.raw_weight


def test_last_trade_far_outside_book_is_ignored() -> None:
    # Live case 2026-10-01: Polymarket ME Gov D book 0.958/0.961 with last 0.045.
    wide = estimate_source(pq("P", 0.70, 0.96, last=0.045), 1, None, NOW, BP)
    assert wide is None  # book too wide for a mid, and the last trade is garbage
    ok = estimate_source(pq("P", 0.958, 0.961, last=0.045, traded_ago_s=None, vol=None),
                         1, None, NOW, BP)
    assert ok is not None and ok.p == pytest.approx(0.9595)
