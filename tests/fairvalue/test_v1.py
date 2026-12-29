"""FV v1: calibration stretch, model blend, confidence effects, backward compatibility."""

from __future__ import annotations

import itertools
import math
import random
from datetime import timedelta

import pytest

from sigcup.core.bus import EventBus
from sigcup.core.clock import FakeClock
from sigcup.core.models import MappingStatus, Office, Party
from sigcup.fairvalue.blend import (
    BlendParams,
    ModelConsensus,
    apply_v1,
    compute_race,
    compute_race_detailed,
    model_consensus,
)
from sigcup.fairvalue.calibration import logistic, logit, logit_blend, logit_mean, stretch
from sigcup.fairvalue.confidence import (
    ConfidenceInputs,
    ConfidenceParams,
    compute_confidence,
    confidence_breakdown,
    model_factor,
)
from sigcup.fairvalue.engine import FairValueEngine, default_blend_params
from sigcup.fairvalue.models_ingest import ModelPoint, ModelStore

from .helpers import NOW, StaticMapping, kq, pq, quotes_map, row

V0 = BlendParams(stretch_k=1.0)
V1 = BlendParams()  # k = 1.25
CP = ConfidenceParams()


def mp(
    p: float,
    party: Party = Party.DEM,
    *,
    model: str = "m1",
    state: str = "TX",
    office: Office = Office.SENATE,
    district: int | None = None,
    age_h: float = 1.0,
) -> ModelPoint:
    return ModelPoint(
        model, office, state, district, party, p, NOW - timedelta(hours=age_h), "t.csv"
    )


def store(*pts: ModelPoint) -> ModelStore:
    return ModelStore.from_points(pts)


# ---------------------------------------------------------------- stretch math


def test_default_k_is_1_25() -> None:
    assert BlendParams().stretch_k == 1.25


def test_stretch_formula() -> None:
    for p in (0.03, 0.1, 0.3, 0.5, 0.62, 0.9, 0.97):
        assert stretch(p, 1.25) == pytest.approx(1 / (1 + math.exp(-1.25 * logit(p))))
    assert stretch(0.8, 1.25) == pytest.approx(0.8498, abs=1e-4)
    assert stretch(0.2, 1.25) == pytest.approx(0.1502, abs=1e-4)


def test_stretch_k1_is_identity_bitwise() -> None:
    rng = random.Random(1)
    for _ in range(1000):
        p = rng.random()
        assert stretch(p, 1.0) == p


def test_stretch_fixed_points_symmetry_monotone() -> None:
    assert stretch(0.5, 1.25) == pytest.approx(0.5)
    xs = [0.03 + i * 0.0094 for i in range(100)]  # stays inside [0.03, 0.97]
    ys = [stretch(x, 1.25) for x in xs]
    assert all(b > a for a, b in itertools.pairwise(ys))
    for x in xs:
        assert stretch(1 - x, 1.25) == pytest.approx(1 - stretch(x, 1.25))
        # favorites up, long shots down
        if x > 0.5:
            assert stretch(x, 1.25) > x
        elif x < 0.5:
            assert stretch(x, 1.25) < x


def test_stretch_extremes_untouched_and_clamped() -> None:
    for p in (0.0, 0.001, 0.0299, 0.9701, 0.99, 1.0):
        assert stretch(p, 1.25) == p
    # big k: outputs clamped into [0.005, 0.995]
    assert stretch(0.03, 3.0) == 0.005
    assert stretch(0.97, 3.0) == 0.995
    assert stretch(float("nan"), 1.25) != stretch(float("nan"), 1.25)  # NaN passthrough


def test_logit_helpers() -> None:
    assert logistic(logit(0.37)) == pytest.approx(0.37)
    assert logit_mean([0.2]) == 0.2
    assert logit_mean([0.2, 0.8]) == pytest.approx(0.5)
    assert logit_blend(0.6, 0.9, 0.0) == 0.6
    assert logit_blend(0.6, 0.6, 0.5) == pytest.approx(0.6)
    # odds-space 50/50 of 0.5 and 0.9 is logistic(0.5 * logit(0.9))
    assert logit_blend(0.5, 0.9, 0.5) == pytest.approx(logistic(0.5 * logit(0.9)))
    with pytest.raises(ValueError):
        logit_mean([])


# ---------------------------------------------------------------- backward compatibility


def _race_quotes() -> tuple[list, dict]:  # type: ignore[type-arg]
    rows = [row("d", Party.DEM, kalshi="KD", poly="PD"), row("r", Party.REP, kalshi="KR")]
    qs = quotes_map([kq("KD", 0.70, 0.72), pq("PD", 0.69, 0.73, vol=5000.0), kq("KR", 0.30, 0.32)])
    return rows, qs


def test_k1_no_models_equals_v0_exactly() -> None:
    rng = random.Random(7)
    for _ in range(200):
        a = round(rng.uniform(0.01, 0.95), 2)
        b = round(rng.uniform(0.01, 0.95), 2)
        rows = [row("d", Party.DEM, kalshi="KD", poly="PD"), row("r", Party.REP, kalshi="KR")]
        qs = quotes_map(
            [kq("KD", a, a + 0.02), pq("PD", a, a + 0.03), kq("KR", b, b + 0.04, vol=None)]
        )
        new = compute_race(rows, qs, NOW, V0, CP)
        # empty model store must behave exactly like no store
        new2 = compute_race(rows, qs, NOW, V0, CP, models=store())
        for eid in new:
            assert new[eid] == new2[eid]
        # the v0 pipeline is reproduced: p = projection of the raw market legs
        _, det = compute_race_detailed(rows, qs, NOW, V0, CP)
        for eid, d in det.items():
            assert d.p_stretched == d.p_market == d.p_blend
            assert d.p_final == new[eid].p
            assert d.stretch_k == 1.0


def test_no_models_v1_is_stretched_market_then_projected() -> None:
    rows, qs = _race_quotes()
    fvs, det = compute_race_detailed(rows, qs, NOW, V1, CP)
    for eid in ("d", "r"):
        assert det[eid].p_stretched == pytest.approx(stretch(det[eid].p_market, 1.25))
        assert det[eid].p_model is None
    assert fvs["d"].p + fvs["r"].p == pytest.approx(1.0)
    assert fvs["d"].p > 0.74  # 0.71 favorite stretched upward (~0.744)


def test_projection_after_stretch_sums_to_one() -> None:
    rng = random.Random(3)
    for _ in range(300):
        a = round(rng.uniform(0.01, 0.96), 2)
        b = round(rng.uniform(0.01, 0.96), 2)
        rows = [row("d", Party.DEM, kalshi="KD"), row("r", Party.REP, poly="PR")]
        qs = quotes_map([kq("KD", a, a + 0.02), pq("PR", b, b + 0.03)])
        fvs = compute_race(rows, qs, NOW, V1, CP)
        assert fvs["d"].p + fvs["r"].p == pytest.approx(1.0)
        assert 0.0 <= fvs["d"].p <= 1.0 and 0.0 <= fvs["r"].p <= 1.0


def test_projection_shift_measured_from_stretched_value() -> None:
    # Consistent legs (0.71 / 0.29): the stretch moves both legs symmetrically, so the
    # projection barely moves anything and confidence must not drop vs v0.
    rows = [
        row("d", Party.DEM, kalshi="KD", poly="PD"),
        row("r", Party.REP, kalshi="KR", poly="PR"),
    ]
    qs = quotes_map(
        [kq("KD", 0.70, 0.72), pq("PD", 0.70, 0.72), kq("KR", 0.28, 0.30), pq("PR", 0.28, 0.30)]
    )
    v0 = compute_race(rows, qs, NOW, V0, CP)
    v1 = compute_race(rows, qs, NOW, V1, CP)
    assert v1["d"].confidence == pytest.approx(v0["d"].confidence)
    assert v1["d"].p > v0["d"].p


def test_sources_and_input_ts_unchanged_by_v1() -> None:
    rows, qs = _race_quotes()
    v0 = compute_race(rows, qs, NOW, V0, CP)
    v1 = compute_race(rows, qs, NOW, V1, CP, models=store(mp(0.8)))
    for eid in v0:
        assert v1[eid].sources == v0[eid].sources
        assert v1[eid].source_disagreement == v0[eid].source_disagreement
        assert v1[eid].input_ts == v0[eid].input_ts


# ---------------------------------------------------------------- model blend


def test_model_weights_full_reduced_stale_ignored() -> None:
    r = row("d", Party.DEM, kalshi="KD")
    # two fresh models: 50/50, average in logit space
    c = model_consensus(r, store(mp(0.6, model="a"), mp(0.8, model="b")), NOW, V1)
    assert c is not None and c.weight == 0.5 and c.n_models == 2
    assert c.p == pytest.approx(logit_mean([0.6, 0.8]))
    # one fresh model: 70/30
    c = model_consensus(r, store(mp(0.6)), NOW, V1)
    assert c is not None and c.weight == 0.3
    # two models, one stale (> 48 h): reduced weight, both averaged
    c = model_consensus(r, store(mp(0.6, model="a"), mp(0.8, model="b", age_h=60)), NOW, V1)
    assert c is not None and c.weight == 0.3 and c.n_models == 2 and c.n_fresh == 1
    # three models, two fresh: only the fresh pair at full weight
    c = model_consensus(
        r, store(mp(0.6, model="a"), mp(0.7, model="b"), mp(0.1, model="c", age_h=60)), NOW, V1
    )
    assert c is not None and c.weight == 0.5 and c.n_models == 2
    # older than 7 days: ignored
    assert model_consensus(r, store(mp(0.6, age_h=24 * 8)), NOW, V1) is None
    # other party / race: no match
    assert model_consensus(r, store(mp(0.6, Party.REP)), NOW, V1) is None
    assert model_consensus(r, store(mp(0.6, state="AZ")), NOW, V1) is None


def test_market_model_blend_in_odds_space() -> None:
    r = row("d", Party.DEM, kalshi="KD")
    qs = quotes_map([kq("KD", 0.49, 0.51)])
    params = BlendParams(stretch_k=1.0)
    fvs, det = compute_race_detailed(
        [r], qs, NOW, params, CP, models=store(mp(0.7, model="a"), mp(0.7, model="b"))
    )
    assert det["d"].p_blend == pytest.approx(logistic(0.5 * logit(0.5) + 0.5 * logit(0.7)))
    assert fvs["d"].p == pytest.approx(det["d"].p_blend)
    fvs, det = compute_race_detailed([r], qs, NOW, params, CP, models=store(mp(0.7)))
    assert det["d"].p_blend == pytest.approx(logistic(0.3 * logit(0.7)))


def test_stretch_k_capped_when_model_disagrees() -> None:
    m = ModelConsensus(p=0.85, weight=0.3, n_models=1, n_fresh=1, oldest_age_s=0.0, models=())
    v = apply_v1(0.70, m, V1)  # gap 0.15 > 0.10
    assert v.k == 1.15
    assert v.p_stretched == pytest.approx(stretch(v.p_blend, 1.15))
    m2 = ModelConsensus(p=0.75, weight=0.3, n_models=1, n_fresh=1, oldest_age_s=0.0, models=())
    assert apply_v1(0.70, m2, V1).k == 1.25
    # cap never raises a smaller configured k
    assert apply_v1(0.70, m, BlendParams(stretch_k=1.0)).k == 1.0
    assert apply_v1(0.70, None, V1).k == 1.25


def test_model_complement_for_partner_leg() -> None:
    rows, qs = _race_quotes()
    fvs, det = compute_race_detailed(rows, qs, NOW, V1, CP, models=store(mp(0.8)))
    assert det["r"].model_complement and det["r"].p_model == pytest.approx(0.2)
    assert not det["d"].model_complement
    assert fvs["d"].p + fvs["r"].p == pytest.approx(1.0)
    # no complement in an at-most-one (third-party) race
    rows3 = [
        row("d", Party.DEM, kalshi="KD", third_party=True),
        row("r", Party.REP, kalshi="KR", third_party=True),
    ]
    qs3 = quotes_map([kq("KD", 0.40, 0.42), kq("KR", 0.30, 0.32)])
    _, det3 = compute_race_detailed(rows3, qs3, NOW, V1, CP, models=store(mp(0.5)))
    assert det3["r"].p_model is None


def test_model_alone_never_creates_fair_value() -> None:
    r = row("d", Party.DEM, kalshi="KD")
    assert compute_race([r], {}, NOW, V1, CP, models=store(mp(0.6))) == {}


def test_house_district_and_rejected_rows() -> None:
    r = row("h", Party.REP, office=Office.HOUSE, state="AZ", kalshi="K")
    r = r.model_copy(update={"district": 6})
    qs = quotes_map([kq("K", 0.55, 0.57)])
    pts = store(mp(0.70, Party.REP, office=Office.HOUSE, state="AZ", district=6))
    _, det = compute_race_detailed([r], qs, NOW, V1, CP, models=pts)
    assert det["h"].p_model == pytest.approx(0.70)
    pts2 = store(mp(0.70, Party.REP, office=Office.HOUSE, state="AZ", district=7))
    _, det2 = compute_race_detailed([r], qs, NOW, V1, CP, models=pts2)
    assert det2["h"].p_model is None
    rej = row("x", Party.DEM, kalshi="K", status=MappingStatus.REJECTED)
    assert compute_race([rej], qs, NOW, V1, CP, models=store(mp(0.6))) == {}


# ---------------------------------------------------------------- confidence


def test_model_factor_shape() -> None:
    assert model_factor(None, True, CP) == 1.0
    assert model_factor(0.01, True, CP) == pytest.approx(1.10)
    assert model_factor(0.01, False, CP) == 1.0  # stale model: no boost
    assert model_factor(0.065, True, CP) == pytest.approx(1.05)
    assert model_factor(0.10, True, CP) == pytest.approx(1.0)
    assert model_factor(0.1001, True, CP) == pytest.approx(0.85, abs=1e-3)
    assert model_factor(0.175, False, CP) == pytest.approx(0.675)
    assert model_factor(0.40, True, CP) == pytest.approx(0.5)


def test_confidence_boost_and_penalty_end_to_end() -> None:
    r = row("d", Party.DEM, kalshi="KD")  # single source: v0 confidence 0.75
    qs = quotes_map([kq("KD", 0.59, 0.61)])
    base = compute_race([r], qs, NOW, V1, CP)["d"].confidence
    agree = compute_race([r], qs, NOW, V1, CP, models=store(mp(0.61)))["d"].confidence
    off = compute_race([r], qs, NOW, V1, CP, models=store(mp(0.80)))["d"].confidence
    assert base == pytest.approx(0.75)
    assert agree == pytest.approx(0.825)
    assert off < base * 0.86


def test_boost_never_lifts_blocked_or_above_one() -> None:
    blocked = ConfidenceInputs(
        n_sources=2, disagreement=0.12, effective_spread=0.01, newest_age_s=1.0,
        mapping_factor=1.0, model_gap=0.0, model_fresh=True,
    )  # fmt: skip
    assert compute_confidence(blocked, CP) <= CP.blocked_ceiling
    perfect = ConfidenceInputs(
        n_sources=2, disagreement=0.0, effective_spread=0.01, newest_age_s=1.0,
        mapping_factor=1.0, model_gap=0.0, model_fresh=True,
    )  # fmt: skip
    assert compute_confidence(perfect, CP) == 1.0


def test_breakdown_keys_unchanged_without_model() -> None:
    inp = ConfidenceInputs(
        n_sources=1, disagreement=None, effective_spread=0.02, newest_age_s=1.0,
        mapping_factor=1.0,
    )  # fmt: skip
    assert "model" not in confidence_breakdown(inp, CP)


# ---------------------------------------------------------------- engine


def test_engine_env_k_and_model_reload(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("SIGCUP_FV_STRETCH_K", "1.25")
    assert default_blend_params().stretch_k == 1.25
    monkeypatch.setenv("SIGCUP_FV_STRETCH_K", "banana")
    assert default_blend_params().stretch_k == 1.25  # invalid -> default
    monkeypatch.setenv("SIGCUP_FV_STRETCH_K", "1.0")
    assert default_blend_params().stretch_k == 1.0

    clock = FakeClock(NOW)
    rows = [row("d", Party.DEM, kalshi="KD")]
    eng = FairValueEngine(
        EventBus(), StaticMapping(rows), clock=clock, blend_params=V1,
        models=ModelStore(tmp_path),
    )  # fmt: skip
    eng.on_quote(kq("KD", 0.59, 0.61))
    fv0 = eng.get("d")
    assert fv0 is not None and eng.detail("d") is not None
    assert eng.detail("d").p_model is None  # type: ignore[union-attr]
    assert eng.reload_models() is False  # nothing changed

    (tmp_path / "sb_2026-10-01.csv").write_text(
        "race,dem_win_prob,rep_win_prob\nTX Senate,0.70,0.30\n"
    )
    assert eng.reload_models() is True
    d = eng.detail("d")
    assert d is not None and d.p_model == pytest.approx(0.70)
    fv1 = eng.get("d")
    assert fv1 is not None and fv1.p > fv0.p


def test_engine_models_none_and_default_disabled() -> None:
    # conftest sets SIGCUP_FORECAST_DIR="" -> default store disabled
    eng = FairValueEngine(EventBus(), StaticMapping([]), clock=FakeClock(NOW))
    assert eng.models is None
    assert eng.reload_models() is False
