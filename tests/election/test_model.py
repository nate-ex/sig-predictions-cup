"""Race model: count/prior blend, late-count shift, runoff, RCV, plurality."""

from __future__ import annotations

import pytest

from sigcup.core.models import Office
from sigcup.data.race_flags import RaceFlags
from sigcup.election.model import ModelConfig, PreElectionPrior, RaceModel, fat_tail_cdf
from sigcup.election.national import SwingEstimate
from sigcup.election.rcv import simulate_plurality, simulate_rcv
from sigcup.election.results import race_key
from tests.election.helpers import SEN_GA, SEN_PA, flat_priors, res


def test_no_count_is_prior_only() -> None:
    m = RaceModel(flat_priors())
    pr = m.project(SEN_PA, None, PreElectionPrior(3.0, 5.0))
    assert pr.method == "prior" and pr.count_weight == 0
    assert pr.p_d == pytest.approx(fat_tail_cdf(3.0, 5.0, m.cfg))
    flat = m.project(SEN_PA, None, None)
    assert flat.p_d == pytest.approx(0.5)


def test_tiny_count_ignored() -> None:
    m = RaceModel(flat_priors())
    pr = m.project(SEN_PA, res(d=200, r=10, expected=1_000_000), PreElectionPrior(-5.0, 5.0))
    assert pr.method == "prior" and pr.p_d < 0.5


def test_late_count_lean_moves_projection() -> None:
    m = RaceModel(flat_priors(state_rows={"PA": 20.0}))
    r = res(d=4800, r=5200, expected=20_000)  # R+4 at 50% counted
    pr = m.project(SEN_PA, r)
    assert pr.current_margin_d == pytest.approx(-4.0)
    # count estimate -4 + 0.5*20 = +6, blended with a flat prior
    assert pr.projected_margin_d > 3.0
    assert pr.p_d > 0.6
    assert pr.lean_used == 20.0


def test_uncertainty_shrinks_with_count() -> None:
    m = RaceModel(flat_priors(sd=12.0))
    sds = [
        m.project(SEN_PA, res(d=int(n * 0.52), r=int(n * 0.48), expected=100_000)).sd
        for n in (5_000, 30_000, 70_000, 99_000)
    ]
    assert sds == sorted(sds, reverse=True)
    done = m.project(SEN_PA, res(d=52_000, r=48_000, expected=100_500))
    assert done.counted_fraction > 0.99
    assert done.p_d > 0.99


def test_count_above_expected_is_not_treated_as_final() -> None:
    m = RaceModel(flat_priors(sd=12.0))
    over = m.project(SEN_PA, res(d=52_500, r=52_500 - 2_000, expected=100_000))  # 103%
    assert over.counted_fraction == pytest.approx(0.97)
    assert over.sd > 1.0  # not collapsed to sd_floor
    assert any("stale" in n for n in over.notes)


def test_fat_tail_less_confident_than_normal() -> None:
    cfg = ModelConfig()
    from statistics import NormalDist

    assert fat_tail_cdf(3.0, 1.0, cfg) < NormalDist().cdf(3.0)
    assert fat_tail_cdf(0.0, 1.0, cfg) == pytest.approx(0.5)


def test_precinct_fallback_when_no_expected_vote() -> None:
    m = RaceModel(flat_priors())
    pr = m.project(SEN_PA, res(d=5500, r=4500, expected=None, reporting_pct=100.0))
    assert pr.counted_fraction == pytest.approx(0.85)
    assert any("precincts" in n for n in pr.notes)


def test_national_factor_shifts_prior() -> None:
    m = RaceModel(flat_priors())
    base = m.project(SEN_PA, None, PreElectionPrior(1.0, 5.0))
    red = m.project(
        SEN_PA,
        None,
        PreElectionPrior(1.0, 5.0),
        SwingEstimate(swing_d=-4.0, se=1.0, n_units=5, n_states=3),
    )
    assert red.projected_margin_d < base.projected_margin_d
    assert red.sd < base.sd


def test_from_probability_inverts() -> None:
    p = PreElectionPrior.from_probability(0.8, sd=5.0)
    assert fat_tail_cdf(p.margin_d, 5.0, ModelConfig(tail_weight=0.0)) == pytest.approx(
        0.8, abs=1e-6
    )


def test_ga_runoff_probability_and_eventual_value() -> None:
    m = RaceModel(flat_priors(sd=4.0))
    # 99% counted, D 49.0 / R 48.5 / Lib 2.5 -> nobody near 50%: runoff very likely
    pr = m.project(SEN_GA, res(SEN_GA, d=49_000, r=48_500, o=2_500, expected=100_500))
    assert pr.method == "runoff"
    assert pr.p_no_winner_on_night > 0.9
    assert 0.45 < pr.p_d < 0.65  # eventual-winner value, not the majority value
    # clear majority: no runoff
    clear = m.project(SEN_GA, res(SEN_GA, d=56_000, r=43_000, o=1_000, expected=100_000))
    assert clear.p_no_winner_on_night < 0.01 and clear.p_d > 0.99


def test_vt_governor_majority_rule() -> None:
    m = RaceModel(flat_priors(sd=4.0))
    vt = race_key(Office.GOVERNOR, "VT")
    pr = m.project(vt, res(vt, d=30_000, r=65_000, o=5_000, expected=100_000))
    assert pr.method == "runoff" and pr.p_r > 0.99


def test_rcv_race_uses_simulation() -> None:
    me2 = race_key(Office.HOUSE, "ME", 2)
    m = RaceModel(flat_priors(sd=4.0))
    # Alaska-2022-like: D 46, R1 31, R2 23 (all counted) -> RCV transfers decide
    r = res(
        me2,
        candidates={"Dem": ("D", 46_000), "Rep1": ("R", 31_000), "Rep2": ("R", 23_000)},
        expected=100_000,
    )
    pr = m.project(me2, r)
    assert pr.method == "rcv"
    assert pr.p_d + pr.p_r == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < pr.p_d < 1.0


def test_three_way_plurality() -> None:
    mi = race_key(Office.GOVERNOR, "MI")
    m = RaceModel(flat_priors(sd=4.0), flags={mi: RaceFlags(third_party=True)})
    r = res(
        mi,
        candidates={"Benson": ("D", 40_000), "James": ("R", 38_000), "Duggan": ("I", 22_000)},
        expected=100_000,
    )
    pr = m.project(mi, r)
    assert pr.method == "plurality"
    assert set(pr.p_win) == {"D", "R", "I"}
    assert pr.p_win["I"] < 0.01


def test_simulate_rcv_majority_in_round_one() -> None:
    out = simulate_rcv(
        {"a": 0.6, "b": 0.3, "c": 0.1}, {"a": "D", "b": "R", "c": "O"}, share_sd=0.01, n_sims=500
    )
    assert out.p_win_candidate["a"] == 1.0
    assert out.p_decided_round1 == 1.0


def test_simulate_rcv_same_party_transfer_flips_leader() -> None:
    # R leads D1 on first round; D2 eliminated, 55% to D1 vs 25% cross to R -> D favored
    out = simulate_rcv(
        {"R": 0.42, "D1": 0.38, "D2": 0.20},
        {"R": "R", "D1": "D", "D2": "D"},
        share_sd=0.005,
        n_sims=1000,
    )
    assert out.p_win_party["D"] > 0.7
    assert out.p_decided_round1 == 0.0


def test_simulate_rcv_cross_party_transfers_apply_with_same_party_present() -> None:
    # Alaska-like: D 46, R2 40, R1 14. R1's ballots: 55% R2 (+7.7), 25% D (+3.5) ->
    # D 49.5 vs R2 47.7 => D favored. (Same-party-only transfers would give R2 the win.)
    out = simulate_rcv(
        {"D": 0.46, "R2": 0.40, "R1": 0.14},
        {"D": "D", "R2": "R", "R1": "R"},
        share_sd=0.003,
        n_sims=2000,
    )
    assert out.p_win_party["D"] > 0.6


def test_simulate_plurality_deterministic_seed() -> None:
    a = simulate_plurality({"x": 0.5, "y": 0.5}, {"x": "D", "y": "R"}, n_sims=200, seed=3)
    b = simulate_plurality({"x": 0.5, "y": 0.5}, {"x": "D", "y": "R"}, n_sims=200, seed=3)
    assert a == b
