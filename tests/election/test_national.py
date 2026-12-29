"""National swing estimator and county baselines."""

from __future__ import annotations

import math

import pytest

from sigcup.core.models import Office
from sigcup.election.national import (
    TONMCG_2024,
    CountyBaseline,
    SwingEstimate,
    SwingObservation,
    apply_to_prior,
    estimate_swing,
    load_tonmcg_baseline,
    observations_from_counties,
    posterior_national,
)
from sigcup.election.results import CountyResult, RaceResult, race_key
from tests.election.helpers import T0


def test_estimate_swing_two_level() -> None:
    obs = [
        SwingObservation("a", "IN", 0.0, -4.0, 1.0),
        SwingObservation("b", "IN", 0.0, -6.0, 1.0),
        SwingObservation("c", "KY", 10.0, 7.0, 1.0),
    ]
    est = estimate_swing(obs, tau_unit=2.0, tau_state=3.0)
    assert est is not None
    assert est.n_states == 2 and est.n_units == 3
    assert est.by_state["IN"] == pytest.approx(-5.0)
    assert -5.0 < est.swing_d < -3.0
    assert est.se < 3.0
    assert estimate_swing([]) is None
    assert estimate_swing(obs, min_states=3) is None


def test_more_states_shrink_se() -> None:
    one = estimate_swing([SwingObservation("a", "IN", 0, -3, 1)], tau_unit=0)
    many = estimate_swing(
        [SwingObservation(s, s, 0, -3, 1) for s in ("IN", "KY", "FL", "GA")], tau_unit=0
    )
    assert one is not None and many is not None
    assert many.se < one.se
    assert many.swing_d == pytest.approx(-3.0)


def test_posterior_and_apply() -> None:
    est = SwingEstimate(swing_d=-4.0, se=2.75, n_units=1, n_states=1)
    m, sd = posterior_national(est, prior_sd=2.75)
    assert m == pytest.approx(-2.0) and sd == pytest.approx(2.75 / math.sqrt(2))
    mu, s = apply_to_prior(2.0, 5.5, est)
    assert mu == pytest.approx(0.0)
    assert s < 5.5
    assert apply_to_prior(2.0, 5.5, None) == (2.0, 5.5)
    assert apply_to_prior(2.0, 5.5, est, loading=0.0) == (2.0, 5.5)


def test_observations_from_counties() -> None:
    base = {
        "21001": CountyBaseline("21001", "KY", "A", -40.0, 10_000),
        "21003": CountyBaseline("21003", "KY", "B", 20.0, 10_000),
    }
    rr = RaceResult(
        race=race_key(Office.SENATE, "KY"),
        timestamp=T0,
        source="t",
        total_votes=20_000,
        counties=[
            CountyResult(
                fips="21001",
                name="A",
                votes_by_party={"D": 2800, "R": 7200},
                total_votes=10_000,
                expected_votes=10_000,
            ),
            CountyResult(
                fips="21003",
                name="B",
                votes_by_party={"D": 1000, "R": 1000},
                total_votes=2_000,
                expected_votes=10_000,
            ),
        ],
    )
    # state baseline -10; race expected -10 => uniform shift 0
    obs = observations_from_counties(rr, base, race_expected_margin_d=-10.0)
    assert [o.unit for o in obs] == ["21001"]  # B only 20% counted
    assert obs[0].surprise == pytest.approx(-44.0 + 40.0)


@pytest.mark.skipif(not TONMCG_2024.exists(), reason="research data not present")
def test_tonmcg_baseline_loads() -> None:
    b = load_tonmcg_baseline()
    assert len(b) > 3000
    assert b["01001"].state == "AL" and b["01001"].baseline_margin_d < -40
