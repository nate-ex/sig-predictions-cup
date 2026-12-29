"""Late-count priors: builder math, lookup, round-trip, committed table."""

from __future__ import annotations

from pathlib import Path

import pytest

from sigcup.election.priors import (
    DEFAULT_PRIORS_PATH,
    LateCountPrior,
    LateCountPriors,
    Snapshot,
    build_priors,
    race_leans,
)


def _race(
    final_margin: float, early_margin: float, c: float, total: int = 100_000
) -> list[Snapshot]:
    def snap(m: float, votes: int, ts: str) -> Snapshot:
        d = votes * (1 + m / 100) / 2
        return Snapshot(ts, votes, d, votes - d)

    return [
        snap(early_margin, int(total * c), "2024-11-06T01:00:00Z"),
        snap(final_margin, total, "2024-11-12T00:00:00Z"),
    ]


def test_race_lean_definition() -> None:
    # 60% counted at D+0, final D+4 -> remaining 40% must have been D+10: lean = +10
    leans = race_leans(_race(4.0, 0.0, 0.6))
    assert len(leans) == 1
    assert next(iter(leans.values())) == pytest.approx(10.0, abs=0.01)


def test_build_and_lookup_with_fallback() -> None:
    series = {(2024, "CA", "House", i, False): _race(4.0, 0.0, 0.6) for i in range(1, 6)} | {
        (2024, "FL", "House", 1, False): _race(-1.0, 0.0, 0.6)
    }
    pri = build_priors(series, shrink_k=0.0)
    ca = pri.lookup("CA", 0.6)
    assert ca.lean_d == pytest.approx(10.0, abs=0.01)
    assert ca.n_races == 5
    # bucket with no CA data falls back to national
    assert pri.lookup("CA", 0.1).state == "*"
    assert pri.lookup("ZZ", 0.6).state == "*"


def test_exclude_years_and_weights() -> None:
    series = {
        (2020, "AZ", "House", 1, False): _race(-5.0, 0.0, 0.6),  # lean -12.5
        (2024, "AZ", "House", 1, False): _race(2.0, 0.0, 0.6),  # lean +5
    }
    only24 = build_priors(series, exclude_years=[2020], shrink_k=0.0)
    assert only24.lookup("AZ", 0.6).lean_d == pytest.approx(5.0, abs=0.01)
    w = build_priors(series, year_weights={2024: 3.0, 2020: 1.0}, shrink_k=0.0)
    assert w.lookup("AZ", 0.6).lean_d == pytest.approx((3 * 5 - 12.5) / 4, abs=0.01)


def test_requires_national_rows() -> None:
    with pytest.raises(ValueError):
        LateCountPriors([LateCountPrior("CA", 0, 1, 1, 1)])


def test_round_trip(tmp_path: Path) -> None:
    pri = LateCountPriors([LateCountPrior("*", 0.0, 1.0, 1.5, 5.0, manual_adj_d=0.5, note="x")])
    p = tmp_path / "p.csv"
    pri.save(p)
    back = LateCountPriors.load(p)
    row = back.lookup("NV", 0.99)
    assert row.effective_lean == pytest.approx(2.0)
    assert row.note == "x"


def test_committed_table_loads_and_is_sane() -> None:
    pri = LateCountPriors.load(DEFAULT_PRIORS_PATH)
    assert len(pri.states()) >= 45
    for st in ("CA", "AZ", "NV", "PA", "WI", "GA", "ME", "AK"):
        for c in (0.01, 0.3, 0.6, 0.9, 0.99, 1.0):
            row = pri.lookup(st, c)
            assert row.count_lo <= c <= row.count_hi + 1e-9
            assert row.lean_sd >= 2.0
            assert abs(row.lean_d) <= 40.0
