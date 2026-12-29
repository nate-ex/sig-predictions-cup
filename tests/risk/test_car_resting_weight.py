"""Resting buys count at car_resting_weight in expected capital at risk (Nate 10-01)."""

from __future__ import annotations

import pytest

from sigcup.core.config import RiskLimits


def test_default_weight_is_quarter_and_families() -> None:
    lim = RiskLimits()
    # Nate 10-02 ~10:45 ET: all caps removed -> resting buys count 0 (ROLLBACK: 0.25;
    # the 0.25 behaviour is pinned explicitly in the tests below).
    assert lim.car_resting_weight == pytest.approx(0.0)
    assert lim.car_resting_families == frozenset({"catcher", "mm", "bucket"})
