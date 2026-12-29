"""Bucket family minimum edge (2026-10-02, Nate's overnight test authorization): the
risk floor for the family is 5 pts through fair (was 20). Deep buckets still carry
``min_edge`` 0.20 on the intent, and the effective minimum is the larger of the two."""

from __future__ import annotations

from pathlib import Path

import pytest

from sigcup.app_wiring import WIRED_STRATEGIES
from sigcup.bots.sweep_buckets import BucketConfig
from sigcup.core.models import KeyName, OrderIntent, Party, RejectReason, Side
from sigcup.risk.limits import DEFAULT_STRATEGIES
from tests.risk.fakes import Env, intent, make_env

R = RejectReason
STRATS = {**DEFAULT_STRATEGIES, "bucket": WIRED_STRATEGIES["bucket"]}


def _env(tmp_path: Path) -> Env:
    e = make_env(tmp_path, strategies=STRATS, live_strategies=frozenset({"bucket"}))
    e.mapping.add("1077", Party.REP, state="RI")
    e.fv.set("1077", 0.05)  # fair NO 0.95
    return e


def _no(price: float, min_edge: float) -> OrderIntent:
    return intent("1077", side=Side.NO, qty=100, price=price, strategy="bucket",
                  bot=KeyName.EXTRA4, min_edge=min_edge)


def test_family_floor_is_five_points() -> None:
    assert WIRED_STRATEGIES["bucket"].min_edge == pytest.approx(0.05)
    c = BucketConfig()
    assert c.near_min_through_fair >= WIRED_STRATEGIES["bucket"].min_edge
    assert c.forecast_ladder_min_through >= WIRED_STRATEGIES["bucket"].min_edge
    assert c.min_through == pytest.approx(0.20)  # deep buckets unchanged


def test_accepts_five_point_edge_for_bucket(tmp_path: Path) -> None:
    e = _env(tmp_path)
    d = e.manager.decide(_no(0.90, 0.05), reserve=False)  # exactly 5 pts through fair
    assert d.approved, d.detail
    assert e.manager.decide(_no(0.85, 0.05), reserve=False).approved  # 10 pts


def test_still_rejects_below_five_points(tmp_path: Path) -> None:
    e = _env(tmp_path)
    d = e.manager.decide(_no(0.905, 0.05), reserve=False)  # 4.5 pts
    assert not d.approved and R.EDGE_BELOW_MIN in d.reasons
    # A bot cannot go under the family floor by asking for less.
    d = e.manager.decide(_no(0.91, 0.0), reserve=False)  # 4 pts, intent floor 0
    assert not d.approved and R.EDGE_BELOW_MIN in d.reasons
    d = e.manager.decide(_no(0.955, 0.0), reserve=False)  # above fair
    assert not d.approved and R.WRONG_SIDE_OF_FV in d.reasons


def test_deep_bucket_intents_keep_their_twenty_points(tmp_path: Path) -> None:
    e = _env(tmp_path)
    d = e.manager.decide(_no(0.85, 0.20), reserve=False)  # 10 pts, deep bucket intent
    assert not d.approved and R.EDGE_BELOW_MIN in d.reasons
    assert e.manager.decide(_no(0.75, 0.20), reserve=False).approved  # 20 pts
