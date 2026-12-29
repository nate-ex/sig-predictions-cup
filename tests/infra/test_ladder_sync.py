"""infra/ladder_sync.py (stdlib sidecar, imported by path): both-sided catch ladders.
"no" rungs sit above fair where YES buyers reach, "yes" rungs below fair where YES sellers
reach; every rung at least MIN_THROUGH through fair; churn bounded like thin_sync."""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

PATH = Path(__file__).resolve().parents[2] / "infra" / "ladder_sync.py"


@pytest.fixture
def ls() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ladder_sync_under_test", PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_ids = itertools.count()


def orders(*lasts: float) -> dict[str, Any]:
    return {k: {"last": v, "exhausted": False}
            for k, v in zip(("25000", "50000", "100000"), lasts, strict=True)}


def row(ex: str, fair: float, buy: tuple[float, float, float],
        sell: tuple[float, float, float], conf: float = 0.95) -> dict[str, Any]:
    return {"exchange_id": ex, "fair": fair, "verified": True, "fair_fresh": True,
            "confidence": conf, "buy": {"orders": orders(*buy)},
            "sell": {"orders": orders(*sell)}}


# 1068-like favorite: fair 0.985, a $25k/$50k/$100k seller pushes YES to 0.92/0.91/0.90.
FAV = row("1068", 0.985, buy=(0.99, 0.99, 0.99), sell=(0.92, 0.91, 0.90))
# Montana-like longshot: fair 0.005, a buyer pushes YES to 0.245/0.28/0.46.
LONG = row("963", 0.005, buy=(0.245, 0.28, 0.46), sell=(0.004, 0.003, 0.002))


def test_favorite_gets_yes_rungs_below_fair(ls: ModuleType) -> None:
    want = ls.plan([FAV], 100_000.0, set())
    assert set(want) == {("1068", "yes")}
    rungs = want[("1068", "yes")]
    # $50k / $100k / ~$200k reach (0.91 / 0.90 / 0.89), one tick in front
    assert [r["yes"] for r in rungs] == [0.895, 0.905, 0.915]
    assert all(r["price"] == r["yes"] for r in rungs)  # we buy YES at the YES price
    assert all(0.985 - r["yes"] >= ls.MIN_THROUGH - 1e-9 for r in rungs)
    assert sum(r["cost"] for r in rungs) == pytest.approx(85_000, abs=2)


def test_longshot_gets_no_rungs_above_fair(ls: ModuleType) -> None:
    want = ls.plan([LONG], 100_000.0, set())
    assert set(want) == {("963", "no")}
    rungs = want[("963", "no")]
    assert [r["yes"] for r in rungs] == [0.275, 0.455, 0.635]
    assert all(abs(r["price"] - (1 - r["yes"])) < 1e-9 for r in rungs)  # NO price


def test_rungs_too_close_to_fair_are_dropped_and_low_confidence_skipped(
        ls: ModuleType) -> None:
    near = row("1", 0.90, buy=(0.91, 0.92, 0.93), sell=(0.88, 0.87, 0.86))
    assert ls.plan([near], 100_000.0, set()) == {}
    shaky = row("2", 0.985, buy=(0.99, 0.99, 0.99), sell=(0.92, 0.91, 0.90), conf=0.8)
    assert ls.plan([shaky], 100_000.0, set()) == {}


def test_top_n_is_per_side_so_favorites_are_not_crowded_out(ls: ModuleType) -> None:
    """Longshot reaches (45 pts) dwarf favorite ones (8.5): rank each side separately."""
    ls.TOP_N, ls.KEEP_RANK = 1, 1
    fav2 = row("1076", 0.992, buy=(0.995, 0.995, 0.995), sell=(0.87, 0.87, 0.86))
    want = ls.plan([FAV, LONG, fav2], 100_000.0, set())
    assert set(want) == {("963", "no"), ("1076", "yes")}  # 13 pts beats 8.5 on "yes"


def _ours(want: dict[tuple[str, str], list[dict[str, Any]]], cash: float) -> list[
        dict[str, Any]]:
    return [{"id": str(next(_ids)), "exchange_id": ex, "side": side, "price": w["price"],
             "cost": w["cost"], "filled_qty": 0.0,
             "note": f"ladder2: x; sized at cash {cash:.0f}"}
            for (ex, side), rungs in want.items() for w in rungs]


def test_no_churn_when_nothing_moved_and_resize_only_past_30pct(ls: ModuleType) -> None:
    want = ls.plan([FAV, LONG], 100_000.0, set())
    ours = _ours(want, 100_000.0)
    assert ls.diff(ours, want, 100_000.0) == ([], [])
    want2 = ls.plan([FAV, LONG], 120_000.0, {k for k in want})
    assert ls.diff(ours, want2, 120_000.0) == ([], [])  # +20% cash: keep
    want3 = ls.plan([FAV, LONG], 140_000.0, {k for k in want})
    dels, adds = ls.diff(ours, want3, 140_000.0)
    assert len(adds) == 6 and len(dels) == 6  # +40%: resize everything


def test_a_side_nobody_wants_is_removed_and_ops_are_capped(ls: ModuleType) -> None:
    want = ls.plan([FAV, LONG], 100_000.0, set())
    ours = _ours(want, 100_000.0)
    dels, adds = ls.diff(ours, {("963", "no"): want[("963", "no")]}, 100_000.0)
    assert adds == [] and {d["exchange_id"] for d in dels} == {"1068"}
    ls.MAX_OPS, ls.MAX_ADDS = 2, 2
    dels, adds = ls.diff([], want, 100_000.0)
    assert len(adds) == 2 and dels == []


def test_adds_carry_side_price_and_sizing_note(ls: ModuleType) -> None:
    want = ls.plan([FAV], 100_000.0, set())
    _, adds = ls.diff([], want, 100_000.0)
    assert {a["catch_side"] for a in adds} == {"yes"}
    assert all("sized at cash 100000" in a["note"] and a["note"].startswith("ladder2")
               for a in adds)


def test_refused_adds_keep_old_rungs(ls: ModuleType) -> None:
    adds = [{"exchange_id": "1068", "catch_side": "yes", "price": 0.9, "cost": 1}]
    dels = [{"id": "a", "exchange_id": "1068", "side": "yes"},
            {"id": "b", "exchange_id": "963", "side": "no"}]
    kept = ls.keep_on_refusal(dels, adds, {"added": []})
    assert [d["id"] for d in kept] == ["b"]


def test_rung_no_longer_through_fair_is_replaced_not_matched(ls: ModuleType) -> None:
    """Review 10-06: fair fell 0.985 -> 0.955; the 0.915 rung (4 pts through) is parked by
    the bot and must not count as the wanted rung."""
    want = ls.plan([FAV], 100_000.0, set())
    ours = _ours(want, 100_000.0)
    moved = row("1068", 0.955, buy=(0.99, 0.99, 0.99), sell=(0.89, 0.88, 0.87))
    want2 = ls.plan([moved], 100_000.0, {("1068", "yes")})
    dels, _ = ls.diff(ours, want2, 100_000.0, {"1068": 0.955})
    assert 0.915 in {d["price"] for d in dels}


def test_hysteresis_keeps_a_held_side_ranked_just_below_top_n(ls: ModuleType) -> None:
    ls.TOP_N, ls.KEEP_RANK = 1, 2
    fav2 = row("1076", 0.992, buy=(0.995, 0.995, 0.995), sell=(0.87, 0.87, 0.86))
    want = ls.plan([FAV, fav2], 100_000.0, {("1068", "yes")})
    assert set(want) == {("1068", "yes")}  # held, rank 1 < KEEP_RANK: kept over 1076


def test_rungs_must_be_past_sigs_mid_not_just_fair(ls: ModuleType) -> None:
    """Nate 10-06: 987 was bought at 0.855 with SIG's mid at 0.865. Every rung must sit
    MIN_PAST_MID beyond SIG's mid."""
    fav = dict(FAV, mid=0.94)  # rungs 0.895/0.905/0.915: only <= 0.90 are 4 pts past
    want = ls.plan([fav], 100_000.0, set())
    assert [r["yes"] for r in want[("1068", "yes")]] == [0.895]
    close = dict(FAV, mid=0.92)
    assert ls.plan([close], 100_000.0, set()) == {}
