"""infra/thin_sync.py (stdlib sidecar, imported by path): rungs are resized only past a
30% cash move, missing rungs are re-added in priority order without touching the others,
and a pass never exceeds MAX_OPS."""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

PATH = Path(__file__).resolve().parents[2] / "infra" / "thin_sync.py"


@pytest.fixture
def ts() -> ModuleType:
    spec = importlib.util.spec_from_file_location("thin_sync_under_test", PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_ids = itertools.count()


def row(ex: str, fair: float, l25: float, l50: float) -> dict[str, Any]:
    return {"exchange_id": ex, "fair": fair, "verified": True, "fair_fresh": True,
            "confidence": 0.9,
            "buy": {"orders": {"25000": {"last": l25, "exhausted": False},
                               "50000": {"last": l50, "exhausted": False}}}}


ROWS = [row("1", 0.02, 0.30, 0.70), row("2", 0.02, 0.25, 0.60), row("3", 0.03, 0.22, 0.50),
        row("4", 0.02, 0.20, 0.45)]


def installed(ts: ModuleType, want: dict[str, list[dict[str, Any]]], cash: float
              ) -> list[dict[str, Any]]:
    """The manual buckets a sync would have created for ``want`` (as GET returns them)."""
    out = []
    for ex, rungs in want.items():
        for w in rungs:
            out.append({"id": f"b{next(_ids)}", "exchange_id": ex, "side": "no",
                        "price": w["price"], "cost": w["cost"], "filled_qty": 0,
                        "note": (f"{ts.TAG}: sell YES at {w['yes']} for a $40,000 buyer; "
                                 f"sized at cash {cash:.0f}")})
    return out


def test_small_cash_moves_change_nothing(ts: ModuleType) -> None:
    want = ts.plan(ROWS, 100_000.0, set())
    assert len(want) == 4
    ours = installed(ts, want, 100_000.0)
    for cash in (100_000.0, 80_000.0, 125_000.0, 71_000.0, 129_000.0):
        deletes, adds = ts.diff(ours, ts.plan(ROWS, cash, set()), cash)
        assert (deletes, adds) == ([], []), cash  # catches and sales burn no writes


def test_big_cash_move_resizes_one_market_at_a_time_in_rank_order(ts: ModuleType) -> None:
    want = ts.plan(ROWS, 100_000.0, set())
    ours = installed(ts, want, 100_000.0)
    cash = 140_000.0  # +40% > 30%
    new = ts.plan(ROWS, cash, set())
    deletes, adds = ts.diff(ours, new, cash)
    assert len(deletes) + len(adds) <= ts.MAX_OPS and len(adds) <= ts.MAX_ADDS
    top = next(iter(new))
    assert {a["exchange_id"] for a in adds} == {top}
    assert {b["exchange_id"] for b in deletes} == {top}  # the rungs they replace
    assert len(adds) == len(new[top]) == len(deletes)
    assert all(f"sized at cash {cash:.0f}" in a["note"] for a in adds)
    assert sum(a["cost"] for a in adds) == pytest.approx(ts.MARKET_CASH_FRAC * cash, abs=3)


def test_custom_resize_frac(ts: ModuleType) -> None:
    want = ts.plan(ROWS, 100_000.0, set())
    ours = installed(ts, want, 100_000.0)
    ts.RESIZE_FRAC = 0.5
    assert ts.diff(ours, ts.plan(ROWS, 140_000.0, set()), 140_000.0) == ([], [])
    ts.RESIZE_FRAC = 0.1
    assert ts.diff(ours, ts.plan(ROWS, 115_000.0, set()), 115_000.0)[1]


def test_vanished_rungs_readded_in_priority_order_others_untouched(ts: ModuleType) -> None:
    cash = 100_000.0
    want = ts.plan(ROWS, cash, set())
    ours = installed(ts, want, cash)
    order = list(want)
    # SIG cancelled rungs it could not fund after a fill elsewhere and they dropped out of
    # the list: one rung of the 3rd market and every rung of the 2nd market.
    gone_3rd = next(b for b in ours if b["exchange_id"] == order[2])
    left = [b for b in ours if b is not gone_3rd and b["exchange_id"] != order[1]]
    cash_after = 92_000.0  # the fill moved cash a little
    deletes, adds = ts.diff(left, ts.plan(ROWS, cash_after, set()), cash_after)
    assert deletes == []  # nothing else churns
    exs = [a["exchange_id"] for a in adds]
    assert exs[: len(want[order[1]])] == [order[1]] * len(want[order[1]])  # rank 2 first
    assert exs[len(want[order[1]]):] == [order[2]]  # then the 3rd market's missing rung
    assert adds[-1]["price"] == gone_3rd["price"]
    # Within a market the heaviest rung goes first.
    first = adds[: len(want[order[1]])]
    costs = [a["cost"] for a in first]
    assert costs == sorted(costs, reverse=True)


def test_adds_capped_and_strict_priority(ts: ModuleType) -> None:
    cash = 100_000.0
    want = ts.plan(ROWS, cash, set())
    deletes, adds = ts.diff([], want, cash)  # nothing installed yet
    order = list(want)
    assert deletes == [] and len(adds) == ts.MAX_ADDS == 5
    # rank 1's three rungs, then rank 2's two heaviest; ranks 3-4 wait for later passes
    assert [a["exchange_id"] for a in adds] == [order[0]] * 3 + [order[1]] * 2
    assert [a["cost"] for a in adds[3:]] == [w["cost"] for w in want[order[1]][:2]]
    # next pass (those five installed): the rest, still in rank order
    ours = installed(ts, {order[0]: want[order[0]], order[1]: want[order[1]][:2]}, cash)
    deletes, adds = ts.diff(ours, want, cash)
    assert deletes == []
    assert [a["exchange_id"] for a in adds] == [order[1]] + [order[2]] * 3 + [order[3]]


def test_replacement_never_split_behind_other_changes(ts: ModuleType) -> None:
    want = ts.plan(ROWS, 100_000.0, set())
    order = list(want)
    ours = installed(ts, {ex: want[ex] for ex in order[1:]}, 100_000.0)
    cash = 140_000.0  # rank 1 missing entirely, ranks 2-4 need a resize
    deletes, adds = ts.diff(ours, ts.plan(ROWS, cash, set()), cash)
    # rank 1's 3 adds fit; rank 2's 3 adds + 3 deletes do not -> next pass, not half done
    assert [a["exchange_id"] for a in adds] == [order[0]] * 3 and deletes == []


def test_dropped_market_deleted_first_and_filled_rungs_kept(ts: ModuleType) -> None:
    cash = 100_000.0
    want = ts.plan(ROWS, cash, set())
    ours = installed(ts, want, cash)
    ours.append({"id": "old", "exchange_id": "999", "side": "no", "price": 0.5,
                 "cost": 1000, "filled_qty": 0, "note": f"{ts.TAG}: x; sized at cash 1000"})
    ours.append({"id": "filled", "exchange_id": "1", "side": "no", "price": 0.2,
                 "cost": 1000, "filled_qty": 50, "note": f"{ts.TAG}: x"})
    deletes, adds = ts.diff(ours, want, cash)
    assert [b["id"] for b in deletes] == ["old"] and adds == []


def test_reprice_past_tolerance_replaces_only_that_rung(ts: ModuleType) -> None:
    cash = 100_000.0
    want = ts.plan(ROWS, cash, set())
    ours = installed(ts, want, cash)
    ex = next(iter(want))
    moved = next(b for b in ours if b["exchange_id"] == ex)
    moved["price"] = round(moved["price"] - (ts.REPRICE_TICKS + 2) * ts.TICK, 3)
    deletes, adds = ts.diff(ours, want, cash)
    assert [b["id"] for b in deletes] == [moved["id"]]
    assert len(adds) == 1 and adds[0]["exchange_id"] == ex


def test_legacy_rungs_without_sized_note_use_cost_tolerance(ts: ModuleType) -> None:
    cash = 100_000.0
    want = ts.plan(ROWS, cash, set())
    ours = installed(ts, want, cash)
    for b in ours:
        b["note"] = f"{ts.TAG}: sell YES for a $40,000 buyer"
    assert ts.sized_cash(ours[0]) is None
    assert ts.diff(ours, ts.plan(ROWS, 120_000.0, set()), 120_000.0) == ([], [])
    assert ts.diff(ours, ts.plan(ROWS, 150_000.0, set()), 150_000.0)[1]


def test_refused_adds_keep_the_old_rungs(ts: ModuleType) -> None:
    deletes = [{"id": "a", "exchange_id": "1"}, {"id": "b", "exchange_id": "2"},
               {"id": "c", "exchange_id": "999"}]
    adds = [{"exchange_id": "1"}, {"exchange_id": "2"}]
    res = {"ok": False, "added": [{"exchange_id": "2"}], "rejected": [{"index": 0}]}
    assert [b["id"] for b in ts.keep_on_refusal(deletes, adds, res)] == ["b", "c"]
    assert [b["id"] for b in ts.keep_on_refusal(deletes, adds,
                                                {"ok": False, "http": 422})] == ["c"]


def test_sync_end_to_end_posts_then_deletes(ts: ModuleType,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    cash = 100_000.0
    want = ts.plan(ROWS, cash, set())
    ours = installed(ts, want, cash)
    calls: list[tuple[str, str]] = []

    def fake_call(path: str, body: Any = None, method: str = "GET", base: str = "") -> Any:
        calls.append((method, path))
        if path == "/thinness":
            return {"rows": ROWS}
        if path == "/api/snapshot":
            return {"money": {"cash": 150_000.0}}
        if path == "/bucket/manual" and method == "GET":
            return {"buckets": ours}
        if method == "POST":
            return {"ok": True, "added": body, "rejected": []}
        return {"ok": True}

    monkeypatch.setattr(ts, "call", fake_call)
    msg = ts.sync()
    writes = [c for c in calls if c[0] != "GET"]
    # cash +50%: the top market is resized (3 new rungs in one POST, then its 3 old rungs)
    assert [m for m, _ in writes] == ["POST", "DELETE", "DELETE", "DELETE"]
    assert "deleted=3" in msg and "added=3" in msg
