"""RaceResult contract, ResultsHub, SnapshotGuard."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from sigcup.core.models import Office
from sigcup.election.results import (
    AT_LARGE_DISTRICT,
    GuardConfig,
    RaceResult,
    ResultsHub,
    ResultsSource,
    SnapshotGuard,
    normalize_party,
    race_key,
    two_party_margin,
)
from tests.election.helpers import SEN_GA, SEN_PA, T0, res


def test_party_normalization() -> None:
    assert normalize_party("DEM") == "D"
    assert normalize_party("Republican") == "R"
    assert normalize_party("GOP") == "R"
    assert normalize_party("NPA") == "I"
    assert normalize_party("LIB") == "O"
    assert normalize_party(None) == "O"


def test_margin_other_share_counted() -> None:
    r = res(d=6000, r=4000, o=500, expected=21_000)
    assert r.margin_d == pytest.approx(20.0)
    assert r.other_share == pytest.approx(500 / 10500)
    assert r.counted_fraction == pytest.approx(0.5)
    assert two_party_margin(0, 0) is None


def test_validation_rejects_naive_ts_and_bad_party() -> None:
    with pytest.raises(ValidationError):
        RaceResult(race=SEN_PA, timestamp=datetime(2026, 11, 4), source="x", total_votes=1)
    with pytest.raises(ValidationError):
        RaceResult(race=SEN_PA, timestamp=T0, source="x", total_votes=1, votes_by_party={"LIB": 1})
    with pytest.raises(ValidationError):
        RaceResult(race=SEN_PA, timestamp=T0, source="x", total_votes=1, votes_by_party={"D": -1})


def test_at_large_convention() -> None:
    assert race_key(Office.HOUSE, "wy", 0).district == AT_LARGE_DISTRICT
    assert race_key(Office.HOUSE, "WY", None).district == AT_LARGE_DISTRICT
    assert race_key(Office.SENATE, "pa", 3).district is None


class _Src:
    def __init__(self, name: str, batches: list[list[RaceResult]] | Exception) -> None:
        self.name = name
        self.poll_interval_s = 0.01
        self._b = batches

    async def fetch(self) -> list[RaceResult]:
        if isinstance(self._b, Exception):
            raise self._b
        return self._b.pop(0) if self._b else []


def test_source_protocol() -> None:
    assert isinstance(_Src("a", []), ResultsSource)


async def test_hub_dedup_out_of_order_and_handlers() -> None:
    seen: list[int] = []
    a1 = res(d=100, r=100, minutes=1)
    a2 = res(d=200, r=100, minutes=2)
    stale = res(d=150, r=100, minutes=0.5)
    src = _Src("a", [[a1], [a1, a2], [stale]])

    async def h(r: RaceResult) -> None:
        seen.append(r.total_votes)

    hub = ResultsHub([src], handlers=[h])
    assert len(await hub.poll_once(src)) == 1
    assert len(await hub.poll_once(src)) == 1  # a1 deduplicated
    assert await hub.poll_once(src) == []  # older timestamp dropped
    assert seen == [200, 300]
    assert hub.best(SEN_PA) == a2
    assert hub.health["a"].snapshots == 2


async def test_hub_fetch_error_counts_and_continues() -> None:
    bad = _Src("bad", RuntimeError("boom"))
    hub = ResultsHub([bad])
    assert await hub.poll_once(bad) == []
    assert hub.health["bad"].consecutive_errors == 1
    assert "boom" in (hub.health["bad"].last_error or "")
    assert hub.stale_sources(60) == ["bad"]


async def test_hub_best_prefers_most_counted_then_preference() -> None:
    hub = ResultsHub([])
    await hub.ingest("ddhq", [res(d=500, r=500, source="ddhq")])
    await hub.ingest("clarity:GA", [res(d=700, r=500, source="clarity:GA")])
    assert hub.best(SEN_PA).source == "clarity:GA"  # type: ignore[union-attr]
    await hub.ingest("ddhq", [res(d=700, r=500, source="ddhq", minutes=1)])
    assert hub.best(SEN_PA, prefer=["ddhq"]).source == "ddhq"  # type: ignore[union-attr]
    assert hub.best(SEN_GA) is None


async def test_hub_run_stops() -> None:
    src = _Src("a", [[res()]])
    hub = ResultsHub([src])
    stop = asyncio.Event()
    task = asyncio.create_task(hub.run(stop))
    await asyncio.sleep(0.05)
    stop.set()
    await asyncio.wait_for(task, 1)
    assert hub.health["a"].snapshots == 1


# ---------------------------------------------------------------- guard


def test_guard_overshoot_quarantines_then_accepts_after_hold() -> None:
    g = SnapshotGuard(GuardConfig(hold_s=600))
    good = res(d=3000, r=3000, expected=10_000)
    assert g.update(good) == (good, False, [])
    bad = res(d=7000, r=5000, expected=10_000, minutes=1)  # 120% of expected
    use, suspect, why = g.update(bad)
    assert use == good and suspect and "expected" in why[0]
    later = res(d=7001, r=5000, expected=10_000, minutes=12)
    use, suspect, why = g.update(later)
    assert use == later and not suspect and "accepted after hold" in why


def test_guard_implausible_batch() -> None:
    g = SnapshotGuard()
    g.update(res(d=2200, r=1800, expected=20_000))  # D+10
    batch = res(d=2200 + 500, r=1800 + 4500, expected=20_000, minutes=5)  # 5000 votes at R+80
    use, suspect, why = g.update(batch)
    assert suspect and use is not None and use.total_votes == 4000
    assert "batch" in why[0]


def test_guard_normal_big_batch_passes() -> None:
    g = SnapshotGuard()
    g.update(res(d=2000, r=2000, expected=20_000))
    use, suspect, _ = g.update(res(d=5000, r=3000, expected=20_000, minutes=5))  # +25 batch
    assert not suspect and use is not None and use.total_votes == 8000


def test_guard_vote_drop_accepted_and_confirm() -> None:
    g = SnapshotGuard()
    g.update(res(d=3000, r=3000, expected=10_000))
    use, suspect, _ = g.update(res(d=7000, r=5000, expected=10_000, minutes=1))
    assert suspect
    g.confirm(SEN_PA, "test")
    nxt = res(d=7000, r=5001, expected=10_000, minutes=2)
    use, suspect, _ = g.update(nxt)
    assert use == nxt
    drop = res(d=3000, r=3001, expected=10_000, minutes=3)
    use, suspect, why = g.update(drop)
    assert use == drop and "fell" in why[0]
    assert suspect  # a 50% drop is flagged (possible truncated feed)


def test_guard_without_expected_vote_only_checks_drops() -> None:
    g = SnapshotGuard()
    g.update(res(d=10, r=10, expected=None))
    use, suspect, _ = g.update(
        res(d=10_000, r=10, expected=None, minutes=timedelta(minutes=1).seconds / 60)
    )
    assert not suspect and use is not None


def test_party_labels_nd_mn() -> None:
    assert normalize_party("Democratic-NPL") == "D"
    assert normalize_party("Democratic-Nonpartisan League") == "D"
    assert normalize_party("Democratic-Farmer-Labor") == "D"
    assert normalize_party("Republican Party") == "R"


async def test_hub_accepts_revert_to_earlier_count() -> None:
    a = res(d=100, r=100, minutes=1)
    b = res(d=300, r=100, minutes=2)
    a2 = res(d=100, r=100, minutes=3)  # same count as a, later timestamp
    hub = ResultsHub([])
    await hub.ingest("test", [a])
    await hub.ingest("test", [b])
    fresh = await hub.ingest("test", [a2])
    assert fresh == [a2]
    assert hub.best(SEN_PA) == a2


def test_guard_big_drop_flagged() -> None:
    g = SnapshotGuard()
    g.update(res(d=5000, r=5000, expected=20_000))
    use, suspect, _ = g.update(res(d=3000, r=3000, expected=20_000, minutes=1))
    assert suspect and use is not None and use.total_votes == 6000
    use, suspect, _ = g.update(res(d=3000, r=3001, expected=20_000, minutes=2))
    assert not suspect


def test_guard_is_per_source() -> None:
    g = SnapshotGuard()
    g.update(res(d=5000, r=5000, expected=20_000, source="ddhq"))
    # a lagging second source is not a "vote drop"
    _, suspect, why = g.update(res(d=1000, r=1000, expected=20_000, source="clarity:PA"))
    assert not suspect and why == []


async def test_hub_guard_quarantine_and_second_source_confirm() -> None:
    hub = ResultsHub([], guard=SnapshotGuard())
    await hub.ingest("ddhq", [res(d=3000, r=3000, expected=10_000, source="ddhq")])
    odd = res(d=7000, r=5000, expected=10_000, minutes=1, source="ddhq")  # 120%
    assert await hub.ingest("ddhq", [odd]) == []
    assert hub.is_suspect(SEN_PA)
    assert hub.best(SEN_PA).total_votes == 6000  # type: ignore[union-attr]
    # a second source shows the same count -> confirmed
    other = res(d=7000, r=5000, expected=10_000, minutes=1, source="clarity:PA")
    await hub.ingest("clarity:PA", [other])
    again = res(d=7001, r=5000, expected=10_000, minutes=2, source="ddhq")
    assert await hub.ingest("ddhq", [again]) == [again]
    assert not hub.is_suspect(SEN_PA)
