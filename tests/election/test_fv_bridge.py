"""Election FV bridge: RaceProjection -> FairValue, blend policy, confidence, staleness."""

from __future__ import annotations

from datetime import timedelta

import pytest

from sigcup.core.models import (
    FairValue,
    FairValueSource,
    MappingRow,
    MappingStatus,
    Office,
    Party,
    RaceKey,
    Source,
)
from sigcup.election.fv_bridge import (
    BridgeParams,
    ElectionFvBridge,
    ResultsQuality,
    bridge_exchange,
    quality_from_hub,
    results_weight,
    row_race,
)
from sigcup.election.model import RaceProjection
from sigcup.election.results import ResultsHub
from sigcup.election.results import race_key as rk
from tests.election.helpers import SEN_GA, SEN_PA, T0, res

NOW = T0 + timedelta(hours=2)
P = BridgeParams()


def row(ex: str = "1", party: Party | None = Party.DEM, race: RaceKey = SEN_PA, *,
        verified: bool = True, **flags: bool) -> MappingRow:
    return MappingRow(
        sig_market_id="m" + ex, sig_exchange_id=ex, title="t", party=party,
        office=race.office, state=race.state, district=race.district,
        status=MappingStatus.VERIFIED if verified else MappingStatus.AUTO, **flags,
    )


def proj(p_d: float = 0.8, c: float = 0.5, *, race: RaceKey = SEN_PA, method: str = "count",
         suspect: bool = False) -> RaceProjection:
    return RaceProjection(
        race=race, as_of=NOW - timedelta(minutes=30), method=method, counted_fraction=c,
        current_margin_d=1.0, projected_margin_d=2.0, sd=3.0,
        p_win={"D": p_d, "R": 1.0 - p_d}, count_weight=0.5, suspect=suspect,
    )


def q(n: int = 2, *, age_s: float = 5.0, suspect: bool = False) -> ResultsQuality:
    return ResultsQuality(feed_checked_at=NOW - timedelta(seconds=age_s), n_sources=n,
                          suspect=suspect)


def mkt(p: float = 0.6, *, age_s: float = 10.0, conf: float = 0.8, ex: str = "1") -> FairValue:
    ts = NOW - timedelta(seconds=age_s)
    return FairValue(
        exchange_id=ex, p=p, confidence=conf, ts=ts, input_ts=ts,
        sources=[FairValueSource(source=Source.KALSHI, external_id="K", p=p, weight=1.0,
                                 spread=0.02, age_s=age_s)],
    )


def test_weight_ramp() -> None:
    assert results_weight(0.0, P) == 0.0
    assert results_weight(0.10, P) == 0.0
    assert results_weight(0.45, P) == pytest.approx(0.5)
    assert results_weight(0.80, P) == pytest.approx(1.0)
    assert results_weight(0.99, P) == pytest.approx(1.0)
    ws = [results_weight(c / 100, P) for c in range(101)]
    assert ws == sorted(ws)  # monotone: the count only ever takes over


def test_blend_midway_and_deterministic() -> None:
    d1 = bridge_exchange(row(), proj(0.8, 0.45), q(), mkt(0.6), NOW)
    d2 = bridge_exchange(row(), proj(0.8, 0.45), q(), mkt(0.6), NOW)
    assert d1 is not None and d2 is not None
    assert d1.fair_value == d2.fair_value
    assert d1.w_results == pytest.approx(0.5)
    assert 0.6 < d1.fair_value.p < 0.8
    # market sources are kept, weights scaled by the market share
    assert d1.fair_value.sources[0].weight == pytest.approx(0.5)
    assert d1.method == "count" and d1.tradable_results


def test_results_take_over_late_and_market_rules_early() -> None:
    late = bridge_exchange(row(), proj(0.8, 0.9), q(), mkt(0.6), NOW)
    early = bridge_exchange(row(), proj(0.8, 0.05), q(), mkt(0.6), NOW)
    assert late is not None and early is not None
    assert late.fair_value.p == pytest.approx(0.8)
    assert late.fair_value.sources == []
    assert early.fair_value.p == pytest.approx(0.6)
    assert early.w_results == 0.0 and not early.tradable_results


def test_r_exchange_uses_r_probability() -> None:
    d = bridge_exchange(row("2", Party.REP), proj(0.8, 0.9), q(), None, NOW)
    assert d is not None and d.fair_value.p == pytest.approx(0.2)
    assert d.party == "R"


def test_independent_win_excluded_from_both_parties() -> None:
    pr = proj(0.5, 0.9).model_copy(update={"p_win": {"D": 0.3, "R": 0.2, "I": 0.5},
                                           "method": "plurality"})
    dd = bridge_exchange(row("1", Party.DEM), pr, q(), None, NOW)
    dr = bridge_exchange(row("2", Party.REP), pr, q(), None, NOW)
    assert dd is not None and dr is not None
    assert dd.fair_value.p == pytest.approx(0.3) and dr.fair_value.p == pytest.approx(0.2)
    assert dd.fair_value.confidence <= P.special_conf_cap


def test_no_market_results_only_full_weight() -> None:
    d = bridge_exchange(row(), proj(0.7, 0.3), q(), None, NOW)
    assert d is not None
    assert d.w_results == 1.0 and d.fair_value.p == pytest.approx(0.7)
    assert any("results only" in f for f in d.flags)


def test_prior_only_projection_passes_market_through() -> None:
    d = bridge_exchange(row(), proj(0.9, 0.0, method="prior"), q(), mkt(0.55), NOW)
    assert d is not None and d.fair_value.p == pytest.approx(0.55) and d.w_results == 0.0
    assert d.fair_value.confidence == pytest.approx(0.8)
    assert bridge_exchange(row(), proj(0.9, 0.0, method="prior"), q(), None, NOW) is None


def test_suspect_blocks_new_risk_but_still_publishes() -> None:
    d = bridge_exchange(row(), proj(0.9, 0.6, suspect=True), q(), mkt(0.6), NOW)
    assert d is not None and d.fair_value.confidence == 0.0 and d.suspect
    d2 = bridge_exchange(row(), proj(0.9, 0.6), q(suspect=True), mkt(0.6), NOW)
    assert d2 is not None and d2.fair_value.confidence == 0.0
    # suspect + stale feed + no market: still published with confidence 0
    d3 = bridge_exchange(row(), proj(0.9, 0.6, suspect=True), q(age_s=999), None, NOW)
    assert d3 is not None and d3.fair_value.confidence == 0.0


def test_single_source_extreme_capped_two_sources_not() -> None:
    one = bridge_exchange(row(), proj(0.99, 0.9), q(n=1), None, NOW)
    two = bridge_exchange(row(), proj(0.99, 0.9), q(n=2), None, NOW)
    mid = bridge_exchange(row(), proj(0.80, 0.9), q(n=1), None, NOW)
    assert one is not None and two is not None and mid is not None
    assert one.fair_value.confidence == pytest.approx(P.single_source_conf_cap)
    assert one.fair_value.confidence < 0.5  # risk manager blocks new risk
    assert two.fair_value.confidence == pytest.approx(P.conf_results_hi)
    assert mid.fair_value.confidence == pytest.approx(P.conf_results_hi)


def test_runoff_and_flagged_rows_capped() -> None:
    d = bridge_exchange(row(race=SEN_GA), proj(0.8, 0.9, race=SEN_GA, method="runoff"), q(),
                        None, NOW)
    assert d is not None and d.fair_value.confidence == pytest.approx(P.special_conf_cap)
    f = bridge_exchange(row(fusion_flag=True), proj(0.8, 0.9), q(), None, NOW)
    assert f is not None and f.fair_value.confidence == pytest.approx(P.special_conf_cap)


def test_stale_feed_drops_results_component() -> None:
    d = bridge_exchange(row(), proj(0.9, 0.9), q(age_s=P.results_max_age_s + 1), mkt(0.6), NOW)
    assert d is not None and d.w_results == 0.0 and d.fair_value.p == pytest.approx(0.6)
    assert any("stale" in f for f in d.flags)


def test_input_ts_is_oldest_weighted_component() -> None:
    d = bridge_exchange(row(), proj(0.8, 0.45), q(age_s=5), mkt(0.6, age_s=50), NOW)
    assert d is not None
    assert d.fair_value.age_s(NOW) == pytest.approx(50)
    # results-only late: market age irrelevant
    d2 = bridge_exchange(row(), proj(0.8, 0.95), q(age_s=5), mkt(0.6, age_s=50), NOW)
    assert d2 is not None and d2.fair_value.age_s(NOW) == pytest.approx(5)


def test_stale_or_weak_market_ignored() -> None:
    d = bridge_exchange(row(), proj(0.8, 0.45), q(), mkt(0.6, age_s=P.market_max_age_s + 1), NOW)
    assert d is not None and d.w_results == 1.0
    d2 = bridge_exchange(row(), proj(0.8, 0.45), q(), mkt(0.6, conf=0.3), NOW)
    assert d2 is not None and d2.w_results == 1.0


def test_wrong_race_projection_and_chamber_rows() -> None:
    d = bridge_exchange(row(), proj(0.8, 0.9, race=SEN_GA), q(), mkt(0.6), NOW)
    assert d is not None and d.w_results == 0.0
    ch = MappingRow(sig_market_id="m", sig_exchange_id="9", title="House", party=Party.DEM,
                    office=Office.CHAMBER, state="US-HOUSE", status=MappingStatus.VERIFIED)
    assert row_race(ch) is None
    d2 = bridge_exchange(ch, None, None, mkt(0.6, ex="9"), NOW)
    assert d2 is not None and d2.fair_value.p == pytest.approx(0.6)


def test_house_row_race_key() -> None:
    h = rk(Office.HOUSE, "AZ", 6)
    assert row_race(row(race=h)) == h


class _Mapping:
    def __init__(self, rows: list[MappingRow]) -> None:
        self._r = {r.sig_exchange_id: r for r in rows}

    def get(self, ex: str) -> MappingRow | None:
        return self._r.get(ex)

    def is_verified(self, ex: str) -> bool:
        r = self._r.get(ex)
        return r is not None and r.tradable

    def party(self, ex: str) -> Party | None:
        r = self._r.get(ex)
        return r.party if r else None

    def rows(self) -> list[MappingRow]:
        return list(self._r.values())


class _FV:
    def __init__(self, vals: dict[str, FairValue]) -> None:
        self.vals = vals

    def get(self, ex: str) -> FairValue | None:
        return self.vals.get(ex)


def test_bridge_provider_overlay() -> None:
    rows = [row("1", Party.DEM), row("2", Party.REP), row("3", Party.DEM, SEN_GA, verified=False),
            row("4", Party.DEM, rk(Office.SENATE, "OH"))]
    market = _FV({"1": mkt(0.6, ex="1"), "2": mkt(0.4, ex="2"), "4": mkt(0.3, ex="4")})
    b = ElectionFvBridge(_Mapping(rows), market, lambda: NOW)
    assert SEN_GA not in b.races()  # unverified row never bridged
    out = b.update(proj(0.9, 0.95), q())
    assert {d.exchange_id for d in out} == {"1", "2"}
    g1, g2 = b.get("1"), b.get("2")
    assert g1 is not None and g2 is not None
    assert g1.p == pytest.approx(0.9) and g2.p == pytest.approx(0.1)
    g4 = b.get("4")
    assert g4 is not None and g4.p == pytest.approx(0.3)  # no projection: market fallback
    assert b.detail("4") is None
    det = b.detail("1")
    assert det is not None and det.method == "count"
    # projection for an unmapped race is held but produces nothing
    assert b.update(proj(0.5, 0.5, race=SEN_GA), q()) == []


class _Src:
    poll_interval_s = 1.0

    def __init__(self, name: str, batch: list) -> None:
        self.name = name
        self.batch = batch

    async def fetch(self) -> list:
        return self.batch


async def test_quality_from_hub_counts_agreeing_sources() -> None:
    a = _Src("a", [res(d=5100, r=4900, source="a")])
    b = _Src("b", [res(d=5090, r=4910, source="b")])
    c = _Src("c", [res(d=3000, r=7000, source="c")])
    hub = ResultsHub([a, b, c], now=lambda: NOW)
    for s in (a, b, c):
        await hub.poll_once(s)
    qq = quality_from_hub(hub, SEN_PA)
    assert qq is not None
    assert qq.n_sources == 2 and not qq.suspect and qq.feed_checked_at == NOW
    assert quality_from_hub(hub, SEN_GA) is None
