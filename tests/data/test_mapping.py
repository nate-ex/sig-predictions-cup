"""Matcher, CSV round-trip/validation, approvals, review sheet."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from sigcup.core.interfaces import MappingProvider
from sigcup.core.models import MappingRow, MappingStatus, Office, Party, RaceKey, Semantics, Source
from sigcup.data.mapping import (
    CSV_COLUMNS,
    ExternalContract,
    MappingTable,
    MappingValidationError,
    ReviewOrder,
    build_table,
    external_from_dict,
    load_external_snapshot,
    match_source,
    render_review_sheet,
    review_lines,
)
from sigcup.data.race_flags import RaceFlags, flags_for, no_major_nominee
from sigcup.data.universe import Universe

TWO_WAY = RaceFlags()
THIRD = RaceFlags(third_party=True)
IA_SEN = RaceKey(office=Office.SENATE, state="IA")


def ext(
    eid: str, party: str | None, *, src: Source = Source.KALSHI, race: RaceKey = IA_SEN,
    sem: Semantics = Semantics.PARTY, cand: str | None = None, bid: float | None = None,
    ask: float | None = None, active: bool = True,
) -> ExternalContract:
    return ExternalContract(
        source=src, external_id=eid, market_id=f"m-{eid}", title=f"t-{eid}",
        office=race.office, state=race.state, district=race.district,
        party=party,  # type: ignore[arg-type]
        semantics=sem, candidate=cand, bid=bid, ask=ask, active=active,
    )


# ---------------------------------------------------------------- matcher


def test_same_party_match() -> None:
    m = match_source(IA_SEN, "D", TWO_WAY, [ext("K-D", "D"), ext("K-R", "R")])
    assert m.contract is not None and m.contract.external_id == "K-D" and m.sign == 1


def test_inversion_when_only_opposite_exists_two_way() -> None:
    m = match_source(IA_SEN, "D", TWO_WAY, [ext("K-R", "R")])
    assert m.contract is not None and m.contract.external_id == "K-R"
    assert m.sign == -1 and "INVERTED" in m.note


def test_inversion_blocked_by_third_party_and_fusion() -> None:
    assert match_source(IA_SEN, "D", THIRD, [ext("K-R", "R")]).contract is None
    assert match_source(IA_SEN, "D", RaceFlags(fusion=True), [ext("K-R", "R")]).contract is None


def test_inversion_blocked_when_independent_contract_listed() -> None:
    m = match_source(IA_SEN, "D", TWO_WAY, [ext("K-R", "R"), ext("K-I", "I")])
    assert m.contract is None


def test_independent_never_inverted() -> None:
    m = match_source(IA_SEN, "I", TWO_WAY, [ext("K-R", "R"), ext("K-D", "D")])
    assert m.contract is None
    m2 = match_source(IA_SEN, "I", THIRD, [ext("K-I", "I"), ext("K-D", "D")])
    assert m2.contract is not None and m2.contract.external_id == "K-I"


def test_candidate_semantics_mapped_via_explicit_party() -> None:
    cs = [
        ext("P-A", "D", src=Source.POLYMARKET, sem=Semantics.CANDIDATE, cand="Alice"),
        ext("P-B", "R", src=Source.POLYMARKET, sem=Semantics.CANDIDATE, cand="Bob"),
    ]
    m = match_source(IA_SEN, "R", TWO_WAY, cs)
    assert m.contract is not None and m.contract.external_id == "P-B" and m.sign == 1
    assert "Bob" in m.note


def test_candidate_without_party_is_ambiguous() -> None:
    cs = [ext("P-A", None, sem=Semantics.CANDIDATE, cand="Alice"), ext("P-B", "R")]
    m = match_source(IA_SEN, "D", TWO_WAY, cs)
    assert m.contract is None and m.ambiguous


def test_two_same_party_contracts_ambiguous_and_dedupe() -> None:
    assert match_source(IA_SEN, "D", TWO_WAY, [ext("A", "D"), ext("B", "D")]).ambiguous
    m = match_source(IA_SEN, "D", TWO_WAY, [ext("A", "D"), ext("A", "D")])
    assert m.contract is not None


def test_wrong_race_and_inactive_ignored() -> None:
    other = RaceKey(office=Office.GOVERNOR, state="IA")
    house = RaceKey(office=Office.HOUSE, state="IA", district=1)
    cs = [ext("G", "D", race=other), ext("H", "D", race=house), ext("X", "D", active=False)]
    m = match_source(IA_SEN, "D", TWO_WAY, cs)
    assert m.contract is None and "no external market" in m.note
    m2 = match_source(RaceKey(office=Office.HOUSE, state="IA", district=2), "D", TWO_WAY, cs)
    assert m2.contract is None


def test_external_from_dict_variants() -> None:
    c = external_from_dict({
        "source": "polymarket", "token_id": "123", "condition_id": "0xabc",
        "title": "Iowa Senate", "office": "Senate", "state": "Iowa", "party": "Republican",
        "semantics": "party", "yes_bid": 40, "yes_ask": 44, "status": "active",
    })
    assert c is not None and c.race == IA_SEN and c.party == "R"
    assert c.bid == pytest.approx(0.40) and c.mid == pytest.approx(0.42)
    h = external_from_dict({"source": "kalshi", "ticker": "K1", "office": "house",
                            "state": "AZ", "district": "06", "party": "D"})
    assert h is not None and h.race == RaceKey(office=Office.HOUSE, state="AZ", district=6)
    ch = external_from_dict({"source": "kalshi", "ticker": "C", "office": "chamber",
                             "state": None, "chamber": "House", "party": "D"})
    assert ch is not None and ch.race == RaceKey(office=Office.CHAMBER, state="US-HOUSE")
    assert external_from_dict({"source": "kalshi"}) is None


def test_load_external_snapshot_shapes(tmp_path: Path) -> None:
    p = tmp_path / "k.json"
    p.write_text(json.dumps({"markets": [{"ticker": "K", "office": "senate", "state": "IA",
                                          "party": "D"}]}))
    assert len(load_external_snapshot(p, Source.KALSHI)) == 1
    assert load_external_snapshot(tmp_path / "missing.json", Source.KALSHI) == []


# ---------------------------------------------------------------- flags


def test_flags() -> None:
    assert flags_for(RaceKey(office=Office.SENATE, state="ME")).rcv
    assert not flags_for(RaceKey(office=Office.GOVERNOR, state="ME")).rcv
    assert flags_for(RaceKey(office=Office.HOUSE, state="ME", district=2)).rcv
    assert flags_for(RaceKey(office=Office.GOVERNOR, state="AK")).rcv
    assert flags_for(RaceKey(office=Office.SENATE, state="GA")).runoff
    assert not flags_for(RaceKey(office=Office.SENATE, state="LA")).runoff
    assert flags_for(RaceKey(office=Office.SENATE, state="NE")).third_party
    assert flags_for(RaceKey(office=Office.HOUSE, state="NY", district=17)).fusion
    assert no_major_nominee(RaceKey(office=Office.SENATE, state="SD"))
    assert flags_for(RaceKey(office=Office.CHAMBER, state="US-HOUSE")) == RaceFlags()


# ---------------------------------------------------------------- table


def _raw(mid: str, title: str, ex: str) -> dict[str, object]:
    return {"id": mid, "title": title, "status": "open", "categories": [],
            "exchanges": [{"id": ex, "option": "YES", "initialPrice": 0.5}]}


def _universe() -> Universe:
    return Universe.from_raw([
        _raw("1", "Will the Democratic Party win the Iowa Senate?", "10"),
        _raw("2", "Will the Republican Party win the Iowa Senate?", "11"),
        _raw("3", "Will the Democratic Party win the Nebraska Senate?", "12"),
        _raw("4", "Will the Independent Party win the Nebraska Senate?", "13"),
        _raw("5", "Will the Democratic Party win the AZ-06 House race?", "14"),
    ])


NE_SEN = RaceKey(office=Office.SENATE, state="NE")
AZ6 = RaceKey(office=Office.HOUSE, state="AZ", district=6)


def _externals() -> tuple[list[ExternalContract], list[ExternalContract]]:
    kalshi = [ext("K-IA-R", "R", bid=0.6, ask=0.62), ext("K-NE-R", "R", race=NE_SEN),
              ext("K-AZ6-D", "D", race=AZ6, bid=0.5, ask=0.52)]
    poly = [ext("P-IA-D", "D", src=Source.POLYMARKET, bid=0.38, ask=0.40),
            ext("P-IA-R", "R", src=Source.POLYMARKET, bid=0.59, ask=0.61),
            ext("P-NE-I", None, src=Source.POLYMARKET, race=NE_SEN, sem=Semantics.CANDIDATE,
                cand="Osborn")]
    return kalshi, poly


def test_build_table_rows() -> None:
    k, p = _externals()
    t = build_table(_universe(), k, p)
    assert isinstance(t, MappingProvider)
    d = t.get("10")
    assert d is not None
    assert d.kalshi_ticker == "K-IA-R" and d.kalshi_sign == -1
    assert d.poly_token_id == "P-IA-D" and d.poly_sign == 1 and d.poly_market_id == "m-P-IA-D"
    assert d.status is MappingStatus.AUTO and not t.is_verified("10")
    r = t.get("11")
    assert r is not None and r.kalshi_sign == 1 and r.poly_token_id == "P-IA-R"
    ne_d = t.get("12")
    assert ne_d is not None and ne_d.third_party_flag and ne_d.kalshi_ticker is None
    assert ne_d.poly_token_id is None and "AMBIGUOUS" in ne_d.notes
    ind = t.get("13")
    assert ind is not None and ind.party is None and "Independent" in ind.notes
    assert t.party("14") is Party.DEM and t.get("14").district == 6  # type: ignore[union-attr]
    assert all(r.status is MappingStatus.AUTO for r in t.rows())


def test_csv_round_trip(tmp_path: Path) -> None:
    k, p = _externals()
    t = build_table(_universe(), k, p)
    path = tmp_path / "race_map.csv"
    t.save(path)
    header = path.read_text().splitlines()[0].split(",")
    assert header == CSV_COLUMNS
    t2 = MappingTable.load(path)
    assert list(t2.rows()) == list(t.rows())


def _row(ex: str, **kw: object) -> MappingRow:
    base: dict[str, object] = dict(
        sig_market_id="1", sig_exchange_id=ex, title="t", party=Party.DEM,
        office=Office.SENATE, state="IA",
    )
    base.update(kw)
    return MappingRow(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "rows",
    [
        [_row("1"), _row("1")],
        [_row("1", status=MappingStatus.VERIFIED)],
        [_row("1", kalshi_sign=-1)],
        [_row("1", kalshi_ticker="K", kalshi_semantics=Semantics.PARTY, kalshi_sign=-1,
              third_party_flag=True)],
        [_row("1", kalshi_ticker="K")],
        [_row("1", office=Office.HOUSE)],
        [_row("1", party=None, kalshi_ticker="K", kalshi_semantics=Semantics.PARTY,
              status=MappingStatus.VERIFIED)],
    ],
)
def test_validation_rejects(rows: list[MappingRow]) -> None:
    with pytest.raises(MappingValidationError):
        MappingTable(rows)


def test_load_rejects_bad_sign_and_columns(tmp_path: Path) -> None:
    t = MappingTable([_row("1", kalshi_ticker="K", kalshi_semantics=Semantics.PARTY)])
    path = tmp_path / "m.csv"
    t.save(path)
    txt = path.read_text()
    bad = tmp_path / "bad.csv"
    bad.write_text(txt.replace("party,1,", "party,2,"))
    with pytest.raises(MappingValidationError):
        MappingTable.load(bad)
    bad.write_text(txt.replace("poly_sign,", "polysign,"))
    with pytest.raises(MappingValidationError):
        MappingTable.load(bad)


# ---------------------------------------------------------------- approvals


def _order(t: MappingTable, flagged: set[str] | None = None) -> ReviewOrder:
    return ReviewOrder("now", tuple(r.sig_exchange_id for r in t.rows()),
                       frozenset(flagged or set()))


def test_approve_ids_and_audit_note() -> None:
    k, p = _externals()
    t = build_table(_universe(), k, p)
    now = datetime(2026, 10, 1, 13, 0, tzinfo=UTC)
    changed, skipped = t.approve(["10", "13", "12", "999"], now=now)
    assert changed == ["10"]
    assert any("13" in s for s in skipped)  # independent: no party
    assert any("12" in s for s in skipped)  # no external id
    assert any("999" in s for s in skipped)
    r = t.get("10")
    assert r is not None and r.status is MappingStatus.VERIFIED
    assert "[verified by nate at 2026-10-01T13:00:00Z]" in r.notes
    assert t.is_verified("10")


def test_approve_top_n_plus_flagged_with_rejects(tmp_path: Path) -> None:
    rows = [_row(str(i), kalshi_ticker=f"K{i}", kalshi_semantics=Semantics.PARTY)
            for i in range(1, 71)]
    t = MappingTable(rows)
    order = _order(t, flagged={"65", "3"})
    changed, _ = t.approve("top60+flagged", review_order=order, exclude_rows=[4])
    assert len(changed) == 60  # 1..60 minus row 4 plus flagged 65
    assert "65" in changed and "4" not in changed and "61" not in changed
    r4 = t.get("4")
    assert r4 is not None and r4.status is MappingStatus.REJECTED
    p = tmp_path / "o.json"
    order.save(p)
    assert ReviewOrder.load(p) == order
    with pytest.raises(ValueError):
        t.approve("top60+flagged")
    with pytest.raises(ValueError):
        order.exchange_for_row(0)


def test_rebuild_keeps_verified_only_if_unchanged() -> None:
    k, p = _externals()
    t = build_table(_universe(), k, p)
    t.approve(["10", "11"])
    same = build_table(_universe(), k, p, previous=t)
    assert same.is_verified("10") and same.is_verified("11")
    k2 = [c for c in k if c.external_id != "K-IA-R"]
    changed = build_table(_universe(), k2, p, previous=t)
    r10 = changed.get("10")
    assert r10 is not None and r10.status is MappingStatus.AUTO and "WAS VERIFIED" in r10.notes


# ---------------------------------------------------------------- review sheet


def test_review_sheet_sorted_by_gap_and_signs_applied() -> None:
    k, p = _externals()
    t = build_table(_universe(), k, p)
    quotes = {"10": (0.50, 0.54), "11": (0.60, 0.62), "14": (0.80, 0.84)}
    lines = review_lines(t, k, p, quotes)
    first = lines[0]
    assert first.row.sig_exchange_id == "14"  # gap 0.82 - 0.51 = 0.31
    d = next(ln for ln in lines if ln.row.sig_exchange_id == "10")
    assert d.kalshi_p == pytest.approx(1 - 0.61)  # inverted
    assert d.poly_p == pytest.approx(0.39)
    assert d.gap == pytest.approx(0.52 - 0.39)
    assert first.flagged  # big gap
    md = render_review_sheet(lines, generated_at=datetime(2026, 10, 1, tzinfo=UTC),
                             universe_report={"total_markets": 5, "parsed": 5,
                                              "parse_failures": []},
                             external_status="test")
    assert "approve top 60" in md and "| 1 |" in md and "flipped" in md
    assert "NO candidate" in md  # NE D row note


def test_adapter_for_workstream_c_shape() -> None:
    row = {
        "source": "kalshi", "external_id": "SENATENE-26-OSB", "event_id": "SENATENE-26",
        "series_id": None, "market_id": None, "title": "Nebraska Senate winner?",
        "subtitle": "Dan Osborn (I)", "office": "senate", "state": "NE", "district": None,
        "party": None, "candidate": "Dan Osborn", "semantics": "candidate",
        "yes_means": "Osborn wins", "status": "active", "bid": 0.3, "ask": 0.33,
        "last": 0.31, "party_inferred": False, "third_party": True, "notes": [],
    }
    c = external_from_dict(row)
    assert c is not None and c.party == "I" and c.semantics is Semantics.CANDIDATE
    assert c.outcome_label == "Dan Osborn (I)" and "Osborn" in c.display
    inferred = external_from_dict({**row, "party": "R", "third_party": False,
                                   "party_inferred": True, "external_id": "X"})
    assert inferred is not None and inferred.party_inferred
    m = match_source(NE_SEN, "R", THIRD, [inferred])
    assert m.contract is not None and "INFERRED" in m.note


def test_party_semantics_preferred_over_candidate() -> None:
    cs = [ext("K-D", "D"), ext("K-CAND-D", "D", sem=Semantics.CANDIDATE, cand="Alice"),
          ext("K-CAND-X", None, sem=Semantics.CANDIDATE, cand="Zed")]
    m = match_source(IA_SEN, "D", TWO_WAY, cs)
    assert m.contract is not None and m.contract.external_id == "K-D"


def test_candidate_fallback_negligible_rules() -> None:
    c = Semantics.CANDIDATE
    main = ext("D1", "D", sem=c, cand="Main", bid=0.70, ask=0.72)
    stale_d = ext("D2", "D", sem=c, cand="Stale", ask=0.001)
    stale_x = ext("X1", None, sem=c, cand="Unknown", ask=0.001)
    m = match_source(IA_SEN, "D", TWO_WAY, [main, stale_d, stale_x])
    assert m.contract is not None and m.contract.external_id == "D1" and "ignored 1" in m.note
    live_x = ext("X2", None, sem=c, cand="Real", bid=0.2, ask=0.25)
    assert match_source(IA_SEN, "D", TWO_WAY, [main, live_x]).ambiguous
    two_live = [main, ext("D3", "D", sem=c, cand="Other", bid=0.1, ask=0.12)]
    assert match_source(IA_SEN, "D", TWO_WAY, two_live).ambiguous
    unpriced = ext("D4", "D", sem=c, cand="NoPrice")
    assert match_source(IA_SEN, "D", TWO_WAY, [main, unpriced]).ambiguous


def test_contract_warnings() -> None:
    from sigcup.data.mapping import contract_warnings

    ky = RaceKey(office=Office.SENATE, state="KY")
    c = ExternalContract(source=Source.KALSHI, external_id="SENATELA-26-D",
                         title="Kentucky Senate winner?", yes_means="Senator of Kentucky 2027")
    w = contract_warnings(ky, c)
    assert any("ticker says LA" in x for x in w) and not any("mention" in x for x in w)
    nh = RaceKey(office=Office.GOVERNOR, state="NH")
    c2 = ExternalContract(source=Source.KALSHI, external_id="GOVPARTYNH-28-D",
                          title="New Hampshire Governor winner?",
                          yes_means="pursuant to the 2026 election")
    assert any("ticker year '28'" in x for x in contract_warnings(nh, c2))
    ok = ExternalContract(source=Source.KALSHI, external_id="KXSENATELA-26NOV-R",
                          title="Louisiana Senate winner?", yes_means="term beginning in 2027")
    assert contract_warnings(RaceKey(office=Office.SENATE, state="LA"), ok) == []
    wrong = ExternalContract(source=Source.POLYMARKET, external_id="1", title="Ohio Senate")
    assert contract_warnings(ky, wrong)
