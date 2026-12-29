"""New-market sniper: listing diff, auto-verify rule, approvals, go-live sequence, alerts,
pacing. FakeClock + fakes only (no network, no SIG calls)."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from sigcup.bots.new_markets import (
    APPROVED_MARK,
    LADDER_STRATEGY,
    PENDING_MARK,
    SNIPE_STRATEGY,
    CachedContractSource,
    ChangeKind,
    MarketSnap,
    NewMarketConfig,
    SlidingPacer,
    assess_mapping,
    bucket_front,
    build_new_market_sniper,
    diff_listings,
    ladder_price,
    quote_mid,
    resolve_key,
    size_by_cost,
    snipe_legs,
    telegram_command,
)
from sigcup.core.bus import EventBus
from sigcup.core.clock import FakeClock
from sigcup.core.models import (
    AlertEvent,
    AlertLevel,
    BookLevel,
    ExternalQuote,
    ExternalQuoteEvent,
    FairValue,
    KeyName,
    KillEvent,
    MappingRow,
    MappingStatus,
    Office,
    OrderBook,
    OrderIntent,
    OrderRecord,
    OrderStatus,
    Party,
    RaceKey,
    RejectReason,
    RiskDecision,
    Semantics,
    Side,
    Source,
)
from sigcup.data.mapping import ExternalContract, MappingTable, build_row
from sigcup.data.universe import TitleParseError, market_from_api, parse_title

T0 = datetime(2026, 10, 1, 20, 0, 0, tzinfo=UTC)
IA = RaceKey(office=Office.GOVERNOR, state="IA")


# --------------------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------------------


def raw_market(mid: str, ex: str, title: str, status: str = "open",
               extra_ex: Sequence[str] = ()) -> dict[str, Any]:
    return {"id": mid, "title": title, "status": status, "isComposite": False,
            "isMultiOutcome": False, "categories": ["Politics"],
            "exchanges": [{"id": e, "option": None, "initialPrice": 0.5, "latestPrice": None}
                          for e in (ex, *extra_ex)]}


BASE = [raw_market("388", "1077", "Will the Republican Party win the Rhode Island Senate?")]
NEW_IA = raw_market("500", "1080", "Will the Democratic Party win the Iowa Governor?")


class FakeHttp:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.markets: list[dict[str, Any]] = list(BASE)
        self.books: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[datetime, str, dict[str, Any]]] = []
        self.page = 100
        self.fail = False

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        params = params or {}
        self.calls.append((self.clock.now(), path, dict(params)))
        if self.fail:
            raise RuntimeError("boom")
        if path == "/markets":
            start = int(params.get("cursor") or 0)
            rows = self.markets[start: start + self.page]
            nxt = start + self.page
            more = nxt < len(self.markets)
            return {"data": rows, "pagination": {"hasMore": more,
                                                 "nextCursor": str(nxt) if more else None}}
        if path.startswith("/exchanges/") and path.endswith("/orderbook"):
            ex = path.split("/")[2]
            return self.books.get(ex, {"exchangeId": ex, "marketId": "500", "bids": [],
                                       "asks": []})
        raise AssertionError(path)

    def listing_reads(self) -> int:
        return sum(1 for _, p, _ in self.calls if p == "/markets")


class FakeFV:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.vals: dict[str, tuple[float, float]] = {}
        self.reloads = 0
        self.quotes: list[ExternalQuote] = []

    def set(self, ex: str, p: float, conf: float = 1.0) -> None:
        self.vals[ex] = (p, conf)

    def get(self, exchange_id: str) -> FairValue | None:
        v = self.vals.get(exchange_id)
        if v is None:
            return None
        now = self.clock.now()
        return FairValue(exchange_id=exchange_id, p=v[0], confidence=v[1], ts=now, input_ts=now)

    def reload_mapping(self) -> None:
        self.reloads += 1

    def on_quote(self, q: ExternalQuote) -> list[FairValue]:
        self.quotes.append(q)
        return []


class FakeBooks:
    def __init__(self) -> None:
        self.books: dict[str, OrderBook] = {}
        self.applied = 0

    def get(self, exchange_id: str) -> OrderBook | None:
        return self.books.get(exchange_id)

    def apply(self, book: OrderBook) -> bool:
        self.books[book.exchange_id] = book
        self.applied += 1
        return True


class FakeRealtime:
    def __init__(self) -> None:
        self.added: list[list[str]] = []
        self.books = FakeBooks()

    async def add_markets(self, market_ids: Sequence[str]) -> list[str]:
        self.added.append(list(market_ids))
        return list(market_ids)


class RealtimeNoAdd:
    def __init__(self) -> None:
        self.books = FakeBooks()


class FakeCatcherCfg(BaseModel):
    model_config = ConfigDict(frozen=True)
    deep_enabled: bool = True
    deep_exchanges: tuple[str, ...] = ("1077",)


class FakeCatcher:
    def __init__(self, deep: bool = True, stopped: bool = False) -> None:
        self.cfg = FakeCatcherCfg(deep_enabled=deep)
        self.stopped = stopped
        self.set_calls = 0

    def set_config(self, cfg: FakeCatcherCfg) -> None:
        self.cfg = cfg
        self.set_calls += 1


class FakeGateway:
    def __init__(self, approve: bool = True) -> None:
        self.approve = approve
        self.intents: list[OrderIntent] = []
        self.batches: list[list[OrderIntent]] = []
        self.cancels: list[str] = []
        self.cancel_all_calls = 0
        self.bot = KeyName.EXTRA4

    def _one(self, i: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        self.intents.append(i)
        if not self.approve:
            return RiskDecision(intent_id=i.intent_id, approved=False,
                                reasons=[RejectReason.MAX_EXCHANGE_POSITION],
                                detail="cap"), None
        key = uuid.uuid4()
        rec = OrderRecord(idempotency_key=key, intent_id=i.intent_id, key_name=i.bot,
                          exchange_id=i.exchange_id, status=OrderStatus.RESTING,
                          order_id=f"o{len(self.intents)}")
        return RiskDecision(intent_id=i.intent_id, approved=True, idempotency_key=key), rec

    async def submit(self, intent: OrderIntent) -> tuple[RiskDecision, OrderRecord | None]:
        return self._one(intent)

    async def submit_batch(self, intents: Sequence[OrderIntent]
                           ) -> list[tuple[RiskDecision, OrderRecord | None]]:
        self.batches.append(list(intents))
        return [self._one(i) for i in intents]

    async def submit_multi_leg(self, group: Any) -> Any:
        raise AssertionError("not used")

    async def cancel_all(self, **kw: Any) -> int:
        self.cancel_all_calls += 1
        return 0

    async def cancel_order(self, order_id: str, *, reason: str) -> bool:
        self.cancels.append(order_id)
        return True


def kc(ticker: str = "GOVPARTYIA-26-D", party: str = "D", race: RaceKey = IA,
       sem: Semantics = Semantics.PARTY, inferred: bool = False) -> ExternalContract:
    return ExternalContract(source=Source.KALSHI, external_id=ticker, title="Iowa Governor",
                            yes_means="Democratic Party wins the 2026 Iowa governor race",
                            close_time="2026-11-04T00:00:00Z", office=race.office,
                            state=race.state, district=race.district,
                            party=party,  # type: ignore[arg-type]
                            semantics=sem, party_inferred=inferred, bid=0.44, ask=0.46,
                            candidate="Rob Sand" if sem is Semantics.CANDIDATE else None)


def pc(token: str = "tokIA-D", party: str = "D", race: RaceKey = IA,
       sem: Semantics = Semantics.PARTY) -> ExternalContract:
    return ExternalContract(source=Source.POLYMARKET, external_id=token, market_id="0xia",
                            title="Iowa Governor Election Winner",
                            yes_means="Democratic Party wins Iowa governor 2026",
                            close_time="2026-11-04T00:00:00Z", office=race.office,
                            state=race.state, district=race.district,
                            party=party,  # type: ignore[arg-type]
                            semantics=sem, bid=0.45, ask=0.47)


class FakeContracts:
    def __init__(self, k: list[ExternalContract] | None = None,
                 p: list[ExternalContract] | None = None) -> None:
        self.k = [kc()] if k is None else k
        self.p = [pc()] if p is None else p
        self.calls: list[RaceKey] = []

    async def contracts_for(self, race: RaceKey
                            ) -> tuple[list[ExternalContract], list[ExternalContract]]:
        self.calls.append(race)
        return ([c for c in self.k if c.race == race], [c for c in self.p if c.race == race])


class FakeQuotes:
    def __init__(self, mids: dict[str, tuple[float, float]] | None = None) -> None:
        self.mids = mids if mids is not None else {"GOVPARTYIA-26-D": (0.44, 0.46),
                                                   "tokIA-D": (0.455, 0.465)}
        self.calls: list[tuple[list[str], list[str]]] = []

    async def fetch(self, kalshi_tickers: Sequence[str], poly_tokens: Sequence[str]
                    ) -> list[ExternalQuote]:
        self.calls.append((list(kalshi_tickers), list(poly_tokens)))
        out = []
        for src, ids in ((Source.KALSHI, kalshi_tickers), (Source.POLYMARKET, poly_tokens)):
            for i in ids:
                if i in self.mids:
                    b, a = self.mids[i]
                    out.append(ExternalQuote(source=src, external_id=i, bid=b, ask=a, last=None))
        return out


def base_rows() -> list[MappingRow]:
    return [MappingRow(
        sig_market_id="388", sig_exchange_id="1077",
        title="Will the Republican Party win the Rhode Island Senate?", party=Party.REP,
        office=Office.SENATE, state="RI", kalshi_ticker="SENATERI-26-R",
        kalshi_semantics=Semantics.PARTY, poly_token_id="tokRI-R", poly_market_id="0xri",
        poly_semantics=Semantics.PARTY, status=MappingStatus.VERIFIED)]


def ia_auto_row(notes: str) -> MappingRow:
    return MappingRow(
        sig_market_id="500", sig_exchange_id="1080",
        title="Will the Democratic Party win the Iowa Governor?", party=Party.DEM,
        office=Office.GOVERNOR, state="IA", kalshi_ticker="GOVPARTYIA-26-D",
        kalshi_semantics=Semantics.PARTY, status=MappingStatus.AUTO, notes=notes)


class Rig:
    def __init__(self, tmp_path: Path, *, catcher: Any = None, realtime: Any = "default",
                 quotes: FakeQuotes | None = None, contracts: FakeContracts | None = None,
                 gateway: FakeGateway | None = None, rows: list[MappingRow] | None = None,
                 **cfg: Any) -> None:
        self.clock = FakeClock(T0)
        self.bus = EventBus()
        self.alerts_sub = self.bus.subscribe(AlertEvent, name="test-alerts")
        self.quotes_sub = self.bus.subscribe(ExternalQuoteEvent, name="test-quotes")
        self.http = FakeHttp(self.clock)
        self.mapping = MappingTable(rows if rows is not None else base_rows())
        self.fv = FakeFV(self.clock)
        self.rt = FakeRealtime() if realtime == "default" else realtime
        self.gw = gateway or FakeGateway()
        self.quotes = quotes or FakeQuotes()
        self.contracts = contracts or FakeContracts()
        self.registered: list[str] = []
        self.map_path = tmp_path / "race_map.csv"
        self.inbox = tmp_path / "inbox.jsonl"
        self.cfg = NewMarketConfig(mapping_path=self.map_path, inbox_path=self.inbox, **cfg)
        self.bot = build_new_market_sniper(
            http_reader=self.http, settings=None, mapping_table=self.mapping,
            fv_engine=self.fv, realtime=self.rt, catcher=catcher,
            gateways={KeyName.EXTRA4: self.gw}, bus=self.bus, clock=self.clock,
            config=self.cfg, contract_source=self.contracts, quote_source=self.quotes,
            register_market=lambda um: self.registered.append(um.market.market_id))

    def titles(self) -> list[str]:
        return [a.title for a in self.bot.alerts]

    def run(self, coro: Any) -> Any:
        return asyncio.run(coro)


# --------------------------------------------------------------------------------------
# Listing diff
# --------------------------------------------------------------------------------------


def snaps(*items: tuple[str, str, tuple[str, ...]]) -> list[MarketSnap]:
    return [MarketSnap(mid, f"T{mid}", status, exs) for mid, status, exs in items]


def test_diff_first_poll_reports_only_unmapped_markets() -> None:
    cur = snaps(("1", "open", ("10",)), ("2", "open", ("20",)), ("3", "closed", ("30",)))
    ch = diff_listings(None, cur, known_exchanges={"10", "30"})
    assert [(c.kind, c.market_id) for c in ch] == [(ChangeKind.NEW_MARKET, "2")]


def test_diff_new_market_new_exchange_reopen_close_removed() -> None:
    prev = {s.market_id: s for s in snaps(("1", "open", ("10",)), ("2", "closed", ("20",)),
                                          ("3", "open", ("30",)), ("4", "open", ("40",)))}
    cur = snaps(("1", "open", ("10", "11")), ("2", "open", ("20",)),
                ("3", "settled", ("30",)), ("5", "open", ("50",)))
    ch = diff_listings(prev, cur, known_exchanges={"10", "20", "30", "40"})
    kinds = {(c.kind, c.market_id) for c in ch}
    assert kinds == {(ChangeKind.NEW_EXCHANGE, "1"), (ChangeKind.REOPENED, "2"),
                     (ChangeKind.STATUS, "3"), (ChangeKind.NEW_MARKET, "5"),
                     (ChangeKind.REMOVED, "4")}
    ne = next(c for c in ch if c.kind is ChangeKind.NEW_EXCHANGE)
    assert ne.exchange_ids == ("11",)
    re_ = next(c for c in ch if c.kind is ChangeKind.REOPENED)
    assert (re_.old_status, re_.new_status) == ("closed", "open")


def test_diff_no_changes_and_open_to_closed_is_status_not_reopen() -> None:
    prev = {s.market_id: s for s in snaps(("1", "open", ("10",)))}
    assert diff_listings(prev, snaps(("1", "open", ("10",))), {"10"}) == []
    ch = diff_listings(prev, snaps(("1", "closed", ("10",))), {"10"})
    assert [c.kind for c in ch] == [ChangeKind.STATUS]


def test_diff_new_listing_already_mapped_is_not_new() -> None:
    prev = {s.market_id: s for s in snaps(("1", "open", ("10",)))}
    ch = diff_listings(prev, snaps(("1", "open", ("10",)), ("2", "open", ("20",))),
                       {"10", "20"})
    assert ch == []


# --------------------------------------------------------------------------------------
# Title parsing on realistic new titles
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("title,office,state,district,party", [
    ("Will the Democratic Party win the Iowa Governor?", Office.GOVERNOR, "IA", None, "D"),
    ("Will the Republican Party win the New Hampshire Senate?", Office.SENATE, "NH", None,
     "R"),
    ("Will the Republican Party win the NY-04 House race?", Office.HOUSE, "NY", 4, "R"),
    ("Will the Democratic Party win the WY-AL House race?", Office.HOUSE, "WY", 0, "D"),
    ("Will the Independent Party win the Maine Governor?", Office.GOVERNOR, "ME", None, "I"),
    ("Will the Democratic Party win the U.S. Senate?", Office.CHAMBER, "US-SENATE", None,
     "D"),
])
def test_parse_realistic_new_titles(title: str, office: Office, state: str,
                                    district: int | None, party: str) -> None:
    p = parse_title(title)
    assert (p.race.office, p.race.state, p.race.district, p.party_label) == (
        office, state, district, party)


@pytest.mark.parametrize("title", [
    "Will Democrats win the Iowa Senate?",
    "Will the Democratic Party win the Iowa Senate special election?",
    "Will the Democratic Party win the Iowa Lt. Governor?",
    "Will the Democratic Party win the XX-01 House race?",
    "Will the Democratic Party win the Puerto Rico Governor?",
])
def test_unexpected_titles_do_not_parse(title: str) -> None:
    with pytest.raises(TitleParseError):
        parse_title(title)


# --------------------------------------------------------------------------------------
# Auto-verify rule
# --------------------------------------------------------------------------------------


def _assess(raw: dict[str, Any] | None = None, k: list[ExternalContract] | None = None,
            p: list[ExternalContract] | None = None, kp: float | None = 0.45,
            pp: float | None = 0.46, rows: list[MappingRow] | None = None,
            row_update: dict[str, Any] | None = None) -> Any:
    um = market_from_api(raw or NEW_IA)
    k = [kc()] if k is None else k
    p = [pc()] if p is None else p
    row = build_row(um, k, p)
    if row_update:
        row = row.model_copy(update=row_update)
    kcon = next((c for c in k if c.external_id == row.kalshi_ticker), None)
    pcon = next((c for c in p if c.external_id == row.poly_token_id), None)
    return assess_mapping(um, row, kcon, pcon, kp, pp, rows if rows is not None else
                          base_rows(), agree_within=0.03)


def test_auto_verify_passes_only_when_everything_holds() -> None:
    a = _assess()
    assert a.passed, a.summary()
    assert a.score == pytest.approx(1.0)


@pytest.mark.parametrize("case,failing", [
    ("kalshi_candidate", "kalshi_party"),
    ("poly_missing", "poly_party"),
    ("kalshi_inferred", "kalshi_party"),
    ("gap_004", "sources_agree"),
    ("no_live_poly", "sources_agree"),
    ("inverted", "exact_race"),
    ("check_note", "exact_race"),
    ("rcv_flag", "no_flags"),
    ("third_party_flag", "no_flags"),
    ("fusion_flag", "no_flags"),
    ("runoff_flag", "no_flags"),
    ("independent_title", "title_template"),
    ("unparsed_title", "title_template"),
    ("two_exchanges", "binary_market"),
    ("duplicate", "no_duplicate"),
])
def test_each_failing_condition_blocks_auto_verify(case: str, failing: str) -> None:
    kw: dict[str, Any] = {}
    if case == "kalshi_candidate":
        kw["k"] = [kc(sem=Semantics.CANDIDATE)]
    elif case == "poly_missing":
        kw["p"] = []
    elif case == "kalshi_inferred":
        kw["k"] = [kc(inferred=True)]
    elif case == "gap_004":
        kw["kp"], kw["pp"] = 0.45, 0.49
    elif case == "no_live_poly":
        kw["pp"] = None
    elif case == "inverted":
        kw["k"] = [kc(ticker="GOVPARTYIA-26-R", party="R")]
        kw["p"] = [pc(token="tokIA-R", party="R")]
    elif case == "check_note":
        kw["row_update"] = {"notes": "kalshi: CHECK: ticker says IL, contract text says IA"}
    elif case in ("rcv_flag", "third_party_flag", "fusion_flag", "runoff_flag"):
        kw["row_update"] = {case: True}
    elif case == "independent_title":
        kw["raw"] = raw_market("501", "1081", "Will the Independent Party win the Iowa "
                                              "Governor?")
    elif case == "unparsed_title":
        kw["raw"] = raw_market("501", "1081", "Will Democrats win the Iowa Governor?")
    elif case == "two_exchanges":
        raw = raw_market("501", "1081", "Will the Democratic Party win the Iowa Governor?")
        um = market_from_api(raw)
        row = build_row(um, [kc()], [pc()])
        um2 = market_from_api(raw_market("501", "1081", raw["title"], extra_ex=("1082",)))
        a = assess_mapping(um2, row, kc(), pc(), 0.45, 0.46, base_rows())
        assert not a.passed and failing in {c.name for c in a.failures}
        return
    elif case == "duplicate":
        dup = [*base_rows(), MappingRow(
            sig_market_id="499", sig_exchange_id="1070", title="old IA Gov D", party=Party.DEM,
            office=Office.GOVERNOR, state="IA", status=MappingStatus.AUTO)]
        kw["rows"] = dup
    a = _assess(**kw)
    assert not a.passed
    assert failing in {c.name for c in a.failures}, a.summary()
    assert a.score < 1.0


def test_quote_mid_requires_two_sided_tight_quote() -> None:
    q = ExternalQuote(source=Source.KALSHI, external_id="x", bid=0.40, ask=0.42, last=0.9)
    assert quote_mid(q, 0.10) == pytest.approx(0.41)
    assert quote_mid(q.model_copy(update={"ask": None}), 0.10) is None
    assert quote_mid(q.model_copy(update={"ask": 0.60}), 0.10) is None
    assert quote_mid(None, 0.10) is None


# --------------------------------------------------------------------------------------
# Onboarding sequence (auto-verified)
# --------------------------------------------------------------------------------------


def _with_seed_book(rig: Rig) -> None:
    # SIG MM seeds the fresh book far from consensus (fair ~0.455): asks 0.30, bids 0.25.
    rig.http.books["1080"] = {"exchangeId": "1080", "marketId": "500",
                              "bids": [{"price": 0.25, "quantity": 1000}],
                              "asks": [{"price": 0.30, "quantity": 1000}]}


def test_new_market_auto_verified_and_goes_live_with_own_ladder(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    _with_seed_book(rig)
    rig.run(rig.bot.poll_once())  # baseline: nothing new
    assert rig.bot.changes == [] and rig.gw.intents == []
    rig.http.markets.append(NEW_IA)
    rig.fv.set("1080", 0.455)
    changes = rig.run(rig.bot.poll_once())
    assert [c.kind for c in changes] == [ChangeKind.NEW_MARKET]
    row = rig.mapping.get("1080")
    assert row is not None and row.status is MappingStatus.VERIFIED
    assert "auto-verified by new-market rule at 2026-10-01T20:00:00Z" in row.notes
    assert "[verified by new-market rule at" in row.notes
    # persisted
    saved = MappingTable.load(rig.map_path)
    assert saved.is_verified("1080") and saved.is_verified("1077")
    # go-live sequence
    assert rig.registered == ["500"]
    assert rig.rt.added == [["500"]]
    assert rig.fv.reloads == 1
    assert rig.rt.books.applied == 1  # REST seed of the fresh book into the cache
    assert any(q.external_id == "GOVPARTYIA-26-D" for q in rig.fv.quotes)  # bridge
    snipes = [i for i in rig.gw.intents if i.strategy == SNIPE_STRATEGY]
    ladder = [i for i in rig.gw.intents if i.strategy == LADDER_STRATEGY]
    assert [(i.side, i.price, i.quantity) for i in snipes] == [(Side.YES, 0.30, 1000)]
    assert snipes[0].expiration == T0 + timedelta(seconds=15)
    # fair 0.455: YES 0.40 -> 0.055; NO fair 0.545 -> 0.40 -> 0.145; deeper levels < 0.005
    assert sorted((i.side.value, i.price) for i in ladder) == [("no", 0.145), ("yes", 0.055)]
    assert all(i.quantity * i.price <= 1500 + 1e-6 for i in ladder)
    assert all(i.bot is KeyName.EXTRA4 and i.min_edge >= 0.40 for i in ladder)
    assert rig.gw.cancel_all_calls == 0
    titles = rig.titles()
    assert any(t.startswith("NEW MARKET auto-verified") for t in titles)
    assert any(t.startswith("LIVE on new market") for t in titles)
    auto = next(a for a in rig.bot.alerts if a.title.startswith("NEW MARKET auto-verified"))
    assert "Mapping confidence: 1.00" in auto.body and "K 0.450 / P 0.460" in auto.body


def test_go_live_uses_catcher_deep_ladder_when_running(tmp_path: Path) -> None:
    cat = FakeCatcher(deep=True)
    rig = Rig(tmp_path, catcher=cat)
    _with_seed_book(rig)
    rig.run(rig.bot.poll_once())
    rig.http.markets.append(NEW_IA)
    rig.fv.set("1080", 0.455)
    rig.run(rig.bot.poll_once())
    assert cat.set_calls == 1 and cat.cfg.deep_exchanges == ("1077", "1080")
    assert [i.strategy for i in rig.gw.intents] == [SNIPE_STRATEGY]  # no own ladder
    # closing the market removes it from the catcher targets again
    rig.http.markets[-1] = {**NEW_IA, "status": "closed"}
    rig.run(rig.bot.poll_once())
    assert cat.cfg.deep_exchanges == ("1077",)
    assert "1080" not in rig.bot.live


def test_stopped_catcher_is_respected_no_deep_ladder(tmp_path: Path) -> None:
    rig = Rig(tmp_path, catcher=FakeCatcher(deep=True, stopped=True))
    rig.run(rig.bot.poll_once())
    rig.http.markets.append(NEW_IA)
    rig.fv.set("1080", 0.455)
    rig.run(rig.bot.poll_once())
    assert not [i for i in rig.gw.intents if i.strategy == LADDER_STRATEGY]
    assert rig.bot.live["1080"].ladder_owner == "none"


def test_realtime_without_add_markets_falls_back_to_rest_books(tmp_path: Path) -> None:
    rig = Rig(tmp_path, realtime=RealtimeNoAdd())
    rig.run(rig.bot.poll_once())
    rig.http.markets.append(NEW_IA)
    rig.fv.set("1080", 0.455)
    rig.run(rig.bot.poll_once())
    lm = rig.bot.live["1080"]
    assert lm.rest_books and any("add_markets missing" in s for s in lm.steps)
    before = sum(1 for _, p, _ in rig.http.calls if p.endswith("/orderbook"))
    rig.clock.advance(11)
    rig.run(rig.bot.maintain())
    after = sum(1 for _, p, _ in rig.http.calls if p.endswith("/orderbook"))
    assert after == before + 1


def test_first_poll_onboards_market_listed_while_down(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.http.markets.append(NEW_IA)
    rig.fv.set("1080", 0.455)
    rig.run(rig.bot.poll_once())
    assert rig.mapping.is_verified("1080")


def test_unverified_mapping_never_goes_live(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    assert rig.run(rig.bot.go_live("1080")) is None
    assert rig.gw.intents == []


# --------------------------------------------------------------------------------------
# Approval path
# --------------------------------------------------------------------------------------


def test_disagreeing_sources_wait_for_approve_then_telegram_inbox_approves(
        tmp_path: Path) -> None:
    rig = Rig(tmp_path, quotes=FakeQuotes({"GOVPARTYIA-26-D": (0.44, 0.46),
                                           "tokIA-D": (0.50, 0.52)}))
    rig.run(rig.bot.poll_once())
    rig.http.markets.append(NEW_IA)
    rig.fv.set("1080", 0.47)
    rig.run(rig.bot.poll_once())
    row = rig.mapping.get("1080")
    assert row is not None and row.status is MappingStatus.AUTO and PENDING_MARK in row.notes
    assert "1080" in rig.bot.pending and rig.gw.intents == [] and rig.bot.live == {}
    ask = next(a for a in rig.bot.alerts if a.title.startswith("NEW MARKET needs your OK"))
    assert ask.level is AlertLevel.WARN
    assert "/approve 1080" in ask.body and "sources_agree" in ask.body
    assert MappingTable.load(rig.map_path).get("1080") is not None  # persisted as auto
    # Telegram side (other process): writes the inbox
    reply = telegram_command("approve", ["1080"], inbox_path=rig.inbox, now=T0)
    assert "Queued /approve 1080" in reply
    assert rig.run(rig.bot.process_inbox()) == 1
    row = rig.mapping.get("1080")
    assert row is not None and row.status is MappingStatus.VERIFIED
    assert APPROVED_MARK in row.notes and PENDING_MARK not in row.notes
    assert "[verified by nate:telegram at" in row.notes
    assert "1080" in rig.bot.live and rig.gw.intents  # went live
    assert MappingTable.load(rig.map_path).is_verified("1080")
    # the same inbox line is never applied twice
    assert rig.run(rig.bot.process_inbox()) == 0


def test_reject_command_marks_rejected(tmp_path: Path) -> None:
    rig = Rig(tmp_path, contracts=FakeContracts(p=[]))  # poly missing -> pending
    rig.run(rig.bot.poll_once())
    rig.http.markets.append(NEW_IA)
    rig.run(rig.bot.poll_once())
    assert "1080" in rig.bot.pending
    msg = rig.run(rig.bot.handle_command("/reject", ["1080"]))
    assert "Rejected 1080" in msg
    row = rig.mapping.get("1080")
    assert row is not None and row.status is MappingStatus.REJECTED
    assert rig.bot.pending == {} and rig.gw.intents == []


def test_inbox_cannot_approve_rows_outside_the_new_market_flow(tmp_path: Path) -> None:
    rows = [*base_rows(), MappingRow(
        sig_market_id="390", sig_exchange_id="1090",
        title="Will the Democratic Party win the Ohio Senate?", party=Party.DEM,
        office=Office.SENATE, state="OH", kalshi_ticker="SENATEOH-26-D",
        kalshi_semantics=Semantics.PARTY, status=MappingStatus.AUTO,
        notes="AMBIGUOUS: something")]
    rig = Rig(tmp_path, rows=rows)
    telegram_command("approve", ["1090"], inbox_path=rig.inbox, now=T0)
    assert rig.run(rig.bot.process_inbox()) == 0
    assert not rig.mapping.is_verified("1090")
    assert any("ignored" in t for t in rig.titles())


def test_old_inbox_lines_are_ignored(tmp_path: Path) -> None:
    rig = Rig(tmp_path, contracts=FakeContracts(p=[]))
    rig.run(rig.bot.poll_once())
    rig.http.markets.append(NEW_IA)
    rig.run(rig.bot.poll_once())
    telegram_command("approve", ["1080"], inbox_path=rig.inbox, now=T0 - timedelta(days=2))
    assert rig.run(rig.bot.process_inbox()) == 0
    assert "1080" in rig.bot.pending


def test_telegram_command_validation(tmp_path: Path) -> None:
    inbox = tmp_path / "i.jsonl"
    assert "Usage" in telegram_command("approve", [], inbox_path=inbox)
    assert "Not an exchange id" in telegram_command("approve", ["10;rm"], inbox_path=inbox)
    assert "Unknown" in telegram_command("enable", ["1"], inbox_path=inbox)
    assert not inbox.exists()
    telegram_command("/Reject", ["1080", "1081"], inbox_path=inbox)
    lines = [json.loads(x) for x in inbox.read_text().splitlines()]
    assert [(d["cmd"], d["exchange_id"]) for d in lines] == [("reject", "1080"),
                                                            ("reject", "1081")]


def test_pending_restored_from_mapping_on_restart(tmp_path: Path) -> None:
    rows = [*base_rows(), ia_auto_row(f"{PENDING_MARK} awaiting /approve 1080")]
    rig = Rig(tmp_path, rows=rows)
    assert "1080" in rig.bot.pending
    msg = rig.run(rig.bot.approve("1080"))
    assert "Approved 1080" in msg and rig.mapping.is_verified("1080")


def test_existing_unapproved_auto_row_is_never_auto_verified(tmp_path: Path) -> None:
    rows = [*base_rows(), ia_auto_row("")]
    rig = Rig(tmp_path, rows=rows)
    rig.http.markets.append({**NEW_IA, "status": "closed"})
    rig.run(rig.bot.poll_once())
    rig.http.markets[-1] = NEW_IA  # reopens
    rig.run(rig.bot.poll_once())
    assert not rig.mapping.is_verified("1080") and rig.gw.intents == []
    assert any(t.startswith("SIG market re-opened") for t in rig.titles())


# --------------------------------------------------------------------------------------
# Reopen / close / kill
# --------------------------------------------------------------------------------------


def test_verified_market_reopening_goes_live_and_closing_cancels(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.http.markets[0] = {**BASE[0], "status": "closed"}
    rig.fv.set("1077", 0.02)
    rig.run(rig.bot.poll_once())
    assert rig.bot.live == {}
    rig.http.markets[0] = BASE[0]
    rig.run(rig.bot.poll_once())
    assert "1077" in rig.bot.live and rig.rt.added == [["388"]]
    placed = [i for i in rig.gw.intents if i.strategy == LADDER_STRATEGY]
    assert placed  # NO side 0.98 fair -> 0.575 / 0.375 / 0.175 / 0.025
    rig.http.markets[0] = {**BASE[0], "status": "settled"}
    rig.run(rig.bot.poll_once())
    assert "1077" not in rig.bot.live
    assert len(rig.gw.cancels) == len(placed)
    assert rig.gw.cancel_all_calls == 0


def test_status_changes_of_other_markets_are_batched(tmp_path: Path) -> None:
    rows = base_rows() + [MappingRow(sig_market_id=str(600 + i), sig_exchange_id=str(2000 + i),
                                     title=f"T{i}", party=None, office=None, state=None)
                          for i in range(30)]
    rig = Rig(tmp_path, rows=rows)
    rig.http.markets += [raw_market(str(600 + i), str(2000 + i), f"T{i}") for i in range(30)]
    rig.run(rig.bot.poll_once())
    for m in rig.http.markets:
        m["status"] = "closed"
    rig.bot.alerts.clear()
    rig.run(rig.bot.poll_once())
    batched = [a for a in rig.bot.alerts if "status change" in a.title]
    assert len(batched) == 1 and "and 11 more" in batched[0].body


def test_kill_blocks_orders_and_cancels_own_ladder(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.run(rig.bot.poll_once())
    rig.http.markets.append(NEW_IA)
    rig.fv.set("1080", 0.455)
    rig.run(rig.bot.poll_once())
    n_live = sum(1 for i in rig.gw.intents if i.strategy == LADDER_STRATEGY)
    assert n_live == 2
    rig.bus.publish_nowait(KillEvent(active=True, reason="test", actor="manual:cli"))
    rig.run(rig.bot.step())
    assert rig.bot.killed and len(rig.gw.cancels) == 2
    before = len(rig.gw.intents)
    rig.clock.advance(3600)
    rig.run(rig.bot.step())
    assert len(rig.gw.intents) == before  # nothing new while killed


def test_new_market_while_killed_maps_but_sends_nothing(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.run(rig.bot.poll_once())
    rig.bus.publish_nowait(KillEvent(active=True, reason="test", actor="manual:cli"))
    rig.http.markets.append(NEW_IA)
    rig.fv.set("1080", 0.455)
    rig.run(rig.bot.step())
    assert rig.mapping.is_verified("1080") and rig.gw.intents == []
    assert any("trading blocked" in s for s in rig.bot.live["1080"].steps)


def test_ladder_fv_move_cancels_and_rearms(tmp_path: Path) -> None:
    rig = Rig(tmp_path, snipe_enabled=False)
    rig.run(rig.bot.poll_once())
    rig.http.markets.append(NEW_IA)
    rig.fv.set("1080", 0.455)
    rig.run(rig.bot.poll_once())
    assert len(rig.gw.intents) == 2
    rig.fv.set("1080", 0.53)  # moved 0.075 >= 0.05
    rig.clock.advance(5)
    rig.run(rig.bot.maintain())
    assert len(rig.gw.cancels) == 2
    assert len(rig.gw.intents) == 4  # re-placed at the new fair
    new = rig.gw.intents[-2:]
    assert all(i.fair_value == pytest.approx(0.53) for i in new)


def test_risk_rejections_cool_down_the_slot(tmp_path: Path) -> None:
    rig = Rig(tmp_path, gateway=FakeGateway(approve=False), snipe_enabled=False)
    rig.run(rig.bot.poll_once())
    rig.http.markets.append(NEW_IA)
    rig.fv.set("1080", 0.455)
    rig.run(rig.bot.poll_once())
    n = len(rig.gw.intents)
    rig.clock.advance(30)
    rig.run(rig.bot.maintain())
    assert len(rig.gw.intents) == n  # no re-send inside reject_cooldown_s
    assert rig.bot.rejections


def test_snipe_not_stacked_on_unexpired_snipe(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    _with_seed_book(rig)
    rig.run(rig.bot.poll_once())
    rig.http.markets.append(NEW_IA)
    rig.fv.set("1080", 0.455)
    rig.run(rig.bot.poll_once())
    rig.clock.advance(6)
    rig.run(rig.bot.maintain())
    assert sum(i.strategy == SNIPE_STRATEGY for i in rig.gw.intents) == 1
    rig.clock.advance(20)
    rig.run(rig.bot.maintain())
    assert sum(i.strategy == SNIPE_STRATEGY for i in rig.gw.intents) == 2


# --------------------------------------------------------------------------------------
# Alerts / bridge / pacing / factory
# --------------------------------------------------------------------------------------


def test_alerts_go_to_bus_and_new_exchange_is_flagged(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.run(rig.bot.poll_once())
    rig.http.markets[0] = raw_market("388", "1077", BASE[0]["title"], extra_ex=("1099",))
    rig.run(rig.bot.poll_once())
    ev = rig.alerts_sub.get_nowait()
    seen = []
    while ev is not None:
        seen.append(ev)
        ev = rig.alerts_sub.get_nowait()
    assert any("New exchange on an existing SIG market" in getattr(a, "title", "")
               for a in seen)
    assert rig.mapping.get("1099") is None


def test_bridge_publishes_quotes_on_interval(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.run(rig.bot.poll_once())
    rig.http.markets.append(NEW_IA)
    rig.fv.set("1080", 0.455)
    rig.run(rig.bot.poll_once())
    n = len(rig.quotes.calls)
    assert rig.run(rig.bot.bridge_tick()) == 2
    assert rig.run(rig.bot.bridge_tick()) == 0  # inside the 10 s interval
    rig.clock.advance(10)
    assert rig.run(rig.bot.bridge_tick()) == 2
    assert len(rig.quotes.calls) == n + 2
    assert rig.quotes_sub.get_nowait() is not None


def test_watcher_polls_every_60s_and_respects_read_cap(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.http.page = 1  # 1 market per page: every poll = len(markets) reads
    rig.http.markets += [raw_market(str(600 + i), str(2000 + i), f"T{i}",
                                    status="closed") for i in range(4)]
    rows = base_rows()
    for i in range(4):
        rows.append(MappingRow(sig_market_id=str(600 + i), sig_exchange_id=str(2000 + i),
                               title=f"T{i}", party=None, office=None, state=None))
    rig2 = Rig(tmp_path, rows=rows, reads_per_min=12)
    rig2.http.page = 1
    rig2.http.markets = rig.http.markets
    for _ in range(90):  # 180 s of 2 s ticks
        rig2.run(rig2.bot.step())
        rig2.clock.advance(2)
    # 5 markets/poll, polls at t=0, 60, 120 (+ pacing delays) -> 3 polls
    assert rig2.bot.polls == 3
    times = [t for t, p, _ in rig2.http.calls if p == "/markets"]
    for t in times:
        window = [u for u in times if t <= u < t + timedelta(seconds=60)]
        assert len(window) <= 12


def test_poll_failures_back_off_to_interval_and_alert(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.http.fail = True
    for _ in range(60):  # 120 s
        rig.run(rig.bot.step())
        rig.clock.advance(2)
    assert rig.bot.poll_errors == 2  # t=0 and t=60, not every tick
    for _ in range(30):
        rig.run(rig.bot.step())
        rig.clock.advance(2)
    assert rig.bot.poll_errors == 3
    assert any("cannot read SIG" in t for t in rig.titles())


def test_sliding_pacer() -> None:
    p = SlidingPacer(3, spacing_s=1.0)
    t = T0
    for _ in range(3):
        assert p.ready(t)
        p.record(t)
        t += timedelta(seconds=1)
    assert not p.ready(t) and p.wait_s(t) == pytest.approx(57.0)
    assert p.ready(T0 + timedelta(seconds=60))


def test_factory_resolves_write_key_with_fallback(tmp_path: Path) -> None:
    gw4, gw_s = FakeGateway(), FakeGateway()
    common = dict(http_reader=FakeHttp(FakeClock(T0)), settings=None,
                  mapping_table=MappingTable(base_rows()), fv_engine=None, realtime=None,
                  catcher=None, bus=None, clock=FakeClock(T0),
                  contract_source=FakeContracts(), quote_source=FakeQuotes())
    b = build_new_market_sniper(gateways={KeyName.SNIPER: gw_s, KeyName.EXTRA4: gw4},
                                config=NewMarketConfig(mapping_path=None, inbox_path=None),
                                **common)  # type: ignore[arg-type]
    assert b.write_key is KeyName.EXTRA4 and b.gateway is gw4  # extra5 missing -> extra4
    b2 = build_new_market_sniper(gateways={}, config=NewMarketConfig(mapping_path=None,
                                                                     inbox_path=None),
                                 **common)  # type: ignore[arg-type]
    assert b2.gateway is None and not b2.can_trade()
    assert resolve_key("EXTRA1", list(KeyName)) is KeyName.EXTRA1
    assert resolve_key("extra99", list(KeyName)) is None


def test_cached_contract_source_rediscovers_missing_race_once(tmp_path: Path) -> None:
    clock = FakeClock(T0)
    calls = 0

    async def refresher() -> tuple[list[Any], list[Any]]:
        nonlocal calls
        calls += 1
        return [kc().model_dump(mode="json")], [pc()]

    src = CachedContractSource(kalshi=[], poly=[], refresher=refresher, clock=clock,
                               min_refresh_interval_s=600)
    k, p = asyncio.run(src.contracts_for(IA))
    assert calls == 1 and [c.external_id for c in k] == ["GOVPARTYIA-26-D"]
    assert [c.external_id for c in p] == ["tokIA-D"]
    other = RaceKey(office=Office.SENATE, state="IA")
    asyncio.run(src.contracts_for(other))
    assert calls == 1  # throttled
    clock.advance(601)
    asyncio.run(src.contracts_for(other))
    assert calls == 2


# --------------------------------------------------------------------------------------
# Pure pricing
# --------------------------------------------------------------------------------------


def _book(bids: list[tuple[float, float]], asks: list[tuple[float, float]]) -> OrderBook:
    return OrderBook(exchange_id="1", market_id="m",
                     bids=[BookLevel(price=p, quantity=q) for p, q in bids],
                     asks=[BookLevel(price=p, quantity=q) for p, q in asks])


def test_ladder_price_and_size() -> None:
    assert ladder_price(0.98, 0.40) == 0.58
    assert ladder_price(0.30, 0.40) is None
    assert size_by_cost(0.58, 1.0, 1500) == 2586
    assert size_by_cost(0.58, 0.75, 1500) == 1293
    assert size_by_cost(0.58, 0.5, 1500) == 0


def test_bucket_front_one_tick_in_front_of_big_bucket() -> None:
    # YES bids: 0.50 x 500 (small), 0.30 x 25,000 (bucket). Fair 0.60.
    book = _book([(0.50, 500), (0.30, 25_000)], [])
    assert bucket_front(0.60, book, Side.YES, None, min_qty=20_000,
                        min_through=0.20) == (0.305, 0.30)
    # our own 10k at 0.30 does not count toward the bucket
    assert bucket_front(0.60, book, Side.YES, {0.30: 10_000}, min_qty=20_000,
                        min_through=0.20) == (None, None)
    # too close to fair -> no bucket-front
    assert bucket_front(0.45, book, Side.YES, None, min_qty=20_000,
                        min_through=0.20) == (None, None)
    # NO side uses YES asks: ask 0.80 x 30k == NO bid 0.20; NO fair 0.40 -> 0.205
    book2 = _book([], [(0.80, 30_000)])
    assert bucket_front(0.40, book2, Side.NO, None, min_qty=20_000,
                        min_through=0.20) == (None, None)  # 0.40-0.205 < 0.20
    assert bucket_front(0.50, book2, Side.NO, None, min_qty=20_000,
                        min_through=0.20) == (0.205, 0.20)


def test_snipe_legs_both_sides_and_caps() -> None:
    fv = FairValue(exchange_id="1", p=0.50, confidence=1.0, ts=T0, input_ts=T0)
    book = _book([(0.62, 300), (0.58, 5000)], [(0.40, 200), (0.42, 10_000), (0.47, 9000)])
    legs = {lg.side: lg for lg in snipe_legs(book, fv, min_edge=0.07, cost_cap=1500)}
    # YES: asks <= 0.43 -> limit 0.42, avail 10,200, cost cap 1500/0.42 = 3571
    assert (legs[Side.YES].price, legs[Side.YES].qty) == (0.42, 3571)
    # NO: bids >= 0.57 -> limit NO 0.42 (1 - 0.58), avail 5300 -> capped 3571
    assert (legs[Side.NO].price, legs[Side.NO].qty) == (0.42, 3571)
    assert snipe_legs(_book([(0.52, 100)], [(0.48, 100)]), fv, min_edge=0.07,
                      cost_cap=1500) == []
    low = fv.model_copy(update={"confidence": 0.5})
    assert snipe_legs(book, low, min_edge=0.07, cost_cap=1500) == []


def test_mapping_table_upsert_in_place() -> None:
    t = MappingTable(base_rows())
    view = t  # holders share the same object
    row = MappingRow(sig_market_id="500", sig_exchange_id="1080", title="x", party=Party.DEM,
                     office=Office.GOVERNOR, state="IA")
    assert t.upsert(row) is True
    assert view.get("1080") == row and [r.sig_exchange_id for r in t.rows()] == ["1077",
                                                                                 "1080"]
    assert t.upsert(row.model_copy(update={"notes": "n"})) is False
    assert t.get("1080").notes == "n"  # type: ignore[union-attr]
    bad = row.model_copy(update={"sig_exchange_id": "1081", "kalshi_sign": -1})
    with pytest.raises(ValueError):
        t.upsert(bad)
    assert t.get("1081") is None
