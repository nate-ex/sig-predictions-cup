from __future__ import annotations

import asyncio
import contextlib
import json
from typing import Any

import httpx
import respx

from sigcup.clients.external_common import ExternalContract, enrich_candidate_parties
from sigcup.clients.external_feeds import ExternalFeeds
from sigcup.clients.polymarket_client import (
    CLOB,
    GAMMA,
    PolymarketClient,
    PolymarketFeed,
    best_from_book,
    discover_polymarket_contracts,
    parse_polymarket_event,
    yes_token,
)
from sigcup.core.bus import EventBus
from sigcup.core.config import Settings
from sigcup.core.models import ExternalQuoteEvent, Office, Party, Semantics, Source
from tests.clients.fakes import FakeConnector, FakeWS, drain, fast_sleep, fixture


def _events() -> dict[str, dict[str, Any]]:
    return {str(e["id"]): e for e in fixture("polymarket_events.json")}


def _parse(eid: str) -> list[ExternalContract]:
    return parse_polymarket_event(_events()[eid])


# ---------------------------------------------------------------- discovery parsing


def test_party_semantics_texas_senate_skips_placeholders() -> None:
    cs = _parse("57672")
    assert len(cs) == 2  # "Person A".."Other" placeholders are inactive -> skipped
    by_party = {c.party: c for c in cs}
    d, r = by_party[Party.DEM], by_party[Party.REP]
    assert d.semantics is Semantics.PARTY and d.candidate == "James Talarico"
    assert r.candidate == "Ken Paxton"
    assert (d.office, d.state) == (Office.SENATE, "TX")
    assert d.source is Source.POLYMARKET and d.market_id and d.market_id.startswith("0x")
    assert d.yes_means.startswith("Will the Democrats win")
    assert d.volume_24h is None or d.volume_24h >= 0


def test_yes_token_is_external_id() -> None:
    ev = _events()["57672"]
    m = next(m for m in ev["markets"] if m["active"])
    assert yes_token(m) == json.loads(m["clobTokenIds"])[0]
    flipped = {**m, "outcomes": '["No", "Yes"]'}
    assert yes_token(flipped) == json.loads(m["clobTokenIds"])[1]


def test_nebraska_independent_outcome() -> None:
    cs = _parse("59204")
    dem = [c for c in cs if c.party is Party.DEM]
    assert dem and dem[0].candidate is None  # label is just "Democrat"
    ind = [c for c in cs if c.third_party]
    assert ind and ind[0].party is None and ind[0].semantics is Semantics.PARTY


def test_named_independent_candidate() -> None:
    cs = _parse("57643")  # Idaho Senate, Todd Achilles (I)
    ach = next(c for c in cs if c.candidate == "Todd Achilles")
    assert ach.semantics is Semantics.CANDIDATE and ach.party is None and ach.third_party


def test_candidate_only_events() -> None:
    ca = _parse("57096")  # California governor: candidate markets only
    assert ca and all(c.semantics is Semantics.CANDIDATE for c in ca)
    assert all(c.office is Office.GOVERNOR and c.state == "CA" for c in ca)
    ind = _parse("686285")  # CA-11 House (Individual)
    assert ind and all(c.semantics is Semantics.CANDIDATE and c.district == 11 for c in ind)
    ak = _parse("59233")
    assert any(c.candidate == "Dan Sullivan" for c in ak)  # "Sen." prefix stripped


def test_house_chamber_and_exclusions() -> None:
    az = _parse("106056")
    assert {(c.state, c.district) for c in az} == {("AZ", 6)}
    assert {c.party for c in az} == {Party.DEM, Party.REP}
    ch = _parse("32225")
    assert {c.state for c in ch} == {"US-HOUSE"} and {c.party for c in ch} == {Party.DEM,
                                                                              Party.REP}
    assert _parse("1000154") == []  # Maine *State* Senate
    assert _parse("965553") == []  # Georgia Lieutenant Governor


def test_cross_source_party_enrichment() -> None:
    ca = _parse("57096")
    kalshi_party = ExternalContract(
        source=Source.KALSHI, external_id="GOVPARTYCA-26-D", event_id="GOVPARTYCA-26",
        title="California Governor winner?", office=Office.GOVERNOR, state="CA",
        party=Party.DEM, candidate="Xavier Becerra", semantics=Semantics.PARTY,
        yes_means="...", status="active",
    )
    out = enrich_candidate_parties([*ca, kalshi_party])
    bec = next(c for c in out if c.source is Source.POLYMARKET and c.candidate == "Xavier Becerra")
    assert bec.party is Party.DEM and bec.party_inferred


@respx.mock
async def test_discovery_unions_tags_and_dedupes() -> None:
    evs = fixture("polymarket_events.json")

    def handler(request: httpx.Request) -> httpx.Response:
        tag = request.url.params["tag_slug"]
        off = int(request.url.params["offset"])
        if off > 0:
            return httpx.Response(200, json=[])
        return httpx.Response(200, json=evs if tag == "midterms" else evs[:3])

    respx.get(f"{GAMMA}/events").mock(side_effect=handler)
    async with httpx.AsyncClient() as http:
        cs = await discover_polymarket_contracts(PolymarketClient(http, rps=1000))
    ids = [c.external_id for c in cs]
    assert len(ids) == len(set(ids))
    assert {c.office for c in cs} == {Office.SENATE, Office.GOVERNOR, Office.HOUSE,
                                      Office.CHAMBER}


# ---------------------------------------------------------------- quotes


def _tx_contracts() -> list[ExternalContract]:
    return _parse("57672")


def test_best_from_book_real_sample() -> None:
    for b in fixture("polymarket_books.json"):
        bid, ask = best_from_book(b)
        assert bid is not None and ask is not None and 0 < bid < ask < 1
    assert best_from_book({"bids": [], "asks": []}) == (None, None)


def test_ws_messages_real_sample_and_trade() -> None:
    cs = _tx_contracts()
    feed = PolymarketFeed(EventBus(), PolymarketClient(rps=1), cs, seed_last_trades=False)
    msgs = fixture("polymarket_ws_messages.json")
    for c in cs:  # clear discovery snapshot so the book frame registers a change
        st = feed._state[c.external_id]
        st.bid = st.ask = None
    changed = feed.handle_ws_message(msgs[0])  # initial list of book snapshots
    assert set(changed) == {c.external_id for c in cs}
    for raw in msgs[1:]:
        feed.handle_ws_message(raw)
    tok = cs[0].external_id
    st = feed._state[tok]
    assert st.bid is not None and st.ask is not None and st.bid < st.ask
    trade = json.dumps({"event_type": "last_trade_price", "asset_id": tok, "price": "0.55",
                        "side": "BUY", "size": "10", "timestamp": "1790837479266"})
    assert feed.handle_ws_message(trade) == [tok]
    assert st.last == 0.55 and st.last_trade_ts is not None
    assert st.last_trade_ts.year == 2026
    assert feed.handle_ws_message("PONG") == []
    pc = json.dumps({"event_type": "price_change", "price_changes": [
        {"asset_id": tok, "best_bid": "0.30"}]})  # partial update keeps the ask
    ask_before = st.ask
    assert feed.handle_ws_message(pc) == [tok]
    assert st.bid == 0.30 and st.ask == ask_before


@respx.mock
async def test_rest_poll_emits_every_token() -> None:
    cs = _tx_contracts()
    books = fixture("polymarket_books.json")
    route = respx.post(f"{CLOB}/books").respond(200, json=books)
    bus = EventBus()
    sub = bus.subscribe(ExternalQuoteEvent)
    async with httpx.AsyncClient() as http:
        feed = PolymarketFeed(bus, PolymarketClient(http, rps=1000), cs, seed_last_trades=False)
        await feed.poll_once()
        await feed.poll_once()
    evs = drain(sub)
    assert len(evs) == 2 * len(cs)
    body = json.loads(route.calls[0].request.content)
    assert {b["token_id"] for b in body} == {c.external_id for c in cs}
    assert all(e.quote.source is Source.POLYMARKET for e in evs)


@respx.mock
async def test_ws_down_falls_back_to_fast_rest_then_ws_recovers() -> None:
    cs = _tx_contracts()
    respx.post(f"{CLOB}/books").respond(200, json=fixture("polymarket_books.json"))
    msgs = fixture("polymarket_ws_messages.json")
    ws_ok = FakeWS(msgs, hang=True)
    conn = FakeConnector([ConnectionError("down"), ConnectionError("down"), ws_ok])
    bus = EventBus()
    async with httpx.AsyncClient() as http:
        feed = PolymarketFeed(bus, PolymarketClient(http, rps=1000), cs, ws_connect=conn,
                              sleep=fast_sleep, seed_last_trades=False,
                              poll_interval_ws_up_s=3600, heartbeat_s=3600, ping_s=3600)
        task = asyncio.create_task(feed.run())
        for _ in range(300):
            await asyncio.sleep(0)
            if feed.ws_healthy and feed._stats.ws_messages >= len(msgs):
                break
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    st = feed.stats()
    assert st["ws_connects"] == 1 and st["errors"] >= 2
    assert st["rest_polls"] >= 2  # fast REST polling while the ws was down
    sub_frame = json.loads(ws_ok.sent[0])
    assert sub_frame["type"] == "market" and set(sub_frame["assets_ids"]) == {
        c.external_id for c in cs}


async def test_ws_sharding() -> None:
    cs = _parse("57096")  # many candidate tokens
    feed = PolymarketFeed(EventBus(), PolymarketClient(rps=1), cs, assets_per_ws=5)
    assert feed.stats()["ws_shards"] == (len(cs) + 4) // 5


# ---------------------------------------------------------------- runner


async def test_external_feeds_supervisor_restarts_crashed_feed(tmp_path: Any) -> None:
    settings = Settings(kalshi_api_key_id=None, kalshi_private_key_path=str(tmp_path / "x.pem"))
    feeds = ExternalFeeds(EventBus(), settings, _tx_contracts(), sleep=fast_sleep)
    calls = {"n": 0}

    async def flaky() -> None:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("boom")

    await feeds._supervise("polymarket", flaky)
    assert calls["n"] == 3 and feeds.restarts["polymarket"] == 2
    s = feeds.stats()
    assert s["kalshi"]["mode"] == "rest_only(public)" and s["polymarket"]["tracked"] == 2
    await feeds.aclose()
