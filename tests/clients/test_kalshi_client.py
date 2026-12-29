from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

from sigcup.clients.external_common import (
    AT_LARGE_DISTRICT,
    ExternalContract,
    RateLimitedFetcher,
    enrich_candidate_parties,
    load_contracts,
    save_contracts,
)
from sigcup.clients.kalshi_client import (
    KALSHI_REST,
    KalshiClient,
    KalshiFeed,
    KalshiSigner,
    discover_kalshi_contracts,
    is_2026_cycle,
    load_signer,
    parse_kalshi_event,
    quote_from_market,
    select_race_series,
)
from sigcup.core.bus import EventBus
from sigcup.core.models import ExternalQuoteEvent, Office, Party, Semantics, Source
from tests.clients.fakes import FakeConnector, FakeWS, drain, fast_sleep, fixture


def _events() -> dict[str, dict]:
    return {e["event_ticker"]: e for e in fixture("kalshi_events.json")["events"]}


def _by_id(cs: list[ExternalContract]) -> dict[str, ExternalContract]:
    return {c.external_id: c for c in cs}


# ---------------------------------------------------------------- discovery parsing


def test_select_race_series_filters_primaries_and_foreign() -> None:
    got = set(select_race_series(fixture("kalshi_series.json")["series"]))
    assert {"SENATETX", "GOVPARTYNH", "KXHOUSERACE", "CONTROLH", "CONTROLS", "HOUSEAZ6",
            "KXGOVPARTYAK", "KXMESENATEPERSON"} <= got
    assert not got & {"KXSENATETXD", "KXGOVCANOMD", "KXSENATEWITHIN1", "KXBRAZILSENATE",
                      "KXLTGOVVA"}


def test_party_race_senate_tx() -> None:
    cs = _by_id(parse_kalshi_event(_events()["SENATETX-26"]))
    d, r = cs["SENATETX-26-D"], cs["SENATETX-26-R"]
    assert (d.office, d.state, d.district) == (Office.SENATE, "TX", None)
    assert d.semantics is Semantics.PARTY and d.party is Party.DEM
    assert r.party is Party.REP and r.candidate == "Ken Paxton"
    assert d.candidate == "James Talarico"
    assert "sworn in" in d.yes_means
    assert d.volume_24h is not None and d.volume_24h >= 0
    assert d.source is Source.KALSHI and d.event_id == "SENATETX-26"


def test_dollar_prices_are_probabilities() -> None:
    for c in parse_kalshi_event(_events()["SENATETX-26"]):
        for p in (c.bid, c.ask, c.last):
            assert p is None or 0 < p < 1


def test_independent_is_candidate_semantics_third_party() -> None:
    cs = _by_id(parse_kalshi_event(_events()["SENATENE-26"]))
    osb = cs["SENATENE-26-DOSB"]
    assert osb.semantics is Semantics.CANDIDATE and osb.party is None and osb.third_party
    assert osb.candidate == "Dan Osborn"
    assert cs["SENATENE-26-R"].party is Party.REP


def test_dem_gop_suffix_is_party_semantics() -> None:
    cs = _by_id(parse_kalshi_event(_events()["KXHOUSENC11-26"]))
    assert cs["KXHOUSENC11-26-DEM"].party is Party.DEM
    assert cs["KXHOUSENC11-26-GOP"].party is Party.REP
    assert all(c.semantics is Semantics.PARTY for c in cs.values())
    assert cs["KXHOUSENC11-26-DEM"].district == 11


def test_cycle_comes_from_rules_not_ticker() -> None:
    ev = _events()
    nh = parse_kalshi_event(ev["GOVPARTYNH-28"])  # mis-tickered 2026 race
    assert nh and all(c.state == "NH" and c.office is Office.GOVERNOR for c in nh)
    assert parse_kalshi_event(ev["GOVPARTYKY-27"]) == []  # 2027 election
    assert parse_kalshi_event(ev["SENATEAR-28"]) == []
    assert parse_kalshi_event(ev["CONTROLS-2028"]) == []
    assert is_2026_cycle("If a representative ... for the term beginning in 2027, then")
    assert not is_2026_cycle("pursuant to the 2027 election")


def test_state_from_title_with_mismatch_note() -> None:
    cs = parse_kalshi_event(_events()["SENATELA-26"])
    assert cs and all(c.state == "KY" for c in cs)
    assert any("series ticker suggests LA" in n for n in cs[0].notes)


def test_chamber_and_house_districts() -> None:
    ev = _events()
    ch = _by_id(parse_kalshi_event(ev["CONTROLS-2026"]))
    assert ch["CONTROLS-2026-D"].office is Office.CHAMBER
    assert ch["CONTROLS-2026-D"].state == "US-SENATE"
    assert ch["CONTROLS-2026-D"].party is Party.DEM
    ak = parse_kalshi_event(ev["HOUSEAKAL-26"])
    assert {c.district for c in ak} == {AT_LARGE_DISTRICT} and ak[0].state == "AK"
    al = parse_kalshi_event(ev["KXHOUSERACE-AL01-26"])
    assert {(c.state, c.district) for c in al} == {("AL", 1)}


def test_person_event_and_non_race_excluded() -> None:
    ev = _events()
    me = parse_kalshi_event(ev["KXMESENATEPERSON-26"])
    assert me and all(c.semantics is Semantics.CANDIDATE for c in me)
    assert parse_kalshi_event(ev["KXSENATEWITHIN1-26NOV03"]) == []


def test_enrich_candidate_party_from_party_contract() -> None:
    ev = _events()
    cs = parse_kalshi_event(ev["KXMESENATEPERSON-26"]) + parse_kalshi_event(
        {**ev["SENATENE-26"]}
    )
    # Build a synthetic party contract naming Susan Collins in the same race.
    collins_party = parse_kalshi_event(ev["SENATETX-26"])[0].model_copy(
        update={"state": "ME", "candidate": "Susan Collins", "party": Party.REP,
                "external_id": "X"}
    )
    out = _by_id(enrich_candidate_parties([*cs, collins_party]))
    col = next(c for c in out.values() if c.candidate == "Susan Collins" and c.external_id != "X")
    assert col.party is Party.REP and col.party_inferred
    assert col.semantics is Semantics.CANDIDATE


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    cs = parse_kalshi_event(_events()["SENATETX-26"])
    save_contracts(tmp_path / "k.json", cs)
    assert load_contracts(tmp_path / "k.json") == cs


# ---------------------------------------------------------------- quotes


def test_quote_from_market_dollars_and_cents_fallback() -> None:
    m = fixture("kalshi_markets.json")["markets"][0]
    q = quote_from_market(m)
    assert q.source is Source.KALSHI and q.external_id == m["ticker"]
    assert q.bid == pytest.approx(float(m["yes_bid_dollars"]))
    legacy = {"ticker": "T", "yes_bid": 61, "yes_ask": 62, "last_price": 60, "volume_24h": 5}
    q2 = quote_from_market(legacy)
    assert (q2.bid, q2.ask, q2.last, q2.volume_24h) == (0.61, 0.62, 0.60, 5.0)
    empty = quote_from_market({"ticker": "T", "yes_bid_dollars": "0.0000",
                               "yes_ask_dollars": "1.0000", "last_price_dollars": "0"})
    assert (empty.bid, empty.ask, empty.last) == (None, None, None)


def _market(ticker: str, bid: str, ask: str, vol: str) -> dict:
    return {"ticker": ticker, "yes_bid_dollars": bid, "yes_ask_dollars": ask,
            "last_price_dollars": bid, "volume_fp": vol, "volume_24h_fp": "10.00"}


@respx.mock
async def test_poll_emits_every_ticker_every_time_and_tracks_trades() -> None:
    route = respx.get(f"{KALSHI_REST}/markets")
    route.side_effect = [
        httpx.Response(200, json={"markets": [_market("A", "0.40", "0.42", "100"),
                                              _market("B", "0.10", "0.12", "5")], "cursor": ""}),
        httpx.Response(200, json={"markets": [_market("A", "0.40", "0.42", "150"),
                                              _market("B", "0.10", "0.12", "5")], "cursor": ""}),
    ]
    bus = EventBus()
    sub = bus.subscribe(ExternalQuoteEvent)
    async with httpx.AsyncClient() as http:
        feed = KalshiFeed(bus, KalshiClient(http, rps=100), ["A", "B"], seed_last_trades=False)
        await feed.poll_once()
        await feed.poll_once()
    evs = drain(sub)
    assert len(evs) == 4  # unchanged prices still re-emitted with a fresh ts
    assert "tickers=A%2CB" in str(route.calls[0].request.url) or "A,B" in str(
        route.calls[0].request.url.params)
    a2 = [e.quote for e in evs if e.quote.external_id == "A"][-1]
    b2 = [e.quote for e in evs if e.quote.external_id == "B"][-1]
    assert a2.last_trade_ts is not None  # volume went 100 -> 150
    assert b2.last_trade_ts is None
    assert feed.stats()["rest_polls"] == 2 and feed.stats()["quoted"] == 2


@respx.mock
async def test_fetcher_retries_429() -> None:
    respx.get("https://x.test/a").side_effect = [
        httpx.Response(429), httpx.Response(200, json={"ok": 1})
    ]
    async with httpx.AsyncClient() as http:
        f = RateLimitedFetcher(http, rps=100, backoff_base_s=0.001)
        assert await f.request_json("GET", "https://x.test/a") == {"ok": 1}
        assert f.throttled == 1


@respx.mock
async def test_discover_kalshi_contracts_end_to_end() -> None:
    respx.get(f"{KALSHI_REST}/series").respond(200, json=fixture("kalshi_series.json"))
    by_series: dict[str, list[dict]] = {}
    for e in fixture("kalshi_events.json")["events"]:
        by_series.setdefault(e["series_ticker"], []).append(e)

    def events(request: httpx.Request) -> httpx.Response:
        s = request.url.params["series_ticker"]
        return httpx.Response(200, json={"events": by_series.get(s, []), "cursor": ""})

    respx.get(f"{KALSHI_REST}/events").mock(side_effect=events)
    async with httpx.AsyncClient() as http:
        cs = await discover_kalshi_contracts(KalshiClient(http, rps=1000))
    ids = {c.external_id for c in cs}
    assert {"SENATETX-26-D", "CONTROLS-2026-R", "GOVPARTYNH-28-R"} <= ids
    assert not any(i.startswith("CONTROLS-2028") for i in ids)
    assert len(ids) == len(cs)


# ---------------------------------------------------------------- websocket + signing


def test_rsa_pss_signature_verifies() -> None:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    h = KalshiSigner("kid", key).sign("GET", "/trade-api/ws/v2?x=1", ts_ms=1700000000000)
    assert h["KALSHI-ACCESS-KEY"] == "kid" and h["KALSHI-ACCESS-TIMESTAMP"] == "1700000000000"
    key.public_key().verify(
        base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]),
        b"1700000000000GET/trade-api/ws/v2",
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256(),
    )


def test_ed25519_signature_and_loader(tmp_path: Path) -> None:
    key = ed25519.Ed25519PrivateKey.generate()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    p = tmp_path / "k.pem"
    p.write_bytes(pem)
    signer = load_signer("kid", p)
    assert signer is not None and signer.key_type == "ed25519"
    h = signer.sign("GET", "/trade-api/ws/v2", ts_ms=1)
    key.public_key().verify(base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]),
                            b"1GET/trade-api/ws/v2")


def test_missing_key_file_means_public_mode(tmp_path: Path) -> None:
    assert load_signer("kid", tmp_path / "nope.pem") is None
    assert load_signer(None, tmp_path / "nope.pem") is None


def _ticker_msg(t: str, bid: str, ask: str, vol: str = "10.00") -> str:
    return json.dumps({"type": "ticker", "sid": 1, "msg": {
        "market_ticker": t, "yes_bid_dollars": bid, "yes_ask_dollars": ask,
        "price_dollars": bid, "volume_fp": vol, "ts_ms": 1790837472631}})


def test_handle_ws_ticker_and_trade() -> None:
    feed = KalshiFeed(EventBus(), KalshiClient(rps=1), ["A"], seed_last_trades=False)
    assert feed.handle_ws_message(_ticker_msg("A", "0.50", "0.52")) == ["A"]
    assert feed.handle_ws_message(_ticker_msg("A", "0.50", "0.52")) == []  # unchanged
    assert feed.handle_ws_message(_ticker_msg("ZZZ", "0.5", "0.6")) == []  # untracked
    trade = json.dumps({"type": "trade", "msg": {"market_ticker": "A",
                        "yes_price_dollars": "0.51", "ts": 1790837480}})
    assert feed.handle_ws_message(trade) == ["A"]
    st = feed._state["A"]
    assert st.last == 0.51
    assert st.last_trade_ts == datetime.fromtimestamp(1790837480, tz=UTC)
    assert feed.handle_ws_message("not json") == []


@respx.mock
async def test_ws_reconnects_and_rest_fallback_runs_while_down() -> None:
    respx.get(f"{KALSHI_REST}/markets").respond(
        200, json={"markets": [_market("A", "0.40", "0.42", "1")], "cursor": ""})
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    conn = FakeConnector([
        ConnectionError("boom"),
        FakeWS([_ticker_msg("A", "0.45", "0.47")]),  # then drops
        FakeWS([_ticker_msg("A", "0.46", "0.48")], hang=True),
    ])
    bus = EventBus()
    sub = bus.subscribe(ExternalQuoteEvent)
    async with httpx.AsyncClient() as http:
        feed = KalshiFeed(bus, KalshiClient(http, rps=1000), ["A"], signer=KalshiSigner("k", key),
                          ws_connect=conn, sleep=fast_sleep, seed_last_trades=False,
                          poll_interval_ws_up_s=3600, heartbeat_s=3600)
        task = asyncio.create_task(feed.run())
        for _ in range(200):
            await asyncio.sleep(0)
            if feed.stats()["ws_connects"] >= 2 and feed._stats.ws_messages >= 2:
                break
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    st = feed.stats()
    assert st["ws_connects"] == 2 and st["errors"] >= 2
    assert st["rest_polls"] >= 1  # REST kept quoting while ws was down
    assert all("KALSHI-ACCESS-SIGNATURE" in h for _, h in conn.calls)
    bids = [e.quote.bid for e in drain(sub)]
    assert 0.45 in bids and 0.46 in bids and 0.40 in bids


async def test_subscribe_frame_lists_tickers() -> None:
    key = ed25519.Ed25519PrivateKey.generate()
    ws = FakeWS([], hang=True)
    conn = FakeConnector([ws])
    feed = KalshiFeed(EventBus(), KalshiClient(rps=1), ["A", "B"],
                      signer=KalshiSigner("k", key), ws_connect=conn, sleep=fast_sleep)
    task = asyncio.create_task(feed._ws_loop())
    for _ in range(20):
        await asyncio.sleep(0)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    frame = json.loads(ws.sent[0])
    assert frame["cmd"] == "subscribe"
    assert frame["params"]["market_tickers"] == ["A", "B"]
    assert set(frame["params"]["channels"]) == {"ticker", "trade"}
