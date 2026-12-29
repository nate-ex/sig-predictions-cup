"""Polymarket: discovery of 2026 midterm race contracts + live quotes.

- Gamma (metadata, public): https://gamma-api.polymarket.com  ``/events?tag_slug=...``
- CLOB (books, public):     https://clob.polymarket.com  ``POST /books`` (bulk)
- Market websocket:         wss://ws-subscriptions-clob.polymarket.com/ws/market
  subscribe ``{"assets_ids": [...], "type": "market", "custom_feature_enabled": true}``;
  app-level heartbeat: send text ``PING`` every 10 s (server answers ``PONG``).
- Data API (trades):        https://data-api.polymarket.com/trades?market=<conditionId>

Structure (verified live 2026-10-01): race events are negRisk multi-outcome events,
e.g. "Texas Senate Election Winner" with binary markets "Will the Democrats win the
Texas Senate race in 2026?" (groupItemTitle "James Talarico (D)") -> party semantics;
"Will Dan Osborn win ..." -> candidate semantics. Inactive placeholder markets
("Person A", "Option B", "Party C") are skipped. Some events (California governor,
Alaska Senate/governor, "(Individual)" House events) are candidate-only.

We quote the YES token of each binary market (``external_id`` = YES token id). Volumes
and liquidity on Polymarket are USD.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import datetime
from typing import Any

import httpx
import structlog
import websockets

from sigcup.clients.external_common import (
    CHAMBER_HOUSE,
    CHAMBER_SENATE,
    ExternalContract,
    FeedStats,
    RateLimitedFetcher,
    backoff_delay,
    clean_price,
    is_party_label,
    letter_to_party,
    parse_dt,
    parse_house_code,
    party_from_word,
    split_candidate_label,
    state_code,
    to_float,
)
from sigcup.clients.kalshi_client import WsConnect, WsConnection
from sigcup.core.bus import EventBus
from sigcup.core.models import (
    ExternalQuote,
    ExternalQuoteEvent,
    Office,
    Party,
    Semantics,
    Source,
    utcnow,
)

log = structlog.get_logger(__name__)

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA_API = "https://data-api.polymarket.com"
POLY_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
# "midterms" misses some races (e.g. California governor), so we union several tags.
DEFAULT_TAGS = ("midterms", "governor-midterms", "senate-elections", "house-elections")
BOOKS_PER_REQUEST = 100
ASSETS_PER_WS = 400

_SEN_GOV_TITLE = re.compile(
    r"^(?P<state>[A-Za-z .]+?) (?P<office>Senate|Governor) Election Winner$", re.I
)
_HOUSE_TITLE = re.compile(
    r"^(?P<code>[A-Z]{2}-(\d{1,2}|AL)) House Election Winner"
    r"(?P<ind>\s*\((Individual|by individual)\))?$",
    re.I,
)
_CHAMBER_TITLE = re.compile(r"^Which party will win the (?P<ch>House|Senate) in 2026\?$", re.I)
_Q_PARTY = re.compile(
    r"^Will (the )?(?P<p>Democrat(s|ic Party)?|Republican(s| Party)?) (win|control)\b", re.I
)
_Q_OTHER_PARTY = re.compile(
    r"^Will (an(other)? (independent|party)|a candidate not listed|another candidate|Other)\b",
    re.I,
)


def _json_list(v: Any) -> list[Any]:
    if isinstance(v, list):
        return v
    if isinstance(v, str) and v:
        try:
            x = json.loads(v)
        except ValueError:
            return []
        return x if isinstance(x, list) else []
    return []


def yes_token(market: dict[str, Any]) -> str | None:
    tokens = _json_list(market.get("clobTokenIds"))
    outcomes = [str(o).lower() for o in _json_list(market.get("outcomes"))]
    if len(tokens) != 2:
        return None
    if outcomes and "yes" in outcomes:
        return str(tokens[outcomes.index("yes")])
    return str(tokens[0])


def classify_event(event: dict[str, Any]) -> tuple[Office, str, int | None, bool] | None:
    """-> (office, state, district, candidate_only_event) or None."""
    title = " ".join(str(event.get("title", "")).split())
    if m := _CHAMBER_TITLE.match(title):
        chamber = CHAMBER_HOUSE if m["ch"].lower() == "house" else CHAMBER_SENATE
        return Office.CHAMBER, chamber, None, False
    if m := _SEN_GOV_TITLE.match(title):
        st = state_code(m["state"])
        if st is None:  # "Georgia Lieutenant", "Guam", "Baja California", ...
            return None
        office = Office.SENATE if m["office"].lower() == "senate" else Office.GOVERNOR
        return office, st, None, False
    if m := _HOUSE_TITLE.match(title):
        hc = parse_house_code(m["code"].upper())
        if hc is None:
            return None
        return Office.HOUSE, hc[0], hc[1], bool(m["ind"])
    return None


def _is_live(m: dict[str, Any]) -> bool:
    return bool(m.get("active")) and not m.get("closed") and not m.get("archived")


def parse_polymarket_event(event: dict[str, Any]) -> list[ExternalContract]:
    """Turn one Gamma event (with nested markets) into ExternalContracts. Pure."""
    cls = classify_event(event)
    if cls is None:
        return []
    office, state, district, candidate_only = cls
    title = " ".join(str(event.get("title", "")).split())
    end = parse_dt(event.get("endDate"))
    out: list[ExternalContract] = []
    for m in event.get("markets") or []:
        if not _is_live(m):
            continue
        tok = yes_token(m)
        if tok is None:
            continue
        q = " ".join(str(m.get("question", "")).split())
        label = (m.get("groupItemTitle") or "").strip() or None
        name, letter = split_candidate_label(label) if label else ("", None)
        notes: list[str] = []
        third = False
        party: Party | None
        candidate: str | None
        if (pm := _Q_PARTY.match(q)) and not candidate_only:
            semantics = Semantics.PARTY
            party = party_from_word(pm["p"])
            candidate = None if (not name or is_party_label(name)) else name
            if letter and letter_to_party(letter) not in (None, party):
                notes.append("label party disagrees with question")
        elif _Q_OTHER_PARTY.match(q) or (label or "").lower() in ("other", "independent"):
            semantics = Semantics.PARTY
            party = None
            candidate = None
            third = True
            notes.append("other/independent outcome")
        else:
            semantics = Semantics.CANDIDATE
            candidate = name or label
            party = letter_to_party(letter)
            if letter == "I":
                third = True
                notes.append("independent candidate")
        out.append(
            ExternalContract(
                source=Source.POLYMARKET,
                external_id=tok,
                event_id=str(event.get("id")),
                series_id=str(event.get("slug") or "") or None,
                market_id=str(m.get("conditionId") or "") or None,
                title=title,
                subtitle=label,
                office=office,
                state=state,
                district=district,
                party=party,
                candidate=candidate,
                semantics=semantics,
                yes_means=q,
                status="active",
                volume_24h=to_float(m.get("volume24hr")),
                liquidity=to_float(m.get("liquidityNum") or m.get("liquidity")),
                close_time=parse_dt(m.get("endDate")) or end,
                bid=clean_price(m.get("bestBid")),
                ask=clean_price(m.get("bestAsk"), is_ask=True),
                last=clean_price(m.get("lastTradePrice")),
                third_party=third,
                notes=notes,
            )
        )
    return out


# --------------------------------------------------------------------------------------
# REST client
# --------------------------------------------------------------------------------------


class PolymarketClient:
    def __init__(
        self,
        http: httpx.AsyncClient | None = None,
        *,
        gamma_url: str = GAMMA,
        clob_url: str = CLOB,
        data_url: str = DATA_API,
        rps: float = 10.0,
        backoff_base_s: float = 1.0,
    ) -> None:
        self._own_http = http is None
        self.http = http or httpx.AsyncClient(timeout=20.0)
        self.gamma_url = gamma_url.rstrip("/")
        self.clob_url = clob_url.rstrip("/")
        self.data_url = data_url.rstrip("/")
        self.fetch = RateLimitedFetcher(
            self.http, rps=rps, burst=rps, backoff_base_s=backoff_base_s, name="polymarket"
        )

    async def aclose(self) -> None:
        if self._own_http:
            await self.http.aclose()

    async def get_events_by_tag(self, tag_slug: str, *, page: int = 100) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        offset = 0
        while True:
            data = await self.fetch.request_json(
                "GET",
                f"{self.gamma_url}/events",
                params={"tag_slug": tag_slug, "closed": "false", "limit": page, "offset": offset},
            )
            batch = list(data or [])
            out.extend(batch)
            offset += len(batch)
            if len(batch) < page:
                return out

    async def get_books(self, token_ids: Sequence[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i in range(0, len(token_ids), BOOKS_PER_REQUEST):
            chunk = token_ids[i : i + BOOKS_PER_REQUEST]
            data = await self.fetch.request_json(
                "POST", f"{self.clob_url}/books", json_body=[{"token_id": t} for t in chunk]
            )
            out.extend(data or [])
        return out

    async def get_last_trade_ts(self, condition_id: str) -> datetime | None:
        data = await self.fetch.request_json(
            "GET", f"{self.data_url}/trades", params={"market": condition_id, "limit": 1}
        )
        rows = list(data or [])
        return parse_dt(rows[0].get("timestamp")) if rows else None


async def discover_polymarket_contracts(
    client: PolymarketClient, *, tags: Sequence[str] = DEFAULT_TAGS
) -> list[ExternalContract]:
    events: dict[str, dict[str, Any]] = {}
    for tag in tags:
        try:
            for ev in await client.get_events_by_tag(tag):
                events.setdefault(str(ev.get("id")), ev)
        except Exception as exc:
            log.warning("poly.discovery.tag_failed", tag=tag, error=str(exc))
    out: list[ExternalContract] = []
    seen: set[str] = set()
    for ev in events.values():
        for c in parse_polymarket_event(ev):
            if c.external_id not in seen:
                seen.add(c.external_id)
                out.append(c)
    log.info("poly.discovery.done", events=len(events), contracts=len(out))
    return out


# --------------------------------------------------------------------------------------
# Quotes
# --------------------------------------------------------------------------------------


def best_from_book(book: dict[str, Any]) -> tuple[float | None, float | None]:
    bids = [to_float(lv.get("price")) for lv in book.get("bids") or [] if to_float(lv.get("size"))]
    asks = [to_float(lv.get("price")) for lv in book.get("asks") or [] if to_float(lv.get("size"))]
    bid = max((b for b in bids if b is not None), default=None)
    ask = min((a for a in asks if a is not None), default=None)
    return clean_price(bid), clean_price(ask, is_ask=True)


@contextlib.asynccontextmanager
async def _default_ws_connect(url: str, headers: dict[str, str]) -> AsyncIterator[WsConnection]:
    async with websockets.connect(
        url, additional_headers=headers or None, ping_interval=20, ping_timeout=20,
        max_size=2**24,
    ) as ws:
        yield ws


class _AssetState:
    __slots__ = ("ask", "bid", "last", "last_trade_ts", "volume_24h")

    def __init__(self, volume_24h: float | None = None) -> None:
        self.bid: float | None = None
        self.ask: float | None = None
        self.last: float | None = None
        self.volume_24h = volume_24h
        self.last_trade_ts: datetime | None = None


class PolymarketFeed:
    """Quotes for a fixed set of Polymarket YES tokens.

    - Websocket (no auth) across ``ceil(n / ASSETS_PER_WS)`` connections; emits on
      change; re-emits the cache every ``heartbeat_s`` while all shards are connected.
    - REST ``POST /books`` refresh of ALL tokens every ``poll_interval_s`` (15 s) while
      any shard is down, every ``poll_interval_ws_up_s`` (60 s) otherwise. Each REST
      refresh emits a quote for every tracked token (fresh ``ts``).
    - ``last_trade_ts`` from ws ``last_trade_price`` events, seeded from the data API.
    - ``volume_24h`` (USD) from discovery; refreshed by passing new contracts.
    """

    def __init__(
        self,
        bus: EventBus,
        client: PolymarketClient,
        contracts: Sequence[ExternalContract],
        *,
        poll_interval_s: float = 15.0,
        poll_interval_ws_up_s: float = 60.0,
        heartbeat_s: float = 15.0,
        ping_s: float = 10.0,
        seed_last_trades: bool = True,
        ws_url: str = POLY_WS,
        ws_connect: WsConnect | None = None,
        assets_per_ws: int = ASSETS_PER_WS,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.bus = bus
        self.client = client
        pm = [c for c in contracts if c.source is Source.POLYMARKET]
        self.tokens = list(dict.fromkeys(c.external_id for c in pm))
        self._condition = {c.external_id: c.market_id for c in pm if c.market_id}
        self._state = {c.external_id: _AssetState(c.volume_24h) for c in pm}
        for c in pm:  # discovery snapshot is a valid starting point
            st = self._state[c.external_id]
            st.bid, st.ask, st.last = c.bid, c.ask, c.last
        self.poll_interval_s = poll_interval_s
        self.poll_interval_ws_up_s = poll_interval_ws_up_s
        self.heartbeat_s = heartbeat_s
        self.ping_s = ping_s
        self.seed_last_trades = seed_last_trades
        self.ws_url = ws_url
        self._ws_connect = ws_connect or _default_ws_connect
        self._sleep = sleep
        self._shards = [
            self.tokens[i : i + assets_per_ws] for i in range(0, len(self.tokens), assets_per_ws)
        ]
        self._shard_up = [False] * len(self._shards)
        self._ws_down = asyncio.Event()
        self._ws_down.set()
        self._stats = FeedStats(source="polymarket", ws_enabled=True, tracked=len(self.tokens))

    # ---- public ------------------------------------------------------------------

    @property
    def ws_healthy(self) -> bool:
        return bool(self._shards) and all(self._shard_up)

    def stats(self) -> dict[str, Any]:
        d = self._stats.as_dict()
        d["ws_connected"] = self.ws_healthy
        d["ws_shards"] = len(self._shards)
        d["ws_shards_up"] = sum(self._shard_up)
        d["rest_requests"] = self.client.fetch.requests
        d["rest_throttled"] = self.client.fetch.throttled
        d["volume_units"] = "USD"
        return d

    async def run(self) -> None:
        tasks = [self._poll_loop(), self._heartbeat_loop()]
        tasks += [self._ws_loop(i) for i in range(len(self._shards))]
        if self.seed_last_trades:
            tasks.append(self._seed_loop())
        await asyncio.gather(*tasks)

    async def poll_once(self) -> int:
        books = await self.client.get_books(self.tokens)
        now = utcnow()
        for b in books:
            tok = str(b.get("asset_id", ""))
            st = self._state.get(tok)
            if st is None:
                continue
            st.bid, st.ask = best_from_book(b)
            last = clean_price(b.get("last_trade_price"))
            if last is not None:
                st.last = last
            await self._emit(tok, st, now)
        self._stats.rest_polls += 1
        self._stats.last_rest_poll = now
        return len(books)

    def handle_ws_message(self, raw: str | bytes) -> list[str]:
        """Apply one ws frame (object or list of objects). Returns changed token ids."""
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        if raw.strip().upper() == "PONG":
            return []
        try:
            data = json.loads(raw)
        except ValueError:
            return []
        items = data if isinstance(data, list) else [data]
        changed: list[str] = []
        for it in items:
            if isinstance(it, dict):
                changed.extend(self._apply(it))
        return list(dict.fromkeys(changed))

    # ---- internals ---------------------------------------------------------------

    def _apply(self, it: dict[str, Any]) -> list[str]:
        et = it.get("event_type")
        if et == "book" or (et is None and "bids" in it and "asks" in it):
            tok = str(it.get("asset_id", ""))
            st = self._state.get(tok)
            if st is None:
                return []
            before = (st.bid, st.ask)
            st.bid, st.ask = best_from_book(it)
            last = clean_price(it.get("last_trade_price"))
            if last is not None:
                st.last = last
            return [tok] if before != (st.bid, st.ask) else []
        if et == "price_change":
            out: list[str] = []
            for pc in it.get("price_changes") or []:
                tok = str(pc.get("asset_id", ""))
                st = self._state.get(tok)
                if st is None or ("best_bid" not in pc and "best_ask" not in pc):
                    continue
                before = (st.bid, st.ask)
                if "best_bid" in pc:
                    st.bid = clean_price(pc.get("best_bid"))
                if "best_ask" in pc:
                    st.ask = clean_price(pc.get("best_ask"), is_ask=True)
                if before != (st.bid, st.ask):
                    out.append(tok)
            return out
        if et == "best_bid_ask":
            tok = str(it.get("asset_id", ""))
            st = self._state.get(tok)
            if st is None:
                return []
            before = (st.bid, st.ask)
            st.bid = clean_price(it.get("best_bid"))
            st.ask = clean_price(it.get("best_ask"), is_ask=True)
            return [tok] if before != (st.bid, st.ask) else []
        if et == "last_trade_price":
            tok = str(it.get("asset_id", ""))
            st = self._state.get(tok)
            if st is None:
                return []
            p = clean_price(it.get("price"))
            if p is not None:
                st.last = p
            st.last_trade_ts = parse_dt(it.get("timestamp")) or utcnow()
            return [tok]
        return []

    async def _emit(self, tok: str, st: _AssetState, ts: datetime) -> None:
        q = ExternalQuote(
            source=Source.POLYMARKET, external_id=tok, bid=st.bid, ask=st.ask, last=st.last,
            volume_24h=st.volume_24h, last_trade_ts=st.last_trade_ts, ts=ts,
        )
        await self.bus.publish(ExternalQuoteEvent(quote=q, ts=ts))
        self._stats.quotes_emitted += 1
        self._stats.last_quote = ts
        self._stats.quoted.add(tok)

    async def _poll_loop(self) -> None:
        while True:
            try:
                await self.poll_once()
            except Exception as exc:
                self._stats.errors += 1
                self._stats.last_error = f"rest: {type(exc).__name__}: {exc}"[:200]
                log.warning("poly.poll.failed", error=self._stats.last_error)
            if self.ws_healthy:
                with contextlib.suppress(TimeoutError):
                    self._ws_down.clear()
                    await asyncio.wait_for(self._ws_down.wait(), self.poll_interval_ws_up_s)
            else:
                await self._sleep(self.poll_interval_s)

    async def _heartbeat_loop(self) -> None:
        while True:
            await self._sleep(self.heartbeat_s)
            if self.ws_healthy:
                now = utcnow()
                for tok, st in self._state.items():
                    await self._emit(tok, st, now)

    async def _seed_loop(self) -> None:
        for tok in self.tokens:
            cid = self._condition.get(tok)
            st = self._state[tok]
            if not cid or st.last_trade_ts is not None:
                continue
            await self._sleep(0.1)
            try:
                ts = await self.client.get_last_trade_ts(cid)
            except Exception as exc:
                log.debug("poly.seed.failed", token=tok[:12], error=str(exc))
                continue
            if ts is not None and st.last_trade_ts is None:
                st.last_trade_ts = ts
        log.info("poly.seed.done", seeded=sum(1 for s in self._state.values() if s.last_trade_ts))

    def _set_shard(self, i: int, up: bool) -> None:
        self._shard_up[i] = up
        self._stats.ws_connected = self.ws_healthy
        if not up:
            self._ws_down.set()

    async def _pinger(self, ws: WsConnection) -> None:
        while True:
            await self._sleep(self.ping_s)
            await ws.send("PING")

    async def _ws_loop(self, i: int) -> None:
        assets = self._shards[i]
        attempt = 0
        while True:
            pinger: asyncio.Task[None] | None = None
            try:
                async with self._ws_connect(self.ws_url, {}) as ws:
                    await ws.send(json.dumps({"assets_ids": assets, "type": "market",
                                              "custom_feature_enabled": True}))
                    self._stats.ws_connects += 1
                    self._set_shard(i, True)
                    log.info("poly.ws.connected", shard=i, assets=len(assets))
                    attempt = 0
                    pinger = asyncio.create_task(self._pinger(ws))
                    while True:
                        raw = await ws.recv()
                        self._stats.ws_messages += 1
                        self._stats.last_ws_message = utcnow()
                        for tok in self.handle_ws_message(raw):
                            await self._emit(tok, self._state[tok], utcnow())
            except asyncio.CancelledError:
                self._set_shard(i, False)
                raise
            except Exception as exc:
                self._stats.errors += 1
                self._stats.last_error = f"ws[{i}]: {type(exc).__name__}: {exc}"[:200]
                log.warning("poly.ws.disconnected", shard=i, error=self._stats.last_error)
            finally:
                if pinger is not None:
                    pinger.cancel()
            if self._shard_up[i]:
                self._stats.ws_disconnects += 1
            self._set_shard(i, False)
            await self._sleep(backoff_delay(attempt))
            attempt += 1
