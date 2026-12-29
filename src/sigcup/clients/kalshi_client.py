"""Kalshi: discovery of 2026 midterm race contracts + live quotes.

REST base: https://api.elections.kalshi.com/trade-api/v2 (market data is public).
Websocket: wss://external-api-ws.kalshi.com/trade-api/ws/v2 (legacy
wss://api.elections.kalshi.com/trade-api/ws/v2 still documented as supported). The
websocket needs an API key: headers KALSHI-ACCESS-KEY / -SIGNATURE / -TIMESTAMP where the
signature is over ``f"{ts_ms}GET/trade-api/ws/v2"``. Kalshi accepts RSA-PSS (SHA-256,
salt = digest length) and Ed25519 keys; we support both.

Prices: Kalshi now returns ``*_dollars`` string fields (0..1). Legacy integer-cent
fields (``yes_bid`` etc.) are divided by 100 if they are ever present instead.

Market structure (verified live 2026-10-01):
- Race events: series like SENATETX / GOVPARTYAZ / HOUSEAZ6 / KXHOUSERACE (one event per
  district) / CONTROLH / CONTROLS. Markets ``<EVENT>-D`` / ``<EVENT>-R`` resolve on the
  *party* ("a representative of the Democratic party is sworn in ..."), with
  ``yes_sub_title`` = that party's candidate. Other suffixes (e.g. ``SENATENE-26-DOSB``)
  are named independents (candidate semantics).
- "(Person)" events (KXMESENATEPERSON, KXGOVCA, ...) are candidate semantics.
- Ticker suffix years are unreliable (GOVPARTYNH-28 and GOVPARTYKS-27 are the 2026
  races; SENATELA-26 is Kentucky). We decide the cycle from ``rules_primary`` and the
  state from the title.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import httpx
import structlog
import websockets
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

from sigcup.clients.external_common import (
    AT_LARGE_DISTRICT,
    CHAMBER_HOUSE,
    CHAMBER_SENATE,
    ExternalContract,
    FeedStats,
    RateLimitedFetcher,
    backoff_delay,
    is_party_label,
    parse_dt,
    parse_house_code,
    party_from_word,
    state_code,
    to_float,
)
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

KALSHI_REST = "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_WS_URLS = (
    "wss://external-api-ws.kalshi.com/trade-api/ws/v2",
    "wss://api.elections.kalshi.com/trade-api/ws/v2",
)
WS_SIGN_PATH = "/trade-api/ws/v2"
# Unauthenticated requests get 429s above ~4-5 req/s (observed); stay under that.
PUBLIC_RPS = 4.0
TICKERS_PER_BATCH = 100

_SERIES_INCLUDE = re.compile(r"SENATE|GOV|HOUSE|^CONTROL[HS]$")
_SERIES_EXCLUDE_TICKER = re.compile(
    r"NOM[DR]?$|PRIMARY|COMBO|ADVANCE|LTGOV|MOV|TURNOUT|WITHIN|SEATS|WON|POPVOTE|"
    r"EXPEL|SPEAKER|DEMLEAD|RUN$|ROUND|CLOSEST|SWEEP|DIFF|SPLIT|FORM|WINS|WINSTATE|"
    r"CHILE|BRAZIL|AUSTRALIA|PHILIPPINES|JAPAN|ARGENTINA|NIGERIA|BOLIVIA|ITALY|KENYA|"
    r"PARAGUAY|DOMINICAN|SAOPAULO|COLOMBIA|MEXICO|PARA|DF|GUAM|HEADJP|LOUDOUN"
)
_SERIES_EXCLUDE_TITLE = re.compile(
    r"nominee|primary|combo|advance|lieutenant|lt\.? gov|turnout|margin|within|"
    r"how many|speaker|leader|run for|rounds|closest|sweep",
    re.I,
)
_SENATE_GOV_TITLE = re.compile(
    r"^(?P<state>[A-Za-z .]+?) (?P<office>Senate|Governor) winner\?"
    r"\s*(\((?P<tag>Person|Party)\))?$",
    re.I,
)
_HOUSE_TITLE = re.compile(r"^(?P<code>[A-Z]{2}-(\d{1,2}|AL)) House winner\?", re.I)
_HOUSE_STATE_TITLE = re.compile(r"^(?P<state>[A-Za-z .]+?) House winner\?$", re.I)
_RULES_PARTY = re.compile(r"(?:representative|member) of the ([A-Z][A-Za-z]+) [Pp]arty")
_SUFFIX_PARTY = {"D": Party.DEM, "DEM": Party.DEM, "R": Party.REP, "REP": Party.REP,
                 "GOP": Party.REP}
_CHAMBER_TITLE = re.compile(r"Which party will win the U\.S\. (?P<ch>House|Senate)\?", re.I)


# --------------------------------------------------------------------------------------
# Signing
# --------------------------------------------------------------------------------------


class KalshiSigner:
    """Signs ``timestamp_ms + METHOD + path`` with an RSA-PSS or Ed25519 private key."""

    def __init__(self, key_id: str, private_key: rsa.RSAPrivateKey | ed25519.Ed25519PrivateKey):
        self._key_id = key_id
        self._key = private_key

    @classmethod
    def from_file(cls, key_id: str, path: str | Path) -> KalshiSigner:
        raw = Path(path).read_bytes()
        key = serialization.load_pem_private_key(raw, password=None)
        if not isinstance(key, rsa.RSAPrivateKey | ed25519.Ed25519PrivateKey):
            raise ValueError("Kalshi private key must be RSA or Ed25519")
        return cls(key_id, key)

    @property
    def key_type(self) -> str:
        return "rsa" if isinstance(self._key, rsa.RSAPrivateKey) else "ed25519"

    def sign(self, method: str, path: str, ts_ms: int | None = None) -> dict[str, str]:
        ts = str(ts_ms if ts_ms is not None else int(time.time() * 1000))
        path = path.split("?", 1)[0]
        msg = f"{ts}{method.upper()}{path}".encode()
        if isinstance(self._key, rsa.RSAPrivateKey):
            sig = self._key.sign(
                msg,
                padding.PSS(
                    mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH
                ),
                hashes.SHA256(),
            )
        else:
            sig = self._key.sign(msg)
        return {
            "KALSHI-ACCESS-KEY": self._key_id,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            "KALSHI-ACCESS-TIMESTAMP": ts,
        }


def load_signer(key_id: str | None, key_path: str | Path | None) -> KalshiSigner | None:
    """Returns None (public REST mode) if the key id or key file is missing/invalid."""
    if not key_id or not key_path:
        log.warning("kalshi.no_key", reason="KALSHI_API_KEY_ID or key path not set",
                    mode="public_rest_polling")
        return None
    p = Path(key_path)
    if not p.is_absolute():
        from sigcup.core.config import PROJECT_ROOT

        p = PROJECT_ROOT / p
    if not p.exists():
        log.warning("kalshi.no_key_file", path=str(p), mode="public_rest_polling")
        return None
    try:
        return KalshiSigner.from_file(key_id, p)
    except (ValueError, TypeError) as exc:
        log.warning("kalshi.bad_key_file", path=str(p), error=type(exc).__name__,
                    mode="public_rest_polling")
        return None


# --------------------------------------------------------------------------------------
# REST client
# --------------------------------------------------------------------------------------


class KalshiClient:
    """Thin public-REST client. All calls go through one rate limiter."""

    def __init__(
        self,
        http: httpx.AsyncClient | None = None,
        *,
        base_url: str = KALSHI_REST,
        rps: float = PUBLIC_RPS,
        backoff_base_s: float = 1.0,
    ) -> None:
        self._own_http = http is None
        self.http = http or httpx.AsyncClient(timeout=20.0)
        self.base_url = base_url.rstrip("/")
        self.fetch = RateLimitedFetcher(
            self.http, rps=rps, burst=rps, backoff_base_s=backoff_base_s, name="kalshi"
        )

    async def aclose(self) -> None:
        if self._own_http:
            await self.http.aclose()

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return await self.fetch.request_json("GET", f"{self.base_url}{path}", params=params)

    async def get_series(self, category: str = "Elections") -> list[dict[str, Any]]:
        data = await self._get("/series", {"category": category})
        return list(data.get("series") or [])

    async def get_events(
        self, series_ticker: str, *, status: str = "open", nested: bool = True
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params: dict[str, Any] = {
                "series_ticker": series_ticker,
                "status": status,
                "limit": 200,
                "with_nested_markets": "true" if nested else "false",
            }
            if cursor:
                params["cursor"] = cursor
            data = await self._get("/events", params)
            out.extend(data.get("events") or [])
            cursor = data.get("cursor") or None
            if not cursor or not data.get("events"):
                return out

    async def get_markets(self, tickers: Sequence[str]) -> list[dict[str, Any]]:
        """Batch fetch by ticker (chunks of TICKERS_PER_BATCH)."""
        out: list[dict[str, Any]] = []
        for i in range(0, len(tickers), TICKERS_PER_BATCH):
            chunk = tickers[i : i + TICKERS_PER_BATCH]
            cursor: str | None = None
            while True:
                params: dict[str, Any] = {"tickers": ",".join(chunk), "limit": 1000}
                if cursor:
                    params["cursor"] = cursor
                data = await self._get("/markets", params)
                out.extend(data.get("markets") or [])
                cursor = data.get("cursor") or None
                if not cursor or not data.get("markets"):
                    break
        return out

    async def get_last_trade_ts(self, ticker: str) -> datetime | None:
        data = await self._get("/markets/trades", {"ticker": ticker, "limit": 1})
        trades = data.get("trades") or []
        return parse_dt(trades[0].get("created_time")) if trades else None


# --------------------------------------------------------------------------------------
# Discovery (pure parsing + orchestration)
# --------------------------------------------------------------------------------------


def select_race_series(series: Sequence[dict[str, Any]]) -> list[str]:
    """Series tickers that may hold 2026 race-winner / chamber events."""
    out: list[str] = []
    for s in series:
        t = str(s.get("ticker", ""))
        title = str(s.get("title", ""))
        if not _SERIES_INCLUDE.search(t):
            continue
        if t not in ("CONTROLH", "CONTROLS") and (
            _SERIES_EXCLUDE_TICKER.search(t) or _SERIES_EXCLUDE_TITLE.search(title)
        ):
            continue
        out.append(t)
    return sorted(set(out))


def is_2026_cycle(rules: str) -> bool:
    """Kalshi rules say 'term beginning in 2027' / 'pursuant to the 2026 election' /
    'control of the U.S. Senate in 2026' / 'wins the 2026 ... election'."""
    r = rules or ""
    if re.search(r"20(27|28|29) election|beginning in 20(29|31)|in 2028", r):
        return False
    return bool(re.search(r"beginning in 2027|2026", r))


def _cents_or_dollars(m: dict[str, Any], name: str) -> float | None:
    d = to_float(m.get(f"{name}_dollars"))
    if d is not None:
        return d
    c = to_float(m.get(name))
    return c / 100.0 if c is not None else None


def _kalshi_prices(m: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    bid = _cents_or_dollars(m, "yes_bid")
    ask = _cents_or_dollars(m, "yes_ask")
    last = _cents_or_dollars(m, "last_price")
    if bid is not None and bid <= 0:
        bid = None
    if ask is not None and (ask <= 0 or ask >= 1):
        ask = None
    if last is not None and last <= 0:
        last = None
    return bid, ask, last


def _kalshi_volume_24h(m: dict[str, Any]) -> float | None:
    v = to_float(m.get("volume_24h_fp"))
    return v if v is not None else to_float(m.get("volume_24h"))


def classify_event(
    event: dict[str, Any],
) -> tuple[Office, str, int | None, bool] | None:
    """-> (office, state, district, person_event) or None if not a 2026 race event."""
    title = " ".join(str(event.get("title", "")).split())
    markets = event.get("markets") or []
    if not markets:
        return None
    if not is_2026_cycle(str(markets[0].get("rules_primary", ""))):
        return None
    if m := _CHAMBER_TITLE.search(title):
        chamber = CHAMBER_HOUSE if m["ch"].lower() == "house" else CHAMBER_SENATE
        return Office.CHAMBER, chamber, None, False
    if m := _SENATE_GOV_TITLE.match(title):
        st = state_code(m["state"])
        if st is None:
            return None
        office = Office.SENATE if m["office"].lower() == "senate" else Office.GOVERNOR
        return office, st, None, (m["tag"] or "").lower() == "person"
    if m := _HOUSE_TITLE.match(title):
        hc = parse_house_code(m["code"].upper())
        return (Office.HOUSE, hc[0], hc[1], False) if hc else None
    if m := _HOUSE_STATE_TITLE.match(title):
        st = state_code(m["state"])
        return (Office.HOUSE, st, AT_LARGE_DISTRICT, False) if st else None
    return None


def parse_kalshi_event(event: dict[str, Any]) -> list[ExternalContract]:
    """Turn one Kalshi event (with nested markets) into ExternalContracts. Pure."""
    cls = classify_event(event)
    if cls is None:
        return []
    office, state, district, person_event = cls
    event_ticker = str(event["event_ticker"])
    series = str(event.get("series_ticker") or event_ticker.split("-")[0])
    title = " ".join(str(event.get("title", "")).split())
    notes_ev: list[str] = []
    st_hint = re.match(r"^(?:KX)?(?:SENATE|GOVPARTY|GOV)(?:PARTY)?-?([A-Z]{2})S?$", series)
    if office in (Office.SENATE, Office.GOVERNOR) and st_hint and st_hint.group(1) != state:
        notes_ev.append(f"series ticker suggests {st_hint.group(1)} but title says {state}")

    out: list[ExternalContract] = []
    for m in event.get("markets") or []:
        status = str(m.get("status", ""))
        if status not in ("active", "open", "initialized"):
            continue
        ticker = str(m["ticker"])
        suffix = ticker[len(event_ticker) + 1 :] if ticker.startswith(event_ticker + "-") else ""
        yes_sub = (m.get("yes_sub_title") or "").strip() or None
        sub = str(m.get("subtitle") or "")
        rules = " ".join(str(m.get("rules_primary") or "").split())
        notes = list(notes_ev)
        third = False
        party: Party | None
        candidate: str | None
        rule_party_m = _RULES_PARTY.search(rules)
        suffix_party = _SUFFIX_PARTY.get(suffix)
        if not person_event and office is not Office.CHAMBER and (rule_party_m or suffix_party):
            semantics = Semantics.PARTY
            rule_party = party_from_word(rule_party_m.group(1)) if rule_party_m else None
            party = rule_party or suffix_party
            if rule_party_m and rule_party is None:
                third = True
                notes.append(f"resolves on {rule_party_m.group(1)} party")
            if suffix_party and rule_party and suffix_party is not rule_party:
                notes.append("rules party disagrees with ticker suffix")
            candidate = None if (yes_sub is None or is_party_label(yes_sub)) else yes_sub
        elif office is Office.CHAMBER:
            semantics = Semantics.PARTY
            party = party_from_word(yes_sub)
            candidate = None
        else:
            semantics = Semantics.CANDIDATE
            candidate = yes_sub
            tail = sub.split("::")[-1] if "::" in sub else ""
            party = party_from_word(tail) if tail else None
            if re.search(r"independent", sub, re.I) or (tail and party is None):
                third = True
                notes.append("independent/third-party candidate")
        bid, ask, last = _kalshi_prices(m)
        out.append(
            ExternalContract(
                source=Source.KALSHI,
                external_id=ticker,
                event_id=event_ticker,
                series_id=series,
                title=title,
                subtitle=yes_sub,
                office=office,
                state=state,
                district=district,
                party=party,
                candidate=candidate,
                semantics=semantics,
                yes_means=rules or str(m.get("title") or ""),
                status=status,
                volume_24h=_kalshi_volume_24h(m),
                liquidity=to_float(m.get("liquidity_dollars")),
                close_time=parse_dt(m.get("close_time")),
                bid=bid,
                ask=ask,
                last=last,
                third_party=third,
                notes=notes,
            )
        )
    return out


async def discover_kalshi_contracts(
    client: KalshiClient, *, category: str = "Elections"
) -> list[ExternalContract]:
    """Live discovery: /series -> race series -> open events with nested markets."""
    series = await client.get_series(category)
    tickers = select_race_series(series)
    log.info("kalshi.discovery.series", candidates=len(tickers), total=len(series))
    out: list[ExternalContract] = []
    seen: set[str] = set()
    for t in tickers:
        try:
            events = await client.get_events(t)
        except Exception as exc:
            log.warning("kalshi.discovery.series_failed", series=t, error=str(exc))
            continue
        for ev in events:
            for c in parse_kalshi_event(ev):
                if c.external_id not in seen:
                    seen.add(c.external_id)
                    out.append(c)
    log.info("kalshi.discovery.done", contracts=len(out))
    return out


# --------------------------------------------------------------------------------------
# Quotes
# --------------------------------------------------------------------------------------


def quote_from_market(m: dict[str, Any], *, last_trade_ts: datetime | None = None,
                      ts: datetime | None = None) -> ExternalQuote:
    bid, ask, last = _kalshi_prices(m)
    return ExternalQuote(
        source=Source.KALSHI,
        external_id=str(m["ticker"]),
        bid=bid,
        ask=ask,
        last=last,
        volume_24h=_kalshi_volume_24h(m),
        last_trade_ts=last_trade_ts,
        ts=ts or utcnow(),
    )


class WsConnection(Protocol):
    async def send(self, message: str) -> None: ...

    async def recv(self) -> str | bytes: ...


WsConnect = Callable[[str, dict[str, str]], contextlib.AbstractAsyncContextManager[WsConnection]]


@contextlib.asynccontextmanager
async def _default_ws_connect(url: str, headers: dict[str, str]) -> AsyncIterator[WsConnection]:
    async with websockets.connect(
        url, additional_headers=headers, ping_interval=10, ping_timeout=20, max_size=2**23
    ) as ws:
        yield ws


class _TickerState:
    __slots__ = ("ask", "bid", "last", "last_trade_ts", "volume_24h", "volume_total")

    def __init__(self) -> None:
        self.bid: float | None = None
        self.ask: float | None = None
        self.last: float | None = None
        self.volume_total: float | None = None
        self.volume_24h: float | None = None
        self.last_trade_ts: datetime | None = None


class KalshiFeed:
    """Quotes for a fixed set of Kalshi tickers.

    - Always: REST batch poll. Every ``poll_interval_s`` (15 s) while the websocket is
      down/disabled, every ``poll_interval_ws_up_s`` (60 s) as a safety net while it is up.
      Each poll emits a quote for EVERY tracked ticker (fresh ``ts`` keeps FV non-stale).
    - With a signer: websocket ``ticker`` + ``trade`` channels; emits on change and
      re-emits the cache every ``heartbeat_s`` while connected.
    - ``last_trade_ts``: seeded from /markets/trades (background, low priority), then
      updated from ws trades or when cumulative volume increases between observations.
    """

    def __init__(
        self,
        bus: EventBus,
        client: KalshiClient,
        tickers: Sequence[str],
        *,
        signer: KalshiSigner | None = None,
        poll_interval_s: float = 15.0,
        poll_interval_ws_up_s: float = 60.0,
        heartbeat_s: float = 15.0,
        seed_last_trades: bool = True,
        seed_gap_s: float = 0.5,
        ws_urls: Sequence[str] = KALSHI_WS_URLS,
        ws_connect: WsConnect | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.bus = bus
        self.client = client
        self.tickers = list(dict.fromkeys(tickers))
        self.signer = signer
        self.poll_interval_s = poll_interval_s
        self.poll_interval_ws_up_s = poll_interval_ws_up_s
        self.heartbeat_s = heartbeat_s
        self.seed_last_trades = seed_last_trades
        self.seed_gap_s = seed_gap_s
        self._polling = asyncio.Event()  # set while a REST refresh is in flight
        self.ws_urls = list(ws_urls)
        self._ws_connect = ws_connect or _default_ws_connect
        self._sleep = sleep
        self._state: dict[str, _TickerState] = {t: _TickerState() for t in self.tickers}
        self._stats = FeedStats(source="kalshi", ws_enabled=signer is not None,
                                tracked=len(self.tickers))
        self._ws_up = asyncio.Event()
        self._ws_down = asyncio.Event()
        self._ws_down.set()

    # ---- public ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        d = self._stats.as_dict()
        d["rest_requests"] = self.client.fetch.requests
        d["rest_throttled"] = self.client.fetch.throttled
        d["mode"] = "ws+rest" if self.signer else "rest_only(public)"
        return d

    async def run(self) -> None:
        if self.signer is None:
            log.warning("kalshi.feed.public_mode", tickers=len(self.tickers),
                        note="no Kalshi key file; websocket disabled, REST polling only")
        tasks = [self._poll_loop()]
        if self.signer is not None:
            tasks.append(self._ws_loop())
            tasks.append(self._heartbeat_loop())
        if self.seed_last_trades:
            tasks.append(self._seed_loop())
        await asyncio.gather(*tasks)

    async def poll_once(self) -> int:
        """One REST refresh of all tickers; emits one quote per returned market."""
        self._polling.set()
        try:
            markets = await self.client.get_markets(self.tickers)
        finally:
            self._polling.clear()
        now = utcnow()
        for m in markets:
            t = str(m.get("ticker", ""))
            st = self._state.get(t)
            if st is None:
                continue
            bid, ask, last = _kalshi_prices(m)
            self._observe(st, bid, ask, last, to_float(m.get("volume_fp")),
                          _kalshi_volume_24h(m), now)
            await self._emit(t, st, now)
        self._stats.rest_polls += 1
        self._stats.last_rest_poll = now
        return len(markets)

    def handle_ws_message(self, raw: str | bytes) -> list[str]:
        """Apply one ws message to state. Returns tickers whose quote changed."""
        try:
            msg = json.loads(raw)
        except (ValueError, TypeError):
            return []
        typ = msg.get("type")
        body = msg.get("msg") or {}
        if typ == "error":
            self._stats.errors += 1
            self._stats.last_error = str(body)[:200]
            log.warning("kalshi.ws.error", msg=str(body)[:200])
            return []
        t = str(body.get("market_ticker", ""))
        st = self._state.get(t)
        if st is None:
            return []
        now = utcnow()
        ts = parse_dt(body.get("ts_ms")) or parse_dt(body.get("ts")) or now
        if typ == "ticker":
            bid = _cents_or_dollars(body, "yes_bid")
            ask = _cents_or_dollars(body, "yes_ask")
            last = to_float(body.get("price_dollars"))
            if last is None and body.get("price") is not None:
                last = (to_float(body.get("price")) or 0.0) / 100.0
            bid = bid if bid and bid > 0 else None
            ask = ask if ask and 0 < ask < 1 else None
            last = last if last and last > 0 else None
            before = (st.bid, st.ask, st.last)
            self._observe(st, bid, ask, last, to_float(body.get("volume_fp")), None, ts)
            return [t] if before != (st.bid, st.ask, st.last) else []
        if typ == "trade":
            price = to_float(body.get("yes_price_dollars"))
            if price is None and body.get("yes_price") is not None:
                price = (to_float(body.get("yes_price")) or 0.0) / 100.0
            st.last = price if price and price > 0 else st.last
            st.last_trade_ts = ts
            return [t]
        return []

    # ---- internals ---------------------------------------------------------------

    def _observe(self, st: _TickerState, bid: float | None, ask: float | None,
                 last: float | None, volume_total: float | None,
                 volume_24h: float | None, ts: datetime) -> None:
        if (
            volume_total is not None
            and st.volume_total is not None
            and volume_total > st.volume_total
            and (st.last_trade_ts is None or st.last_trade_ts < ts)
        ):
            st.last_trade_ts = ts
        if volume_total is not None:
            st.volume_total = volume_total
        if volume_24h is not None:
            st.volume_24h = volume_24h
        st.bid, st.ask = bid, ask
        if last is not None:
            st.last = last

    async def _emit(self, ticker: str, st: _TickerState, ts: datetime) -> None:
        q = ExternalQuote(
            source=Source.KALSHI, external_id=ticker, bid=st.bid, ask=st.ask, last=st.last,
            volume_24h=st.volume_24h, last_trade_ts=st.last_trade_ts, ts=ts,
        )
        await self.bus.publish(ExternalQuoteEvent(quote=q, ts=ts))
        self._stats.quotes_emitted += 1
        self._stats.last_quote = ts
        self._stats.quoted.add(ticker)

    async def _poll_loop(self) -> None:
        while True:
            try:
                await self.poll_once()
            except Exception as exc:
                self._stats.errors += 1
                self._stats.last_error = f"rest: {type(exc).__name__}: {exc}"[:200]
                log.warning("kalshi.poll.failed", error=self._stats.last_error)
            interval = self.poll_interval_ws_up_s if self._ws_up.is_set() else self.poll_interval_s
            await self._wait_for_poll(interval)

    async def _wait_for_poll(self, interval: float) -> None:
        """Sleep ``interval``, but wake early if the websocket drops (go to fast polling)."""
        if not self._ws_up.is_set():
            await self._sleep(interval)
            return
        with contextlib.suppress(TimeoutError):
            self._ws_down.clear()
            await asyncio.wait_for(self._ws_down.wait(), timeout=interval)

    async def _heartbeat_loop(self) -> None:
        while True:
            await self._sleep(self.heartbeat_s)
            if self._ws_up.is_set():
                now = utcnow()
                for t, st in self._state.items():
                    if st.bid is not None or st.ask is not None or st.last is not None:
                        await self._emit(t, st, now)

    async def _seed_loop(self) -> None:
        """Low priority: one trades call per ticker, never while a poll is in flight."""
        for t in self.tickers:
            st = self._state[t]
            if st.last_trade_ts is not None:
                continue
            while self._polling.is_set():
                await self._sleep(0.1)
            await self._sleep(self.seed_gap_s)
            try:
                ts = await self.client.get_last_trade_ts(t)
            except Exception as exc:
                log.debug("kalshi.seed.failed", ticker=t, error=str(exc))
                continue
            if ts is not None and (st.last_trade_ts is None or ts > st.last_trade_ts):
                st.last_trade_ts = ts
        log.info("kalshi.seed.done", seeded=sum(1 for s in self._state.values() if s.last_trade_ts))

    def _set_ws(self, up: bool) -> None:
        self._stats.ws_connected = up
        if up:
            self._ws_up.set()
            self._ws_down.clear()
        else:
            self._ws_up.clear()
            self._ws_down.set()

    async def _ws_loop(self) -> None:
        assert self.signer is not None
        attempt = 0
        while True:
            url = self.ws_urls[attempt % len(self.ws_urls)]
            try:
                headers = self.signer.sign("GET", WS_SIGN_PATH)
                async with self._ws_connect(url, headers) as ws:
                    await ws.send(json.dumps({
                        "id": 1,
                        "cmd": "subscribe",
                        "params": {"channels": ["ticker", "trade"],
                                   "market_tickers": self.tickers},
                    }))
                    self._stats.ws_connects += 1
                    self._set_ws(True)
                    log.info("kalshi.ws.connected", url=url, tickers=len(self.tickers))
                    attempt = 0
                    while True:
                        raw = await ws.recv()
                        self._stats.ws_messages += 1
                        self._stats.last_ws_message = utcnow()
                        for t in self.handle_ws_message(raw):
                            await self._emit(t, self._state[t], utcnow())
            except asyncio.CancelledError:
                self._set_ws(False)
                raise
            except Exception as exc:
                self._stats.errors += 1
                self._stats.last_error = f"ws: {type(exc).__name__}: {exc}"[:200]
                log.warning("kalshi.ws.disconnected", url=url, error=self._stats.last_error)
            if self._stats.ws_connected:
                self._stats.ws_disconnects += 1
            self._set_ws(False)
            await self._sleep(backoff_delay(attempt))
            attempt += 1
