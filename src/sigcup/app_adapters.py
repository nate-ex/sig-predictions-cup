"""Thin adapters that let the app wire independently built components together.

Nothing here trades. Everything reads through a rate-limited, logged ``SigClient`` (or
``SigHttp`` for the realtime token) and never touches SIG write endpoints.

- ``make_limiter``           per-key limiter whose 60-second worst case stays under SIG's
                             hard limits (see the docstring: a plain full-capacity
                             ``KeyRateLimiter`` can do 2x its rate in one window).
- ``fetch_universe``         SIG markets + relationships -> ``Universe`` (strict title parse).
- ``BookSeeder``             paced REST orderbook reads into the realtime ``BookCache``.
- ``QuoteCache``             bulk top-of-book (``GET /exchanges/prices``) for marks/summaries.
- ``SigProbeReader``         ``bots.probes.ProbeReader`` over the probes-key ``SigClient``.
- ``BookMarkSource``         ``risk.loss.MarkSource``: book mid, else last bulk price.
- ``ExposureFeeder``         routes bus fills/order updates into the ``ExposureBook``.
- ``RestFillPoller``         REST fills -> ``FillEvent`` when realtime is off (mock runs).
- ``realtime_token_minter``  realtime token on the logger key's write budget.
- ``candidate_sink``         sniper candidate dict -> ``storage.record_sniper_candidate``.
- ``probe_result_saver``     ``ProbeResult`` -> ``storage.record_probe_result``.
- ``heartbeat_snapshot_fn``  builds the 30-minute ``HeartbeatSnapshot``.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any

import httpx
import structlog
from pydantic import SecretStr

from sigcup.bots.probe_report import ProbeResult, ProbeStatus
from sigcup.bots.probes import CollateralView, ProbeOrderView, RelationshipView
from sigcup.clients.realtime_protocol import TokenInfo
from sigcup.clients.sig_client import SigClient, SigHttp
from sigcup.clients.sig_errors import NotFound
from sigcup.clients.sig_parse import OrderInfo
from sigcup.clients.sig_realtime import mint_token_via_httpx
from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import Clock, SystemClock
from sigcup.core.models import (
    Fill,
    FillEvent,
    OrderBook,
    OrderUpdateEvent,
    Position,
    Quote,
)
from sigcup.core.ratelimit import KeyRateLimiter, Kind, Priority, TokenBucket
from sigcup.data.universe import Universe

log = structlog.get_logger(__name__)


# --------------------------------------------------------------------------------------
# Rate limiting
# --------------------------------------------------------------------------------------


def make_limiter(
    key_name: str,
    *,
    reads_per_min: float = 80.0,
    writes_per_min: float = 24.0,
    read_burst: float = 10.0,
    write_burst: float = 5.0,
    clock: Callable[[], float] = time.monotonic,
) -> KeyRateLimiter:
    """A ``KeyRateLimiter`` with SMALL bursts.

    ``TokenBucket(capacity=C, period=60)`` starts full and refills at C/min, so any
    60-second window can contain up to C (the initial burst) + C (refill) = 2C requests.
    With the defaults (80 reads, 24 writes) that is 160 reads / 48 writes in one window,
    above SIG's sliding 100 / 30 per minute. Here the sustained rate is unchanged but the
    burst is ``*_burst``, so the worst window is ``rate + burst`` (90 reads, 29 writes).
    """
    lim = KeyRateLimiter(key_name, reads_per_min, writes_per_min, clock)
    lim.buckets[Kind.READ] = TokenBucket(read_burst, read_burst * 60.0 / reads_per_min, clock)
    lim.buckets[Kind.WRITE] = TokenBucket(
        write_burst, write_burst * 60.0 / writes_per_min, clock
    )
    return lim


# --------------------------------------------------------------------------------------
# Universe
# --------------------------------------------------------------------------------------


async def fetch_raw_markets(client: SigClient) -> list[dict[str, Any]]:
    """Every tournament market as raw API JSON (``GET /markets``, cursor-paginated)."""
    out: list[dict[str, Any]] = []
    cursor: str | None = None
    seen: set[str] = set()
    while True:
        body = await client.http.get(
            "/markets",
            {"tournamentId": client.tournament_id, "limit": 100, "status": "any",
             "cursor": cursor},
        )
        out.extend(body.get("data") or [])
        pag = body.get("pagination") or {}
        nxt = pag.get("nextCursor")
        if not pag.get("hasMore") or not nxt or nxt in seen:
            return out
        seen.add(nxt)
        cursor = nxt


async def fetch_universe(client: SigClient, *, with_relationships: bool = True) -> Universe:
    raw = await fetch_raw_markets(client)
    rels: list[dict[str, Any]] = []
    if with_relationships:
        try:
            rels = await client.list_relationships()
        except Exception as exc:  # relationships are informational for day 1
            log.warning("app.relationships_failed", error=repr(exc))
    return Universe.from_raw(raw, rels)


# --------------------------------------------------------------------------------------
# Books and quotes
# --------------------------------------------------------------------------------------


class BookSeeder:
    """REST orderbook reads paced by an extra bucket on top of the key's limiter, so
    seeding never starves resyncs or other reads on the same key.

    Use ``seed_markets`` for the startup seed / realtime resyncs (one read per market)
    and ``fetch_exchanges`` as the sniper's ``BookSeeder`` callable.
    """

    def __init__(
        self,
        client: SigClient,
        apply: Callable[[Sequence[OrderBook], datetime], Sequence[OrderBook]],
        *,
        reads_per_min: float = 70.0,
        burst: float = 5.0,
        depth: int = 200,
        clock: Clock | None = None,
        on_books: Callable[[Sequence[OrderBook]], None] | None = None,
    ) -> None:
        self._client = client
        self._apply = apply
        self._bucket = TokenBucket(burst, burst * 60.0 / reads_per_min)
        self._depth = depth
        self._clock: Clock = clock or SystemClock()
        self._on_books = on_books
        self.reads = 0
        self.failures = 0
        self.seeded_markets: set[str] = set()

    @property
    def key_name(self) -> str:
        http = getattr(self._client, "http", None)
        return str(getattr(getattr(http, "key_name", None), "value", "?"))

    def wait_time(self) -> float:
        """Seconds until this seeder's own pacing bucket has a token (0 = ready)."""
        return self._bucket.wait_time()

    async def _pace(self) -> None:
        while not self._bucket.try_acquire():  # noqa: ASYNC110 - token bucket pacing
            await asyncio.sleep(max(self._bucket.wait_time(), 0.01))

    async def seed_market(self, market_id: str) -> int:
        await self._pace()
        return await self.seed_market_paced(market_id)

    async def seed_market_paced(self, market_id: str) -> int:
        """One orderbook read; the caller has ALREADY taken a pacing token (``_pace``).
        The key's own rate limiter still applies inside ``SigHttp``."""
        requested_at = self._clock.now()
        self.reads += 1
        books = await self._client.get_market_orderbook(market_id, depth=self._depth)
        applied = self._apply(books, requested_at)
        self.seeded_markets.add(market_id)
        if self._on_books is not None and applied:
            self._on_books(applied)
        return len(applied)

    async def seed_markets(self, market_ids: Iterable[str]) -> int:
        """Seed sequentially (paced). Failures are logged and skipped, never raised."""
        n = 0
        for mid in market_ids:
            try:
                n += await self.seed_market(mid)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.failures += 1
                log.warning("app.book_seed_failed", market_id=mid, error=repr(exc))
        return n

    async def fetch_exchanges(self, exchange_ids: Sequence[str]) -> list[OrderBook]:
        out: list[OrderBook] = []
        for eid in exchange_ids:
            await self._pace()
            self.reads += 1
            try:
                out.append(await self._client.get_exchange_orderbook(eid, depth=self._depth))
            except Exception as exc:
                self.failures += 1
                log.warning("app.exchange_book_failed", exchange_id=eid, error=repr(exc))
        return out


class BookSeederPool:
    """REST book seeding spread over several READ keys (Nate 2026-10-01: 237 markets on
    one key took 10+ minutes).

    Each member is a :class:`BookSeeder` on its own key with its own pacing bucket
    (``reads_per_min``, 70/min by default) on top of that key's ``SigHttp`` limiter, so
    every per-key limit is unchanged; the pool only adds parallelism. With 4 keys a full
    seed of ~240 markets takes ~1 minute instead of ~3.5+.

    ``seed_markets`` keeps the caller's PRIORITY ORDER: workers (``workers_per_key`` per
    member) first take a pacing token from their own member, THEN pop the next market
    from the shared queue, so the front of the list is always read first by whichever
    key is ready. ``seed_market`` (single-market resyncs) goes to the member whose
    bucket is ready soonest (round-robin on ties). Same duck-typed interface as
    ``BookSeeder`` (``seed_market``, ``seed_markets``, ``fetch_exchanges``, counters).
    """

    def __init__(self, seeders: Sequence[BookSeeder], *, workers_per_key: int = 2) -> None:
        if not seeders:
            raise ValueError("BookSeederPool needs at least one seeder")
        self.seeders = list(seeders)
        self.workers_per_key = max(1, workers_per_key)
        self._rr = 0
        self.last_seed_s: float | None = None
        self.last_seed_count = 0

    @property
    def keys(self) -> list[str]:
        return [s.key_name for s in self.seeders]

    @property
    def reads(self) -> int:
        return sum(s.reads for s in self.seeders)

    @property
    def failures(self) -> int:
        return sum(s.failures for s in self.seeders)

    @property
    def seeded_markets(self) -> set[str]:
        out: set[str] = set()
        for s in self.seeders:
            out |= s.seeded_markets
        return out

    def _pick(self) -> BookSeeder:
        n = len(self.seeders)
        order = [self.seeders[(self._rr + i) % n] for i in range(n)]
        best = min(order, key=lambda s: s.wait_time())  # min() keeps the first on ties
        self._rr = (self.seeders.index(best) + 1) % n
        return best

    async def seed_market(self, market_id: str) -> int:
        return await self._pick().seed_market(market_id)

    async def seed_markets(self, market_ids: Iterable[str]) -> int:
        """Seed every market once, in order of priority, across all keys. Failures are
        logged and skipped, never raised (like ``BookSeeder.seed_markets``)."""
        queue: collections.deque[str] = collections.deque(dict.fromkeys(market_ids))
        total = len(queue)
        started = time.monotonic()
        counts = [0]

        async def worker(s: BookSeeder) -> None:
            while queue:
                await s._pace()
                if not queue:
                    return
                mid = queue.popleft()
                try:
                    counts[0] += await s.seed_market_paced(mid)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    s.failures += 1
                    log.warning("app.book_seed_failed", market_id=mid, key=s.key_name,
                                error=repr(exc))

        await asyncio.gather(*[worker(s) for s in self.seeders
                               for _ in range(self.workers_per_key)])
        self.last_seed_s = time.monotonic() - started
        self.last_seed_count = total
        log.info("app.book_seed_pool_done", markets=total, books=counts[0],
                 seconds=round(self.last_seed_s, 1), keys=self.keys)
        return counts[0]

    async def fetch_exchanges(self, exchange_ids: Sequence[str]) -> list[OrderBook]:
        return await self._pick().fetch_exchanges(exchange_ids)

    def stats(self) -> dict[str, Any]:
        return {"keys": self.keys, "reads": self.reads, "failures": self.failures,
                "seeded_markets": len(self.seeded_markets),
                "last_full_seed_s": (round(self.last_seed_s, 1)
                                     if self.last_seed_s is not None else None),
                "last_full_seed_markets": self.last_seed_count}


class QuoteCache:
    """Latest bulk top-of-book per exchange (``SigClient.get_prices``)."""

    def __init__(self) -> None:
        self.quotes: dict[str, Quote] = {}
        self.refreshed_at: datetime | None = None

    async def refresh(self, client: SigClient, exchange_ids: Sequence[str]) -> int:
        res = await client.get_prices(exchange_ids)
        for q in res.quotes:
            self.quotes[q.exchange_id] = q
        self.refreshed_at = SystemClock().now()
        return len(res.quotes)

    async def refresh_loop(self, client: SigClient, exchange_ids: Callable[[], Sequence[str]],
                           every_s: float = 60.0) -> None:
        """Keep the loss-stop fallback marks fresh (ceil(N/100) reads per refresh)."""
        while True:
            await asyncio.sleep(every_s)
            try:
                await self.refresh(client, exchange_ids())
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("app.quote_refresh_failed", error=repr(exc))

    def get(self, exchange_id: str) -> Quote | None:
        return self.quotes.get(exchange_id)


def book_mid(book: OrderBook | None) -> float | None:
    if book is None or not book.bids or not book.asks:
        return None
    return (book.bids[0].price + book.asks[0].price) / 2.0


def quote_mid(q: Quote | None) -> float | None:
    if q is None:
        return None
    if q.best_bid is not None and q.best_ask is not None:
        return (q.best_bid + q.best_ask) / 2.0
    return q.latest_price


class BookMarkSource:
    """SIG valuation proxy for loss stops: live book mid, else the last bulk quote."""

    def __init__(self, books: Any, quotes: QuoteCache) -> None:
        self._books = books
        self._quotes = quotes

    def mark(self, exchange_id: str) -> float | None:
        m = book_mid(self._books.get(exchange_id))
        return m if m is not None else quote_mid(self._quotes.get(exchange_id))


# --------------------------------------------------------------------------------------
# Realtime token
# --------------------------------------------------------------------------------------


def _retry_after_s(resp: httpx.Response) -> float | None:
    try:
        return max(0.0, float(resp.headers.get("Retry-After", "")))
    except ValueError:
        return None


def realtime_token_minter(
    http: SigHttp, api_key: SecretStr, clock: Clock | None = None
) -> Callable[[], Awaitable[TokenInfo]]:
    """``POST /realtime/token`` (via ``sig_realtime.mint_token_via_httpx``), first taking
    a WRITE token from ``http``'s limiter AND the account budget (SIG counts the mint as
    one write; lowest write priority, behind cancels and orders). Not an order endpoint."""
    clk: Clock = clock or SystemClock()

    async def mint() -> TokenInfo:
        await http.acquire(Kind.WRITE, timeout_s=30.0, priority=Priority.NORMAL)
        try:
            token = await mint_token_via_httpx(http.base_url, api_key.get_secret_value(),
                                               clock=clk)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429:
                http.note_429(Kind.WRITE, _retry_after_s(exc.response))
            raise
        log.info("realtime.token_minted_via_key", key=http.key_name.value,
                 expires_at=token.expires_at.isoformat())
        return token

    return mint


# --------------------------------------------------------------------------------------
# Probes
# --------------------------------------------------------------------------------------


def _order_view(o: OrderInfo) -> ProbeOrderView:
    return ProbeOrderView(
        order_id=o.order_id,
        exchange_id=o.exchange_id,
        side=o.side,
        action=o.action,
        quantity=o.quantity,
        price_limit=o.price_limit,
        open=o.open,
        created_at=o.created_at,
        expiration=o.expiration_date,
    )


def relationship_view(raw: Mapping[str, Any]) -> RelationshipView:
    nodes = raw.get("nodes") or []
    return RelationshipView(
        relationship_id=str(raw["id"]),
        type=str(raw.get("type") or ""),
        status=str(raw.get("status") or ""),
        exchange_ids=[str(n["exchangeId"]) for n in nodes if n.get("exchangeId") is not None],
        is_exhaustive=bool(raw.get("isExhaustive", False)),
        label=raw.get("label"),
    )


class SigProbeReader:
    """``ProbeReader`` over the probes-key ``SigClient`` (its limiter paces reads)."""

    def __init__(self, client: SigClient, market_of: Callable[[str], str | None]) -> None:
        self._c = client
        self._market_of = market_of
        self._order_exchange: dict[str, str] = {}

    async def get_tournament_balance(self) -> float:
        t = await self._c.get_tournament()
        if t.my_balance is None:
            raise RuntimeError("tournament response has no myBalance")
        return float(t.my_balance)

    async def list_open_orders(self) -> Sequence[ProbeOrderView]:
        orders = await self._c.list_orders("open")
        for o in orders:
            self._order_exchange[o.order_id] = o.exchange_id
        return [_order_view(o) for o in orders]

    async def get_order(self, order_id: str) -> ProbeOrderView | None:
        try:
            o = await self._c.get_order(order_id)
        except NotFound:
            return None
        self._order_exchange[o.order_id] = o.exchange_id
        return _order_view(o)

    async def get_order_fills(self, order_id: str) -> Sequence[Fill]:
        eid = self._order_exchange.get(order_id)
        if eid is None:
            view = await self.get_order(order_id)
            if view is None:
                return []
            eid = view.exchange_id
        mid = self._market_of(eid)
        if mid is None:
            raise RuntimeError(f"unknown market for exchange {eid}")
        page = await self._c.get_order_fills(order_id, market_id=mid)
        return list(page.fills)

    async def get_positions(self) -> Sequence[Position]:
        return await self._c.get_positions()

    async def get_collateral(self) -> Sequence[CollateralView]:
        return [
            CollateralView(
                component_id=c.component_id,
                outstanding_advance=c.outstanding_advance,
                covered_exchange_ids=list(c.covered_exchange_ids),
                relationship_ids=list(c.relationship_ids),
                guaranteed_payout_floor=c.guaranteed_payout_floor,
                diagnostic=c.diagnostic,
            )
            for c in await self._c.get_collateral()
        ]

    async def list_relationships(self, market_id: str) -> Sequence[RelationshipView]:
        return [relationship_view(r) for r in await self._c.list_relationships(market_id=market_id)]

    async def get_orderbook(self, exchange_id: str) -> OrderBook | None:
        try:
            return await self._c.get_exchange_orderbook(exchange_id)
        except NotFound:
            return None


# --------------------------------------------------------------------------------------
# Exposure routing
# --------------------------------------------------------------------------------------


class ExposureFeeder:
    """Bus -> ExposureBook. ``after_fill`` (e.g. ``LossGuard.tick``) runs after each
    applied fill, debounced to at most one call in flight."""

    def __init__(
        self,
        bus: EventBus,
        book: Any,
        *,
        after_fill: Callable[[], Awaitable[object]] | None = None,
    ) -> None:
        self._book = book
        self._after = after_fill
        self._sub: Subscription = bus.subscribe(FillEvent, OrderUpdateEvent, name="exposure")
        self.fills_applied = 0
        self.updates = 0
        self._tick_task: asyncio.Task[None] | None = None

    def handle(self, event: object) -> None:
        if isinstance(event, FillEvent):
            if self._book.apply_fill(event.fill):
                self.fills_applied += 1
                self._schedule_tick()
        elif isinstance(event, OrderUpdateEvent):
            self.updates += 1
            self._book.on_order_update(
                event.order_id, open_=event.open, quantity_traded=event.quantity_traded
            )

    def _schedule_tick(self) -> None:
        if self._after is None or (self._tick_task and not self._tick_task.done()):
            return
        self._tick_task = asyncio.get_running_loop().create_task(self._tick())

    async def _tick(self) -> None:
        assert self._after is not None
        try:
            await self._after()
        except Exception:
            log.exception("exposure.after_fill_failed")

    async def drain(self) -> None:
        """Apply everything queued right now (tests / shutdown)."""
        while (ev := self._sub.get_nowait()) is not None:
            self.handle(ev)

    async def run(self) -> None:
        """Consume forever. The subscription is closed ONLY on cancellation (shutdown):
        if ``handle`` raises, the supervisor restarts ``run`` on the SAME subscription,
        so fills published meanwhile are still applied (closing it here used to leave
        the restarted feeder reading a queue nobody published to: exposure silently
        stopped updating)."""
        try:
            async for ev in self._sub:
                self.handle(ev)
        except asyncio.CancelledError:
            self.close()
            raise

    def close(self) -> None:
        self._sub.close()
        if self._tick_task is not None:
            self._tick_task.cancel()


class RestFillPoller:
    """When realtime is off (mock), poll ``GET /tournaments/{slug}/portfolio/fills`` and
    publish new fills as ``FillEvent(origin=rest)``. The ExposureBook dedupes."""

    def __init__(self, client: SigClient, bus: EventBus, *, interval_s: float = 2.0) -> None:
        self._c = client
        self._bus = bus
        self.interval_s = interval_s
        self._seen: set[str] = set()
        self.published = 0

    async def poll_once(self) -> int:
        n = 0
        for f in await self._c.get_fills():
            if f.dedupe_key in self._seen:
                continue
            self._seen.add(f.dedupe_key)
            await self._bus.publish(FillEvent(fill=f))
            n += 1
        self.published += n
        return n

    async def run(self) -> None:
        while True:
            try:
                await self.poll_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("app.fill_poll_failed", error=repr(exc))
            await asyncio.sleep(self.interval_s)


# --------------------------------------------------------------------------------------
# Storage sinks
# --------------------------------------------------------------------------------------


def candidate_sink(storage: Any, run_id: str) -> Callable[[dict[str, Any]], Awaitable[None]]:
    async def sink(row: dict[str, Any]) -> None:
        await storage.record_sniper_candidate(
            run_id=run_id,
            exchange_id=str(row.get("exchange_id")),
            market_id=row.get("market_id"),
            side=str(row.get("side") or ""),
            price=row.get("price"),
            fair_value=row.get("fair"),
            edge=row.get("edge"),
            size=row.get("qty"),
            confidence=row.get("confidence"),
            selected=row.get("decision") == "selected",
            reason=str(row.get("decision") or ""),
            detail=row,
        )

    return sink


def probe_result_saver(storage: Any) -> Callable[[ProbeResult], Awaitable[None]]:
    async def save(result: ProbeResult) -> None:
        await storage.record_probe_result(
            result.id,
            ok=result.status is ProbeStatus.OK,
            summary=result.answer or result.status.value,
            detail=result.model_dump(mode="json"),
            ts=result.finished_at,
        )

    return save


# --------------------------------------------------------------------------------------
# Heartbeat
# --------------------------------------------------------------------------------------


def heartbeat_snapshot_fn(
    *,
    mode: Callable[[], str],
    state: Any | None,
    book: Any | None,
    ops_client: SigClient | None,
    my_rank: Callable[[], int | None],
    sniper_status: Callable[[], str | None],
    health: Callable[[], Mapping[str, Any]] | None,
) -> Callable[[], Awaitable[Any]]:
    """Builds the async snapshot callable ``ops.alerts.Heartbeat`` expects. Costs at most
    two reads (balance + P&L) on the ops key every 30 minutes."""
    from sigcup.ops.alerts import HeartbeatSnapshot

    async def snap() -> HeartbeatSnapshot:
        notes: list[str] = []
        balance = pnl_total = value = None
        if ops_client is not None:
            with contextlib.suppress(Exception):
                t = await ops_client.get_tournament()
                balance = t.my_balance
            try:
                pnl = await ops_client.get_pnl("all")
                pnl_total, value = pnl.period_pnl, pnl.total_account_value
            except Exception as exc:
                notes.append(f"P&L read failed: {type(exc).__name__}")
        open_orders = positions = None
        if book is not None:
            open_orders = len(book.open_entries())
            positions = sum(1 for p in book.positions.values() if p.side is not None)
        kill = paused = None
        if state is not None:
            state.refresh()
            kill, paused = bool(state.killed), bool(state.paused)
        return HeartbeatSnapshot(
            mode=mode(),
            kill_active=kill,
            paused=paused,
            balance=balance,
            portfolio_value=value,
            pnl_total=pnl_total,
            open_orders=open_orders,
            positions=positions,
            my_rank=my_rank(),
            sniper_status=sniper_status(),
            health=dict(health()) if health is not None else None,
            notes=notes,
        )

    return snap


__all__ = [
    "BookMarkSource",
    "BookSeeder",
    "ExposureFeeder",
    "QuoteCache",
    "RestFillPoller",
    "SigProbeReader",
    "book_mid",
    "candidate_sink",
    "fetch_raw_markets",
    "fetch_universe",
    "heartbeat_snapshot_fn",
    "make_limiter",
    "probe_result_saver",
    "quote_mid",
    "realtime_token_minter",
    "relationship_view",
]
