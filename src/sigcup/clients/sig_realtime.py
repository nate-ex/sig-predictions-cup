"""SIG Realtime service: versioned book cache + Supabase Realtime (Phoenix) client.

Library choice: we speak the Phoenix channel protocol directly over ``websockets``
instead of using supabase ``realtime-py``. realtime-py 2.x hides reconnects (no hook to
trigger the mandatory resync), gives up after ``max_retries`` inside a background task,
only catches ``ConnectionClosedError`` in its reader, never times out a dead heartbeat,
and validates every server frame against its own pydantic schema (unknown frames are
dropped). For a feed whose contract is "resync after every reconnect/error", we need
those events explicitly, plus per-socket sharding and join-reply visibility.

Wiring::

    rt = SigRealtime(bus=bus, mint_token=mint, resync=resync_cb,
                     tournament_id=tid, market_ids=ids)
    await rt.start()          # background tasks
    rt.books.get(exchange_id) # BookProvider
    rt.stats()                # health
    await rt.stop()

``mint_token`` -> ``TokenInfo`` (``mint_token_via_httpx`` is a minimal implementation;
prefer the rate-limited/logged ``sig_client`` once it exposes one). ``resync(market_id)``
refetches REST BOOK state for one market (``None`` = every market's books); calls are
coalesced and serialized here. It should seed with
``books.seed_from_rest(books, requested_at=<time the REST request was issued>)``.
Every resync request is also published on the bus as ``ResyncRequired``; account
reconciliation (orders/positions/fills) is driven by those bus events
(``ops.reconcile``). Account-only reasons (``account_*``) are published on the bus but
never trigger book reads: a fill gap must not cost ~237 orderbook reads.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import time
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Protocol

import httpx
import structlog
import websockets

from sigcup.clients.realtime_protocol import (
    LEADERBOARD_TOPIC,
    PHOENIX_TOPIC,
    OrderSideLookup,
    ResyncReason,
    TokenInfo,
    TopicState,
    decode_frame,
    encode_frame,
    fill_side,
    is_account_reason,
    join_payload,
    market_id_from_topic,
    market_topic,
    next_refresh_at,
    parse_fill,
    parse_market_settled,
    parse_refund,
    parse_settlement,
    parse_token_response,
    parse_violation,
    process_account_batch,
    process_market_batch,
    violations_topic,
    websocket_url,
)
from sigcup.core.bus import EventBus
from sigcup.core.clock import Clock, SystemClock
from sigcup.core.models import (
    BookUpdate,
    FillEvent,
    LeaderboardTick,
    OrderBook,
    OrderRecordEvent,
    ResyncRequired,
    TradeEvent,
)

log = structlog.get_logger(__name__)

MintToken = Callable[[], Awaitable[TokenInfo]]
ResyncCallback = Callable[[str | None], Awaitable[None]]


# --------------------------------------------------------------------------------------
# Book cache (implements core.interfaces.BookProvider)
# --------------------------------------------------------------------------------------


class BookCache:
    """Latest book per exchange, applied strictly by ``asOf`` version."""

    def __init__(self, refresh_retry_s: float = 30.0,
                 expiry_min_interval_s: float = 30.0) -> None:
        self._expiry_min_interval = timedelta(seconds=expiry_min_interval_s)
        self._books: dict[str, OrderBook] = {}
        self._refresh_requested: dict[str, datetime] = {}
        self._refresh_retry = timedelta(seconds=refresh_retry_s)
        self.applied = 0
        self.rejected_stale = 0

    def get(self, exchange_id: str) -> OrderBook | None:
        return self._books.get(exchange_id)

    def __len__(self) -> int:
        return len(self._books)

    def exchange_ids(self) -> list[str]:
        return list(self._books)

    def _store(self, book: OrderBook) -> None:
        # The expiry-refresh marker is NOT cleared here: due_expiry_refreshes compares it
        # with the stored book's next_expiry_at, so a book whose expiry is still in the
        # past (clock skew, server lag) is retried every refresh_retry_s, not every tick.
        self._books[book.exchange_id] = book
        self.applied += 1

    def apply(self, book: OrderBook) -> bool:
        """Apply a pushed book iff it supersedes the held one. Returns True if applied."""
        if book.supersedes(self._books.get(book.exchange_id)):
            self._store(book)
            return True
        self.rejected_stale += 1
        return False

    def seed_from_rest(
        self, books: Iterable[OrderBook], *, requested_at: datetime | None = None
    ) -> list[OrderBook]:
        """Apply authoritative REST books. Versioned books use the normal rule. A REST
        book also replaces a held book received at or before ``requested_at`` (when the
        REST request was issued) if it has a null ``asOf`` (read from the DB) or the SAME
        engine version: order expiry emits no engine event, so a post-expiry REST read
        carries the held book's ``asOf`` with the expired orders filtered out. Without
        this, expiry refreshes would never apply. A newer push is never regressed."""
        applied: list[OrderBook] = []
        for book in books:
            held = self._books.get(book.exchange_id)
            later_read = (
                requested_at is not None
                and held is not None
                and held.received_at <= requested_at
            )
            same_version = (
                book.as_of is not None
                and held is not None
                and held.as_of is not None
                and book.as_of.sequence == held.as_of.sequence
                and book.as_of.at >= held.as_of.at
            )
            take = book.supersedes(held) or (
                later_read and (book.as_of is None or same_version)
            )
            if take:
                self._store(book)
                applied.append(book)
            else:
                self.rejected_stale += 1
        return applied

    def due_expiry_refreshes(self, now: datetime) -> list[tuple[str, str]]:
        """``(exchange_id, market_id)`` whose ``next_expiry_at`` has passed and that have
        not been requested in the last ``refresh_retry_s``. Marks them requested."""
        due: list[tuple[str, str]] = []
        for eid, book in self._books.items():
            if book.next_expiry_at is None or book.next_expiry_at > now:
                continue
            asked = self._refresh_requested.get(eid)
            # Already asked after this expiry passed: wait refresh_retry_s before asking
            # again. A book with a LATER expiry is due as soon as that expiry passes.
            if (asked is not None and book.next_expiry_at <= asked
                    and now - asked < self._refresh_retry):
                continue
            # Throttle: at most one expiry refresh per exchange per expiry_min_interval.
            # 2026-10-02 ~00:20 ET: short-TTL orders (ours and others') made every book
            # expire every few seconds -> ~4 REST resyncs/s, CPU saturation, unhealthy app.
            # A book may show already-expired size for up to this long (orders hitting it
            # just don't fill).
            if asked is not None and now - asked < self._expiry_min_interval:
                continue
            self._refresh_requested[eid] = now
            due.append((eid, book.market_id))
        return due


# --------------------------------------------------------------------------------------
# Resync scheduler: coalesce + serialize REST resyncs
# --------------------------------------------------------------------------------------


class ResyncScheduler:
    """Queue of pending resyncs. A pending full resync absorbs per-market ones. Failed
    resyncs are re-queued after ``retry_s``."""

    def __init__(self, callback: ResyncCallback, retry_s: float = 5.0) -> None:
        self._callback = callback
        self._retry_s = retry_s
        self._full = False
        self._markets: dict[str, None] = {}  # ordered set
        self._wake = asyncio.Event()
        self.completed = 0
        self.failed = 0
        self.in_flight: str | None = None

    def request(self, market_id: str | None) -> None:
        if market_id is None:
            self._full = True
            self._markets.clear()
        elif not self._full:
            self._markets[market_id] = None
        self._wake.set()

    @property
    def pending(self) -> int:
        return (1 if self._full else 0) + len(self._markets)

    def _pop(self) -> tuple[bool, str | None]:
        if self._full:
            self._full = False
            return True, None
        if self._markets:
            mid = next(iter(self._markets))
            del self._markets[mid]
            return True, mid
        return False, None

    async def run_once(self) -> bool:
        """Execute one pending resync. Returns False if nothing was pending."""
        has, mid = self._pop()
        if not has:
            return False
        self.in_flight = mid or "*"
        try:
            await self._callback(mid)
            self.completed += 1
        except Exception:
            self.failed += 1
            log.exception("realtime.resync_failed", market_id=mid)
            loop = asyncio.get_running_loop()
            loop.call_later(self._retry_s, self.request, mid)
        finally:
            self.in_flight = None
        return True

    async def run(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            while await self.run_once():
                pass


# --------------------------------------------------------------------------------------
# Phoenix shard: one websocket carrying a subset of topics
# --------------------------------------------------------------------------------------


class WsLike(Protocol):
    async def send(self, message: str) -> None: ...

    async def recv(self) -> str | bytes: ...

    async def close(self) -> None: ...


Connector = Callable[[str], Awaitable[WsLike]]


async def default_connector(url: str) -> WsLike:
    ws = await websockets.connect(url, max_size=16 * 2**20, open_timeout=15,
                                  ping_interval=None, close_timeout=5)
    return ws


@dataclass
class RealtimeConfig:
    topics_per_socket: int = 60  # hard cap 100/socket (MAX_CHANNELS_PER_SOCKET)
    join_rate_per_s: float = 20.0  # per socket
    heartbeat_s: float = 25.0
    liveness_timeout_s: float = 70.0  # no frame at all for this long -> reconnect
    join_timeout_s: float = 10.0
    join_retry_max_s: float = 60.0
    reconnect_max_backoff_s: float = 30.0
    initial_round_timeout_s: float = 30.0
    token_refresh_after: timedelta = timedelta(hours=2, minutes=30)
    token_refresh_min_margin: timedelta = timedelta(minutes=15)
    token_retry_s: float = 30.0
    expiry_check_s: float = 1.0
    resync_retry_s: float = 5.0
    # Parked fills (orderId not attributable yet, e.g. our ack is still in flight): after
    # this long without the order id becoming known, request an account resync (REST
    # reconciliation). They stay parked (and still flush on the ack) up to the max age.
    fill_park_resync_s: float = 60.0
    fill_park_max_s: float = 600.0
    # Feed health (2026-10-02: sockets connected and every join OK, yet SIG delivered no
    # broadcast for hours). No broadcast on ANY topic for this long -> "silent": /status
    # stops reporting the feed healthy and the REST fallbacks take over.
    silent_after_s: float = 300.0
    # A market batch whose newest trade is older than this on arrival -> "lagging".
    lag_warn_s: float = 120.0
    recent_window_s: float = 300.0  # window of the per-event-type "recent" counters
    # After re-joining a topic whose earlier join may still be alive on the server (join
    # timeout), a phx_close/phx_error WITHOUT a join ref within this long is the server
    # closing that earlier instance, not the live channel.
    stale_close_window_s: float = 30.0


@dataclass
class _ParkedFill:
    received_at: datetime
    raw: dict[str, Any]
    resync_requested: bool = False


class JoinStatus:
    PENDING = "pending"
    OK = "ok"
    ERROR = "error"


class PhoenixShard:
    """Owns one socket: connect, join its topics (rate-limited), heartbeat, reconnect
    forever with backoff, and report everything to the owning service via callbacks."""

    def __init__(
        self,
        index: int,
        topics: Sequence[str],
        *,
        url: Callable[[], str],
        token: Callable[[], str],
        connector: Connector,
        on_broadcast: Callable[[str, str, dict[str, Any]], None],
        on_topic_event: Callable[[str, str, dict[str, Any]], None],
        on_round_complete: Callable[[PhoenixShard, bool], None],
        on_disconnect: Callable[[PhoenixShard, str], None],
        config: RealtimeConfig,
    ) -> None:
        self.index = index
        self.topics = list(topics)
        self._url = url
        self._token = token
        self._connector = connector
        self._on_broadcast = on_broadcast
        self._on_topic_event = on_topic_event
        self._on_round_complete = on_round_complete
        self._on_disconnect = on_disconnect
        self._cfg = config
        self._ws: WsLike | None = None
        self._refs = itertools.count(1)
        self._join_refs: dict[str, str] = {}  # ref -> topic
        self._topic_join_ref: dict[str, str] = {}
        self.join_status: dict[str, str] = dict.fromkeys(self.topics, JoinStatus.PENDING)
        self.join_errors: dict[str, Any] = {}
        self._join_attempts: Counter[str] = Counter()
        # topic -> monotonic deadline until which a ref-less close is attributed to a
        # superseded join (see ``_is_stale_close``).
        self._superseded_until: dict[str, float] = {}
        self.stale_closes = 0
        # Topics added after the session's join round (``add_topic``): their first OK
        # join is reported like a rejoin, so the owner reads the book AFTER subscribing.
        self._late_topics: set[str] = set()
        self._round_open = False
        self._round_ok = 0
        self.connected = False
        self.connects = 0
        self.last_frame_mono = 0.0
        self.last_error: str | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    # -- public -------------------------------------------------------------------------

    async def run(self) -> None:
        backoff = 0.5
        while True:
            try:
                ws = await self._connector(self._url())
            except Exception as exc:
                self.last_error = f"connect: {type(exc).__name__}: {exc}"
                log.warning("realtime.connect_failed", shard=self.index, error=self.last_error)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, self._cfg.reconnect_max_backoff_s)
                continue
            backoff = 0.5
            reason = await self._session(ws)
            self.connected = False
            self._cancel_tasks()
            with contextlib.suppress(Exception):
                await ws.close()
            self._ws = None
            self.last_error = reason
            log.warning("realtime.disconnected", shard=self.index, reason=reason)
            self._on_disconnect(self, reason)
            await asyncio.sleep(backoff)

    def add_topic(self, topic: str) -> bool:
        """Subscribe one more topic on this socket (new market listed while running).
        Connected and past the join round: joined now and reported via
        ``on_topic_event(topic, "rejoined")`` once SIG confirms. Otherwise the topic is
        joined by the next/ongoing round (whose resync covers it). False if present."""
        if topic in self.topics:
            return False
        self.topics.append(topic)
        self.join_status[topic] = JoinStatus.PENDING
        if self.connected and self._ws is not None:
            if not self._round_open:
                self._late_topics.add(topic)
            self._spawn(self._join(topic))
        return True

    async def push_token(self, token: str) -> None:
        """Refresh auth on every joined channel (Supabase ``access_token`` event)."""
        for topic, status in self.join_status.items():
            if status == JoinStatus.OK:
                await self._send(topic, "access_token", {"access_token": token})

    async def close(self) -> None:
        self._cancel_tasks()
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()

    def stats(self) -> dict[str, Any]:
        counts = Counter(self.join_status.values())
        return {
            "connected": self.connected,
            "connects": self.connects,
            "topics": len(self.topics),
            "joined": counts.get(JoinStatus.OK, 0),
            "join_pending": counts.get(JoinStatus.PENDING, 0),
            "join_error": counts.get(JoinStatus.ERROR, 0),
            "join_errors_sample": dict(itertools.islice(self.join_errors.items(), 3)),
            "join_attempts": sum(self._join_attempts.values()),
            "stale_closes_ignored": self.stale_closes,
            "last_error": self.last_error,
        }

    # -- internals ----------------------------------------------------------------------

    def _spawn(self, coro: Awaitable[None]) -> None:
        task: asyncio.Task[None] = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            # e.g. a join send on a socket that just died; the reader reconnects.
            log.warning("realtime.shard_task_failed", shard=self.index,
                        error=f"{type(exc).__name__}: {exc}")

    def _cancel_tasks(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        self._tasks.clear()

    async def _send(self, topic: str, event: str, payload: Mapping[str, Any],
                    join_ref: str | None = None) -> str:
        ref = str(next(self._refs))
        if self._ws is None:
            raise ConnectionError("not connected")
        await self._ws.send(encode_frame(topic, event, payload, ref, join_ref))
        return ref

    async def _session(self, ws: WsLike) -> str:
        self._ws = ws
        self.connected = True
        self.connects += 1
        self.last_frame_mono = time.monotonic()
        self.join_status = dict.fromkeys(self.topics, JoinStatus.PENDING)
        self._join_refs.clear()
        self._topic_join_ref.clear()
        self._superseded_until.clear()
        self._round_open = True
        self._round_ok = 0
        self._spawn(self._heartbeat())
        self._spawn(self._join_all())
        try:
            while True:
                raw = await ws.recv()
                self.last_frame_mono = time.monotonic()
                try:
                    self._handle(raw)
                except Exception:  # a handler bug must never drop the socket
                    log.exception("realtime.frame_handler_failed", shard=self.index)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"

    async def _join_all(self) -> None:
        gap = 1.0 / self._cfg.join_rate_per_s if self._cfg.join_rate_per_s > 0 else 0.0
        for topic in list(self.topics):  # snapshot: add_topic joins late topics itself
            await self._join(topic)
            if gap:
                await asyncio.sleep(gap)
        await asyncio.sleep(self._cfg.initial_round_timeout_s)
        self._maybe_close_round(force=True)

    async def _join(self, topic: str) -> None:
        # A join sent while the previous one was never refused/closed (it timed out, or
        # is still joined) makes the server close that earlier channel instance with a
        # ``phx_close``. That close is NOT about the new join (see ``_is_stale_close``).
        if topic in self._topic_join_ref and self.join_status.get(topic) != JoinStatus.ERROR:
            self._superseded_until[topic] = (time.monotonic()
                                             + self._cfg.stale_close_window_s)
        self.join_status[topic] = JoinStatus.PENDING
        self._join_attempts[topic] += 1
        ref = str(next(self._refs))
        self._join_refs[ref] = topic
        self._topic_join_ref[topic] = ref
        if self._ws is None:
            return
        await self._ws.send(encode_frame(topic, "phx_join", join_payload(self._token()),
                                         ref, join_ref=ref))
        self._spawn(self._join_timeout(topic, ref))

    async def _join_timeout(self, topic: str, ref: str) -> None:
        await asyncio.sleep(self._cfg.join_timeout_s)
        if self._topic_join_ref.get(topic) == ref and self.join_status[topic] == JoinStatus.PENDING:
            self.join_errors[topic] = "join timeout"
            await self._retry_join(topic)

    async def _retry_join(self, topic: str) -> None:
        n = self._join_attempts[topic]
        await asyncio.sleep(min(2.0 ** min(n, 6), self._cfg.join_retry_max_s))
        if self.connected:
            await self._join(topic)

    def _maybe_close_round(self, force: bool = False) -> None:
        if not self._round_open:
            return
        if force or all(s != JoinStatus.PENDING for s in self.join_status.values()):
            self._round_open = False
            first = self.connects == 1
            self._on_round_complete(self, first)

    async def _heartbeat(self) -> None:
        while True:
            await asyncio.sleep(self._cfg.heartbeat_s)
            if time.monotonic() - self.last_frame_mono > self._cfg.liveness_timeout_s:
                log.warning("realtime.liveness_timeout", shard=self.index)
                if self._ws is not None:
                    with contextlib.suppress(Exception):
                        await self._ws.close()  # makes recv() raise -> reconnect
                return
            with contextlib.suppress(Exception):
                await self._send(PHOENIX_TOPIC, "heartbeat", {})

    def _is_stale_close(self, msg: Any) -> bool:
        """True when a ``phx_close``/``phx_error`` is about a channel instance we already
        replaced. Phoenix closes the old instance when a second join for the same topic
        arrives on the socket and reports it with the OLD join ref (as ``join_ref`` and
        ``ref``). Treating that as an error of the live channel made every such topic
        rejoin (and REST-read its book) every 60 s forever: 462-1,509 ``channel_rejoin``
        resyncs an hour on 2026-10-02. phoenix.js drops these the same way."""
        closed = msg.join_ref if msg.join_ref is not None else msg.ref
        current = self._topic_join_ref.get(msg.topic)
        if closed is not None:
            return current is not None and closed != current
        deadline = self._superseded_until.pop(msg.topic, None)
        return deadline is not None and time.monotonic() < deadline

    def _handle(self, raw: str | bytes) -> None:
        msg = decode_frame(raw)
        if msg is None or msg.topic == PHOENIX_TOPIC:
            return
        if msg.event == "phx_reply" and msg.ref in self._join_refs:
            topic = self._join_refs.pop(msg.ref)
            if self._topic_join_ref.get(topic) != msg.ref:
                return  # stale reply to a superseded join
            ok = msg.payload.get("status") == "ok"
            late = topic in self._late_topics
            was_rejoin = (self._join_attempts[topic] > 1 or late) and not self._round_open
            self.join_status[topic] = JoinStatus.OK if ok else JoinStatus.ERROR
            if ok:
                self.join_errors.pop(topic, None)
                self._late_topics.discard(topic)
                if was_rejoin:
                    self._on_topic_event(topic, "rejoined", {})
            else:
                self.join_errors[topic] = msg.payload.get("response")
                log.warning("realtime.join_error", shard=self.index, topic=topic,
                            response=msg.payload.get("response"))
                self._spawn(self._retry_join(topic))
            self._maybe_close_round()
            return
        if msg.event == "broadcast":
            event = str(msg.payload.get("event", ""))
            inner = msg.payload.get("payload")
            self._on_broadcast(msg.topic, event, inner if isinstance(inner, dict) else {})
            return
        if msg.event in ("phx_error", "phx_close") or (
            msg.event == "system" and msg.payload.get("status") == "error"
        ):
            if msg.topic not in self.join_status:
                return
            if self._is_stale_close(msg):
                self.stale_closes += 1
                log.info("realtime.stale_close_ignored", shard=self.index, topic=msg.topic,
                         phx_event=msg.event, ref=msg.ref, join_ref=msg.join_ref)
                return
            log.warning("realtime.channel_error", shard=self.index, topic=msg.topic,
                        phx_event=msg.event, payload=msg.payload, ref=msg.ref,
                        join_ref=msg.join_ref)
            self.join_status[msg.topic] = JoinStatus.ERROR
            self.join_errors[msg.topic] = {"event": msg.event, "payload": msg.payload}
            self._on_topic_event(msg.topic, "error", msg.payload)
            self._spawn(self._retry_join(msg.topic))


# Verified live 2026-10-01: SIG's Supabase project rejects the 101st channel on one
# socket with "ChannelRateLimitReached: Too many channels". Shard below that.
MAX_CHANNELS_PER_SOCKET = 100


def shard_topics(topics: Sequence[str], per_socket: int) -> list[list[str]]:
    per = max(1, min(per_socket, MAX_CHANNELS_PER_SOCKET))
    return [list(topics[i : i + per]) for i in range(0, len(topics), per)] or [[]]


# --------------------------------------------------------------------------------------
# Service
# --------------------------------------------------------------------------------------


class SigRealtime:
    def __init__(
        self,
        *,
        bus: EventBus,
        mint_token: MintToken,
        resync: ResyncCallback,
        tournament_id: str,
        market_ids: Sequence[str],
        clock: Clock | None = None,
        connector: Connector = default_connector,
        config: RealtimeConfig | None = None,
        book_cache: BookCache | None = None,
        order_side_lookup: OrderSideLookup | None = None,
    ) -> None:
        self._bus = bus
        self._mint = mint_token
        self._tid = tournament_id
        self._market_ids = list(dict.fromkeys(market_ids))
        self._clock: Clock = clock or SystemClock()
        self._connector = connector
        self.config = config or RealtimeConfig()
        self.books = book_cache or BookCache()
        self._side_lookup = order_side_lookup
        self._scheduler = ResyncScheduler(resync, self.config.resync_retry_s)
        self.token: TokenInfo | None = None
        self.topic_states: dict[str, TopicState] = {}
        self.shards: list[PhoenixShard] = []
        self._initial_pending: set[int] = set()
        self._late_shards: set[int] = set()  # shards created by add_markets
        self._tasks: list[asyncio.Task[None]] = []
        self.resync_counts: Counter[str] = Counter()
        self.event_counts: Counter[str] = Counter()
        self.token_refreshes = 0
        self.disconnects = 0
        self.unknown_events: Counter[str] = Counter()
        self.skipped_foreign = 0
        self.dead_tasks: list[str] = []  # background loops that crashed (health: CRITICAL)
        # order_id -> parked raw fills (received_at, raw, resync_requested)
        self.parked_fills: dict[str, list[_ParkedFill]] = {}
        self.parked_applied = 0
        self.parked_expired = 0
        # Feed health: what SIG actually DELIVERS (a connected socket proves nothing).
        self.started_at: datetime | None = None
        self.last_broadcast_at: datetime | None = None
        self.last_by_kind: dict[str, datetime] = {}  # "<topic kind>:<event>" -> last seen
        self.kind_counts: Counter[str] = Counter()
        self._recent: deque[tuple[datetime, str]] = deque(maxlen=100_000)
        self.trades_received = 0
        self.books_received = 0
        self.fills_received = 0
        self.order_updates_received = 0
        self.last_trade_executed_at: datetime | None = None
        self.last_trade_lag_s: float | None = None  # arrival - execution, newest trade
        self.last_trade_batch_at: datetime | None = None

    # -- lifecycle ----------------------------------------------------------------------

    def topics(self) -> list[str]:
        if self.token is None:
            raise RuntimeError("token not minted")
        return [
            self.token.user_channel,
            LEADERBOARD_TOPIC,
            violations_topic(self._tid),
            *(market_topic(self._tid, m) for m in self._market_ids),
        ]

    async def start(self) -> None:
        self.token = await self._mint()
        self.started_at = self._clock.now()
        log.info("realtime.token_minted", expires_at=self.token.expires_at.isoformat(),
                 user_channel=self.token.user_channel)
        topics = self.topics()
        for t in topics:
            self.topic_states.setdefault(t, TopicState(topic=t))
        groups = shard_topics(topics, self.config.topics_per_socket)
        self.shards = [self._make_shard(i, g) for i, g in enumerate(groups)]
        self._initial_pending = {s.index for s in self.shards}
        self._tasks = [self._watch(s.run(), f"shard{s.index}") for s in self.shards]
        self._tasks.append(self._watch(self._scheduler.run(), "resync_scheduler"))
        self._tasks.append(self._watch(self._token_loop(), "token_loop"))
        self._tasks.append(self._watch(self._expiry_loop(), "expiry_loop"))
        self._tasks.append(self._watch(self._order_watch(), "order_watch"))

    @property
    def market_ids(self) -> list[str]:
        return list(self._market_ids)

    def add_markets(self, market_ids: Sequence[str]) -> list[str]:
        """Subscribe newly listed markets while running (new-market sniper). Each new
        market topic goes on the first socket with room (< ``topics_per_socket``), else a
        new socket is opened. Its book is REST-read once the join is confirmed (late join
        -> ``CHANNEL_REJOIN`` resync; new socket -> per-market resyncs after its first
        round). Before ``start`` the ids are simply added to the startup set. Returns
        the market ids actually added."""
        added = [m for m in dict.fromkeys(market_ids) if m and m not in self._market_ids]
        if not added:
            return []
        self._market_ids.extend(added)
        if self.token is None or not self.shards:
            return added  # not started: start() subscribes them with the rest
        per = max(1, min(self.config.topics_per_socket, MAX_CHANNELS_PER_SOCKET))
        new_topics: list[str] = []
        for mid in added:
            topic = market_topic(self._tid, mid)
            self.topic_states.setdefault(topic, TopicState(topic=topic))
            shard = next((sh for sh in self.shards if len(sh.topics) < per), None)
            if shard is not None:
                shard.add_topic(topic)
            else:
                new_topics.append(topic)
        for group in shard_topics(new_topics, per) if new_topics else []:
            sh = self._make_shard(len(self.shards), group)
            self.shards.append(sh)
            self._late_shards.add(sh.index)
            self._tasks.append(self._watch(sh.run(), f"shard{sh.index}"))
        log.info("realtime.markets_added", markets=added, new_sockets=len(new_topics) > 0)
        return added

    def _watch(self, coro: Awaitable[None], name: str) -> asyncio.Task[None]:
        """These loops run forever; if one crashes the feed silently degrades (no
        resyncs, no token refresh), so record it loudly for health checks."""
        task: asyncio.Task[None] = asyncio.ensure_future(coro)

        def done(t: asyncio.Task[None]) -> None:
            if t.cancelled():
                return
            exc = t.exception()
            self.dead_tasks.append(name)
            log.critical("realtime.task_died", task=name,
                         error=None if exc is None else f"{type(exc).__name__}: {exc}")

        task.add_done_callback(done)
        return task

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        for s in self.shards:
            await s.close()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    def _make_shard(self, index: int, topics: Sequence[str]) -> PhoenixShard:
        return PhoenixShard(
            index,
            topics,
            url=self._ws_url,
            token=self._token_str,
            connector=self._connector,
            on_broadcast=self.handle_broadcast,
            on_topic_event=self._on_topic_event,
            on_round_complete=self._on_round_complete,
            on_disconnect=self._on_disconnect,
            config=self.config,
        )

    def _ws_url(self) -> str:
        assert self.token is not None
        return websocket_url(self.token.supabase_url, self.token.anon_key.get_secret_value())

    def _token_str(self) -> str:
        assert self.token is not None
        return self.token.token.get_secret_value()

    # -- resync -------------------------------------------------------------------------

    def request_resync(self, market_id: str | None, reason: ResyncReason | str) -> None:
        reason = str(reason)
        self.resync_counts[reason] += 1
        log.info("realtime.resync", market_id=market_id, reason=reason)
        self._bus.publish_nowait(ResyncRequired(market_id=market_id, reason=reason))
        if not is_account_reason(reason):
            self._scheduler.request(market_id)

    def _on_round_complete(self, shard: PhoenixShard, first: bool) -> None:
        """A shard finished a join round. Docs: read REST only once subscribed."""
        was_pending = bool(self._initial_pending)
        self._initial_pending.discard(shard.index)
        if first and shard.index in self._late_shards:
            # A socket opened by add_markets: read its markets' books now that they are
            # subscribed (the startup-wide initial resync has already happened).
            self._late_shards.discard(shard.index)
            for topic in shard.topics:
                mid = market_id_from_topic(topic)
                if mid is not None:
                    self.request_resync(mid, ResyncReason.CHANNEL_REJOIN)
            return
        if not first:
            # Only THIS shard's topics lost delivery: refetch its markets' books (not all
            # ~237), and announce one market-less event so account state is reconciled.
            reason = str(ResyncReason.RECONNECT)
            self.resync_counts[reason] += 1
            log.info("realtime.resync", market_id=None, reason=reason, shard=shard.index)
            self._bus.publish_nowait(ResyncRequired(market_id=None, reason=reason))
            for topic in shard.topics:
                mid = market_id_from_topic(topic)
                if mid is not None:
                    self._scheduler.request(mid)
        elif was_pending and not self._initial_pending:
            self.request_resync(None, ResyncReason.INITIAL_SUBSCRIBE)

    def _on_disconnect(self, shard: PhoenixShard, reason: str) -> None:
        # Revisions for this shard's topics are meaningless across the outage; the full
        # resync after the rejoin round re-establishes state.
        for t in shard.topics:
            if t in self.topic_states:
                self.topic_states[t].reset()
        # Announce immediately so consumers treat books as unverified during the outage;
        # the REST resync itself is scheduled once the rejoin round completes.
        self.disconnects += 1
        self._bus.publish_nowait(
            ResyncRequired(market_id=None, reason=str(ResyncReason.SOCKET_ERROR))
        )

    def _on_topic_event(self, topic: str, what: str, payload: dict[str, Any]) -> None:
        if what == "rejoined":
            state = self.topic_states.get(topic)
            if state is not None:
                state.reset()
            mid = market_id_from_topic(topic)
            if mid is not None:
                self.request_resync(mid, ResyncReason.CHANNEL_REJOIN)
            elif topic == (self.token.user_channel if self.token else None):
                self.request_resync(None, ResyncReason.ACCOUNT_CHANNEL_REJOIN)

    # -- token --------------------------------------------------------------------------

    async def refresh_token(self) -> None:
        token = await self._mint()
        self.token = token
        self.token_refreshes += 1
        for s in self.shards:
            try:
                await s.push_token(token.token.get_secret_value())
            except Exception:
                log.exception("realtime.push_token_failed", shard=s.index)
        log.info("realtime.token_refreshed", expires_at=token.expires_at.isoformat())
        self.request_resync(None, ResyncReason.TOKEN_REFRESH)

    async def _token_loop(self) -> None:
        while True:
            assert self.token is not None
            await self._clock.sleep_until(next_refresh_at(
                self.token, self.config.token_refresh_after, self.config.token_refresh_min_margin
            ))
            try:
                await self.refresh_token()
            except Exception:
                log.exception("realtime.token_refresh_failed")
                await asyncio.sleep(self.config.token_retry_s)

    # -- expiry -------------------------------------------------------------------------

    def check_expiries(self) -> list[str]:
        markets = sorted({mid for _, mid in self.books.due_expiry_refreshes(self._clock.now())})
        for mid in markets:
            self.request_resync(mid, ResyncReason.BOOK_EXPIRY)
        return markets

    async def _expiry_loop(self) -> None:
        while True:
            await asyncio.sleep(self.config.expiry_check_s)
            self.check_expiries()
            self.flush_parked_fills()

    # -- parked fills (order id not known yet) ------------------------------------------

    async def _order_watch(self) -> None:
        """Executor publishes an ``OrderRecordEvent`` once an ack binds the order id:
        flush that order's parked fills immediately (the 1 s loop is the backstop)."""
        sub = self._bus.subscribe(OrderRecordEvent, name="realtime_parked_fills")
        try:
            async for ev in sub:
                if isinstance(ev, OrderRecordEvent) and ev.record.order_id is not None \
                        and ev.record.order_id in self.parked_fills:
                    self.on_order_known(ev.record.order_id)
        finally:
            sub.close()

    def _park_fill(self, raw: dict[str, Any], now: datetime) -> None:
        oid = str(raw["orderId"])
        self.parked_fills.setdefault(oid, []).append(_ParkedFill(now, raw))
        log.warning("realtime.fill_parked", order_id=oid,
                    exchange_id=raw.get("exchangeId"), quantity=raw.get("quantity"),
                    price=raw.get("price"))

    def parked_fill_items(self) -> list[tuple[dict[str, Any], datetime]]:
        """Snapshot of parked fills as (raw fill, received at): evidence for
        reconciliation (a drift explained by a parked fill of one of OUR orders is
        adopted instead of killed). Read-only."""
        return [(dict(p.raw), p.received_at)
                for items in self.parked_fills.values() for p in items]

    def on_order_known(self, order_id: str) -> int:
        """Flush the parked fills of one order (call once its ack is recorded)."""
        return self._flush_order(order_id, self._clock.now())

    def _flush_order(self, order_id: str, now: datetime) -> int:
        items = self.parked_fills.get(order_id)
        if not items:
            return 0
        side = fill_side(items[0].raw, self._side_lookup)
        if side is None:
            return 0
        del self.parked_fills[order_id]
        for p in items:
            fill = parse_fill(p.raw, side)
            self.parked_applied += 1
            log.info("realtime.parked_fill_applied", order_id=order_id,
                     exchange_id=fill.exchange_id, quantity=fill.quantity,
                     parked_s=round((now - p.received_at).total_seconds(), 3))
            self._bus.publish_nowait(FillEvent(fill=fill))
        return len(items)

    def flush_parked_fills(self) -> int:
        """Apply parked fills whose order id is now known; request one account resync
        for fills parked longer than ``fill_park_resync_s``; drop them after
        ``fill_park_max_s`` (REST reconciliation owns them by then)."""
        now = self._clock.now()
        applied = 0
        resync_markets: list[str | None] = []
        for oid in list(self.parked_fills):
            applied += self._flush_order(oid, now)
            items = self.parked_fills.get(oid)
            if not items:
                continue
            for p in items:
                age = (now - p.received_at).total_seconds()
                if not p.resync_requested and age >= self.config.fill_park_resync_s:
                    p.resync_requested = True
                    mid = p.raw.get("marketId")
                    resync_markets.append(None if mid is None else str(mid))
            keep = [p for p in items
                    if (now - p.received_at).total_seconds() < self.config.fill_park_max_s]
            if len(keep) < len(items):
                self.parked_expired += len(items) - len(keep)
                log.warning("realtime.parked_fill_expired", order_id=oid,
                            dropped=len(items) - len(keep))
            if keep:
                self.parked_fills[oid] = keep
            else:
                del self.parked_fills[oid]
        for mid in dict.fromkeys(resync_markets):
            # account_ reason: reconciliation reads REST fills/positions (no book reads).
            self.request_resync(mid, ResyncReason.ACCOUNT_FILL_SIDE_UNKNOWN)
        return applied

    # -- message handling ---------------------------------------------------------------

    def handle_broadcast(self, topic: str, event: str, payload: dict[str, Any]) -> None:
        """Entry point for every broadcast frame (public for tests)."""
        self.event_counts[event] += 1
        now = self._clock.now()
        kind = f"{topic.split(':', 1)[0]}:{event}"
        self.kind_counts[kind] += 1
        self.last_by_kind[kind] = now
        self.last_broadcast_at = now
        self._recent.append((now, kind))
        state = self.topic_states.setdefault(topic, TopicState(topic=topic))
        try:
            mid = market_id_from_topic(topic)
            if mid is not None:
                self._handle_market(state, mid, event, payload, now)
            elif self.token is not None and topic == self.token.user_channel:
                self._handle_account(state, event, payload, now)
            elif topic == LEADERBOARD_TOPIC and event == "tick":
                state.last_message_at = now
                self._bus.publish_nowait(LeaderboardTick())
            elif topic.startswith("relationships:violations") and event == "violation":
                state.last_message_at = now
                self._bus.publish_nowait(parse_violation(payload))
            else:
                self.unknown_events[f"{topic.split(':')[0]}:{event}"] += 1
        except Exception:
            log.exception("realtime.handle_failed", topic=topic, event_name=event)
            mid = market_id_from_topic(topic)
            if mid is not None:
                self.request_resync(mid, ResyncReason.PARSE_ERROR)
            elif self.token is not None and topic == self.token.user_channel:
                self.request_resync(None, ResyncReason.ACCOUNT_PARSE_ERROR)
            else:  # leaderboard/violation: informational, never worth a resync
                self.unknown_events[f"parse_error:{topic.split(':')[0]}:{event}"] += 1

    def _handle_market(self, state: TopicState, mid: str, event: str,
                       payload: dict[str, Any], now: datetime) -> None:
        if event == "market_batch":
            res = process_market_batch(state, payload, mid, now)
            for book in res.books:  # books first, by version, even on duplicates
                if self.books.apply(book):
                    self._bus.publish_nowait(BookUpdate(tournament_id=self._tid, book=book))
            self.books_received += len(res.books)
            for trade in res.trades:
                self._bus.publish_nowait(TradeEvent(trade=trade))
            if res.trades:
                self.trades_received += len(res.trades)
                newest = max(t.executed_at for t in res.trades)
                self.last_trade_executed_at = newest
                self.last_trade_lag_s = (now - newest).total_seconds()
                self.last_trade_batch_at = now
            for st in res.settlements:
                self._bus.publish_nowait(st)
            for reason in dict.fromkeys(res.resync_reasons):
                self.request_resync(mid, reason)
        elif event == "book_dirty":
            state.last_message_at = now
            self.request_resync(mid, ResyncReason.BOOK_DIRTY_WITHOUT_BOOK)
        elif event == "market_settled":
            state.last_message_at = now
            self._bus.publish_nowait(parse_market_settled(payload, mid))
        else:
            self.unknown_events[f"market:{event}"] += 1

    def _handle_account(self, state: TopicState, event: str, payload: dict[str, Any],
                        now: datetime) -> None:
        if event == "account_batch":
            res = process_account_batch(state, payload, self._tid, now, self._side_lookup)
            self.skipped_foreign += res.skipped_foreign
            self.fills_received += len(res.fills) + len(res.unattributed)
            self.order_updates_received += len(res.order_updates)
            for fill in res.fills:
                self._bus.publish_nowait(FillEvent(fill=fill))
            for raw in res.unattributed:
                self._park_fill(raw, now)
            for ou in res.order_updates:
                self._bus.publish_nowait(ou)
            for st in res.settlements:
                self._bus.publish_nowait(st)
            for cc in res.collateral:
                self._bus.publish_nowait(cc)
            for reason in dict.fromkeys(res.resync_reasons):
                self.request_resync(None, reason)
        elif event == "position_settled":
            state.last_message_at = now
            self._bus.publish_nowait(parse_settlement(payload))
        elif event == "refund":
            state.last_message_at = now
            self._bus.publish_nowait(parse_refund(payload))
        else:
            self.unknown_events[f"user:{event}"] += 1

    # -- health -------------------------------------------------------------------------

    def feed_health(self) -> dict[str, Any]:
        """What the feed delivers. ``delivering`` is False when every socket is up but no
        broadcast arrived for ``silent_after_s`` (counted from the start if none ever
        did); ``lagging`` when the newest trade of the last trade batch was older than
        ``lag_warn_s`` on arrival. ``healthy`` = connected, delivering and not lagging."""
        now = self._clock.now()
        cfg = self.config
        sockets = bool(self.shards) and all(s.connected for s in self.shards)
        # Only market data counts: on 10-02 the feed still sent leaderboard ticks while no
        # book or trade arrived, which read as "delivering".
        market = [t for k, t in self.last_by_kind.items() if not k.startswith("leaderboard")]
        ref = max(market) if market else self.started_at

        def age(t: datetime | None) -> float | None:
            return None if t is None else round(max(0.0, (now - t).total_seconds()), 1)

        silence = age(ref)
        delivering = sockets and silence is not None and silence <= cfg.silent_after_s
        cutoff = now - timedelta(seconds=cfg.recent_window_s)
        while self._recent and self._recent[0][0] < cutoff:
            self._recent.popleft()
        recent = Counter(k for _, k in self._recent)
        # A lag reading is only current while trade batches keep arriving.
        lag = self.last_trade_lag_s
        lag_fresh = (self.last_trade_batch_at is not None
                     and now - self.last_trade_batch_at <= timedelta(seconds=cfg.recent_window_s))
        lagging = bool(lag_fresh and lag is not None and lag > cfg.lag_warn_s)
        joined = sum(1 for s in self.shards for v in s.join_status.values()
                     if v == JoinStatus.OK)
        return {
            "sockets_connected": sockets,
            "delivering": delivering,
            "lagging": lagging,
            "healthy": bool(delivering and not lagging),
            "last_broadcast_age_s": age(self.last_broadcast_at),
            "silent_for_s": silence,
            "silent_after_s": cfg.silent_after_s,
            "last_age_s_by_event": {k: age(t) for k, t in sorted(self.last_by_kind.items())},
            "events_total": dict(sorted(self.kind_counts.items())),
            "events_recent": dict(sorted(recent.items())),
            "recent_window_s": cfg.recent_window_s,
            "trades_received": self.trades_received,
            "books_received": self.books_received,
            "fills_received": self.fills_received,
            "order_updates_received": self.order_updates_received,
            "last_trade_lag_s": None if lag is None else round(lag, 1),
            "last_trade_batch_age_s": age(self.last_trade_batch_at),
            "topics": sum(len(s.topics) for s in self.shards),
            "topics_joined": joined,
            "topics_join_error": sum(1 for s in self.shards for v in s.join_status.values()
                                     if v == JoinStatus.ERROR),
            "stale_closes_ignored": sum(s.stale_closes for s in self.shards),
            "disconnects": self.disconnects,
        }

    def stats(self) -> dict[str, Any]:
        now = self._clock.now()
        last_msgs = [s.last_message_at for s in self.topic_states.values() if s.last_message_at]
        return {
            "connected": bool(self.shards) and all(s.connected for s in self.shards),
            "feed": self.feed_health(),
            "shards": [s.stats() for s in self.shards],
            "topics": len(self.topic_states),
            "gaps": sum(s.gaps for s in self.topic_states.values()),
            "duplicates": sum(s.duplicates for s in self.topic_states.values()),
            "resync_required_batches": sum(s.resync_required for s in self.topic_states.values()),
            "resyncs": dict(self.resync_counts),
            "resync_total": sum(self.resync_counts.values()),
            "resync_pending": self._scheduler.pending,
            "resync_completed": self._scheduler.completed,
            "resync_failed": self._scheduler.failed,
            "last_message_at": max(last_msgs).isoformat() if last_msgs else None,
            "last_message_by_topic": {
                t: s.last_message_at.isoformat()
                for t, s in self.topic_states.items() if s.last_message_at
            },
            "events": dict(self.event_counts),
            "unknown_events": dict(self.unknown_events),
            "skipped_foreign_items": self.skipped_foreign,
            "books": len(self.books),
            "token_expires_in_s": (
                (self.token.expires_at - now).total_seconds() if self.token else None
            ),
            "token_refreshes": self.token_refreshes,
            "disconnects": self.disconnects,
            "dead_tasks": list(self.dead_tasks),
            "parked_fills": sum(len(v) for v in self.parked_fills.values()),
            "parked_applied": self.parked_applied,
            "parked_expired": self.parked_expired,
        }


# --------------------------------------------------------------------------------------
# Minimal token minting (direct httpx; not an order endpoint)
# --------------------------------------------------------------------------------------


async def mint_token_via_httpx(
    base_url: str, api_key: str, *, clock: Clock | None = None,
    client: httpx.AsyncClient | None = None,
) -> TokenInfo:
    """``POST /realtime/token``. Counts as one WRITE against the key's budget."""
    clk = clock or SystemClock()
    own = client is None
    c = client or httpx.AsyncClient(timeout=15)
    try:
        resp = await c.post(f"{base_url.rstrip('/')}/realtime/token",
                            headers={"Authorization": f"Bearer {api_key}"})
        resp.raise_for_status()
        return parse_token_response(resp.json(), minted_at=clk.now())
    finally:
        if own:
            await c.aclose()
