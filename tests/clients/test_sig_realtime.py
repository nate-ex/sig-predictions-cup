"""Tests for SIG Realtime: revision rules, book versioning, payload parsing, token
refresh, sharding, and reconnect -> resync. Fixtures mirror the api-1.json examples."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from sigcup.clients.realtime_protocol import (
    ResyncReason,
    TokenInfo,
    TopicState,
    Verdict,
    assess_delivery,
    decode_frame,
    encode_frame,
    market_id_from_topic,
    next_refresh_at,
    parse_book,
    parse_token_response,
    process_account_batch,
    process_market_batch,
    websocket_url,
)
from sigcup.clients.sig_realtime import (
    BookCache,
    RealtimeConfig,
    ResyncScheduler,
    SigRealtime,
    shard_topics,
)
from sigcup.core.bus import EventBus
from sigcup.core.clock import FakeClock
from sigcup.core.models import (
    Action,
    BookLevel,
    BookUpdate,
    BookVersion,
    CollateralChangeEvent,
    Event,
    FillEvent,
    LeaderboardTick,
    OrderBook,
    OrderRecord,
    OrderRecordEvent,
    OrderStatus,
    OrderUpdateEvent,
    ResyncRequired,
    SettlementEvent,
    Side,
    TradeEvent,
    ViolationEvent,
)

T0 = datetime(2026, 10, 1, 16, 0, 0, tzinfo=UTC)
TID = "bda92870-621e-47b0-bc3c-3602c5c26f55"
MID = "26"
TOPIC = f"tournament:{TID}:market:{MID}"
USER = "user:00000000-0000-0000-0000-000000000001"


# --------------------------------------------------------------------------------------
# Fixtures (shapes from the api-1.json Realtime docs)
# --------------------------------------------------------------------------------------


def raw_book(eid: int = 36, seq: int = 4817, at: str = "2026-10-01T16:00:01.125+00:00",
             expiry: str | None = None, bid: float = 0.55) -> dict[str, Any]:
    return {
        "exchangeId": eid,
        "asOf": {"sequence": seq, "at": at},
        "nextExpiryAt": expiry,
        "bids": [{"price": bid - 0.01, "quantity": 100}, {"price": bid, "quantity": 600}],
        "asks": [{"price": bid + 0.02, "quantity": 400}],
    }


def raw_trade(seq: int | None = 4816, eid: str = "36") -> dict[str, Any]:
    return {
        "id": None if seq is None else str(seq), "sequence": seq, "exchangeId": eid,
        "marketId": MID, "price": 0.56, "quantity": 10,
        "executedAt": "2026-10-01T16:00:00.900Z", "tournamentId": TID,
    }


def market_batch(rev: int, prev: int | None, *, books: list[dict[str, Any]] | None = None,
                 trades: list[dict[str, Any]] | None = None, resync: bool = False,
                 dirty: list[str] | None = None,
                 settled: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    p: dict[str, Any] = {
        "delivery": {"revision": rev, "previousRevision": prev, "correlationId": "c"},
        "trades": trades or [],
        "bookDirty": [{"exchangeId": e, "marketId": MID, "tournamentId": TID,
                       "at": "2026-10-01T16:00:01Z"} for e in (dirty or [])],
        "marketSettled": settled or [],
    }
    if books is not None:
        p["books"] = books
    if resync:
        p["resyncRequired"] = True
    return p


def account_batch(rev: int, prev: int | None, **arrays: list[dict[str, Any]]) -> dict[str, Any]:
    base: dict[str, Any] = {"fills": [], "orderUpdates": [], "settlements": [], "refunds": [],
                            "collateralChanges": []}
    base.update(arrays)
    base["delivery"] = {"revision": rev, "previousRevision": prev}
    return base


def raw_fill(**kw: Any) -> dict[str, Any]:
    f: dict[str, Any] = {"orderId": 1001, "exchangeId": "36", "marketId": MID, "price": 0.42,
                         "quantity": 100, "executedAt": "2026-10-01T16:05:00.000Z",
                         "tournamentId": TID}
    f.update(kw)
    return f


def book(seq: int | None, at: datetime = T0, eid: str = "36",
         expiry: datetime | None = None, received: datetime = T0) -> OrderBook:
    return OrderBook(
        exchange_id=eid, market_id=MID, bids=[BookLevel(price=0.5, quantity=1)],
        as_of=None if seq is None else BookVersion(sequence=seq, at=at),
        next_expiry_at=expiry, received_at=received,
    )


def drain(sub: Any) -> list[Event]:
    out: list[Event] = []
    while (e := sub.get_nowait()) is not None:
        out.append(e)
    return out


# --------------------------------------------------------------------------------------
# Revision rules
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("last", "rev", "prev", "resync", "want_last", "verdict"),
    [
        (None, 5, 4, False, 5, Verdict.ACCEPT),  # first batch: accept, no gap check
        (None, 5, None, False, 5, Verdict.ACCEPT),
        (5, 6, 5, False, 6, Verdict.ACCEPT),  # contiguous
        (5, 8, 5, False, 8, Verdict.ACCEPT),  # merged backlog covering 6..8
        (5, 5, 4, False, 5, Verdict.DUPLICATE),  # equal = duplicate
        (5, 3, 2, False, 5, Verdict.DUPLICATE),  # older = duplicate
        (5, 7, 6, False, 7, Verdict.GAP),  # prev 6 > last 5 -> missed 6
        (5, 6, 3, False, 6, Verdict.ACCEPT),  # overlapping retry is not a gap
        (5, 9, 4, True, 9, Verdict.RESYNC_REQUIRED),  # advance if newer
        (5, 4, 3, True, 5, Verdict.RESYNC_REQUIRED),  # never go backwards
        (None, 2, 1, True, 2, Verdict.RESYNC_REQUIRED),
        (5, 7, 6, True, 7, Verdict.RESYNC_REQUIRED),  # resyncRequired checked before gap
    ],
)
def test_assess_delivery_matrix(last: int | None, rev: int, prev: int | None, resync: bool,
                                want_last: int, verdict: Verdict) -> None:
    delivery = {"revision": rev, "previousRevision": prev}
    assert assess_delivery(last, delivery, resync) == (want_last, verdict)


def test_assess_delivery_missing() -> None:
    assert assess_delivery(5, None, False) == (5, Verdict.MISSING_DELIVERY)
    assert assess_delivery(5, {"revision": None}, False) == (5, Verdict.MISSING_DELIVERY)
    assert assess_delivery(5, None, True) == (5, Verdict.RESYNC_REQUIRED)


def test_topic_state_counters() -> None:
    s = TopicState(topic=TOPIC)
    for rev, prev in [(1, 0), (2, 1), (2, 1), (5, 4)]:
        s.observe({"revision": rev, "previousRevision": prev}, False, T0)
    assert (s.last_revision, s.accepted, s.duplicates, s.gaps) == (5, 3, 1, 1)
    s.reset()
    assert s.last_revision is None
    assert s.stats()["last_message_at"] == T0.isoformat()


# --------------------------------------------------------------------------------------
# market_batch processing
# --------------------------------------------------------------------------------------


def test_market_batch_accept_emits_trades_and_books() -> None:
    s = TopicState(topic=TOPIC)
    r = process_market_batch(s, market_batch(1, 0, books=[raw_book()], trades=[raw_trade()],
                                             dirty=["36"]), MID, T0)
    assert r.verdict is Verdict.ACCEPT and not r.resync_reasons
    assert [t.trade_id for t in r.trades] == ["4816"]
    assert r.trades[0].price == 0.56 and r.trades[0].market_id == MID
    b = r.books[0]
    assert b.exchange_id == "36" and b.market_id == MID and b.origin == "realtime"
    assert b.best_bid == 0.55 and b.bids[1].price == pytest.approx(0.54)  # sorted desc
    assert b.as_of == BookVersion(sequence=4817, at=datetime(2026, 10, 1, 16, 0, 1, 125000,
                                                              tzinfo=UTC))


def test_market_batch_duplicate_keeps_books_drops_arrays() -> None:
    s = TopicState(topic=TOPIC, last_revision=3)
    r = process_market_batch(s, market_batch(3, 2, books=[raw_book()], trades=[raw_trade()]),
                             MID, T0)
    assert r.verdict is Verdict.DUPLICATE
    assert len(r.books) == 1 and r.trades == [] and r.resync_reasons == []


def test_market_batch_gap_resyncs_and_keeps_its_trades() -> None:
    """2026-10-02: a batch after a missed one still carries real prints (unique ids);
    dropping them lost the tape while SIG's delivery was degraded. Invalidation arrays
    stay unconsumed (the resync covers them)."""
    s = TopicState(topic=TOPIC, last_revision=3)
    settled = [{"marketId": MID, "tournamentId": TID, "settledWith": "YES", "at": "x"}]
    r = process_market_batch(s, market_batch(6, 5, books=[raw_book()], trades=[raw_trade()],
                                             dirty=["99"], settled=settled), MID, T0)
    assert r.verdict is Verdict.GAP and r.resync_reasons == [ResyncReason.GAP]
    assert [t.trade_id for t in r.trades] == ["4816"]
    assert r.settlements == [] and len(r.books) == 1 and s.last_revision == 6


def test_market_batch_resync_required_compact_form() -> None:
    s = TopicState(topic=TOPIC, last_revision=3)
    r = process_market_batch(s, {"resyncRequired": True,
                                 "delivery": {"revision": 9, "previousRevision": 3}}, MID, T0)
    assert r.verdict is Verdict.RESYNC_REQUIRED
    assert r.resync_reasons == [ResyncReason.RESYNC_REQUIRED]
    assert r.books == [] and r.trades == [] and s.last_revision == 9


def test_market_batch_resync_required_truncated_applies_books_and_carried_trades() -> None:
    s = TopicState(topic=TOPIC, last_revision=3)
    r = process_market_batch(
        s, market_batch(4, 3, books=[raw_book()], trades=[raw_trade()], resync=True), MID, T0)
    assert len(r.books) == 1 and [t.trade_id for t in r.trades] == ["4816"]
    assert r.resync_reasons == [ResyncReason.RESYNC_REQUIRED] and s.last_revision == 4
    # the same batch sent again (revision not advanced): trades are not emitted twice
    r = process_market_batch(
        s, market_batch(4, 3, books=[raw_book()], trades=[raw_trade()], resync=True), MID, T0)
    assert r.trades == [] and r.resync_reasons == [ResyncReason.RESYNC_REQUIRED]


def test_market_batch_resync_required_on_duplicate_still_resyncs() -> None:
    s = TopicState(topic=TOPIC, last_revision=10)
    r = process_market_batch(s, market_batch(4, 3, resync=True), MID, T0)
    assert r.resync_reasons == [ResyncReason.RESYNC_REQUIRED] and s.last_revision == 10


def test_market_batch_null_sequence_trade() -> None:
    s = TopicState(topic=TOPIC)
    trades = [raw_trade(10), raw_trade(None), raw_trade(12)]
    r = process_market_batch(s, market_batch(1, 0, books=[raw_book()], trades=trades), MID, T0)
    assert [t.sequence for t in r.trades] == [10]
    assert r.resync_reasons == [ResyncReason.NULL_TRADE_SEQUENCE]


def test_market_batch_book_dirty_without_book_and_settlement() -> None:
    s = TopicState(topic=TOPIC)
    settled = [{"marketId": MID, "tournamentId": TID, "settledWith": "YES",
                "at": "2026-11-04T03:00:00Z"}]
    r = process_market_batch(s, market_batch(1, 0, books=[], dirty=["37"], settled=settled),
                             MID, T0)
    assert r.resync_reasons == [ResyncReason.BOOK_DIRTY_WITHOUT_BOOK]
    assert r.settlements[0].settled_with == "YES" and r.settlements[0].market_id == MID


def test_market_batch_bad_book_requests_resync() -> None:
    s = TopicState(topic=TOPIC)
    r = process_market_batch(s, market_batch(1, 0, books=[{"exchangeId": 36,
                                                           "bids": [{"price": "x"}]}]), MID, T0)
    assert ResyncReason.PARSE_ERROR in r.resync_reasons and r.books == []


# --------------------------------------------------------------------------------------
# Book cache
# --------------------------------------------------------------------------------------


def test_book_cache_apply_ordering() -> None:
    c = BookCache()
    assert c.apply(book(None))  # empty -> take anything
    assert c.apply(book(10))  # held null asOf -> always replaced
    assert not c.apply(book(None))  # unversioned never beats a versioned held book
    assert not c.apply(book(9, T0 + timedelta(seconds=5)))  # lower seq loses despite later at
    assert not c.apply(book(10, T0))  # identical version: keep held
    assert c.apply(book(10, T0 + timedelta(milliseconds=1)))  # same seq, later at
    assert c.apply(book(11, T0 - timedelta(seconds=1)))  # higher seq wins despite earlier at
    held = c.get("36")
    assert held is not None and held.as_of is not None and held.as_of.sequence == 11
    assert c.rejected_stale == 3 and len(c) == 1


def test_book_cache_seed_from_rest() -> None:
    c = BookCache()
    c.apply(book(10, received=T0))
    # Versioned REST book follows the normal rule.
    assert c.seed_from_rest([book(9)]) == []
    # Null-asOf REST book replaces a held book received before the request was issued...
    applied = c.seed_from_rest([book(None)], requested_at=T0 + timedelta(seconds=1))
    assert len(applied) == 1
    # ...but not one pushed after the request was issued.
    c.apply(book(12, received=T0 + timedelta(seconds=5)))
    assert c.seed_from_rest([book(None)], requested_at=T0 + timedelta(seconds=2)) == []
    assert c.seed_from_rest([book(None)]) == []


def test_book_cache_expiry_refreshes() -> None:
    c = BookCache(refresh_retry_s=30)
    c.apply(book(1, eid="36", expiry=T0 + timedelta(seconds=10)))
    c.apply(book(1, eid="37", expiry=None))
    assert c.due_expiry_refreshes(T0) == []
    assert c.due_expiry_refreshes(T0 + timedelta(seconds=10)) == [("36", MID)]
    assert c.due_expiry_refreshes(T0 + timedelta(seconds=11)) == []  # already requested
    assert c.due_expiry_refreshes(T0 + timedelta(seconds=41)) == [("36", MID)]  # retry
    # A fresh book (new expiry) clears the request marker.
    c.apply(book(2, eid="36", expiry=T0 + timedelta(seconds=100)))
    assert c.due_expiry_refreshes(T0 + timedelta(seconds=50)) == []


# --------------------------------------------------------------------------------------
# account_batch processing
# --------------------------------------------------------------------------------------


def test_account_batch_parses_all_arrays() -> None:
    s = TopicState(topic=USER)
    payload = account_batch(
        1, 0,
        fills=[raw_fill(side="no")],
        orderUpdates=[{"orderId": 1001, "exchangeId": "36", "marketId": MID, "open": False,
                       "quantityTraded": 100, "totalCost": 58, "latestTradePrice": 0.42,
                       "tournamentId": TID, "at": "2026-10-01T16:05:00Z"}],
        settlements=[{"marketId": MID, "exchangeId": "36", "outcomeSide": "yes", "shares": 10,
                      "costBasis": 5, "payout": 10, "realizedPnl": 5,
                      "settlementOutcome": "YES", "tournamentId": TID,
                      "at": "2026-11-04T03:00:00Z"}],
        refunds=[{"marketId": "27", "exchangeId": "38", "shares": 5, "refundAmount": 2.5,
                  "tournamentId": TID, "at": "2026-11-04T03:00:00Z"}],
        collateralChanges=[{"delta": -12.5, "outstandingAdvanceAfter": 40, "componentId": "c1",
                            "tournamentId": TID}],
    )
    r = process_account_batch(s, payload, TID, T0)
    assert r.verdict is Verdict.ACCEPT and r.resync_reasons == []
    f = r.fills[0]
    assert (f.side, f.price, f.quantity, f.order_id, f.origin) == (Side.NO, 0.42, 100, "1001",
                                                                   "realtime")
    assert f.cost == pytest.approx(58.0)  # NO cost = 1 - YES price
    ou = r.order_updates[0]
    assert (ou.order_id, ou.open, ou.total_cost) == ("1001", False, 58)
    assert r.settlements[0].payout == 10 and r.settlements[0].settled_with == "YES"
    assert r.settlements[1].settled_with == "REFUND" and r.settlements[1].payout == 2.5
    assert r.collateral[0].delta == -12.5 and r.collateral[0].component_id == "c1"


def test_account_fill_side_derivation() -> None:
    s = TopicState(topic=USER)
    lookup = {"1001": Side.YES}.get
    payload = account_batch(1, 0, fills=[
        raw_fill(quantity=-50, orderId=7),  # negative -> NO
        raw_fill(),  # positive, no side -> lookup -> YES
        raw_fill(orderId=999),  # order id not known YET -> parked by caller, no resync
        raw_fill(orderId=None),  # no order id at all -> not emitted, resync
    ])
    r = process_account_batch(s, payload, TID, T0, lookup)
    assert [(f.side, f.quantity) for f in r.fills] == [(Side.NO, 50), (Side.YES, 100)]
    assert [u["orderId"] for u in r.unattributed] == [999]
    assert r.resync_reasons == [ResyncReason.ACCOUNT_FILL_SIDE_UNKNOWN]


def test_account_batch_duplicate_gap_and_foreign() -> None:
    s = TopicState(topic=USER, last_revision=5)
    dup = process_account_batch(s, account_batch(5, 4, fills=[raw_fill(side="yes")]), TID, T0)
    assert dup.verdict is Verdict.DUPLICATE and dup.fills == []
    gap = process_account_batch(
        s, account_batch(8, 7, fills=[raw_fill(side="yes"), raw_fill(side="yes",
                                                                     tournamentId="other")]),
        TID, T0)
    assert gap.verdict is Verdict.GAP and len(gap.fills) == 1 and gap.skipped_foreign == 1
    assert gap.resync_reasons == [ResyncReason.ACCOUNT_GAP]


# --------------------------------------------------------------------------------------
# Token, frames, topics
# --------------------------------------------------------------------------------------

TOKEN_BODY = {
    "token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.x.y",
    "expiresAt": "2026-10-01T19:00:00.000Z",
    "supabaseUrl": "https://example.supermarket.com",
    "anonKey": "sb_publishable_xxx",
    "channels": {"user": USER},
}


def make_token(minted: datetime = T0, n: int = 0) -> TokenInfo:
    body = dict(TOKEN_BODY, token=f"tok-{n}",
                expiresAt=(minted + timedelta(hours=3)).isoformat())
    return parse_token_response(body, minted_at=minted)


def test_token_parse_and_refresh_time() -> None:
    t = parse_token_response(TOKEN_BODY, minted_at=T0)
    assert t.profile_id == "00000000-0000-0000-0000-000000000001"
    assert t.expires_at == datetime(2026, 10, 1, 19, 0, tzinfo=UTC)
    assert "eyJ" not in repr(t)  # secrets never render
    assert next_refresh_at(t) == T0 + timedelta(hours=2, minutes=30)
    short = parse_token_response(dict(TOKEN_BODY, expiresAt="2026-10-01T17:00:00Z"), T0)
    assert next_refresh_at(short) == datetime(2026, 10, 1, 16, 45, tzinfo=UTC)


def test_frames_and_urls() -> None:
    assert websocket_url("https://abc.supabase.co/", "anon") == (
        "wss://abc.supabase.co/realtime/v1/websocket?apikey=anon&vsn=1.0.0")
    raw = encode_frame(TOPIC, "phx_join", {"a": 1}, "3", join_ref="3")
    obj = json.loads(raw)
    assert obj["topic"] == f"realtime:{TOPIC}" and obj["join_ref"] == "3"
    msg = decode_frame(raw)
    assert msg is not None and msg.topic == TOPIC and msg.ref == "3"
    assert decode_frame("not json") is None
    assert market_id_from_topic(TOPIC) == MID and market_id_from_topic(USER) is None
    assert shard_topics([str(i) for i in range(5)], 2) == [["0", "1"], ["2", "3"], ["4"]]
    assert [len(g) for g in shard_topics([str(i) for i in range(240)], 10_000)] == [100, 100, 40]


# --------------------------------------------------------------------------------------
# Resync scheduler
# --------------------------------------------------------------------------------------


async def test_resync_scheduler_coalesces() -> None:
    calls: list[str | None] = []

    async def cb(mid: str | None) -> None:
        calls.append(mid)

    s = ResyncScheduler(cb)
    s.request("1")
    s.request("2")
    s.request("1")
    assert s.pending == 2
    s.request(None)  # full absorbs per-market
    s.request("3")  # absorbed while full pending
    assert s.pending == 1
    while await s.run_once():
        pass
    assert calls == [None]
    s.request("4")
    await s.run_once()
    assert calls == [None, "4"]


# --------------------------------------------------------------------------------------
# Fake Phoenix server + service integration
# --------------------------------------------------------------------------------------


class Closed(Exception):
    pass


class FakeWs:
    def __init__(self, server: FakeServer) -> None:
        self.server = server
        self.inbox: asyncio.Queue[str | None] = asyncio.Queue()
        self.sent: list[dict[str, Any]] = []
        self.closed = False

    async def send(self, message: str) -> None:
        obj = json.loads(message)
        self.sent.append(obj)
        if obj["event"] == "phx_join":
            topic = obj["topic"].removeprefix("realtime:")
            if topic in self.server.hold:  # a slow join: no reply to this one
                self.server.hold.discard(topic)
                self.server.held.append(obj["ref"])
                return
            status = "error" if topic in self.server.reject else "ok"
            resp = {"reason": "Unauthorized"} if status == "error" else {}
            self.push(obj["topic"], "phx_reply", {"status": status, "response": resp}, obj["ref"])
        elif obj["event"] == "heartbeat":
            self.push("phoenix", "phx_reply", {"status": "ok", "response": {}}, obj["ref"])

    def push(self, topic: str, event: str, payload: dict[str, Any], ref: str | None = None) -> None:
        self.inbox.put_nowait(json.dumps({"topic": topic, "event": event, "payload": payload,
                                          "ref": ref}))

    def broadcast(self, topic: str, event: str, payload: dict[str, Any]) -> None:
        self.push(f"realtime:{topic}", "broadcast",
                  {"type": "broadcast", "event": event, "payload": payload})

    async def recv(self) -> str:
        item = await self.inbox.get()
        if item is None:
            raise Closed("socket closed")
        return item

    async def close(self) -> None:
        self.closed = True
        self.inbox.put_nowait(None)

    def joined_topics(self) -> list[str]:
        return [m["topic"].removeprefix("realtime:") for m in self.sent
                if m["event"] == "phx_join"]


class FakeServer:
    def __init__(self) -> None:
        self.sockets: list[FakeWs] = []
        self.urls: list[str] = []
        self.reject: set[str] = set()
        self.hold: set[str] = set()  # topics whose NEXT join gets no reply
        self.held: list[str] = []  # refs of the joins left unanswered

    async def connect(self, url: str) -> FakeWs:
        self.urls.append(url)
        ws = FakeWs(self)
        self.sockets.append(ws)
        return ws


class BlockingClock(FakeClock):
    """FakeClock whose sleep_until blocks until the test advances time past ``when``."""

    def __init__(self, start: datetime) -> None:
        super().__init__(start)
        self._changed = asyncio.Event()

    def advance(self, seconds: float) -> None:
        super().advance(seconds)
        self._changed.set()

    async def sleep_until(self, when: datetime) -> None:
        while self.now() < when:
            self._changed.clear()
            await self._changed.wait()


FAST = RealtimeConfig(topics_per_socket=60, join_rate_per_s=0, heartbeat_s=0.02,
                      liveness_timeout_s=30, join_timeout_s=5, initial_round_timeout_s=0.05,
                      expiry_check_s=0.01, resync_retry_s=0.01)


class Harness:
    def __init__(self, markets: list[str], config: RealtimeConfig = FAST,
                 clock: FakeClock | None = None,
                 lookup: Any = None) -> None:
        self.bus = EventBus()
        self.sub = self.bus.subscribe(name="test")
        self.server = FakeServer()
        self.resyncs: list[str | None] = []
        self.mints = 0
        self.clock = clock or BlockingClock(T0)
        self.rt = SigRealtime(bus=self.bus, mint_token=self.mint, resync=self.resync,
                              tournament_id=TID, market_ids=markets, clock=self.clock,
                              connector=self.server.connect, config=config,
                              order_side_lookup=lookup)

    async def mint(self) -> TokenInfo:
        self.mints += 1
        return make_token(self.clock.now(), self.mints)

    async def resync(self, mid: str | None) -> None:
        self.resyncs.append(mid)


async def until(cond: Any, limit_s: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + limit_s
    while not cond():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met")
        await asyncio.sleep(0.005)


def resync_reasons(events: list[Event]) -> list[str]:
    return [e.reason for e in events if isinstance(e, ResyncRequired)]


async def test_service_subscribes_all_topics_and_initial_resync() -> None:
    h = Harness(["1", "2", "3"])
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        ws = h.server.sockets[0]
        assert ws.joined_topics() == [USER, "leaderboard:all", f"relationships:violations:{TID}",
                                      *(f"tournament:{TID}:market:{m}" for m in "123")]
        join = next(m for m in ws.sent if m["event"] == "phx_join")
        assert join["payload"]["config"]["private"] is True
        assert join["payload"]["access_token"] == "tok-1"
        assert h.server.urls[0].endswith("/realtime/v1/websocket?apikey=sb_publishable_xxx"
                                         "&vsn=1.0.0")
        assert resync_reasons(drain(h.sub)) == ["initial_subscribe"]
        st = h.rt.stats()
        assert st["connected"] and st["shards"][0]["joined"] == 6
    finally:
        await h.rt.stop()


async def test_service_market_batch_flow() -> None:
    h = Harness(["26"])
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        drain(h.sub)
        ws = h.server.sockets[0]
        ws.broadcast(TOPIC, "market_batch", market_batch(1, 0, books=[raw_book(seq=10)],
                                                         trades=[raw_trade(9)]))
        await until(lambda: h.rt.books.get("36") is not None)
        ev = drain(h.sub)
        assert [type(e) for e in ev] == [BookUpdate, TradeEvent]
        # duplicate with an older book: nothing applied, nothing emitted
        ws.broadcast(TOPIC, "market_batch", market_batch(1, 0, books=[raw_book(seq=9)],
                                                         trades=[raw_trade(9)]))
        # duplicate revision with a NEWER book: book applies, trade ignored
        ws.broadcast(TOPIC, "market_batch", market_batch(1, 0, books=[raw_book(seq=11)],
                                                         trades=[raw_trade(9)]))
        await until(lambda: (b := h.rt.books.get("36")) is not None and b.as_of is not None
                    and b.as_of.sequence == 11)
        assert [type(e) for e in drain(h.sub)] == [BookUpdate]
        # gap -> ResyncRequired for that market + callback
        ws.broadcast(TOPIC, "market_batch", market_batch(5, 4, books=[]))
        await until(lambda: h.resyncs == [None, "26"])
        ev = drain(h.sub)
        assert [(e.market_id, e.reason) for e in ev if isinstance(e, ResyncRequired)] == [
            ("26", "gap")]
        assert h.rt.stats()["gaps"] == 1
        # individual events
        ws.broadcast(TOPIC, "market_settled", {"marketId": "26", "tournamentId": TID,
                                               "settledWith": "REFUND", "at": "2026-11-04T03:00Z"})
        ws.broadcast("leaderboard:all", "tick", {"at": "x", "delivery": {}})
        ws.broadcast(f"relationships:violations:{TID}", "violation",
                     {"relationshipId": "r1", "violationAmount": 0.07, "tournamentId": TID})
        await until(lambda: h.rt.event_counts["violation"] == 1)
        ev = drain(h.sub)
        assert [type(e) for e in ev] == [SettlementEvent, LeaderboardTick, ViolationEvent]
        assert isinstance(ev[2], ViolationEvent) and ev[2].violation_amount == 0.07
    finally:
        await h.rt.stop()


async def test_service_account_batch_flow() -> None:
    h = Harness(["26"])
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        drain(h.sub)
        h.server.sockets[0].broadcast(USER, "account_batch", account_batch(
            1, 0, fills=[raw_fill(side="yes")],
            orderUpdates=[{"orderId": 5, "exchangeId": "36", "marketId": MID, "open": True,
                           "quantityTraded": 0, "totalCost": 0, "latestTradePrice": None,
                           "at": "2026-10-01T16:00:00Z"}],
            collateralChanges=[{"delta": 1.0, "outstandingAdvanceAfter": 0,
                                "componentId": None}]))
        await until(lambda: h.rt.event_counts["account_batch"] == 1)
        assert [type(e) for e in drain(h.sub)] == [FillEvent, OrderUpdateEvent,
                                                   CollateralChangeEvent]
        # fill with unknown side and no order id -> account resync on the bus, no
        # FillEvent, and NO book resync (a fill must never cost ~237 orderbook reads).
        h.server.sockets[0].broadcast(USER, "account_batch", account_batch(2, 1, fills=[
            raw_fill(orderId=None)]))
        await until(lambda: h.rt.resync_counts["account_fill_side_unknown"] == 1)
        ev = drain(h.sub)
        assert [(e.market_id, e.reason) for e in ev if isinstance(e, ResyncRequired)] == [
            (None, "account_fill_side_unknown")]
        assert not any(isinstance(e, FillEvent) for e in ev)
        # account gap -> also account-only
        h.server.sockets[0].broadcast(USER, "account_batch", account_batch(9, 8))
        await until(lambda: h.rt.resync_counts["account_gap"] == 1)
        await asyncio.sleep(0.05)
        assert h.resyncs == [None]
    finally:
        await h.rt.stop()


async def test_fill_before_ack_is_parked_then_applied_on_ack() -> None:
    """Incident 2026-10-01 12:30 ET: a fill of our order arrived over realtime BEFORE the
    (slow) ack recorded its order id. It used to be dropped (+ resync -> false kill);
    now it is parked and applied as soon as the executor records the order id."""
    known: dict[str, Side] = {}
    h = Harness(["26"], lookup=known.get)
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        drain(h.sub)
        h.server.sockets[0].broadcast(USER, "account_batch", account_batch(
            1, 0, fills=[raw_fill(orderId=766075, quantity=355, price=0.9)]))
        await until(lambda: h.rt.event_counts["account_batch"] == 1)
        await asyncio.sleep(0.03)
        ev = drain(h.sub)
        assert not any(isinstance(e, FillEvent) for e in ev)
        assert resync_reasons(ev) == []  # no resync, no drop
        assert h.rt.stats()["parked_fills"] == 1
        # the ack lands: executor records the order id and publishes OrderRecordEvent
        known["766075"] = Side.YES
        await h.bus.publish(OrderRecordEvent(record=OrderRecord(
            idempotency_key=uuid.uuid4(), intent_id=uuid.uuid4(), key_name="sniper",
            exchange_id="36",
            status=OrderStatus.RESTING, order_id="766075", side=Side.YES,
            action=Action.BUY, price=0.9, quantity=355, updated_at=T0)))
        await until(lambda: h.rt.parked_applied == 1)
        fills = [e.fill for e in drain(h.sub) if isinstance(e, FillEvent)]
        assert [(f.order_id, f.side, f.quantity, f.price) for f in fills] == [
            ("766075", Side.YES, 355, 0.9)]
        assert h.rt.stats()["parked_fills"] == 0
    finally:
        await h.rt.stop()


def test_parked_fill_timeout_requests_one_account_resync_then_still_applies() -> None:
    known: dict[str, Side] = {}
    clock = FakeClock(T0)
    rt = SigRealtime(bus=EventBus(), mint_token=make_token_async, resync=noop_resync,
                     tournament_id=TID, market_ids=["26"], clock=clock,
                     config=RealtimeConfig(fill_park_resync_s=60, fill_park_max_s=600),
                     order_side_lookup=known.get)
    sub = rt._bus.subscribe(name="t")
    rt._park_fill(raw_fill(orderId=42), clock.now())
    assert rt.flush_parked_fills() == 0 and resync_reasons(drain(sub)) == []
    clock.advance(61)
    rt.flush_parked_fills()
    rt.flush_parked_fills()  # only ONE resync per parked fill
    ev = drain(sub)
    assert [(e.market_id, e.reason) for e in ev if isinstance(e, ResyncRequired)] == [
        (MID, "account_fill_side_unknown")]
    assert rt.stats()["parked_fills"] == 1  # still parked: the ack may still come
    known["42"] = Side.NO
    assert rt.flush_parked_fills() == 1
    fills = [e.fill for e in drain(sub) if isinstance(e, FillEvent)]
    assert [(f.order_id, f.side) for f in fills] == [("42", Side.NO)]
    # and an order that never becomes known is dropped after the max age
    rt._park_fill(raw_fill(orderId=43), clock.now())
    clock.advance(601)
    rt.flush_parked_fills()
    assert rt.stats()["parked_fills"] == 0 and rt.parked_expired == 1


def test_parked_fill_items_snapshot_for_reconciliation() -> None:
    clock = FakeClock(T0)
    rt = SigRealtime(bus=EventBus(), mint_token=make_token_async, resync=noop_resync,
                     tournament_id=TID, market_ids=["26"], clock=clock)
    rt._park_fill(raw_fill(orderId=42, quantity=140), clock.now())
    items = rt.parked_fill_items()
    assert [(r["orderId"], r["quantity"], at) for r, at in items] == [(42, 140, T0)]
    items[0][0]["quantity"] = 1  # a copy: reconciliation cannot mutate parked state
    assert rt.parked_fills["42"][0].raw["quantity"] == 140


async def make_token_async() -> TokenInfo:
    return make_token()


async def noop_resync(mid: str | None) -> None:
    return None


async def test_reconnect_triggers_resync_and_resets_revisions() -> None:
    h = Harness(["26"])
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        ws = h.server.sockets[0]
        ws.broadcast(TOPIC, "market_batch", market_batch(7, 6))
        await until(lambda: h.rt.topic_states[TOPIC].last_revision == 7)
        drain(h.sub)
        await ws.close()  # socket error
        await until(lambda: len(h.server.sockets) == 2 and h.resyncs == [None, "26"])
        reasons = resync_reasons(drain(h.sub))
        assert reasons == ["socket_error", "reconnect"]
        assert h.rt.topic_states[TOPIC].last_revision is None
        assert len(h.server.sockets[1].joined_topics()) == 4  # all topics rejoined
        assert h.rt.stats()["disconnects"] == 1
    finally:
        await h.rt.stop()


async def test_join_error_is_retried_and_reported() -> None:
    h = Harness(["26"])
    h.server.reject.add(TOPIC)
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])  # round completes even with an error
        shard = h.rt.shards[0]
        assert shard.stats()["join_error"] == 1
        assert shard.join_errors[TOPIC] == {"reason": "Unauthorized"}
        h.server.reject.clear()
        # retry after backoff (2 s for the first retry) -> rejoined -> market resync
        await until(lambda: shard.join_status[TOPIC] == "ok", limit_s=4)
        await until(lambda: h.resyncs == [None, "26"])
        assert "channel_rejoin" in resync_reasons(drain(h.sub))
    finally:
        await h.rt.stop()


async def test_channel_error_rejoins() -> None:
    h = Harness(["26"])
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        ws = h.server.sockets[0]
        ws.push(f"realtime:{TOPIC}", "phx_error", {})
        await until(lambda: h.resyncs == [None, "26"], limit_s=4)
    finally:
        await h.rt.stop()


async def test_sharding_spreads_topics() -> None:
    cfg = RealtimeConfig(**{**FAST.__dict__, "topics_per_socket": 2})
    h = Harness([str(i) for i in range(5)], config=cfg)  # 3 + 5 = 8 topics -> 4 sockets
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])  # one initial resync for all shards
        assert len(h.server.sockets) == 4
        assert sum(len(ws.joined_topics()) for ws in h.server.sockets) == 8
        assert len(h.rt.stats()["shards"]) == 4
    finally:
        await h.rt.stop()


async def test_token_refresh_loop_pushes_token_and_resyncs() -> None:
    clock = BlockingClock(T0)
    h = Harness(["26"], clock=clock)
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        drain(h.sub)
        clock.advance(2 * 3600 + 29 * 60)  # 2h29m: not yet
        await asyncio.sleep(0.05)
        assert h.mints == 1
        clock.advance(60)  # 2h30m: refresh
        await until(lambda: h.mints == 2)
        await until(lambda: h.resyncs == [None, None])
        assert resync_reasons(drain(h.sub)) == ["token_refresh"]
        ws = h.server.sockets[0]
        pushed = [m for m in ws.sent if m["event"] == "access_token"]
        assert len(pushed) == 4 and pushed[0]["payload"]["access_token"] == "tok-2"
        assert h.rt.stats()["token_refreshes"] == 1
        # next refresh is scheduled from the NEW token's mint time
        clock.advance(2 * 3600)
        await asyncio.sleep(0.05)
        assert h.mints == 2
        clock.advance(30 * 60)
        await until(lambda: h.mints == 3)
    finally:
        await h.rt.stop()


async def test_expiry_check_requests_market_resync() -> None:
    clock = FakeClock(T0)
    h = Harness(["26"], clock=clock)
    # check_expiries is pure w.r.t. sockets; drive it directly
    h.rt.books.apply(book(1, expiry=T0 + timedelta(seconds=5)))
    assert h.rt.check_expiries() == []
    clock.advance(6)
    assert h.rt.check_expiries() == [MID]
    assert h.rt.check_expiries() == []
    assert resync_reasons(drain(h.sub)) == ["book_expiry"]


def test_handle_broadcast_parse_failure_requests_resync() -> None:
    h = Harness(["26"])
    h.rt.handle_broadcast(TOPIC, "market_settled", {"settledWith": "YES"})  # ok (mid from topic)
    h.rt.handle_broadcast(f"relationships:violations:{TID}", "violation", {})  # missing id
    ev = drain(h.sub)
    assert isinstance(ev[0], SettlementEvent)
    # A malformed violation is informational: counted, never a (full) resync.
    assert resync_reasons(ev) == []
    assert h.rt.unknown_events["parse_error:relationships:violation"] == 1
    # Market topic parse failure -> that market; user topic -> account-only.
    h.rt.token = make_token()
    h.rt.handle_broadcast(TOPIC, "market_batch", {"books": "bad", "delivery": {"revision": 1}})
    h.rt.handle_broadcast(USER, "position_settled", {})
    assert [(e.market_id, e.reason) for e in drain(h.sub) if isinstance(e, ResyncRequired)] == [
        (MID, "parse_error"), (None, "account_parse_error")]
    assert h.rt._scheduler.pending == 1  # only the market book resync is queued


def test_book_cache_rest_same_version_after_expiry_applies() -> None:
    """Regression: order expiry emits no engine event, so the post-expiry REST book has
    the SAME asOf as the held push. It must replace it (else the expired orders stay in
    our book forever and the expiry refresh repeats every 30 s per market)."""
    c = BookCache(refresh_retry_s=30)
    c.apply(book(10, expiry=T0 + timedelta(seconds=5), received=T0))
    assert c.due_expiry_refreshes(T0 + timedelta(seconds=6)) == [("36", MID)]
    rest = book(10, expiry=None, received=T0 + timedelta(seconds=7))
    rest = rest.model_copy(update={"bids": []})
    applied = c.seed_from_rest([rest], requested_at=T0 + timedelta(seconds=6))
    assert applied == [rest] and c.get("36") is rest
    assert c.due_expiry_refreshes(T0 + timedelta(seconds=60)) == []
    # Same version but the REST request was issued BEFORE the held push: keep the push.
    c.apply(book(11, received=T0 + timedelta(seconds=20)))
    assert c.seed_from_rest([book(11)], requested_at=T0 + timedelta(seconds=19)) == []
    # Older version never applies.
    assert c.seed_from_rest([book(10)], requested_at=T0 + timedelta(seconds=30)) == []


def test_book_cache_expiry_refresh_throttled_when_rest_still_past_expiry() -> None:
    c = BookCache(refresh_retry_s=30, expiry_min_interval_s=0)
    c.apply(book(10, expiry=T0 + timedelta(seconds=5), received=T0))
    assert c.due_expiry_refreshes(T0 + timedelta(seconds=6)) == [("36", MID)]
    # REST (clock skew) still reports the past expiry: retry after 30 s, not every tick.
    c.seed_from_rest([book(10, expiry=T0 + timedelta(seconds=5), received=T0 + timedelta(
        seconds=7))], requested_at=T0 + timedelta(seconds=6))
    assert c.due_expiry_refreshes(T0 + timedelta(seconds=8)) == []
    assert c.due_expiry_refreshes(T0 + timedelta(seconds=37)) == [("36", MID)]
    # A later expiry becomes due as soon as it passes.
    c.apply(book(12, expiry=T0 + timedelta(seconds=40)))
    assert c.due_expiry_refreshes(T0 + timedelta(seconds=41)) == [("36", MID)]


def test_book_cache_expiry_min_interval_per_exchange() -> None:
    """2026-10-02: short-TTL orders made books expire every few seconds (~4 REST
    resyncs/s). At most one expiry refresh per exchange per expiry_min_interval_s."""
    c = BookCache(refresh_retry_s=30, expiry_min_interval_s=30)
    c.apply(book(10, expiry=T0 + timedelta(seconds=5), received=T0))
    assert c.due_expiry_refreshes(T0 + timedelta(seconds=6)) == [("36", MID)]
    c.apply(book(11, expiry=T0 + timedelta(seconds=10)))  # next expiry soon after
    assert c.due_expiry_refreshes(T0 + timedelta(seconds=11)) == []  # throttled
    assert c.due_expiry_refreshes(T0 + timedelta(seconds=36)) == [("36", MID)]


async def test_shard_reconnect_resyncs_only_its_markets() -> None:
    cfg = RealtimeConfig(**{**FAST.__dict__, "topics_per_socket": 4})
    h = Harness([str(i) for i in range(5)], config=cfg)  # shard0: 3 + m0; shard1: m1-m4
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        drain(h.sub)
        shard1_ws = h.server.sockets[1]
        await shard1_ws.close()
        await until(lambda: len(h.server.sockets) == 3 and len(h.resyncs) == 5)
        assert h.resyncs == [None, "1", "2", "3", "4"]
        assert resync_reasons(drain(h.sub)) == ["socket_error", "reconnect"]
    finally:
        await h.rt.stop()


async def test_user_channel_rejoin_is_account_only() -> None:
    h = Harness(["26"])
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        drain(h.sub)
        h.server.sockets[0].push(f"realtime:{USER}", "phx_error", {})
        await until(lambda: h.rt.resync_counts["account_channel_rejoin"] == 1, limit_s=4)
        await asyncio.sleep(0.05)
        assert h.resyncs == [None]
    finally:
        await h.rt.stop()


async def test_dead_background_task_is_reported() -> None:
    h = Harness(["26"])
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])

        async def boom() -> None:
            raise RuntimeError("bug")

        h.rt._tasks.append(h.rt._watch(boom(), "probe"))
        await until(lambda: h.rt.stats()["dead_tasks"] == ["probe"])
    finally:
        await h.rt.stop()


# ----------------------------------------------------------------- add_markets (new listings)


async def test_add_markets_before_start_joins_with_the_rest() -> None:
    h = Harness(["1"])
    assert h.rt.add_markets(["2", "1", "2"]) == ["2"]
    assert h.rt.market_ids == ["1", "2"]
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        assert f"tournament:{TID}:market:2" in h.server.sockets[0].joined_topics()
    finally:
        await h.rt.stop()


async def test_add_markets_joins_on_socket_with_room_then_reads_book() -> None:
    h = Harness(["1"])
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        drain(h.sub)
        assert h.rt.add_markets(["9"]) == ["9"]
        assert h.rt.add_markets(["9"]) == []  # idempotent
        topic = f"tournament:{TID}:market:9"
        ws = h.server.sockets[0]
        await until(lambda: h.resyncs == [None, "9"])  # book read AFTER the join reply
        assert ws.joined_topics().count(topic) == 1 and len(h.server.sockets) == 1
        assert h.rt.shards[0].join_status[topic] == "ok"
        assert resync_reasons(drain(h.sub)) == ["channel_rejoin"]
        assert topic in h.rt.topic_states
        # a later reconnect of that socket rejoins the new topic too
        await ws.close()
        await until(lambda: len(h.server.sockets) == 2)
        await until(lambda: topic in h.server.sockets[1].joined_topics())
    finally:
        await h.rt.stop()


async def test_add_markets_opens_new_socket_when_full() -> None:
    cfg = RealtimeConfig(**{**FAST.__dict__, "topics_per_socket": 4})
    h = Harness(["1"], config=cfg)  # 3 + 1 = 4 topics: socket 0 is full
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        assert h.rt.add_markets(["7", "8"]) == ["7", "8"]
        await until(lambda: len(h.server.sockets) == 2)
        await until(lambda: sorted(m for m in h.resyncs if m) == ["7", "8"])
        assert h.server.sockets[1].joined_topics() == [f"tournament:{TID}:market:7",
                                                       f"tournament:{TID}:market:8"]
        assert len(h.rt.shards) == 2 and not h.rt.dead_tasks
    finally:
        await h.rt.stop()


def test_parse_book_rest_shape() -> None:
    b = parse_book(raw_book(expiry="2026-10-01T16:30:00Z"), MID, T0, origin="rest")
    assert b.origin == "rest" and b.next_expiry_at == datetime(2026, 10, 1, 16, 30, tzinfo=UTC)


# --------------------------------------------------------------------------------------
# Live smoke test (logger key). Run: SIGCUP_LIVE_TESTS=1 pytest -m live -s
# Budget: 1 token mint (write) + <= 5 market-list reads.
# --------------------------------------------------------------------------------------

LIVE_TID = "bda92870-621e-47b0-bc3c-3602c5c26f55"


async def _live_market_ids(base: str, key: str) -> list[str]:
    import httpx

    ids: list[str] = []
    cursor: str | None = None
    async with httpx.AsyncClient(timeout=20) as c:
        for _ in range(5):
            params: dict[str, Any] = {"tournamentId": LIVE_TID, "limit": 100}
            if cursor:
                params["cursor"] = cursor
            r = await c.get(f"{base}/markets", params=params,
                            headers={"Authorization": f"Bearer {key}"})
            r.raise_for_status()
            body = r.json()
            ids += [str(m["id"]) for m in body["data"]]
            pag = body.get("pagination") or {}
            cursor = pag.get("nextCursor")
            if not pag.get("hasMore") or not cursor:
                break
    return ids


async def _live_run(token: TokenInfo, markets: list[str], per_socket: int,
                    seconds: float) -> dict[str, Any]:
    import os

    bus = EventBus()
    resyncs: list[str | None] = []

    async def mint() -> TokenInfo:
        return token

    async def resync(mid: str | None) -> None:
        resyncs.append(mid)

    cfg = RealtimeConfig(topics_per_socket=per_socket,
                         join_rate_per_s=float(os.environ.get("SIGCUP_RT_JOIN_RATE", "20")))
    rt = SigRealtime(bus=bus, mint_token=mint, resync=resync, tournament_id=LIVE_TID,
                     market_ids=markets, config=cfg)
    await rt.start()
    try:
        await asyncio.sleep(seconds)
        st = rt.stats()
        errors: dict[str, Any] = {}
        for sh in rt.shards:
            errors.update(dict(itertools_islice(sh.join_errors.items(), 5)))
        return {
            "sockets": len(rt.shards),
            "joined": sum(s["joined"] for s in st["shards"]),
            "pending": sum(s["join_pending"] for s in st["shards"]),
            "errors": sum(s["join_error"] for s in st["shards"]),
            "error_sample": errors,
            "connected": st["connected"],
            "connects": [s["connects"] for s in st["shards"]],
            "events": st["events"],
            "unknown": st["unknown_events"],
            "resyncs": st["resyncs"],
            "books": st["books"],
        }
    finally:
        await rt.stop()


def itertools_islice(it: Any, n: int) -> Any:
    import itertools

    return itertools.islice(it, n)


@pytest.mark.live
async def test_live_realtime_smoke() -> None:
    import os

    if os.environ.get("SIGCUP_LIVE_TESTS") != "1":
        pytest.skip("set SIGCUP_LIVE_TESTS=1")
    from sigcup.clients.sig_realtime import mint_token_via_httpx
    from sigcup.core.config import load_settings
    from sigcup.core.models import KeyName

    settings = load_settings()
    key = settings.sig_key(KeyName.LOGGER).get_secret_value()
    base = settings.sig_base_url
    token = await mint_token_via_httpx(base, key)
    print("\nTOKEN ok; expires_at", token.expires_at.isoformat(), "user channel present:",
          token.user_channel.startswith("user:"), "host:", token.supabase_url.split("//")[-1])
    markets = await _live_market_ids(base, key)
    print("MARKETS", len(markets))
    assert markets

    small = await _live_run(token, markets[:5], per_socket=60, seconds=20)
    print("SMALL", json.dumps(small, default=str))
    assert small["joined"] == 8, small

    # Finding 2026-10-01: a single socket caps at 100 channels, so shard (default 60).
    sharded = await _live_run(token, markets, per_socket=60, seconds=40)
    print("ALL_SHARDED_60", json.dumps(sharded, default=str))
    assert sharded["joined"] == len(markets) + 3, sharded


# --------------------------------------------------------------------------------------
# 2026-10-02: stale phx_close after a join timeout, and feed health
# --------------------------------------------------------------------------------------


async def test_close_of_a_superseded_join_is_not_a_channel_error() -> None:
    """A join that times out is sent again; the server then closes the FIRST channel
    instance with a phx_close carrying the old join ref. Treating that as an error of
    the live channel rejoined (and REST-read the book of) each such topic every 60 s
    forever (logs 10-01 17:30 UTC; 462-1,509 channel_rejoin resyncs an hour on 10-02)."""
    cfg = RealtimeConfig(**{**FAST.__dict__, "join_timeout_s": 0.05,
                            "join_retry_max_s": 0.05})
    h = Harness(["26"], config=cfg)
    h.server.hold.add(TOPIC)
    await h.rt.start()
    try:
        shard = h.rt.shards[0]
        await until(lambda: shard.join_status[TOPIC] == "ok")
        await until(lambda: h.resyncs == [None, "26"])  # the rejoin reads the book once
        ws = h.server.sockets[0]
        old_ref = h.server.held[0]
        joins = len(ws.joined_topics())

        def push_close(ref: str | None, join_ref: str | None = None) -> None:
            ws.inbox.put_nowait(json.dumps({"topic": f"realtime:{TOPIC}", "event": "phx_close",
                                            "payload": {}, "ref": ref, "join_ref": join_ref}))

        push_close(old_ref, old_ref)  # Phoenix: ref == join_ref == the OLD join
        await until(lambda: shard.stale_closes == 1)
        push_close(None)  # same close without refs: still inside the superseded window
        await until(lambda: shard.stale_closes == 2)
        await asyncio.sleep(0.2)
        assert shard.join_status[TOPIC] == "ok" and len(ws.joined_topics()) == joins
        assert h.resyncs == [None, "26"]
        assert h.rt.feed_health()["stale_closes_ignored"] == 2
        # A close of the LIVE instance (its own join ref) is still an error -> rejoin.
        push_close(shard._topic_join_ref[TOPIC])
        await until(lambda: h.resyncs == [None, "26", "26"])
        # ... and so is a ref-less close once no superseded join is outstanding.
        await until(lambda: shard.join_status[TOPIC] == "ok")
        push_close(None)
        await until(lambda: h.resyncs == [None, "26", "26", "26"])
        assert shard.stale_closes == 2
    finally:
        await h.rt.stop()


def test_decode_frame_keeps_join_ref() -> None:
    m = decode_frame(json.dumps({"topic": f"realtime:{TOPIC}", "event": "phx_close",
                                 "payload": {}, "ref": "7", "join_ref": 7}))
    assert m is not None and m.ref == "7" and m.join_ref == "7"
    m = decode_frame(encode_frame(TOPIC, "phx_join", {}, "3"))
    assert m is not None and m.join_ref is None


async def test_feed_health_goes_unhealthy_when_connected_but_silent() -> None:
    """2026-10-02 08:30-10:25 UTC: every socket up, every join OK, zero broadcasts while
    the markets traded; ``connected`` said true the whole time."""
    h = Harness(["26"])
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        ws = h.server.sockets[0]
        fh = h.rt.feed_health()
        assert fh["sockets_connected"] and fh["delivering"] and fh["healthy"]
        assert fh["last_broadcast_age_s"] is None and fh["topics_joined"] == 4
        h.clock.advance(301)
        fh = h.rt.feed_health()
        assert fh["sockets_connected"] and not fh["delivering"] and not fh["healthy"]
        assert fh["silent_for_s"] == 301.0 and fh["events_total"] == {}
        assert h.rt.stats()["connected"] is True and h.rt.stats()["feed"]["healthy"] is False
        # A batch arrives, but its trade is ~5 minutes old: delivering, yet lagging.
        ws.broadcast(TOPIC, "market_batch", market_batch(1, 0, books=[raw_book(seq=10)],
                                                         trades=[raw_trade(9)]))
        ws.broadcast("leaderboard:all", "tick", {"at": "x"})
        await until(lambda: h.rt.event_counts["tick"] == 1)
        fh = h.rt.feed_health()
        assert fh["delivering"] and fh["lagging"] and not fh["healthy"]
        assert fh["last_trade_lag_s"] == pytest.approx(300.1)
        assert fh["events_total"] == {"leaderboard:tick": 1, "tournament:market_batch": 1}
        assert fh["events_recent"] == fh["events_total"]
        assert fh["trades_received"] == 1 and fh["books_received"] == 1
        assert fh["last_age_s_by_event"]["tournament:market_batch"] == 0.0
        # An on-time batch clears the lag.
        h.clock.advance(10)
        fresh = dict(raw_trade(11), executedAt=(h.clock.now()
                                                - timedelta(seconds=1)).isoformat())
        ws.broadcast(TOPIC, "market_batch", market_batch(2, 1, trades=[fresh]))
        await until(lambda: h.rt.trades_received == 2)
        fh = h.rt.feed_health()
        assert fh["healthy"] and fh["last_trade_lag_s"] == pytest.approx(1.0)
        # Silence again: totals stay, the recent window empties.
        h.clock.advance(301)
        fh = h.rt.feed_health()
        assert not fh["delivering"] and fh["events_recent"] == {}
        assert fh["events_total"]["tournament:market_batch"] == 2
        assert fh["last_broadcast_age_s"] == 301.0
    finally:
        await h.rt.stop()


async def test_gap_batch_trades_reach_the_bus() -> None:
    h = Harness(["26"])
    await h.rt.start()
    try:
        await until(lambda: h.resyncs == [None])
        drain(h.sub)
        ws = h.server.sockets[0]
        ws.broadcast(TOPIC, "market_batch", market_batch(1, 0, trades=[raw_trade(9)]))
        ws.broadcast(TOPIC, "market_batch", market_batch(5, 4, trades=[raw_trade(12)]))
        await until(lambda: h.resyncs == [None, "26"])
        ev = drain(h.sub)
        assert [e.trade.trade_id for e in ev if isinstance(e, TradeEvent)] == ["9", "12"]
        assert resync_reasons(ev) == ["gap"]
    finally:
        await h.rt.stop()


def test_parse_book_fast_path_equals_validated_book() -> None:
    """10-05: parse_book builds OrderBook without re-validating every level; the result
    must equal a fully validated OrderBook built from the same data."""
    from datetime import UTC, datetime

    from sigcup.clients.realtime_protocol import parse_book
    from sigcup.core.models import OrderBook

    now = datetime(2026, 10, 5, 6, 0, tzinfo=UTC)
    raw = {"exchangeId": 963, "marketId": "274",
           "bids": [{"price": "0.09", "quantity": 100}, {"price": 0.1, "quantity": 5}],
           "asks": [{"price": 0.2, "quantity": 7}, {"price": 0.105, "quantity": 3}],
           "asOf": {"sequence": 12, "at": "2026-10-05T05:59:59Z"},
           "nextExpiryAt": None}
    fast = parse_book(raw, "274", now)
    slow = OrderBook.model_validate(fast.model_dump())
    assert fast == slow
    assert fast.exchange_id == "963" and fast.best_bid == 0.1 and fast.best_ask == 0.105
    assert fast.as_of is not None and fast.as_of.sequence == 12
    assert fast.origin == "realtime" and fast.received_at == now


def test_fast_book_level_equals_validated_and_is_frozen() -> None:
    """10-06: ``_level`` skips pydantic's constructor; it must behave like a real one."""
    import pytest
    from pydantic import ValidationError

    from sigcup.clients.realtime_protocol import _level
    from sigcup.core.models import BookLevel

    lv = _level(0.5, 10.0)
    assert lv == BookLevel(price=0.5, quantity=10.0)
    assert lv.model_dump() == {"price": 0.5, "quantity": 10.0}
    assert hash(lv) == hash(BookLevel(price=0.5, quantity=10.0))
    with pytest.raises(ValidationError):
        lv.price = 1.0  # type: ignore[misc]
