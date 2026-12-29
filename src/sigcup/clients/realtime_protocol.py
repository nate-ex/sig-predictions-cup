"""Pure (I/O-free) logic for SIG Realtime: token parsing, Phoenix frames, revision
tracking, and payload parsing into ``core.models`` events.

Everything here is deterministic and unit-tested; ``sig_realtime.py`` wires it to
sockets, the bus, and the clock.

Source of truth: ``docs/api-1.json`` -> ``info.description`` (Realtime) and the
``POST /realtime/token`` description.

Revision rules (per topic, exactly as the docs' reference handler):
1. A batch's ``books`` are applied by ``asOf`` FIRST, even on duplicates (caller does it).
2. ``resyncRequired``: advance the last revision if newer, then resync. Arrays are not
   consumed (a compact one has none; a truncated one is incomplete).
3. ``revision <= last``: duplicate -> ignore arrays.
4. ``previousRevision > last``: gap -> accept revision, resync.
5. Otherwise accept and advance.
6. A trade with ``sequence is None`` -> resync that market (trades before it are emitted,
   trades from it onward are not).
7. Trades are immutable facts with a unique ``id``: the trades a GAP or ``resyncRequired``
   batch does carry are still emitted (the resync is requested as well). Until
   2026-10-02 they were dropped, which lost every print of a batch that followed a missed
   one while SIG's delivery was degraded. ``marketSettled``/``bookDirty`` stay unconsumed
   on those batches (the REST resync covers them). Duplicates emit nothing, and neither
   does a ``resyncRequired`` batch that does not advance the revision (a retried send).

Fill side assumption (realtime ``fills[]`` documents no ``side``):
- an explicit ``side`` / ``outcomeSide`` field wins if SIG sends one;
- else a NEGATIVE quantity means NO (REST fills are outcome-signed; we assume the same
  convention if a sign shows up);
- else the injected ``order_side_lookup(order_id)`` (executor's order records);
- else, if the fill names an ``orderId`` (typically: our order's ack has not been
  processed yet, SIG answers slowly under load), the raw fill is returned in
  ``AccountBatchResult.unattributed`` so the caller can PARK it until the order id is
  known (``sig_realtime.SigRealtime`` flushes it, or requests a resync after a timeout);
- else the side is unknown: the fill is NOT emitted and an account resync is requested
  so the REST fills (which carry ``side``) settle it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, SecretStr

from sigcup.core.models import (
    BookLevel,
    BookVersion,
    CollateralChangeEvent,
    Fill,
    OrderBook,
    OrderUpdateEvent,
    SettlementEvent,
    Side,
    Trade,
    ViolationEvent,
)

# --------------------------------------------------------------------------------------
# Topics and resync reasons
# --------------------------------------------------------------------------------------

PHX_TOPIC_PREFIX = "realtime:"
PHOENIX_TOPIC = "phoenix"

LEADERBOARD_TOPIC = "leaderboard:all"


def market_topic(tournament_id: str, market_id: str) -> str:
    return f"tournament:{tournament_id}:market:{market_id}"


def violations_topic(tournament_id: str) -> str:
    return f"relationships:violations:{tournament_id}"


def market_id_from_topic(topic: str) -> str | None:
    """``tournament:{tid}:market:{mid}`` -> ``mid``; anything else -> None."""
    parts = topic.split(":")
    if len(parts) == 4 and parts[0] == "tournament" and parts[2] == "market":
        return parts[3]
    return None


class ResyncReason(StrEnum):
    """``ResyncRequired.reason`` values. Reasons prefixed ``account_`` only need account
    reconciliation (orders/positions/fills), not books."""

    INITIAL_SUBSCRIBE = "initial_subscribe"
    RECONNECT = "reconnect"
    TOKEN_REFRESH = "token_refresh"
    SOCKET_ERROR = "socket_error"
    CHANNEL_REJOIN = "channel_rejoin"
    GAP = "gap"
    RESYNC_REQUIRED = "resync_required"
    NULL_TRADE_SEQUENCE = "null_trade_sequence"
    MISSING_DELIVERY = "missing_delivery"
    BOOK_DIRTY_WITHOUT_BOOK = "book_dirty_without_book"
    BOOK_EXPIRY = "book_expiry"
    # The feed is connected but SIG delivers nothing (2026-10-02): books whose bulk
    # top-of-book quote differs from the held book are re-read over REST.
    FEED_SILENT = "feed_silent"
    PARSE_ERROR = "parse_error"
    ACCOUNT_GAP = "account_gap"
    ACCOUNT_RESYNC_REQUIRED = "account_resync_required"
    ACCOUNT_FILL_SIDE_UNKNOWN = "account_fill_side_unknown"
    ACCOUNT_PARSE_ERROR = "account_parse_error"
    ACCOUNT_CHANNEL_REJOIN = "account_channel_rejoin"


def is_account_reason(reason: str) -> bool:
    """Account-only resyncs need order/position/fill reconciliation, NOT book reads."""
    return str(reason).startswith("account_")


# --------------------------------------------------------------------------------------
# Token
# --------------------------------------------------------------------------------------


class TokenInfo(BaseModel):
    """Result of ``POST /realtime/token``. Secrets are SecretStr so they never log."""

    model_config = ConfigDict(frozen=True)

    token: SecretStr
    expires_at: datetime
    supabase_url: str
    anon_key: SecretStr
    user_channel: str  # "user:<profile_id>"
    minted_at: datetime

    @property
    def profile_id(self) -> str:
        return self.user_channel.split(":", 1)[1]


def parse_token_response(body: Mapping[str, Any], minted_at: datetime) -> TokenInfo:
    channels = body.get("channels") or {}
    return TokenInfo(
        token=SecretStr(str(body["token"])),
        expires_at=parse_ts(body["expiresAt"]),
        supabase_url=str(body["supabaseUrl"]).rstrip("/"),
        anon_key=SecretStr(str(body["anonKey"])),
        user_channel=str(channels["user"]),
        minted_at=minted_at,
    )


def next_refresh_at(
    token: TokenInfo,
    refresh_after: timedelta = timedelta(hours=2, minutes=30),
    min_margin: timedelta = timedelta(minutes=15),
) -> datetime:
    """Refresh at minted_at + 2.5 h, but never later than ``min_margin`` before expiry."""
    return min(token.minted_at + refresh_after, token.expires_at - min_margin)


def websocket_url(supabase_url: str, anon_key: str) -> str:
    """Supabase Realtime Phoenix endpoint (protocol vsn 1.0.0, JSON object frames)."""
    base = supabase_url.rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base[len("https://") :]
    elif base.startswith("http://"):
        base = "ws://" + base[len("http://") :]
    return f"{base}/realtime/v1/websocket?apikey={anon_key}&vsn=1.0.0"


# --------------------------------------------------------------------------------------
# Phoenix frames (vsn 1.0.0)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PhxMessage:
    topic: str  # without the "realtime:" prefix (except "phoenix")
    event: str
    payload: dict[str, Any]
    ref: str | None
    # Join ref of the channel INSTANCE the frame belongs to. A ``phx_close``/``phx_error``
    # carries the join ref of the instance being closed (also as ``ref``).
    join_ref: str | None = None


def encode_frame(topic: str, event: str, payload: Mapping[str, Any], ref: str | None,
                 join_ref: str | None = None) -> str:
    full_topic = topic if topic == PHOENIX_TOPIC else PHX_TOPIC_PREFIX + topic
    frame: dict[str, Any] = {"topic": full_topic, "event": event, "payload": dict(payload),
                             "ref": ref}
    if join_ref is not None:
        frame["join_ref"] = join_ref
    return json.dumps(frame, separators=(",", ":"))


def join_payload(access_token: str) -> dict[str, Any]:
    return {
        "config": {
            "broadcast": {"ack": False, "self": False},
            "presence": {"key": "", "enabled": False},
            "postgres_changes": [],
            "private": True,
        },
        "access_token": access_token,
    }


def decode_frame(raw: str | bytes) -> PhxMessage | None:
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict):
        return None
    topic = str(obj.get("topic", ""))
    if topic.startswith(PHX_TOPIC_PREFIX):
        topic = topic[len(PHX_TOPIC_PREFIX) :]
    payload = obj.get("payload")
    ref = obj.get("ref")
    join_ref = obj.get("join_ref")
    return PhxMessage(
        topic=topic,
        event=str(obj.get("event", "")),
        payload=payload if isinstance(payload, dict) else {},
        ref=None if ref is None else str(ref),
        join_ref=None if join_ref is None else str(join_ref),
    )


# --------------------------------------------------------------------------------------
# Revision tracking
# --------------------------------------------------------------------------------------


class Verdict(StrEnum):
    ACCEPT = "accept"
    DUPLICATE = "duplicate"
    GAP = "gap"  # accepted (revision advanced) but a batch was missed -> resync
    RESYNC_REQUIRED = "resync_required"
    MISSING_DELIVERY = "missing_delivery"  # no parsable delivery block -> resync


def _opt_int(v: Any) -> int | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def assess_delivery(
    last_revision: int | None, delivery: Any, resync_required: bool
) -> tuple[int | None, Verdict]:
    """Pure revision rule. Returns ``(new_last_revision, verdict)``."""
    revision = _opt_int(delivery.get("revision")) if isinstance(delivery, dict) else None
    previous = _opt_int(delivery.get("previousRevision")) if isinstance(delivery, dict) else None
    if resync_required:
        if revision is not None and (last_revision is None or revision > last_revision):
            return revision, Verdict.RESYNC_REQUIRED
        return last_revision, Verdict.RESYNC_REQUIRED
    if revision is None:
        return last_revision, Verdict.MISSING_DELIVERY
    if last_revision is not None and revision <= last_revision:
        return last_revision, Verdict.DUPLICATE
    missed = last_revision is not None and previous is not None and previous > last_revision
    return revision, (Verdict.GAP if missed else Verdict.ACCEPT)


@dataclass
class TopicState:
    """Per-topic revision state + health counters."""

    topic: str
    last_revision: int | None = None
    last_message_at: datetime | None = None
    batches: int = 0
    accepted: int = 0
    duplicates: int = 0
    gaps: int = 0
    resync_required: int = 0
    missing_delivery: int = 0

    def observe(self, delivery: Any, resync_required: bool, now: datetime) -> Verdict:
        self.last_message_at = now
        self.batches += 1
        self.last_revision, verdict = assess_delivery(
            self.last_revision, delivery, resync_required
        )
        if verdict is Verdict.ACCEPT:
            self.accepted += 1
        elif verdict is Verdict.DUPLICATE:
            self.duplicates += 1
        elif verdict is Verdict.GAP:
            self.accepted += 1
            self.gaps += 1
        elif verdict is Verdict.RESYNC_REQUIRED:
            self.resync_required += 1
        else:
            self.missing_delivery += 1
        return verdict

    def reset(self) -> None:
        """Forget the revision (used after a reconnect, which forces a full resync)."""
        self.last_revision = None

    def stats(self) -> dict[str, Any]:
        return {
            "last_revision": self.last_revision,
            "last_message_at": self.last_message_at.isoformat() if self.last_message_at else None,
            "batches": self.batches,
            "accepted": self.accepted,
            "duplicates": self.duplicates,
            "gaps": self.gaps,
            "resync_required": self.resync_required,
            "missing_delivery": self.missing_delivery,
        }


# --------------------------------------------------------------------------------------
# Field parsers
# --------------------------------------------------------------------------------------


def parse_ts(v: Any) -> datetime:
    if isinstance(v, datetime):
        dt = v
    else:
        s = str(v).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _opt_ts(v: Any) -> datetime | None:
    return None if v is None else parse_ts(v)


def _opt_float(v: Any) -> float | None:
    return None if v is None else float(v)


def _id(v: Any) -> str:
    if v is None:
        raise ValueError("missing id")
    return str(v)


_LEVEL_FIELDS = frozenset({"price", "quantity"})
_new = object.__new__
_set = object.__setattr__


def _level(price: float, quantity: float) -> BookLevel:
    """A BookLevel built the way ``model_construct`` does, without its per-call overhead
    (2.6x faster; equal to a validated BookLevel and still frozen). Pushed books carry
    every level of every market: building levels was ~40% of the app's main thread
    (10-06 04:04 UTC py-spy profile of the live app)."""
    lv = _new(BookLevel)
    _set(lv, "__dict__", {"price": price, "quantity": quantity})
    _set(lv, "__pydantic_fields_set__", _LEVEL_FIELDS)
    _set(lv, "__pydantic_extra__", None)
    _set(lv, "__pydantic_private__", None)
    return lv


def _levels(raw: Any, descending: bool) -> list[BookLevel]:
    # No per-level validation (both fields are already floats); see ``_level``.
    levels = [_level(float(lv["price"]), float(lv["quantity"])) for lv in (raw or [])]
    levels.sort(key=lambda lv: lv.price, reverse=descending)
    return levels


def parse_book(raw: Mapping[str, Any], market_id: str, received_at: datetime,
               origin: str = "realtime") -> OrderBook:
    """A pushed (or REST) per-exchange book -> OrderBook (YES-normalized levels)."""
    as_of_raw = raw.get("asOf")
    as_of = (
        BookVersion(sequence=int(as_of_raw["sequence"]), at=parse_ts(as_of_raw["at"]))
        if isinstance(as_of_raw, dict)
        else None
    )
    # model_construct (every field set, all already typed; OrderBook has no validators):
    # OrderBook(...) re-validated every level of both sides, ~40% of the app's main
    # thread once SIG's feed delivered again (10-05 01:55 ET py-spy profile), which
    # starved the event loop until DB saves timed out and orders were refused.
    return OrderBook.model_construct(
        exchange_id=_id(raw.get("exchangeId")),
        market_id=str(raw.get("marketId") or market_id),
        bids=_levels(raw.get("bids"), descending=True),
        asks=_levels(raw.get("asks"), descending=False),
        as_of=as_of,
        next_expiry_at=_opt_ts(raw.get("nextExpiryAt")),
        received_at=received_at,
        origin="rest" if origin == "rest" else "mock" if origin == "mock" else "realtime",
    )


def parse_trade(raw: Mapping[str, Any], market_id: str) -> Trade:
    seq = raw.get("sequence")
    tid = raw.get("id")
    return Trade(
        trade_id=None if tid is None else str(tid),
        sequence=None if seq is None else int(seq),
        exchange_id=_id(raw.get("exchangeId")),
        market_id=str(raw.get("marketId") or market_id),
        price=float(raw["price"]),
        quantity=float(raw["quantity"]),
        executed_at=parse_ts(raw["executedAt"]),
    )


def parse_market_settled(raw: Mapping[str, Any], market_id: str) -> SettlementEvent:
    return SettlementEvent(
        market_id=str(raw.get("marketId") or market_id),
        exchange_id=None if raw.get("exchangeId") is None else str(raw["exchangeId"]),
        settled_with=None if raw.get("settledWith") is None else str(raw["settledWith"]),
        raw=dict(raw),
    )


def parse_settlement(raw: Mapping[str, Any]) -> SettlementEvent:
    """``account_batch.settlements[]`` item or individual ``position_settled``."""
    outcome = raw.get("settlementOutcome")
    return SettlementEvent(
        market_id=_id(raw.get("marketId")),
        exchange_id=None if raw.get("exchangeId") is None else str(raw["exchangeId"]),
        settled_with=None if outcome is None else str(outcome),
        payout=_opt_float(raw.get("payout")),
        raw=dict(raw),
    )


def parse_refund(raw: Mapping[str, Any]) -> SettlementEvent:
    """``account_batch.refunds[]`` item or individual ``refund``."""
    return SettlementEvent(
        market_id=_id(raw.get("marketId")),
        exchange_id=None if raw.get("exchangeId") is None else str(raw["exchangeId"]),
        settled_with="REFUND",
        payout=_opt_float(raw.get("refundAmount")),
        raw=dict(raw),
    )


def parse_order_update(raw: Mapping[str, Any]) -> OrderUpdateEvent:
    return OrderUpdateEvent(
        order_id=_id(raw.get("orderId")),
        exchange_id=_id(raw.get("exchangeId")),
        market_id=_id(raw.get("marketId")),
        open=bool(raw["open"]),
        quantity_traded=float(raw.get("quantityTraded") or 0.0),
        total_cost=float(raw.get("totalCost") or 0.0),
        latest_trade_price=_opt_float(raw.get("latestTradePrice")),
        at=_opt_ts(raw.get("at")),
    )


def parse_collateral(raw: Mapping[str, Any]) -> CollateralChangeEvent:
    comp = raw.get("componentId")
    return CollateralChangeEvent(
        delta=float(raw["delta"]),
        outstanding_advance_after=float(raw.get("outstandingAdvanceAfter") or 0.0),
        component_id=None if comp is None else str(comp),
    )


def parse_violation(raw: Mapping[str, Any]) -> ViolationEvent:
    return ViolationEvent(
        relationship_id=_id(raw.get("relationshipId")),
        violation_amount=float(raw.get("violationAmount") or 0.0),
        payload=dict(raw),
    )


OrderSideLookup = Callable[[str], Side | None]


def fill_side(raw: Mapping[str, Any], lookup: OrderSideLookup | None) -> Side | None:
    """Derive a realtime fill's side (see module docstring for the precedence)."""
    for key in ("side", "outcomeSide"):
        v = raw.get(key)
        if isinstance(v, str) and v.lower() in ("yes", "no"):
            return Side(v.lower())
    qty = raw.get("quantity")
    if qty is not None and float(qty) < 0:
        return Side.NO
    order_id = raw.get("orderId")
    if lookup is not None and order_id is not None:
        return lookup(str(order_id))
    return None


def parse_fill(raw: Mapping[str, Any], side: Side) -> Fill:
    fid = raw.get("id")
    oid = raw.get("orderId")
    return Fill(
        fill_id=None if fid is None else str(fid),
        order_id=None if oid is None else str(oid),
        exchange_id=_id(raw.get("exchangeId")),
        market_id=_id(raw.get("marketId")),
        side=side,
        price=float(raw["price"]),
        quantity=abs(float(raw["quantity"])),
        executed_at=parse_ts(raw.get("executedAt") or raw.get("filledAt")),
        origin="realtime",
    )


# --------------------------------------------------------------------------------------
# Batch processing
# --------------------------------------------------------------------------------------


@dataclass
class MarketBatchResult:
    verdict: Verdict
    books: list[OrderBook] = field(default_factory=list)
    trades: list[Trade] = field(default_factory=list)
    settlements: list[SettlementEvent] = field(default_factory=list)
    resync_reasons: list[ResyncReason] = field(default_factory=list)


_VERDICT_RESYNC = {
    Verdict.GAP: ResyncReason.GAP,
    Verdict.RESYNC_REQUIRED: ResyncReason.RESYNC_REQUIRED,
    Verdict.MISSING_DELIVERY: ResyncReason.MISSING_DELIVERY,
}


def process_market_batch(
    state: TopicState, payload: Mapping[str, Any], market_id: str, received_at: datetime
) -> MarketBatchResult:
    """Apply the revision rules to one ``market_batch``. Books are always parsed (the
    caller applies them by ``asOf`` first); arrays only when the batch is consumable."""
    books: list[OrderBook] = []
    resync: list[ResyncReason] = []
    for raw in payload.get("books") or []:
        try:
            books.append(parse_book(raw, market_id, received_at))
        except (KeyError, TypeError, ValueError):
            resync.append(ResyncReason.PARSE_ERROR)

    before = state.last_revision
    verdict = state.observe(payload.get("delivery"), bool(payload.get("resyncRequired")),
                            received_at)
    result = MarketBatchResult(verdict=verdict, books=books, resync_reasons=resync)
    if verdict in _VERDICT_RESYNC:
        resync.append(_VERDICT_RESYNC[verdict])
    # A resyncRequired batch at or below the last revision is a retried send: its trades
    # were (or will be) delivered by the batch that advanced the revision.
    repeated = verdict is Verdict.RESYNC_REQUIRED and state.last_revision == before
    if verdict is Verdict.DUPLICATE or repeated:
        return result
    try:
        for raw in payload.get("trades") or []:
            if raw.get("sequence") is None:
                resync.append(ResyncReason.NULL_TRADE_SEQUENCE)
                break
            result.trades.append(parse_trade(raw, market_id))
    except (KeyError, TypeError, ValueError):
        resync.append(ResyncReason.PARSE_ERROR)
    # Docs: on resyncRequired or a gap, refetch before acting. The trades above are
    # facts (rule 7); the invalidation arrays are left to the REST resync.
    if verdict not in (Verdict.ACCEPT, Verdict.MISSING_DELIVERY):
        return result

    try:
        for raw in payload.get("marketSettled") or []:
            result.settlements.append(parse_market_settled(raw, market_id))
        named = {b.exchange_id for b in books}
        for raw in payload.get("bookDirty") or []:
            if str(raw.get("exchangeId")) not in named:
                resync.append(ResyncReason.BOOK_DIRTY_WITHOUT_BOOK)
                break
    except (KeyError, TypeError, ValueError):
        resync.append(ResyncReason.PARSE_ERROR)
    return result


@dataclass
class AccountBatchResult:
    verdict: Verdict
    fills: list[Fill] = field(default_factory=list)
    order_updates: list[OrderUpdateEvent] = field(default_factory=list)
    settlements: list[SettlementEvent] = field(default_factory=list)
    collateral: list[CollateralChangeEvent] = field(default_factory=list)
    skipped_foreign: int = 0  # items from another tournament
    # Fills whose side could not be attributed yet but that name an orderId (raw items;
    # the caller parks them until the order id is known).
    unattributed: list[dict[str, Any]] = field(default_factory=list)
    resync_reasons: list[ResyncReason] = field(default_factory=list)


_ACCOUNT_RESYNC = {
    Verdict.GAP: ResyncReason.ACCOUNT_GAP,
    Verdict.RESYNC_REQUIRED: ResyncReason.ACCOUNT_RESYNC_REQUIRED,
    Verdict.MISSING_DELIVERY: ResyncReason.ACCOUNT_GAP,
}


def _ours(item: Mapping[str, Any], tournament_id: str | None) -> bool:
    tid = item.get("tournamentId")
    return tournament_id is None or tid is None or str(tid) == tournament_id


def process_account_batch(
    state: TopicState,
    payload: Mapping[str, Any],
    tournament_id: str | None,
    received_at: datetime,
    order_side_lookup: OrderSideLookup | None = None,
) -> AccountBatchResult:
    """Revision rules for ``account_batch``. Unlike market trades, account arrays ARE
    emitted on a gap (they are new, and early exposure info is conservative); the gap
    additionally requests an account resync. Duplicates are ignored."""
    verdict = state.observe(payload.get("delivery"), bool(payload.get("resyncRequired")),
                            received_at)
    result = AccountBatchResult(verdict=verdict)
    if verdict in _ACCOUNT_RESYNC:
        result.resync_reasons.append(_ACCOUNT_RESYNC[verdict])
    if verdict is Verdict.DUPLICATE:
        return result

    def keep(item: Mapping[str, Any]) -> bool:
        if _ours(item, tournament_id):
            return True
        result.skipped_foreign += 1
        return False

    def guarded(
        items: Iterable[Mapping[str, Any]], fn: Callable[[Mapping[str, Any]], None]
    ) -> None:
        for item in items:
            if not keep(item):
                continue
            try:
                fn(item)
            except (KeyError, TypeError, ValueError):
                result.resync_reasons.append(ResyncReason.ACCOUNT_PARSE_ERROR)

    def on_fill(item: Mapping[str, Any]) -> None:
        side = fill_side(item, order_side_lookup)
        if side is None and item.get("price") is not None and item.get("orderId") is not None:
            parse_fill(item, Side.YES)  # validate now (raises -> parse-error resync)
            result.unattributed.append(dict(item))
            return
        if side is None or item.get("price") is None:
            result.resync_reasons.append(ResyncReason.ACCOUNT_FILL_SIDE_UNKNOWN)
            return
        result.fills.append(parse_fill(item, side))

    guarded(payload.get("fills") or [], on_fill)
    guarded(payload.get("orderUpdates") or [],
            lambda i: result.order_updates.append(parse_order_update(i)))
    guarded(payload.get("settlements") or [],
            lambda i: result.settlements.append(parse_settlement(i)))
    guarded(payload.get("refunds") or [], lambda i: result.settlements.append(parse_refund(i)))
    guarded(payload.get("collateralChanges") or [],
            lambda i: result.collateral.append(parse_collateral(i)))
    return result
