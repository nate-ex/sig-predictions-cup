"""Executor: the ONLY module (with ops/kill_switch.py) that calls SIG write endpoints.

It never decides whether to trade (that is the RiskManager); it receives an approved
``RiskDecision`` and:

1. builds an ``OrderRecord(status=PENDING)`` and persists it with ``persist_order_now``
   BEFORE anything is sent (if persisting fails, nothing is sent);
2. PAPER mode: marks the record PAPER, releases the reservation, returns (no network);
3. LIVE: re-checks the kill switch (it may have engaged while we were persisting), sends
   with the decision's idempotency key, maps the ``OrderAck`` (canonical fields,
   ``terminalReasonCode``, all economics) into the record and the ExposureBook, persists.

The write client (``clients._sig_write.SigWriteClient``) owns the HTTP retry rules:
same-key retries on 502/5xx/network, a short same-key REQUEST_IN_FLIGHT poll, the 429
penalty box, and the write token bucket (so the executor never consumes tokens itself).
The executor maps its typed outcomes:

- ``OrderAck``                 -> RESTING / FILLED / PARTIAL / CANCELLED / EXPIRED
- ``OrderStatusUnknown``       -> UNKNOWN, reservation KEPT (worst case: it rests),
                                  consecutive-unknown kill counter +1, an early
                                  reconciliation is requested (account-level
                                  ``ResyncRequired``) to resolve it within seconds.
                                  Any definitive outcome resets the counter.
- ``RateLimited``/``LocalRateLimited`` -> REJECTED (nothing placed), no retry.
- ``OrderNotSent`` (connect/pool failure on every attempt) -> REJECTED (nothing placed).
- other ``SigApiError`` (4xx)  -> REJECTED, never retried; 401/403/409 alert CRITICAL.
- anything unexpected          -> UNKNOWN (conservative) + alert.

Latency: the pre-send durable writes (intents + PENDING records) run concurrently, the
SENT status is persisted while the request is in flight, and post-response saves of a
batch run concurrently. The idempotency key is still durably stored before any send.

Batches: one batch key per request, persisted (``batch_bind`` row) with the member keys
before sending. An incomplete batch (503 budget stop, 502, network) or a completed 207
that still has transient (429/5xx) items is retried with the SAME batch key to resume,
bounded by ``ExecutorPolicy.batch_max_calls``. Items that failed terminally in a
completed batch are NOT resubmitted (that needs a new key; the bot decides).

Graceful drain (shutdown, incident 2026-10-01 18:56): ``drain()`` sets ``draining``;
every NEW order/batch/multi-leg is then REJECTED (``SHUTTING_DOWN``, nothing sent) and
the call waits until every execute call already past the gate has finished (sent,
acked and its record saved), or a deadline passes. Cancels stay allowed. A redeploy
that killed the process mid-request left a PENDING row whose order filled at SIG
after the new process had started, which tripped the reconciliation kill.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Protocol

import structlog

from sigcup.clients._sig_write import BatchItemResult, BatchResult, CancelResult, OrderPayload
from sigcup.clients.sig_client import placement_priority
from sigcup.clients.sig_errors import (
    CancelAllIncomplete,
    NotFound,
    OrderStatusUnknown,
    RateLimited,
    RequestInFlight,
    SigApiError,
)
from sigcup.clients.sig_parse import OrderAck
from sigcup.core.bus import EventBus
from sigcup.core.clock import Clock
from sigcup.core.interfaces import Storage
from sigcup.core.models import (
    Action,
    AlertEvent,
    AlertLevel,
    ExecMode,
    MultiLegIntent,
    OrderIntent,
    OrderRecord,
    OrderRecordEvent,
    OrderStatus,
    ResyncRequired,
    RiskDecision,
    Side,
)
from sigcup.core.ratelimit import sig_priority
from sigcup.risk.exposure import EPS, ExposureBook

log = structlog.get_logger(__name__)

MAX_BATCH = 50
MAX_LEGS = 10
RATE_LIMITED = "RATE_LIMITED"
ORDER_STATUS_UNKNOWN = "ORDER_STATUS_UNKNOWN"
SHUTTING_DOWN = "SHUTTING_DOWN"


# ------------------------------------------------------------------------- protocols


class CancelAllClient(Protocol):
    async def cancel_all(
        self,
        tournament_id: str | None = None,
        *,
        exchange_id: str | None = None,
        market_id: str | None = None,
        max_total_s: float = 120.0,
    ) -> int: ...


class WriteClient(CancelAllClient, Protocol):
    """Structural subset of ``SigWriteClient`` (one instance per API key)."""

    async def place_order(self, order: OrderPayload, idempotency_key: uuid.UUID) -> OrderAck: ...

    async def place_batch(
        self, items: Sequence[OrderPayload], idempotency_key: uuid.UUID
    ) -> BatchResult: ...

    async def place_multi_leg(
        self,
        legs: Sequence[OrderPayload],
        idempotency_key: uuid.UUID,
        relationship_constraint: uuid.UUID | None = None,
    ) -> list[OrderAck]: ...

    async def cancel_order(self, order_id: str) -> CancelResult: ...


ExecStorage = Storage
"""``Storage.persist_order_now`` is durable and raises if the DB is down (then we refuse
to send)."""


class UnknownSink(Protocol):
    def record_unknown(self, context: str) -> None: ...

    def record_definitive(self) -> None: ...


class _NullSink:
    def record_unknown(self, context: str) -> None:
        return None

    def record_definitive(self) -> None:
        return None


@dataclass(frozen=True)
class ExecutorPolicy:
    batch_max_calls: int = 3  # place_batch calls (same key) before giving up -> UNKNOWN
    batch_resume_wait_s: float = 1.0
    cancel_max_total_s: float = 30.0  # bot-initiated cancel-all budget
    # Fast unknown resolution: SIG has no "get order by idempotency key" endpoint (the
    # Order schema carries no key/client id), so after any UNKNOWN outcome we ask the
    # Reconciler for an early run (account-level ResyncRequired; it matches UNKNOWN
    # orders to REST open orders by exchange/side/price) instead of waiting for the
    # 5-min timer. Delayed a little so SIG has finished processing; at most one pending.
    unknown_resync: bool = True
    unknown_resync_delay_s: float = 3.0
    # Persist SENT while the request is in flight (so the DB/dashboard stop showing
    # "pending: saved, about to send" for the whole 2-6 s write). Never delays the send;
    # awaited before the record's next save so writes cannot land out of order.
    persist_sent: bool = True
    # A cancel answering NOT_FOUND / already closed (409) for an order we believed
    # RESTING is strong evidence it FILLED (or SIG auto-cancelled it as unfundable after
    # another fill). Ask the Reconciler for an early run (account-level
    # ResyncRequired), at most once per ``closed_resync_min_s``; a request inside that
    # window is served once at its end (2026-10-03).
    closed_resync: bool = True
    closed_resync_min_s: float = 10.0


SleepFn = Callable[[float], Awaitable[None]]


# --------------------------------------------------------------------------- helpers


def ack_fields(ack: OrderAck) -> dict[str, Any]:
    """Map an ``OrderAck`` to ``OrderRecord`` fields (canonical fields as reported)."""
    traded = float(ack.quantity_traded or 0.0)
    if ack.open:
        status = OrderStatus.RESTING
    elif ack.quantity is not None and traded >= ack.quantity - EPS:
        status = OrderStatus.FILLED
    elif (ack.quantity is None and ack.remaining_quantity is not None
          and ack.remaining_quantity <= EPS and traded > EPS):
        status = OrderStatus.FILLED
    elif traded > EPS:
        status = OrderStatus.PARTIAL
    elif ack.terminal_reason_code and "xpir" in ack.terminal_reason_code.lower():
        status = OrderStatus.EXPIRED
    else:
        status = OrderStatus.CANCELLED
    out: dict[str, Any] = {
        "status": status,
        "order_id": ack.order_id,
        "quantity_traded": traded,
        "total_cost": float(ack.total_cost or 0.0),
        "fill_price": ack.fill_price,
        "terminal_reason_code": ack.terminal_reason_code,
        "all_economics": ack.all,
        "remaining_quantity": ack.remaining_quantity,
    }
    if ack.side is not None:
        out["side"] = ack.side
    if ack.action is not None:
        out["action"] = ack.action
    if ack.price is not None:
        out["price"] = ack.price
    if ack.quantity is not None:
        out["quantity"] = ack.quantity
    return out


# -------------------------------------------------------------------------- executor


class Executor:
    def __init__(
        self,
        *,
        clients: Mapping[str, WriteClient],
        storage: ExecStorage,
        book: ExposureBook,
        clock: Clock,
        tournament_id: str | None = None,
        bus: EventBus | None = None,
        unknown_sink: UnknownSink | None = None,
        is_blocked: Callable[[], bool] | None = None,
        policy: ExecutorPolicy | None = None,
        sleep: SleepFn = asyncio.sleep,
    ) -> None:
        self._clients = dict(clients)
        self._storage = storage
        self._book = book
        self._clock = clock
        self._last_forbidden_alert: datetime | None = None
        self.tournament_id = tournament_id
        self._bus = bus
        self._unknown: UnknownSink = unknown_sink or _NullSink()
        self._primary_blocker: Callable[[], bool] = is_blocked or (lambda: False)
        # Extra blockers ORed with the primary one (the risk gateway adds a RiskState
        # check so an unwired / replaced primary blocker can never fail open).
        self._extra_blockers: list[Callable[[], bool]] = []
        self.policy = policy or ExecutorPolicy()
        self._sleep = sleep
        self.in_flight = 0  # HTTP write requests outstanding (kill switch waits on it)
        # Execute calls past the drain gate and not yet returned (persist -> send -> ack
        # -> record saved); ``drain()`` waits for 0.
        self.active = 0
        self.draining = False
        self._by_order_id: dict[str, OrderRecord] = {}
        self._sent_writes: dict[uuid.UUID, asyncio.Task[None]] = {}
        self._resync_task: asyncio.Task[None] | None = None
        self.unknown_resyncs = 0
        self._closed_resync_task: asyncio.Task[None] | None = None
        self._closed_resync_last: datetime | None = None
        self.closed_resyncs = 0
        self.closed_resyncs_skipped = 0  # skipped while the kill switch was active

    def set_unknown_sink(self, sink: UnknownSink) -> None:
        self._unknown = sink

    def set_blocker(self, is_blocked: Callable[[], bool]) -> None:
        self._primary_blocker = is_blocked

    def add_blocker(self, is_blocked: Callable[[], bool]) -> None:
        if is_blocked not in self._extra_blockers:
            self._extra_blockers.append(is_blocked)

    def _is_blocked(self) -> bool:
        """Fail closed: any blocker raising counts as blocked."""
        for fn in (self._primary_blocker, *self._extra_blockers):
            try:
                if fn():
                    return True
            except Exception:
                log.exception("executor.blocker_failed")
                return True
        return False

    # --------------------------------------------------------------- drain

    def start_drain(self) -> None:
        if not self.draining:
            log.warning("executor.drain_started", active=self.active, in_flight=self.in_flight)
        self.draining = True

    async def drain(self, timeout_s: float = 60.0, poll_s: float = 0.05) -> bool:
        """Block new orders and wait until no order call is in progress. Returns True if
        drained, False if ``timeout_s`` passed first (the caller shuts down anyway)."""
        self.start_drain()
        deadline = time.monotonic() + max(0.0, timeout_s)
        while self.active > 0 or self.in_flight > 0:
            if time.monotonic() >= deadline:
                log.error("executor.drain_timeout", active=self.active,
                          in_flight=self.in_flight, timeout_s=timeout_s)
                return False
            await asyncio.sleep(poll_s)
        log.warning("executor.drained")
        return True

    # ------------------------------------------------------------ plumbing

    async def _alert(self, level: AlertLevel, title: str, body: str = "") -> None:
        log.warning("executor.alert", level=level.value, title=title, body=body)
        event = AlertEvent(level=level, title=title, body=body)
        if self._bus is not None:
            await self._bus.publish(event)
        try:
            await self._storage.record_event(event)
        except Exception:
            log.exception("executor.alert_store_failed")

    async def _save(self, record: OrderRecord) -> OrderRecord:
        pending = self._sent_writes.pop(record.idempotency_key, None)
        if pending is not None:  # the SENT row must land before this one
            try:
                await pending
            except Exception:
                pass  # already logged by _persist_sent
        record = record.model_copy(update={"updated_at": self._clock.now()})
        if record.order_id is not None:
            self._by_order_id[record.order_id] = record
        try:
            await self._storage.upsert_order(record)
        except Exception:
            log.exception("executor.upsert_failed", key=str(record.idempotency_key))
        if self._bus is not None:
            await self._bus.publish(OrderRecordEvent(record=record))
        return record

    async def _api_log(self, row: dict[str, Any]) -> None:
        try:
            await self._storage.record_api_call(row)
        except Exception:
            log.exception("executor.api_log_failed")

    def _pending(self, intent: OrderIntent, decision: RiskDecision) -> OrderRecord:
        assert decision.idempotency_key is not None
        return OrderRecord(
            idempotency_key=decision.idempotency_key,
            intent_id=intent.intent_id,
            key_name=intent.bot,
            exchange_id=intent.exchange_id,
            status=OrderStatus.PENDING,
            side=intent.side,
            action=intent.action,
            price=intent.price,
            quantity=intent.quantity,
            updated_at=self._clock.now(),
        )

    def record_for_order(self, order_id: str) -> OrderRecord | None:
        return self._by_order_id.get(order_id)

    def order_side_lookup(self, order_id: str) -> Side | None:
        """Canonical side of one of our orders (as SIG reported it), for attributing
        realtime fills. None if the order id is not ours / not known yet."""
        rec = self._by_order_id.get(order_id)
        return rec.side if rec is not None else None

    async def _persist_first(self, records: Sequence[OrderRecord],
                             intents: Sequence[OrderIntent] = ()) -> bool:
        """Durably write every intent and PENDING record (with its idempotency key)
        BEFORE anything is sent. The writes are independent rows, so they run
        concurrently (a 20-order batch was 40 sequential DB round trips before the
        send); all must succeed or nothing is sent."""
        persist_intent = getattr(self._storage, "persist_intent_now", None)
        intent_list = list(intents) if persist_intent is not None else []
        coros: list[Awaitable[None]] = [persist_intent(i) for i in intent_list]  # type: ignore[misc]
        coros += [self._storage.persist_order_now(rec) for rec in records]
        results = await asyncio.gather(*coros, return_exceptions=True)
        for res in results:
            if isinstance(res, asyncio.CancelledError):
                raise res
        failed = [(i, r) for i, r in enumerate(results) if isinstance(r, BaseException)]
        if not failed:
            return True
        idx, exc = failed[0]
        if idx < len(intent_list):
            log.error("executor.persist_intent_failed",
                      intent_id=str(intent_list[idx].intent_id), error=repr(exc))
            await self._alert(AlertLevel.CRITICAL, "Order NOT sent: could not persist intent")
        else:
            rec = records[idx - len(intent_list)]
            log.error("executor.persist_failed", key=str(rec.idempotency_key), error=repr(exc))
            await self._alert(
                AlertLevel.CRITICAL, "Order NOT sent: could not persist idempotency key",
                f"{exc.__class__.__name__}; {len(records)} order(s) dropped",
            )
        return False

    async def _persist_sent(self, record: OrderRecord) -> None:
        try:
            await self._storage.upsert_order(record)
        except Exception:
            log.exception("executor.persist_sent_failed", key=str(record.idempotency_key))
            raise

    def _request_unknown_resync(self) -> None:
        """Ask the Reconciler for an early run (debounced: one pending at a time)."""
        if not self.policy.unknown_resync or self._bus is None:
            return
        if self._resync_task is not None and not self._resync_task.done():
            return
        self._resync_task = asyncio.create_task(self._unknown_resync())

    async def _unknown_resync(self) -> None:
        try:
            await self._sleep(self.policy.unknown_resync_delay_s)
            if self._bus is not None:
                self.unknown_resyncs += 1
                # ``account_`` prefix: the Reconciler runs (coalesced, >= its
                # min_interval_s apart); book caches ignore account-level resyncs.
                await self._bus.publish(ResyncRequired(market_id=None,
                                                       reason="account_order_unknown"))
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("executor.unknown_resync_failed")

    def _request_closed_resync(self, order_id: str) -> None:
        """A cancel found our "resting" order already closed: early reconciliation,
        debounced to one run per ``closed_resync_min_s`` (one trailing run at most)."""
        if not self.policy.closed_resync or self._bus is None:
            return
        if self._is_blocked():
            # Kill switch active: its cancel-all closed every order, so NOT_FOUND is
            # expected, not a missed fill; a reconciliation per cancel would starve book
            # reads (10-03 review). The kill's own snapshot + the timer run cover it.
            self.closed_resyncs_skipped += 1
            return
        if self._closed_resync_task is not None and not self._closed_resync_task.done():
            return  # a run is already scheduled: it will cover this order too
        now = self._clock.now()
        last = self._closed_resync_last
        delay = 0.0 if last is None else max(
            0.0, self.policy.closed_resync_min_s - (now - last).total_seconds())
        self._closed_resync_last = now + timedelta(seconds=delay)
        log.info("executor.closed_resync_requested", order_id=order_id,
                 delay_s=round(delay, 2))
        self._closed_resync_task = asyncio.create_task(self._closed_resync(delay))

    async def _closed_resync(self, delay: float) -> None:
        try:
            if delay > 0:
                await self._sleep(delay)
            if self._bus is not None:
                self.closed_resyncs += 1
                await self._bus.publish(ResyncRequired(
                    market_id=None, reason="account_cancel_found_closed"))
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("executor.closed_resync_failed")

    async def _reject(self, rec: OrderRecord, code: str, message: str = "",
                      http_status: int | None = None) -> OrderRecord:
        self._book.release(rec.idempotency_key)
        return await self._save(rec.model_copy(update={
            "status": OrderStatus.REJECTED, "error_code": code,
            "error_message": message or None, "http_status": http_status,
        }))

    async def _reject_all(self, records: Sequence[OrderRecord], code: str, message: str = "",
                          http_status: int | None = None) -> list[OrderRecord]:
        return list(await asyncio.gather(
            *(self._reject(r, code, message, http_status) for r in records)))

    async def _apply_ack(self, rec: OrderRecord, ack: OrderAck,
                         http_status: int = 200) -> OrderRecord:
        fields = ack_fields(ack)
        canonical: tuple[Side, float] | None = None
        if ack.action is Action.BUY and ack.side is not None and ack.price is not None:
            canonical = (ack.side, float(ack.price))
        self._book.update_from_response(
            rec.idempotency_key,
            order_id=ack.order_id,
            open_=ack.open,
            traded=fields["quantity_traded"],
            remaining=ack.remaining_quantity,
            status=fields["status"],
            canonical_buy=canonical,
        )
        return await self._save(rec.model_copy(update={**fields, "http_status": http_status}))

    async def _mark_unknown(self, rec: OrderRecord, code: str | None, msg: str | None,
                            http_status: int | None = None) -> OrderRecord:
        self._book.set_status(rec.idempotency_key, OrderStatus.UNKNOWN)
        self._request_unknown_resync()
        return await self._save(rec.model_copy(update={
            "status": OrderStatus.UNKNOWN, "http_status": http_status,
            "error_code": code or ORDER_STATUS_UNKNOWN, "error_message": msg,
        }))

    async def _paper(self, records: Sequence[OrderRecord]) -> list[OrderRecord]:
        out = []
        for rec in records:
            self._book.release(rec.idempotency_key)
            out.append(await self._save(rec.model_copy(update={"status": OrderStatus.PAPER})))
        return out

    async def _sent(self, records: Sequence[OrderRecord], attempts: int = 1) -> list[OrderRecord]:
        now = self._clock.now()
        out = []
        for r in records:
            self._book.set_status(r.idempotency_key, OrderStatus.SENT)
            sent = r.model_copy(update={"status": OrderStatus.SENT, "attempts": attempts,
                                        "sent_at": r.sent_at or now, "updated_at": now})
            out.append(sent)
            if self.policy.persist_sent and r.idempotency_key not in self._sent_writes:
                # Runs concurrently with the HTTP request; ``_save`` awaits it first.
                self._sent_writes[r.idempotency_key] = asyncio.create_task(
                    self._persist_sent(sent))
        return out

    async def _preflight(
        self, records: list[OrderRecord], mode: ExecMode, key_name: str,
        intents: Sequence[OrderIntent] = (),
    ) -> tuple[list[OrderRecord] | None, WriteClient | None]:
        """Persist -> paper -> client -> kill re-check. Returns (final records, None) if
        the flow ends here, else (None, client)."""
        if not await self._persist_first(records, intents):
            return await self._reject_all(records, "PERSIST_FAILED"), None
        if self.draining:
            return await self._reject_all(records, SHUTTING_DOWN,
                                          "shutting_down: process is draining"), None
        if mode is ExecMode.PAPER:
            return await self._paper(records), None
        client = self._clients.get(key_name)
        if client is None:
            return await self._reject_all(records, "NO_CLIENT",
                                          f"no write client for {key_name}"), None
        if self._is_blocked():
            return await self._reject_all(records, "KILL_SWITCH", "kill switch engaged"), None
        return None, client

    async def _api_error(self, records: Sequence[OrderRecord], exc: SigApiError,
                         what: str) -> list[OrderRecord]:
        """Definitive rejection (nothing placed)."""
        self._unknown.record_definitive()
        if exc.status == 403 and exc.code == "FORBIDDEN":
            # Most likely "trading not open yet" around 12:00 (the sniper retries ~1/s
            # and raises its own CRITICAL at 12:02): WARN, at most once per 30 s.
            now = self._clock.now()
            last = self._last_forbidden_alert
            if last is None or (now - last).total_seconds() >= 30:
                self._last_forbidden_alert = now
                await self._alert(AlertLevel.WARN, f"{what} rejected 403 FORBIDDEN",
                                  exc.message)
        elif exc.status in (401, 403, 409):
            await self._alert(AlertLevel.CRITICAL, f"{what} rejected {exc.status} {exc.code}",
                              exc.message)
        return await self._reject_all(records, exc.code, exc.message, exc.status)

    # -------------------------------------------------------------- single

    async def execute(self, intent: OrderIntent, decision: RiskDecision) -> OrderRecord:
        self.active += 1
        try:
            return await self._execute(intent, decision)
        finally:
            self.active -= 1

    async def _execute(self, intent: OrderIntent, decision: RiskDecision) -> OrderRecord:
        if not decision.approved or decision.idempotency_key is None:
            raise ValueError("execute() requires an approved decision")
        rec = self._pending(intent, decision)
        done, client = await self._preflight([rec], decision.mode, intent.bot.value, [intent])
        if done is not None:
            return done[0]
        assert client is not None
        [rec] = await self._sent([rec])
        self.in_flight += 1
        try:
            with sig_priority(placement_priority(intent.risk_reducing)):
                ack = await client.place_order(OrderPayload.from_intent(intent),
                                               rec.idempotency_key)
        except OrderStatusUnknown as exc:
            self._unknown.record_unknown(f"order {rec.idempotency_key}")
            await self._alert(AlertLevel.WARN, "Order status unknown",
                              f"key={rec.idempotency_key}; reconciliation will resolve it")
            return await self._mark_unknown(rec, exc.code, exc.message, exc.status or None)
        except RateLimited as exc:
            return await self._reject(rec, exc.code or RATE_LIMITED, exc.message, exc.status)
        except RequestInFlight as exc:
            # Exhausted REQUEST_IN_FLIGHT waits: SIG holds our request under this key, so
            # the outcome is pending, not lost. Marked UNKNOWN (reconciliation resolves it)
            # but NOT counted toward the consecutive-unknown kill: a SIG 503 storm would
            # otherwise trip it within 5 orders (reviewer 10-01; batches already behave so).
            return await self._mark_unknown(rec, exc.code, exc.message, exc.status)
        except SigApiError as exc:
            return (await self._api_error([rec], exc, "Order"))[0]
        except Exception as exc:
            log.exception("executor.unexpected", key=str(rec.idempotency_key))
            await self._alert(AlertLevel.CRITICAL, "Order outcome unknown (unexpected error)",
                              f"key={rec.idempotency_key} {exc.__class__.__name__}")
            return await self._mark_unknown(rec, "UNEXPECTED_ERROR", exc.__class__.__name__)
        finally:
            self.in_flight -= 1
        self._unknown.record_definitive()
        return await self._apply_ack(rec, ack)

    # --------------------------------------------------------------- batch

    async def execute_batch(
        self, items: Sequence[tuple[OrderIntent, RiskDecision]]
    ) -> list[OrderRecord]:
        """One logical POST /orders/batch (<= 50 approved intents, all on one key)."""
        self.active += 1
        try:
            return await self._execute_batch(items)
        finally:
            self.active -= 1

    async def _execute_batch(
        self, items: Sequence[tuple[OrderIntent, RiskDecision]]
    ) -> list[OrderRecord]:
        if not items:
            return []
        if len(items) > MAX_BATCH:
            raise ValueError(f"batch larger than {MAX_BATCH}")
        bots = {i.bot for i, _ in items}
        if len(bots) != 1:
            raise ValueError("a batch must use a single bot key")
        if not all(d.approved and d.idempotency_key is not None for _, d in items):
            raise ValueError("execute_batch() requires approved decisions")
        mode = items[0][1].mode
        if any(d.mode is not mode for _, d in items):
            raise ValueError("a batch must not mix paper and live decisions")
        key_name = next(iter(bots)).value
        records = [self._pending(i, d) for i, d in items]
        batch_key = uuid.uuid4()
        # Bind the batch key to its members BEFORE sending (OrderRecord has no batch
        # field yet; see contract change request).
        await self._api_log({"service": "internal", "method": "BIND", "path": "/orders/batch",
                             "key_name": key_name, "idempotency_key": str(batch_key),
                             "request": {"kind": "batch_bind", "batch_key": str(batch_key),
                                         "members": [str(r.idempotency_key) for r in records],
                                         "mode": mode.value}})
        done, client = await self._preflight(records, mode, key_name, [i for i, _ in items])
        if done is not None:
            return done
        assert client is not None
        payloads = [OrderPayload.from_intent(i) for i, _ in items]
        self.in_flight += 1
        try:
            with sig_priority(placement_priority(all(i.risk_reducing for i, _ in items))):
                return await self._batch_loop(records, client, payloads, batch_key)
        finally:
            self.in_flight -= 1

    async def _batch_loop(
        self, records: list[OrderRecord], client: WriteClient,
        payloads: list[OrderPayload], batch_key: uuid.UUID,
    ) -> list[OrderRecord]:
        last: BatchResult | None = None
        calls = 0
        while True:
            calls += 1
            records = await self._sent(records, calls)
            try:
                result = await client.place_batch(payloads, batch_key)
            except RateLimited as exc:
                if calls == 1:  # nothing was sent under this key yet
                    return await self._reject_all(records, exc.code or RATE_LIMITED,
                                                  exc.message, exc.status)
                return await self._batch_unknown(records, last, f"rate limited: {exc.code}")
            except RequestInFlight as exc:
                return await self._batch_unknown(records, last, exc.code)
            except SigApiError as exc:
                if calls == 1:
                    return await self._api_error(records, exc, "Batch")
                return await self._batch_unknown(records, last, exc.code)
            except Exception as exc:
                log.exception("executor.batch_unexpected", batch_key=str(batch_key))
                return await self._batch_unknown(records, last, exc.__class__.__name__)
            last = result
            transient = any(it.transient for it in result.items)
            if result.http_status == 502 or any(it.unknown for it in result.items):
                self._unknown.record_unknown(f"batch {batch_key}")
            if result.complete:
                if not transient or calls >= self.policy.batch_max_calls or self._is_blocked():
                    if not transient and not any(it.unknown for it in result.items):
                        self._unknown.record_definitive()
                    return await self._finish_batch(records, result)
            elif (calls == 1 and result.http_status == 429 and result.items
                  and all(it.status == 429 for it in result.items)):
                # Engine rate-limited every item on the first call: nothing was placed.
                return await self._reject_all(records, RATE_LIMITED,
                                              "engine rate limited every item", 429)
            elif calls >= self.policy.batch_max_calls or self._is_blocked():
                return await self._batch_unknown(records, result, result.error_code)
            await self._sleep(result.retry_after or self.policy.batch_resume_wait_s)

    async def _batch_unknown(self, records: list[OrderRecord], last: BatchResult | None,
                             why: str | None) -> list[OrderRecord]:
        """Batch unresolved: items the last response settled keep that outcome; every
        other member becomes UNKNOWN (it may have been placed)."""
        by_index = {it.index: it for it in (last.items if last else [])}
        steps: list[Awaitable[OrderRecord]] = []
        for idx, rec in enumerate(records):
            it = by_index.get(idx)
            if it is not None and it.ok and it.ack is not None:
                steps.append(self._apply_ack(rec, it.ack, it.status))
            else:
                steps.append(self._mark_unknown(rec, why, "batch unresolved",
                                                last.http_status if last else None))
        out = list(await asyncio.gather(*steps))  # independent rows: save concurrently
        await self._alert(AlertLevel.WARN, "Batch outcome unknown",
                          f"{sum(r.status is OrderStatus.UNKNOWN for r in out)} of "
                          f"{len(out)} orders unresolved ({why}); reconciliation will resolve")
        return out

    async def _finish_batch(self, records: list[OrderRecord],
                            result: BatchResult) -> list[OrderRecord]:
        by_index: dict[int, BatchItemResult] = {it.index: it for it in result.items}
        steps: list[Awaitable[OrderRecord]] = []
        for idx, rec in enumerate(records):
            it = by_index.get(idx)
            if it is None:
                steps.append(self._mark_unknown(rec, "MISSING_ITEM", None,
                                                result.http_status))
            elif it.ok and it.ack is not None:
                steps.append(self._apply_ack(rec, it.ack, it.status))
            elif it.ok or it.unknown or it.status >= 500:
                steps.append(self._mark_unknown(rec, it.error_code, it.error_message,
                                                it.status))
            else:  # terminal 4xx or 429: nothing placed for this item
                steps.append(self._reject(rec, it.error_code or f"HTTP_{it.status}",
                                          it.error_message or "", it.status))
        # Every step touches only its own idempotency key (book entry + DB row), so they
        # run concurrently: N sequential DB writes no longer delay the bot's results.
        return list(await asyncio.gather(*steps))

    # ----------------------------------------------------------- multi-leg

    async def execute_multi_leg(
        self, group: MultiLegIntent, decisions: Sequence[RiskDecision]
    ) -> list[OrderRecord]:
        self.active += 1
        try:
            return await self._execute_multi_leg(group, decisions)
        finally:
            self.active -= 1

    async def _execute_multi_leg(
        self, group: MultiLegIntent, decisions: Sequence[RiskDecision]
    ) -> list[OrderRecord]:
        legs = list(group.legs)
        if len(legs) != len(decisions) or not all(
            d.approved and d.idempotency_key is not None for d in decisions
        ):
            raise ValueError("execute_multi_leg() requires one approved decision per leg")
        if len(legs) > MAX_LEGS:
            raise ValueError(f"multi-leg larger than {MAX_LEGS}")
        records = [self._pending(i, d) for i, d in zip(legs, decisions, strict=True)]
        group_key = uuid.uuid4()
        mode = ExecMode.PAPER if any(d.mode is ExecMode.PAPER for d in decisions) else (
            ExecMode.LIVE
        )
        key_name = legs[0].bot.value
        await self._api_log({"service": "internal", "method": "BIND",
                             "path": "/orders/multi-leg", "key_name": key_name,
                             "idempotency_key": str(group_key),
                             "request": {"kind": "multi_leg_bind", "group_key": str(group_key),
                                         "group_id": str(group.group_id),
                                         "members": [str(r.idempotency_key) for r in records]}})
        done, client = await self._preflight(records, mode, key_name, legs)
        if done is not None:
            return done
        assert client is not None
        records = await self._sent(records)
        self.in_flight += 1
        try:
            with sig_priority(placement_priority(all(i.risk_reducing for i in legs))):
                acks = await client.place_multi_leg(
                    [OrderPayload.from_intent(i) for i in legs], group_key,
                    group.relationship_constraint,
                )
        except OrderStatusUnknown as exc:
            self._unknown.record_unknown(f"multi-leg {group_key}")
            await self._alert(AlertLevel.WARN, "Multi-leg outcome unknown", f"group={group_key}")
            return [await self._mark_unknown(r, exc.code, exc.message, exc.status or None)
                    for r in records]
        except RateLimited as exc:
            return await self._reject_all(records, exc.code or RATE_LIMITED, exc.message,
                                          exc.status)
        except RequestInFlight as exc:
            return [await self._mark_unknown(r, exc.code, exc.message, exc.status)
                    for r in records]
        except SigApiError as exc:  # atomic: the whole request rolled back
            return await self._api_error(records, exc, "Multi-leg")
        except Exception as exc:
            log.exception("executor.multi_leg_unexpected", group_key=str(group_key))
            return [await self._mark_unknown(r, "UNEXPECTED_ERROR", exc.__class__.__name__)
                    for r in records]
        finally:
            self.in_flight -= 1
        self._unknown.record_definitive()
        out = []
        for idx, rec in enumerate(records):
            if idx < len(acks):
                out.append(await self._apply_ack(rec, acks[idx]))
            else:
                out.append(await self._mark_unknown(rec, "MISSING_ITEM", None))
        return out

    # ---------------------------------------------------------- cancel-all

    async def cancel_all(
        self, key_name: str, *, exchange_id: str | None = None, market_id: str | None = None,
        reason: str,
    ) -> int:
        """Risk-reducing: allowed even when killed/paused. The client retries until 200
        within its time budget; ``CancelAllIncomplete`` (or a definitive error) is
        alerted and re-raised."""
        if exchange_id is not None and market_id is not None:
            raise ValueError("exchange_id and market_id are mutually exclusive")
        client = self._clients.get(key_name)
        if client is None:
            raise CancelAllIncomplete(0, RuntimeError(f"no write client for {key_name}"))
        log.info("executor.cancel_all", key=key_name, exchange_id=exchange_id,
                 market_id=market_id, reason=reason)
        try:
            n = await client.cancel_all(self.tournament_id, exchange_id=exchange_id,
                                        market_id=market_id,
                                        max_total_s=self.policy.cancel_max_total_s)
        except (CancelAllIncomplete, SigApiError) as exc:
            await self._alert(AlertLevel.CRITICAL, "cancel-all NOT confirmed",
                              f"key={key_name} exchange={exchange_id} market={market_id} "
                              f"reason={reason}: {exc!r}")
            raise
        self._book.cancel_scope(exchange_id, market_id)
        return n

    async def cancel_order(self, key_name: str, order_id: str, *, reason: str) -> bool:
        """Risk-reducing: allowed even when killed/paused. True if this request cancelled
        the order, False if it was already closed (filled or cancelled)."""
        client = self._clients.get(key_name)
        log.info("executor.cancel_order", key=key_name, order_id=order_id, reason=reason)
        try:
            if client is None:
                raise RuntimeError(f"no write client for {key_name}")
            res = await client.cancel_order(order_id)
        except NotFound:
            res = CancelResult(order_id=order_id, cancelled=False, already_closed=True,
                               message="NOT_FOUND")
        except Exception as exc:
            # Never raise to a bot: the order may still be open; reconciliation and the
            # alert make sure a human / the next run sees it.
            log.exception("executor.cancel_order_failed", order_id=order_id)
            await self._alert(AlertLevel.WARN, "cancel_order failed",
                              f"order {order_id} key={key_name}: {exc!r}; may still be open")
            return False
        entry = self._book.entry_by_order_id(order_id)
        rec = self._by_order_id.get(order_id)
        if res.cancelled:
            if entry is not None:
                self._book.close_entry(entry.key, OrderStatus.CANCELLED)
            if rec is not None:
                status = OrderStatus.PARTIAL if rec.quantity_traded > EPS else (
                    OrderStatus.CANCELLED)
                await self._save(rec.model_copy(update={
                    "status": status, "terminal_reason_code": "CancelledByUs",
                    "remaining_quantity": 0.0}))
            return True
        # Already closed: it filled or was cancelled/expired; stop counting it as open.
        # Exact fills arrive via the fill feed / reconciliation, which we ask to run
        # now when we believed the order was still resting (likely a fill we missed).
        thought_resting = (
            (entry is not None and entry.status is OrderStatus.RESTING)
            or (rec is not None and rec.status is OrderStatus.RESTING))
        if thought_resting:
            self._request_closed_resync(order_id)
        if entry is not None:
            self._book.close_entry(entry.key, entry.status if entry.status is not
                                   OrderStatus.RESTING else OrderStatus.CANCELLED,
                                   uncertain=True)
        if rec is not None and rec.status is OrderStatus.RESTING:
            await self._save(rec.model_copy(update={
                "status": OrderStatus.FILLED if rec.quantity is not None and
                rec.quantity_traded >= rec.quantity - EPS else OrderStatus.CANCELLED,
                "terminal_reason_code": res.message or "AlreadyClosed"}))
        return False


__all__ = [
    "MAX_BATCH",
    "MAX_LEGS",
    "CancelAllClient",
    "CancelAllIncomplete",
    "ExecStorage",
    "Executor",
    "ExecutorPolicy",
    "UnknownSink",
    "WriteClient",
    "ack_fields",
]
