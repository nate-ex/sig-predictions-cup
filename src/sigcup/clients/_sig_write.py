"""PRIVATE: SIG order write endpoints.

Only ``sigcup.execution`` (the risk-gated executor) and ``sigcup.ops.kill_switch`` may
import this module; tests/test_import_guard.py enforces it. Nothing here performs risk
checks: callers must already hold an approved ``RiskDecision``.

Idempotency contract (docs/api-1.json):
- Same ``idempotencyKey`` + same payload => replay of the stored response, never a
  second placement. So every retry here re-sends the IDENTICAL body.
- 502 ORDER_STATUS_UNKNOWN / network failure that may have reached SIG: retry same key
  (bounded by attempts and ``RetryPolicy.write_budget_s``), then raise
  ``OrderStatusUnknown``.
- Connect/pool failure (provably never sent): retry same key (bounded); if no attempt
  was ever uncertain, raise ``OrderNotSent`` (definitive: nothing placed).
- 409 REQUEST_IN_FLIGHT: poll with the same key + body on a short schedule
  (``RetryPolicy.in_flight_waits_s``), then raise ``OrderStatusUnknown`` (batch:
  ``RequestInFlight``) so the bot is not blocked for SIG's full 90 s lease.
- Placements use a long per-request read timeout (``DEFAULT_PLACE_TIMEOUT``).
- 503: backoff with jitter, retry same key (bounded).
- 429: penalize the key and surface ``RateLimited`` (the executor decides).
- Other 4xx: raise immediately.
Market orders are never sent: every price must be on the 0.005 tick.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Annotated, Any

import httpx
import structlog
from pydantic import BaseModel, ConfigDict, Field, field_validator

from sigcup.clients.sig_client import DEFAULT_PLACE_TIMEOUT, SigHttp, backoff_delay
from sigcup.clients.sig_errors import (
    BadRequest,
    CancelAllIncomplete,
    LocalRateLimited,
    OrderNotSent,
    OrderStatusUnknown,
    RateLimited,
    RequestInFlight,
    SigApiError,
    SigNetworkError,
    parse_error_envelope,
)
from sigcup.clients.sig_parse import OrderAck, parse_order_ack
from sigcup.core.models import Action, OrderIntent, Side, is_on_tick

log = structlog.get_logger(__name__)

MAX_BATCH = 50
MAX_LEGS = 10


class OrderPayload(BaseModel):
    """One limit order as sent to SIG. ``price`` is side-relative, on tick."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    side: Side
    action: Action
    quantity: Annotated[int, Field(gt=0)]
    price: float
    expiration: datetime | None = None

    @field_validator("price")
    @classmethod
    def _limit_on_tick(cls, v: float) -> float:
        if not is_on_tick(v):
            raise ValueError(f"price {v} is not a 0.005-tick limit in [0.005, 0.995]")
        return round(v, 3)

    @field_validator("expiration")
    @classmethod
    def _aware(cls, v: datetime | None) -> datetime | None:
        if v is not None and v.tzinfo is None:
            raise ValueError("expiration must be timezone-aware")
        return v

    @classmethod
    def from_intent(cls, intent: OrderIntent) -> OrderPayload:
        return cls(
            exchange_id=intent.exchange_id,
            side=intent.side,
            action=intent.action,
            quantity=intent.quantity,
            price=intent.price,
            expiration=intent.expiration,
        )

    def to_body(self, tournament_id: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "exchangeId": self.exchange_id,
            "side": self.side.value,
            "action": self.action.value,
            "quantity": self.quantity,
            "price": self.price,
            "tournamentId": tournament_id,
        }
        if self.expiration is not None:
            exp = self.expiration.astimezone(UTC)
            body["expirationDate"] = exp.isoformat(timespec="milliseconds").replace(
                "+00:00", "Z"
            )
        return body


class BatchItemResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int
    ok: bool
    status: int
    ack: OrderAck | None = None
    error_code: str | None = None
    error_message: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)

    @property
    def unknown(self) -> bool:
        """Item outcome not confirmed (may have been placed)."""
        return self.status == 502 or self.error_code == "ORDER_STATUS_UNKNOWN"

    @property
    def transient(self) -> bool:
        """Non-terminal item: a same-key retry resumes it (429 or 5xx)."""
        return self.status == 429 or self.status >= 500


class BatchResult(BaseModel):
    """Outcome of POST /orders/batch.

    ``complete`` (200/207/422/400-with-results): the batch is final; resubmit failed
    items under a NEW key. Not complete (429/502/503/network after our bounded
    retries): retry the IDENTICAL batch with the SAME key to resume; some items may
    already have been placed.
    """

    model_config = ConfigDict(frozen=True)

    http_status: int
    complete: bool
    items: list[BatchItemResult] = Field(default_factory=list)
    error_code: str | None = None
    retry_after: float | None = None
    attempts: int = 1


class CancelResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    order_id: str
    cancelled: bool  # this request cancelled it
    already_closed: bool  # 409: filled or cancelled before we got there
    message: str = ""


def _parse_batch_items(body: Any) -> list[BatchItemResult]:
    if not isinstance(body, dict):
        return []
    out: list[BatchItemResult] = []
    for r in body.get("results") or []:
        if not isinstance(r, dict):
            continue
        data: dict[str, Any] = r["data"] if isinstance(r.get("data"), dict) else {}
        ok = bool(r.get("ok"))
        status = int(r.get("status") or 0)
        ack = None
        code = msg = None
        if ok:
            try:
                ack = parse_order_ack(data)
            except (KeyError, ValueError, TypeError):
                log.error("sig_batch_item_unparseable", index=r.get("index"))
        else:
            code, msg, _ = parse_error_envelope(data)
        out.append(
            BatchItemResult(
                index=int(r.get("index", len(out))),
                ok=ok,
                status=status,
                ack=ack,
                error_code=code,
                error_message=msg,
                raw=r,
            )
        )
    return out


def _has_results(body: Any) -> bool:
    return isinstance(body, dict) and isinstance(body.get("results"), list)


class SigWriteClient:
    """Order placement/cancellation for one key, in one tournament."""

    def __init__(
        self,
        http: SigHttp,
        tournament_id: str,
        *,
        acquire_timeout_s: float | None = 5.0,
        place_timeout: httpx.Timeout | None = DEFAULT_PLACE_TIMEOUT,
    ) -> None:
        if not tournament_id:
            raise ValueError("tournament_id is required for writes")
        self.http = http
        self.tournament_id = tournament_id
        self.acquire_timeout_s = acquire_timeout_s
        # Per-request timeout for placements (long read timeout: hear SIG's real answer
        # instead of turning a slow write into an unknown outcome). Cancels keep the
        # client default so a hung cancel retries quickly.
        self.place_timeout = place_timeout

    # ----------------------------------------------------------------------------------
    # Single and multi-leg (shared retry loop)
    # ----------------------------------------------------------------------------------

    async def _place(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """POST ``body`` (identical on every attempt) with the order retry rules.

        Once any attempt's outcome is uncertain (502/network/5xx), a later failure that
        is not a definitive rejection is raised as ``OrderStatusUnknown``.
        """
        p = self.http.policy
        unknown = transient = in_flight = not_sent = attempt = 0
        uncertain = False
        start = self.http.monotonic()

        def over_budget() -> bool:
            return self.http.monotonic() - start >= p.write_budget_s

        while True:
            attempt += 1
            try:
                raw = await self.http.send(
                    "POST", path, json_body=body,
                    acquire_timeout_s=self.acquire_timeout_s, attempt=attempt,
                    http_timeout=self.place_timeout,
                )
            except LocalRateLimited as exc:
                if uncertain:
                    raise self._unknown(path, attempt, exc) from exc
                raise
            except SigNetworkError as exc:
                if not exc.maybe_sent:
                    # Connect/pool failure: this attempt never reached SIG.
                    not_sent += 1
                    if not_sent >= p.max_not_sent_attempts or over_budget():
                        if uncertain:
                            raise self._unknown(path, attempt, exc) from exc
                        raise self._not_sent(path, attempt, exc) from exc
                    await self.http.sleep(backoff_delay(not_sent - 1, p, self.http.rng))
                    continue
                uncertain = True
                unknown += 1
                if unknown >= p.max_unknown_attempts or over_budget():
                    raise self._unknown(path, attempt, exc) from exc
                await self.http.sleep(backoff_delay(unknown - 1, p, self.http.rng))
                continue

            if raw.ok:
                result: dict[str, Any] = raw.body
                return result
            err = raw.error()
            if raw.status == 429:
                self.http.penalize(raw.retry_after)
                if uncertain:
                    raise self._unknown(path, attempt, err) from err
                raise err
            if raw.status == 409 and err.code == "REQUEST_IN_FLIGHT":
                # Our own earlier attempt with this key is still running on SIG: poll
                # with the SAME key + body (never a new key), then hand off as UNKNOWN.
                uncertain = True
                if in_flight >= len(p.in_flight_waits_s) or over_budget():
                    raise self._unknown(path, attempt, err) from err
                wait = p.in_flight_waits_s[in_flight]
                in_flight += 1
                log.warning("sig_request_in_flight", path=path, wait_s=wait, poll=in_flight)
                await self.http.sleep(wait)
                continue
            if raw.status == 502 or err.code == "ORDER_STATUS_UNKNOWN":
                uncertain = True
                unknown += 1
                if unknown >= p.max_unknown_attempts or over_budget():
                    raise self._unknown(path, attempt, err) from err
                await self.http.sleep(backoff_delay(unknown - 1, p, self.http.rng))
                continue
            if raw.status in (500, 503, 504):
                uncertain = True
                transient += 1
                if transient >= p.max_attempts or over_budget():
                    raise self._unknown(path, attempt, err) from err
                delay = backoff_delay(transient - 1, p, self.http.rng)
                if raw.retry_after:
                    delay = max(delay, min(raw.retry_after, 60.0))
                await self.http.sleep(delay)
                continue
            if raw.status == 409 and uncertain:
                # After a 502/network/5xx, a 409 (e.g. "duplicate command" from the
                # engine) does NOT prove the order was not placed: report UNKNOWN so
                # reconciliation resolves it instead of the executor marking REJECTED.
                raise self._unknown(path, attempt, err) from err
            raise err  # definitive rejection (400/401/403/404/409 CONFLICT/422)

    @staticmethod
    def _unknown(path: str, attempts: int, cause: Exception) -> OrderStatusUnknown:
        status = cause.status if isinstance(cause, SigApiError) else 0
        return OrderStatusUnknown(
            status,
            "ORDER_STATUS_UNKNOWN",
            f"{path}: outcome unconfirmed after {attempts} attempts ({cause!r})",
            {"attempts": attempts, "cause": type(cause).__name__},
        )

    @staticmethod
    def _not_sent(path: str, attempts: int, cause: SigNetworkError) -> OrderNotSent:
        return OrderNotSent(
            0,
            "NETWORK_NOT_SENT",
            f"{path}: never reached SIG after {attempts} attempts ({cause.exc_type})",
            {"attempts": attempts, "cause": cause.exc_type},
        )

    async def place_order(self, order: OrderPayload, idempotency_key: uuid.UUID) -> OrderAck:
        """POST /orders. Raises typed errors; ``OrderStatusUnknown`` means retry later
        with the SAME key or reconcile."""
        body = {**order.to_body(self.tournament_id), "idempotencyKey": str(idempotency_key)}
        return parse_order_ack(await self._place("/orders", body))

    async def place_multi_leg(
        self,
        legs: Sequence[OrderPayload],
        idempotency_key: uuid.UUID,
        relationship_constraint: uuid.UUID | None = None,
    ) -> list[OrderAck]:
        """POST /orders/multi-leg: atomic, all legs or none. Acks in leg order."""
        if not 1 <= len(legs) <= MAX_LEGS:
            raise ValueError(f"multi-leg needs 1..{MAX_LEGS} legs, got {len(legs)}")
        if len({leg.exchange_id for leg in legs}) != len(legs):
            raise ValueError("duplicate exchange in multi-leg request")
        body: dict[str, Any] = {
            "idempotencyKey": str(idempotency_key),
            "legs": [leg.to_body(self.tournament_id) for leg in legs],
        }
        if relationship_constraint is not None:
            body["relationshipConstraint"] = str(relationship_constraint)
        resp = await self._place("/orders/multi-leg", body)
        results = sorted(resp.get("results") or [], key=lambda r: int(r.get("index", 0)))
        return [parse_order_ack(r["data"]) for r in results]

    # ----------------------------------------------------------------------------------
    # Batch
    # ----------------------------------------------------------------------------------

    async def place_batch(
        self, items: Sequence[OrderPayload], idempotency_key: uuid.UUID
    ) -> BatchResult:
        """POST /orders/batch (best-effort, <=50). Internally retries 502/503/network
        with the same key (bounded), waits out REQUEST_IN_FLIGHT, and returns a
        ``BatchResult``. A key-level 429 (error envelope) penalizes and raises
        ``RateLimited``; an engine 429 (per-item results) returns incomplete."""
        if not 1 <= len(items) <= MAX_BATCH:
            raise ValueError(f"batch needs 1..{MAX_BATCH} orders, got {len(items)}")
        body = {
            "idempotencyKey": str(idempotency_key),
            "orders": [o.to_body(self.tournament_id) for o in items],
        }
        p = self.http.policy
        unknown = transient = in_flight = not_sent = attempt = 0
        uncertain = False  # any attempt so far may have placed something
        start = self.http.monotonic()

        def over_budget() -> bool:
            return self.http.monotonic() - start >= p.write_budget_s

        while True:
            attempt += 1
            try:
                raw = await self.http.send(
                    "POST", "/orders/batch", json_body=body,
                    acquire_timeout_s=self.acquire_timeout_s, attempt=attempt,
                    http_timeout=self.place_timeout,
                )
            except SigNetworkError as exc:
                if not exc.maybe_sent:
                    not_sent += 1
                    if not_sent >= p.max_not_sent_attempts or over_budget():
                        if not uncertain:
                            raise self._not_sent("/orders/batch", attempt, exc) from exc
                        return BatchResult(http_status=0, complete=False,
                                           error_code="NETWORK_ERROR", attempts=attempt)
                    await self.http.sleep(backoff_delay(not_sent - 1, p, self.http.rng))
                    continue
                uncertain = True
                unknown += 1
                if unknown >= p.max_unknown_attempts or over_budget():
                    return BatchResult(http_status=0, complete=False,
                                       error_code="NETWORK_ERROR", attempts=attempt)
                await self.http.sleep(backoff_delay(unknown - 1, p, self.http.rng))
                continue
            except LocalRateLimited:
                if not uncertain:  # nothing can have been placed yet
                    raise
                return BatchResult(http_status=0, complete=False,
                                   error_code="LOCAL_RATE_LIMIT", attempts=attempt)

            status = raw.status
            if status in (200, 207, 422) or (status == 400 and _has_results(raw.body)):
                return BatchResult(
                    http_status=status, complete=True, items=_parse_batch_items(raw.body),
                    retry_after=raw.retry_after, attempts=attempt,
                )
            err = raw.error()
            if status == 429:
                if _has_results(raw.body):  # engine rate-limited every item; none placed
                    return BatchResult(
                        http_status=429, complete=False, items=_parse_batch_items(raw.body),
                        error_code="RATE_LIMITED", retry_after=raw.retry_after,
                        attempts=attempt,
                    )
                self.http.penalize(raw.retry_after)
                if not uncertain:  # nothing can have been placed yet
                    raise err
                return BatchResult(http_status=429, complete=False, error_code=err.code,
                                   retry_after=raw.retry_after, attempts=attempt)
            if status == 409 and err.code == "REQUEST_IN_FLIGHT":
                # Same key + identical body only; hand off once the schedule is spent.
                uncertain = True
                if in_flight >= len(p.in_flight_waits_s) or over_budget():
                    raise RequestInFlight(409, err.code, err.message, err.details)
                wait = p.in_flight_waits_s[in_flight]
                in_flight += 1
                log.warning("sig_request_in_flight", path="/orders/batch", wait_s=wait,
                            poll=in_flight)
                await self.http.sleep(wait)
                continue
            if status == 502:
                uncertain = True
                unknown += 1
                if unknown >= p.max_unknown_attempts or over_budget():
                    return BatchResult(
                        http_status=502, complete=False, items=_parse_batch_items(raw.body),
                        error_code="ORDER_STATUS_UNKNOWN", attempts=attempt,
                    )
                await self.http.sleep(backoff_delay(unknown - 1, p, self.http.rng))
                continue
            if status in (500, 503, 504):
                uncertain = True
                transient += 1
                if transient >= p.max_attempts or over_budget():
                    return BatchResult(
                        http_status=status, complete=False,
                        items=_parse_batch_items(raw.body), error_code=err.code,
                        retry_after=raw.retry_after, attempts=attempt,
                    )
                delay = backoff_delay(transient - 1, p, self.http.rng)
                if raw.retry_after:
                    delay = max(delay, min(raw.retry_after, 60.0))
                await self.http.sleep(delay)
                continue
            raise err  # 400 envelope / 401 / 403 / 409 CONFLICT: nothing placed

    # ----------------------------------------------------------------------------------
    # Cancels
    # ----------------------------------------------------------------------------------

    async def cancel_order(self, order_id: str) -> CancelResult:
        """DELETE /orders/{id}. 409 (already closed) returns a result, not an error."""
        p = self.http.policy
        transient = attempt = 0
        path = f"/orders/{order_id}"
        while True:
            attempt += 1
            try:
                raw = await self.http.send("DELETE", path, attempt=attempt)
            except SigNetworkError:
                transient += 1
                if transient >= p.max_attempts:
                    raise
                await self.http.sleep(backoff_delay(transient - 1, p, self.http.rng))
                continue
            if raw.ok:
                msg = str((raw.body or {}).get("message", ""))
                return CancelResult(order_id=order_id, cancelled=True,
                                    already_closed=False, message=msg)
            err = raw.error()
            if raw.status == 409:
                return CancelResult(order_id=order_id, cancelled=False,
                                    already_closed=True, message=err.message)
            if raw.status == 429:
                self.http.penalize(raw.retry_after)
                raise err
            if raw.status in (500, 502, 503, 504):
                transient += 1
                if transient >= p.max_attempts:
                    raise err
                await self.http.sleep(backoff_delay(transient - 1, p, self.http.rng))
                continue
            raise err

    async def cancel_all(
        self,
        tournament_id: str | None = None,
        *,
        exchange_id: str | None = None,
        market_id: str | None = None,
        max_total_s: float = 120.0,
    ) -> int:
        """POST /orders/cancel-all, retried until 200 or ``max_total_s`` elapses.

        Returns the total number of orders cancelled across all attempts (each 503
        reports partial progress in ``error.details.cancelled``). 429s penalize and keep
        going (token acquisition waits out the penalty). Raises
        ``CancelAllIncomplete`` if the time budget runs out.
        """
        if exchange_id is not None and market_id is not None:
            raise ValueError("exchange_id and market_id are mutually exclusive")
        body: dict[str, Any] = {"tournamentId": tournament_id or self.tournament_id}
        if exchange_id is not None:
            body["exchangeId"] = exchange_id
        if market_id is not None:
            body["marketId"] = market_id

        p = self.http.policy
        start = self.http.monotonic()
        total = 0
        attempt = 0
        last_err: Exception | None = None

        def remaining() -> float:
            return max_total_s - (self.http.monotonic() - start)

        while remaining() > 0:
            attempt += 1
            try:
                raw = await self.http.send(
                    "POST", "/orders/cancel-all", json_body=body,
                    acquire_timeout_s=remaining(), attempt=attempt,
                )
            except LocalRateLimited as exc:
                last_err = exc
                break
            except SigNetworkError as exc:
                last_err = exc
                await self.http.sleep(min(backoff_delay(attempt - 1, p, self.http.rng),
                                          max(remaining(), 0)))
                continue
            if raw.ok:
                total += int((raw.body or {}).get("cancelled") or 0)
                log.info("sig_cancel_all_ok", cancelled=total, attempts=attempt)
                return total
            err = raw.error()
            last_err = err
            if raw.status == 503:
                total += int(err.details.get("cancelled") or 0)
            elif raw.status == 429:
                self.http.penalize(raw.retry_after)
                continue
            elif raw.status not in (500, 502, 504):
                raise err  # 400/403/409(archived): retrying cannot help
            await self.http.sleep(min(backoff_delay(attempt - 1, p, self.http.rng),
                                      max(remaining(), 0)))
        raise CancelAllIncomplete(total, last_err)


__all__ = [
    "MAX_BATCH",
    "MAX_LEGS",
    "BadRequest",
    "BatchItemResult",
    "BatchResult",
    "CancelResult",
    "OrderNotSent",
    "OrderPayload",
    "OrderStatusUnknown",
    "RateLimited",
    "SigWriteClient",
]
