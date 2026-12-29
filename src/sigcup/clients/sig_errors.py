"""Typed SIG API errors.

SIG errors have the shape ``{"error": {"code", "message", "details"}}``. We branch on
``code`` (and on HTTP status only when the code is missing or unknown), never on the
message text.
"""

from __future__ import annotations

from typing import Any


class SigError(Exception):
    """Base for every error raised by the SIG clients."""


class SigNetworkError(SigError):
    """Transport-level failure (connect/read timeout, DNS, reset). No HTTP status.

    ``maybe_sent`` is False only when the request provably never left this process
    (connection could not be established, or no pooled connection was free): retrying
    such a write cannot double-place and the failure is NOT an unknown outcome.
    Everything else (read timeout, reset mid-request, server disconnect) may have
    reached SIG.
    """

    def __init__(self, message: str = "", *, maybe_sent: bool = True,
                 exc_type: str | None = None) -> None:
        super().__init__(message)
        self.maybe_sent = maybe_sent
        self.exc_type = exc_type


class SigApiError(SigError):
    """An HTTP error response from SIG."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str = "",
        details: dict[str, Any] | None = None,
        *,
        retry_after: float | None = None,
        body: Any = None,
    ) -> None:
        self.status = status
        self.code = code
        self.message = message
        self.details: dict[str, Any] = details or {}
        self.retry_after = retry_after
        self.body = body
        super().__init__(f"{status} {code}: {message}")


class BadRequest(SigApiError):
    """400: validation failure, off-tick price, insufficient balance, ..."""


class Unauthorized(SigApiError):
    """401: missing/invalid/revoked/expired key."""


class Forbidden(SigApiError):
    """403: scope, tournament state, membership or account status rejected the call."""


class TermsNotAcknowledged(Forbidden):
    """403 TERMS_NOT_ACKNOWLEDGED: consent documents need accepting in the UI."""


class NotFound(SigApiError):
    """404."""


class Conflict(SigApiError):
    """409 CONFLICT (e.g. idempotency key reused with a different payload)."""


class RequestInFlight(Conflict):
    """409 REQUEST_IN_FLIGHT: same key still executing; retry same payload after 90 s."""


class OrderAlreadyClosed(Conflict):
    """409 on DELETE /orders/{id}: already filled or cancelled."""


class MissingTournamentValuation(Conflict):
    """409 on tournament positions: holdings exist without valuation prices.

    The spec's code for this is ``CONFLICT`` with ``details.missingValuations``.
    """

    @property
    def missing_valuations(self) -> list[dict[str, Any]]:
        mv = self.details.get("missingValuations")
        return list(mv) if isinstance(mv, list) else []


class RelationshipViolation(SigApiError):
    """422 RELATIONSHIP_VIOLATION (multi-leg with relationshipConstraint)."""


class Unprocessable(SigApiError):
    """422 other than RELATIONSHIP_VIOLATION."""


class RateLimited(SigApiError):
    """429 RATE_LIMITED. The key has already been penalized when this is raised."""


class LocalRateLimited(RateLimited):
    """Our own token bucket had no token within the allowed wait. Nothing was sent."""


class ServerError(SigApiError):
    """500 INTERNAL_ERROR / DATABASE_ERROR / unknown 5xx."""


class OrderStatusUnknown(SigApiError):
    """502 ORDER_STATUS_UNKNOWN (or a network failure on a write): the order MAY have
    been placed. Retrying with the same idempotency key is safe. The executor counts
    consecutive unknowns toward the kill trigger."""


class OrderNotSent(SigApiError):
    """A placement whose every attempt failed BEFORE reaching SIG (connect error, pool
    timeout). Definitively not placed: the executor rejects it and frees the reservation.
    Never raised once any attempt's outcome was uncertain."""


class ServiceUnavailable(SigApiError):
    """503 SERVICE_UNAVAILABLE."""


class TxConflict(ServiceUnavailable):
    """503 TX_CONFLICT: serializable transaction conflict; safe to retry with backoff."""


class CancelAllIncomplete(SigError):
    """cancel-all did not reach a 200 within its time budget. Orders may remain open."""

    def __init__(self, cancelled_so_far: int, last_error: Exception | None) -> None:
        self.cancelled_so_far = cancelled_so_far
        self.last_error = last_error
        super().__init__(
            f"cancel-all incomplete after time budget; cancelled so far={cancelled_so_far}; "
            f"last error={last_error!r}"
        )


_BY_CODE: dict[str, type[SigApiError]] = {
    "VALIDATION_ERROR": BadRequest,
    "INVALID_JSON": BadRequest,
    "INVALID_ID": BadRequest,
    "INVALID_CURSOR": BadRequest,
    "MISSING_API_KEY": Unauthorized,
    "INVALID_API_KEY": Unauthorized,
    "API_KEY_REVOKED": Unauthorized,
    "API_KEY_EXPIRED": Unauthorized,
    "UNAUTHORIZED": Unauthorized,
    "TERMS_NOT_ACKNOWLEDGED": TermsNotAcknowledged,
    "INSUFFICIENT_SCOPES": Forbidden,
    "FORBIDDEN": Forbidden,
    "ADMIN_REQUIRED": Forbidden,
    "ACCOUNT_BANNED": Forbidden,
    "RESIDENCE_UPDATE_REQUIRED": Forbidden,
    "NOT_FOUND": NotFound,
    "REQUEST_IN_FLIGHT": RequestInFlight,
    "RELATIONSHIP_VIOLATION": RelationshipViolation,
    "RATE_LIMITED": RateLimited,
    "INTERNAL_ERROR": ServerError,
    "DATABASE_ERROR": ServerError,
    "ORDER_STATUS_UNKNOWN": OrderStatusUnknown,
    "TX_CONFLICT": TxConflict,
    "SERVICE_UNAVAILABLE": ServiceUnavailable,
}

_BY_STATUS: dict[int, type[SigApiError]] = {
    400: BadRequest,
    401: Unauthorized,
    403: Forbidden,
    404: NotFound,
    409: Conflict,
    422: Unprocessable,
    429: RateLimited,
    502: OrderStatusUnknown,
    503: ServiceUnavailable,
}


def parse_error_envelope(body: Any) -> tuple[str | None, str, dict[str, Any]]:
    """Return (code, message, details) from an error body; tolerant of odd shapes."""
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            code = err.get("code")
            details = err.get("details")
            return (
                str(code) if code is not None else None,
                str(err.get("message") or ""),
                details if isinstance(details, dict) else {},
            )
        if isinstance(err, str):  # batch item shape: {"code": ..., "error": "msg"}
            code = body.get("code")
            return (str(code) if code is not None else None, err, {})
    return None, "", {}


def error_from_response(
    status: int, body: Any, retry_after: float | None = None
) -> SigApiError:
    """Build the most specific typed error for an HTTP error response."""
    code, message, details = parse_error_envelope(body)
    cls: type[SigApiError] | None = _BY_CODE.get(code) if code else None
    if cls is None:
        cls = _BY_STATUS.get(status)
        if cls is None:
            cls = ServerError if status >= 500 else SigApiError
    # A 409 with missingValuations is the tournament-positions valuation conflict.
    if status == 409 and cls is Conflict and "missingValuations" in details:
        cls = MissingTournamentValuation
    return cls(
        status,
        code or f"HTTP_{status}",
        message,
        details,
        retry_after=retry_after,
        body=body,
    )
