"""Fault injection for the mock SIG server.

Toggle from Python (``state.faults.inject(...)``) or HTTP (``POST /_admin/faults``).

Kinds
-----
- ``rate_limit``            429 RATE_LIMITED + ``Retry-After: 60`` (nothing executed)
- ``tx_conflict``           503 TX_CONFLICT (nothing executed)
- ``service_unavailable``   503 SERVICE_UNAVAILABLE (nothing executed)
- ``request_in_flight``     409 REQUEST_IN_FLIGHT (nothing executed)
- ``latency``               sleep ``params.ms`` before handling
- ``order_status_unknown``  order/batch/multi-leg IS executed and stored, response is 502
                            ORDER_STATUS_UNKNOWN; a same-key retry replays the stored result
- ``batch_partial``         batch issues ``params.after_items`` (default 1) items, then 503;
                            placed orders are kept, a same-key retry resumes
- ``cancel_all_partial``    cancel-all removes ``params.max_cancel`` (default 1) orders, then
                            503 SERVICE_UNAVAILABLE with ``details.cancelled``

``count`` = how many matching requests the fault fires on (``None`` = until cleared).
``path`` = regex fullmatched against the API path without the ``/api/v1`` prefix
(e.g. ``/orders`` or ``/orders/.*``); ``method`` = HTTP method filter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class FaultKind(StrEnum):
    RATE_LIMIT = "rate_limit"
    TX_CONFLICT = "tx_conflict"
    SERVICE_UNAVAILABLE = "service_unavailable"
    REQUEST_IN_FLIGHT = "request_in_flight"
    LATENCY = "latency"
    ORDER_STATUS_UNKNOWN = "order_status_unknown"
    BATCH_PARTIAL = "batch_partial"
    CANCEL_ALL_PARTIAL = "cancel_all_partial"


# Faults applied by the HTTP middleware before the handler runs (nothing executes).
PRE_HANDLER: tuple[FaultKind, ...] = (
    FaultKind.RATE_LIMIT,
    FaultKind.TX_CONFLICT,
    FaultKind.SERVICE_UNAVAILABLE,
    FaultKind.REQUEST_IN_FLIGHT,
)


@dataclass
class Fault:
    kind: FaultKind
    remaining: int | None = 1
    path: str | None = None
    method: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    fired: int = 0

    def matches(self, kind: FaultKind, path: str, method: str) -> bool:
        if self.kind is not kind:
            return False
        if self.remaining is not None and self.remaining <= 0:
            return False
        if self.method and self.method.upper() != method.upper():
            return False
        return not (self.path and re.fullmatch(self.path, path) is None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "remaining": self.remaining,
            "path": self.path,
            "method": self.method,
            "params": self.params,
            "fired": self.fired,
        }


class FaultInjector:
    def __init__(self) -> None:
        self._faults: list[Fault] = []

    def inject(
        self,
        kind: FaultKind | str,
        count: int | None = 1,
        *,
        path: str | None = None,
        method: str | None = None,
        **params: Any,
    ) -> Fault:
        fault = Fault(FaultKind(kind), count, path, method, dict(params))
        self._faults.append(fault)
        return fault

    def take(self, kind: FaultKind, path: str, method: str) -> Fault | None:
        """Consume one firing of the first matching fault, or return None."""
        for fault in self._faults:
            if fault.matches(kind, path, method):
                fault.fired += 1
                if fault.remaining is not None:
                    fault.remaining -= 1
                self._faults = [f for f in self._faults if f.remaining is None or f.remaining > 0]
                return fault
        return None

    def clear(self) -> None:
        self._faults.clear()

    def active(self) -> list[dict[str, Any]]:
        return [f.to_dict() for f in self._faults]
