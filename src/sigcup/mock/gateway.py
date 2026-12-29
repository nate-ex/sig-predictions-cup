"""Order-write endpoint semantics for the mock: idempotency, batch, multi-leg, cancel-all.

Pure Python (no HTTP) so tests can drive it directly. Every method returns
``(status, body, headers)``.

Idempotency (per profile and endpoint): the request identity is the canonical JSON of the
body minus ``idempotencyKey`` with ``tournamentId`` resolved. Same key + same identity
replays the stored completed response; a different identity returns 409 CONFLICT.
Only completed outcomes are stored (single: 200; batch: 200/207/422; multi-leg: 200), so
validation errors and not-open rejections can be retried under the same key.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from sigcup.mock.engine import Engine, EngineError, ParsedOrder
from sigcup.mock.faults import FaultInjector, FaultKind

Response = tuple[int, dict[str, Any], dict[str, str]]


@dataclass
class _Entry:
    identity: str
    status: int | None = None  # completed status, None while incomplete
    body: dict[str, Any] | None = None
    items: dict[int, dict[str, Any]] = field(default_factory=dict)  # batch per-index results


def _err(status: int, code: str, message: str, details: dict[str, Any] | None = None) -> Response:
    return status, EngineError(status, code, message, details).body(), {}


class OrderDesk:
    def __init__(self, engine: Engine, faults: FaultInjector, tournament_id: str) -> None:
        self.engine = engine
        self.faults = faults
        self.tournament_id = tournament_id
        self._store: dict[tuple[str, str, str], _Entry] = {}
        self.relationships: dict[str, set[str]] = {}  # relationship id -> member exchanges

    def reset(self) -> None:
        self._store.clear()

    # ---- helpers ------------------------------------------------------------------------

    def _check_tournament(self, value: Any) -> None:
        if value is not None and value != self.tournament_id:
            raise EngineError(403, "FORBIDDEN", "Not a member of the requested tournament")

    def _identity(self, body: dict[str, Any]) -> str:
        def resolve(o: Any) -> Any:
            if isinstance(o, dict):
                d = {k: resolve(v) for k, v in o.items() if k != "idempotencyKey"}
                if "exchangeId" in d:
                    d.setdefault("tournamentId", self.tournament_id)
                return d
            if isinstance(o, list):
                return [resolve(v) for v in o]
            return o

        raw = json.dumps(resolve(body), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()

    def _key(self, body: dict[str, Any]) -> str:
        key = body.get("idempotencyKey")
        if not isinstance(key, str) or not key:
            raise EngineError(
                400, "VALIDATION_ERROR", "idempotencyKey is required", {"field": "idempotencyKey"}
            )
        return key

    def _lookup(self, profile: str, ns: str, key: str, identity: str) -> _Entry:
        entry = self._store.get((profile, ns, key))
        if entry is None:
            entry = _Entry(identity)
            self._store[(profile, ns, key)] = entry
        elif entry.identity != identity:
            raise EngineError(409, "CONFLICT", "idempotencyKey reused with a different payload")
        return entry

    @staticmethod
    def _unknown() -> Response:
        return _err(
            502,
            "ORDER_STATUS_UNKNOWN",
            "The engine may have accepted the order but did not confirm it in time",
        )

    # ---- POST /orders -----------------------------------------------------------------

    def place_single(self, profile: str, body: Any, path: str = "/orders") -> Response:
        try:
            if not isinstance(body, dict):
                raise EngineError(400, "VALIDATION_ERROR", "body must be an object")
            key = self._key(body)
            self._check_tournament(body.get("tournamentId"))
            entry = self._lookup(profile, "single", key, self._identity(body))
            if entry.status is not None and entry.body is not None:
                return entry.status, entry.body, {}
            parsed = self.engine.parse_order(body)
            order = self.engine.place(profile, parsed)
        except EngineError as e:
            return e.status, e.body(), {}
        entry.status, entry.body = 200, self.engine.order_response(order)
        if self.faults.take(FaultKind.ORDER_STATUS_UNKNOWN, path, "POST"):
            return self._unknown()
        return 200, entry.body, {}

    # ---- POST /orders/batch -----------------------------------------------------------

    def place_batch(self, profile: str, body: Any, path: str = "/orders/batch") -> Response:
        try:
            if not isinstance(body, dict):
                raise EngineError(400, "VALIDATION_ERROR", "body must be an object")
            key = self._key(body)
            orders = body.get("orders")
            if not isinstance(orders, list) or not 1 <= len(orders) <= 50:
                raise EngineError(
                    400, "VALIDATION_ERROR", "orders must contain 1..50 items", {"field": "orders"}
                )
            parsed: list[ParsedOrder] = []
            for i, raw in enumerate(orders):
                try:
                    parsed.append(self.engine.parse_order(raw, where=f"orders[{i}]"))
                    self._check_tournament(raw.get("tournamentId"))
                except EngineError as e:
                    e.details = {**e.details, "index": i}
                    raise
            entry = self._lookup(profile, "batch", key, self._identity(body))
            if entry.status is not None and entry.body is not None:
                return entry.status, entry.body, {}
            self.engine.check_open()
        except EngineError as e:
            return e.status, e.body(), {}

        partial = self.faults.take(FaultKind.BATCH_PARTIAL, path, "POST")
        budget = int(partial.params.get("after_items", 1)) if partial else None
        issued = 0
        for i, order in enumerate(parsed):
            prior = entry.items.get(i)
            if prior is not None and not (prior["status"] == 429 or prior["status"] >= 500):
                continue  # terminal: replay
            if budget is not None and issued >= budget:
                return _err(
                    503,
                    "SERVICE_UNAVAILABLE",
                    "Batch stopped at its execution budget; retry with the same key",
                    {"issued": issued},
                )
            issued += 1
            try:
                placed = self.engine.place(profile, order)
                entry.items[i] = {
                    "index": i,
                    "ok": True,
                    "status": 200,
                    "data": self.engine.order_response(placed),
                }
            except EngineError as e:
                entry.items[i] = {"index": i, "ok": False, "status": e.status, "data": e.body()}

        results = [entry.items[i] for i in range(len(parsed))]
        n_ok = sum(1 for r in results if r["ok"])
        transient = [
            r for r in results if not r["ok"] and (r["status"] == 429 or r["status"] >= 500)
        ]
        if n_ok == len(results):
            status = 200
        elif n_ok:
            status = 207
        elif not transient:
            status = 422
        elif all(r["status"] == 429 for r in results):
            status = 429
        elif all(r["status"] == 502 for r in results):
            status = 502
        else:
            status = 503
        envelope = {"results": results}
        if status in (200, 207, 422):
            entry.status, entry.body = status, envelope
            if self.faults.take(FaultKind.ORDER_STATUS_UNKNOWN, path, "POST"):
                return (
                    502,
                    {
                        "results": [
                            {
                                "index": r["index"],
                                "ok": False,
                                "status": 502,
                                "data": {
                                    "code": "ORDER_STATUS_UNKNOWN",
                                    "error": "dispatch outcome unknown",
                                },
                            }
                            for r in results
                        ]
                    },
                    {},
                )
        return status, envelope, {}

    # ---- POST /orders/multi-leg -------------------------------------------------------

    def place_multi_leg(self, profile: str, body: Any, path: str = "/orders/multi-leg") -> Response:
        try:
            if not isinstance(body, dict):
                raise EngineError(400, "VALIDATION_ERROR", "body must be an object")
            key = self._key(body)
            legs = body.get("legs")
            if not isinstance(legs, list) or not 1 <= len(legs) <= 10:
                raise EngineError(
                    400, "VALIDATION_ERROR", "legs must contain 1..10 items", {"field": "legs"}
                )
            parsed = []
            for i, raw in enumerate(legs):
                try:
                    parsed.append(self.engine.parse_order(raw, where=f"legs[{i}]"))
                    self._check_tournament(raw.get("tournamentId"))
                except EngineError as e:
                    e.details = {**e.details, "leg": i}
                    raise
            ex_ids = [p.exchange_id for p in parsed]
            if len(set(ex_ids)) != len(ex_ids):
                raise EngineError(400, "VALIDATION_ERROR", "duplicate legs for the same exchange")
            entry = self._lookup(profile, "multi", key, self._identity(body))
            if entry.status is not None and entry.body is not None:
                return entry.status, entry.body, {}
            constraint = body.get("relationshipConstraint")
            if constraint is not None:
                self._check_constraint(str(constraint), ex_ids)
            self.engine.check_open()
        except EngineError as e:
            return e.status, e.body(), {}

        saved = self.engine.snapshot_state()
        results = []
        for i, order in enumerate(parsed):
            try:
                placed = self.engine.place(profile, order)
            except EngineError as e:
                self.engine.restore_state(saved)
                e.details = {**e.details, "leg": i}
                return e.status, e.body(), {}
            results.append({"index": i, "data": self.engine.order_response(placed)})
        entry.status, entry.body = 200, {"results": results}
        if self.faults.take(FaultKind.ORDER_STATUS_UNKNOWN, path, "POST"):
            return self._unknown()
        return 200, entry.body, {}

    def _check_constraint(self, rel_id: str, exchange_ids: list[str]) -> None:
        members = self.relationships.get(rel_id)
        if members is None:
            raise EngineError(422, "RELATIONSHIP_VIOLATION", f"Unknown relationship {rel_id}")
        outsiders = [e for e in exchange_ids if e not in members]
        if outsiders:
            raise EngineError(
                422,
                "RELATIONSHIP_VIOLATION",
                "Legs outside the relationship",
                {"outsiders": outsiders},
            )

    # ---- POST /orders/cancel-all -----------------------------------------------------

    def cancel_all(self, profile: str, body: Any, path: str = "/orders/cancel-all") -> Response:
        body = body or {}
        try:
            if not isinstance(body, dict):
                raise EngineError(400, "VALIDATION_ERROR", "body must be an object")
            ex, mk = body.get("exchangeId"), body.get("marketId")
            if ex is not None and mk is not None:
                raise EngineError(
                    400, "VALIDATION_ERROR", "exchangeId and marketId are mutually exclusive"
                )
            self._check_tournament(body.get("tournamentId"))
        except EngineError as e:
            return e.status, e.body(), {}
        kw: dict[str, Any] = {
            "exchange_id": None if ex is None else str(ex),
            "market_id": None if mk is None else str(mk),
        }
        fault = self.faults.take(FaultKind.CANCEL_ALL_PARTIAL, path, "POST")
        if fault is not None:
            n = self.engine.cancel_all(profile, limit=int(fault.params.get("max_cancel", 1)), **kw)
            return _err(
                503,
                "SERVICE_UNAVAILABLE",
                "Cancellation paused before it finished",
                {"cancelled": n},
            )
        return 200, {"cancelled": self.engine.cancel_all(profile, **kw)}, {}
