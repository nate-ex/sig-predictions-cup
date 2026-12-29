"""Per-exchange quarantine (2026-10-02 evening: ~5 h of trading lost to global kills).

Reconciliation used to engage the GLOBAL kill switch on any single-exchange position
drift: every order on every exchange cancelled, the bucket bot and the recycler gone until
``sigcup enable`` + a 9-minute restart. Most of those drifts were our own catches that
SIG's fills list had not shown yet (it can lag for hours; and when a catch fills, SIG
auto-cancels the other orders it can no longer fund, so many orders "vanish" at once).

Now, when the drift is confined to a few exchanges (``RiskLimits.
recon_quarantine_max_exchanges``), the positions read succeeded and no unknown open order
exists, reconciliation adopts SIG's positions and QUARANTINES each drifting exchange
instead (``ops/reconcile.py``):

- the risk manager rejects every NEW OPENING order there (``RejectReason.QUARANTINED``)
  until the entry expires (``RiskLimits.recon_quarantine_s``, default 30 min);
- verified risk-reducing (closing) orders still pass, so the recycler can sell the
  position back;
- a CRITICAL alert names each exchange with ours vs SIG's quantity.

Bounds (10-03 review; ``ops/reconcile.py`` ``_quarantine_blocker``): a new drift on an
exchange that is still quarantined, more than ``recon_quarantine_max_per_hour`` distinct
exchanges quarantined within ``recon_quarantine_window_s`` (``distinct_since``), or a
run's unexplained drift worth more than ``recon_quarantine_max_bankroll_frac`` of the
bankroll engage the GLOBAL kill instead. When an exchange is quarantined, a
``QuarantineEvent`` on the bus makes the bots cancel their RESTING opening orders there
(they could otherwise keep filling); risk-reducing orders stay.

``add`` on an already-quarantined exchange extends it (the later expiry wins). State is
IN MEMORY only (not persisted): a restart clears it, which is acceptable because a
restart re-adopts SIG's positions at bootstrap and runs the startup cancel-all.
ROLLBACK: ``RiskLimits.recon_drift_action = "kill"`` (old global kill on any drift).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta

import structlog

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class QuarantineEntry:
    exchange_id: str
    since: datetime
    until: datetime
    reason: str
    ours: float | None = None  # our signed quantity when quarantined
    sig: float | None = None  # SIG's signed quantity when quarantined

    def describe(self) -> str:
        qty = (f" ours={self.ours:g} sig={self.sig:g}"
               if self.ours is not None and self.sig is not None else "")
        return f"{self.exchange_id}{qty} until {self.until.isoformat()} ({self.reason})"


class Quarantine:
    """Exchanges where new opening orders are blocked for a while (see module doc)."""

    def __init__(self) -> None:
        self._entries: dict[str, QuarantineEntry] = {}
        self._history: deque[tuple[datetime, str]] = deque()  # (added at, exchange)

    def add(self, exchange_id: str, now: datetime, duration_s: float, reason: str, *,
            ours: float | None = None, sig: float | None = None) -> QuarantineEntry:
        until = now + timedelta(seconds=max(0.0, duration_s))
        old = self._entries.get(exchange_id)
        if old is not None and old.until > until:
            until = old.until
        entry = QuarantineEntry(exchange_id, old.since if old is not None and
                                old.until > now else now, until, reason, ours, sig)
        self._entries[exchange_id] = entry
        self._history.append((now, exchange_id))
        log.warning("quarantine.added", exchange_id=exchange_id, until=until.isoformat(),
                    reason=reason, ours=ours, sig=sig)
        return entry

    def active(self, exchange_id: str, now: datetime) -> QuarantineEntry | None:
        e = self._entries.get(exchange_id)
        if e is None:
            return None
        if e.until <= now:
            del self._entries[exchange_id]
            log.info("quarantine.expired", exchange_id=exchange_id)
            return None
        return e

    def release(self, exchange_id: str) -> bool:
        return self._entries.pop(exchange_id, None) is not None

    def clear(self) -> int:
        n = len(self._entries)
        self._entries.clear()
        return n

    def distinct_since(self, since: datetime) -> set[str]:
        """Exchanges quarantined (added or extended) at or after ``since``, released or
        expired ones included (older history is dropped)."""
        while self._history and self._history[0][0] < since:
            self._history.popleft()
        return {ex for _, ex in self._history}

    def entries(self, now: datetime) -> list[QuarantineEntry]:
        """Active entries (expired ones are dropped)."""
        for ex in [ex for ex, e in self._entries.items() if e.until <= now]:
            del self._entries[ex]
        return list(self._entries.values())
