"""Loss stops (policy section 2).

- **Mark basis** (Nate 15:35, ``RiskLimits.loss_mark_basis``): ``"fv"`` (default) marks
  every position at OUR fair value (FV engine; FV older than ``loss_fv_max_age_s`` or
  missing -> SIG's mark for that position). SIG's own (VWAP-based) total P&L is then an
  ALERT-ONLY signal: WARN if it falls more than ``sig_pnl_alert_drop`` within 60 min. The
  "worse of ours and SIG's" cross-check stays for cash/position consistency only: the
  stops use min(ours, SIG cash + positions at OUR marks - initial balance), so a
  realized loss our ledger missed still counts, but SIG's marks never do. The positions
  in that sum are SIG's latest REST snapshot plus fills applied since
  (``ExposureBook.rest_position_value``; our book's only before the first snapshot), so
  a fill the book missed is not a loss of its whole cost (Montana 64k catch, 10-02).
  When the fast position poll's snapshot is newer than the adopted one, its
  quantities are used instead (10-03 review; prices: our marks, else SIG's).
  ``"sig"`` = the pre-reform rule (SIG marks; worse of ours and SIG's total): rollback.
- **Hourly** (rolling 60 min): P&L = realized + mark-to-market (see mark basis).
  Measured as the drop from the highest P&L seen in the last 60 minutes to now
  (peak-to-now; stricter than start-to-now, and equal to it when P&L only falls).
  ``<= -4,000`` -> pause all bots (risk-reducing orders still allowed) + CRITICAL alert.
- **Daily** (ET calendar day): P&L now minus P&L at the start of the ET day.
  ``<= -10,000`` -> KILL switch. Counts everything.
- **D3 exception** (decisions log): for the hourly computation ONLY, until
  ``OPEN_AT + hourly_stop_sniper_spread_exclusion`` (2 h), the ENTRY SPREAD of sniper
  lots (mark-vs-entry gap frozen at the first mark after each fill) is excluded. Later
  price moves on sniper lots still count, exactly as Nate approved. Every point
  in the window is valued under the rule in force *now*, so the exclusion ending at
  exactly 2 h does not create an artificial step inside the window.

``LossMonitor`` is pure (clock passed in through the observations); ``LossGuard`` wires it
to the ExposureBook, a mark source, the risk state, the kill switch and the bus.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

import structlog

from sigcup.core.bus import EventBus
from sigcup.core.clock import OPEN_AT, Clock, et_day
from sigcup.core.config import RiskLimits
from sigcup.core.interfaces import FairValueProvider
from sigcup.core.models import AlertEvent, AlertLevel, PauseEvent
from sigcup.risk.exposure import ExposureBook
from sigcup.risk.state import Ledger, RiskState

log = structlog.get_logger(__name__)

WINDOW = timedelta(minutes=60)
CASH_CHECK_SETTLE_S = 30.0


@dataclass(frozen=True)
class PnlPoint:
    ts: datetime
    realized: float
    unrealized: float  # all positions at SIG marks
    sniper_unrealized: float  # frozen entry spread of open sniper lots (D3), not later moves

    def total(self) -> float:
        return self.realized + self.unrealized

    def hourly_value(self, exclude_sniper: bool) -> float:
        return self.total() - (self.sniper_unrealized if exclude_sniper else 0.0)


@dataclass(frozen=True)
class LossStatus:
    ts: datetime
    hourly_pnl: float
    daily_pnl: float
    hourly_breached: bool
    daily_breached: bool
    sniper_exclusion_active: bool


class LossMonitor:
    def __init__(
        self,
        limits: RiskLimits,
        *,
        open_at: datetime = OPEN_AT,
        ledger: Ledger | None = None,
    ) -> None:
        self._limits = limits
        self._open_at = open_at
        self._ledger = ledger
        self._points: deque[PnlPoint] = deque()
        self._last: PnlPoint | None = None
        self._day: str | None = None
        self._day_baseline: float | None = None
        if ledger is not None and ledger.data.daily_baseline_day is not None:
            self._day = ledger.data.daily_baseline_day
            self._day_baseline = ledger.data.daily_baseline_pnl

    @property
    def limits(self) -> RiskLimits:
        return self._limits

    def set_limits(self, limits: RiskLimits) -> None:
        """Live change of the loss stops (POST /tune, Nate 10-02 ~10:45 ET): the next
        ``observe`` compares against the new hourly / daily stops. Never awaits."""
        self._limits = limits

    def exclusion_active(self, now: datetime) -> bool:
        return now < self._open_at + self._limits.hourly_stop_sniper_spread_exclusion

    def observe(self, point: PnlPoint) -> LossStatus:
        now = point.ts
        day = et_day(now)
        if day != self._day or self._day_baseline is None:
            # New ET day: baseline is the last P&L seen before midnight, else this one.
            prev = self._last.total() if self._last is not None else point.total()
            self._day, self._day_baseline = day, prev
            if self._ledger is not None:
                self._ledger.set_daily_baseline(day, prev)
        self._points.append(point)
        self._last = point
        while self._points and self._points[0].ts < now - WINDOW:
            self._points.popleft()
        excl = self.exclusion_active(now)
        peak = max(p.hourly_value(excl) for p in self._points)
        hourly = point.hourly_value(excl) - peak
        daily = point.total() - self._day_baseline
        return LossStatus(
            ts=now,
            hourly_pnl=hourly,
            daily_pnl=daily,
            hourly_breached=hourly <= self._limits.hourly_loss_stop,
            daily_breached=daily <= self._limits.daily_loss_stop,
            sniper_exclusion_active=excl,
        )


class MarkSource(Protocol):
    def mark(self, exchange_id: str) -> float | None:
        """SIG valuation price (YES terms) of an exchange, or None if unknown."""
        ...


class KillTrigger(Protocol):
    def trigger(self, reason: str, actor: str) -> object: ...


class PollSnapshot(Protocol):
    """``ops.position_poll.PositionSnapshot`` (not imported: risk must not depend on
    ops)."""

    @property
    def as_of(self) -> datetime: ...

    @property
    def qty(self) -> Mapping[str, float]: ...


class LossGuard:
    """Periodically (and after fills) computes P&L and fires the stops."""

    def __init__(
        self,
        *,
        monitor: LossMonitor,
        book: ExposureBook,
        marks: MarkSource,
        state: RiskState,
        kill: KillTrigger,
        clock: Clock,
        bus: EventBus | None = None,
        on_alert: Callable[[AlertEvent], Awaitable[None]] | None = None,
        fair_values: FairValueProvider | None = None,
        initial_balance: float | None = None,
        position_poll: Callable[[], PollSnapshot | None] | None = None,
    ) -> None:
        self._monitor = monitor
        self._position_poll = position_poll
        self.set_limits = monitor.set_limits  # live change of the loss stops (POST /tune)
        self._book = book
        self._marks = marks
        self._state = state
        self._kill = kill
        self._clock = clock
        self._bus = bus
        self._on_alert = on_alert
        self._fv = fair_values if fair_values is not None else book.fair_values
        self.initial_balance = initial_balance
        self.last: LossStatus | None = None
        self.last_point: PnlPoint | None = None  # latest P&L (auto-scaler)
        self._last_marks: dict[str, float] = {}
        self._external_total: float | None = None
        self._sig_points: deque[tuple[datetime, float]] = deque()
        self.sig_alert_active = False
        self.last_sig_drop: float | None = None
        self.last_cash_total: float | None = None  # SIG cash + our marks - initial

    @property
    def fv_basis(self) -> bool:
        return self._monitor.limits.loss_mark_basis == "fv"

    def set_external_total(self, total_pnl: float | None) -> None:
        """SIG's own total P&L (account value - initial balance), refreshed on every
        reconciliation. ``sig`` basis: the stops use the WORSE of ours and SIG's. ``fv``
        basis: alert-only (``check_sig_pnl``)."""
        self._external_total = total_pnl
        if total_pnl is not None:
            self._sig_points.append((self._clock.now(), float(total_pnl)))

    def _fv_mark(self, exchange_id: str) -> float | None:
        if self._fv is None:
            return None
        fv = self._fv.get(exchange_id)
        if fv is None or not (math.isfinite(fv.p) and 0.0 <= fv.p <= 1.0):
            return None
        if fv.age_s(self._clock.now()) > self._monitor.limits.loss_fv_max_age_s:
            return None
        return float(fv.p)

    def _sig_mark(self, exchange_id: str) -> float | None:
        m = self._marks.mark(exchange_id)
        if m is not None:
            self._last_marks[exchange_id] = m
            return m
        return self._last_marks.get(exchange_id)

    def _mark(self, exchange_id: str) -> float | None:
        if self.fv_basis:
            p = self._fv_mark(exchange_id)
            if p is not None:
                return p
        return self._sig_mark(exchange_id)

    def _poll_snapshot(self) -> tuple[datetime, Mapping[str, float]] | None:
        """The fast position poll's latest (as_of, quantities), None if not wired / no
        read yet / broken (the adopted snapshot is used then)."""
        if self._position_poll is None:
            return None
        try:
            snap = self._position_poll()
        except Exception:
            log.exception("loss.position_poll_failed")
            return None
        return None if snap is None else (snap.as_of, snap.qty)

    async def check_sig_pnl(self) -> float | None:
        """``fv`` basis: SIG's own P&L as an alert-only signal. Returns the drop from the
        60-min peak (<= 0); WARN once per episode when it is <= -sig_pnl_alert_drop."""
        now = self._clock.now()
        while self._sig_points and self._sig_points[0][0] < now - WINDOW:
            self._sig_points.popleft()
        if not self._sig_points:
            self.last_sig_drop = None
            return None
        peak = max(v for _, v in self._sig_points)
        drop = self._sig_points[-1][1] - peak
        self.last_sig_drop = drop
        limit = self._monitor.limits.sig_pnl_alert_drop
        breached = drop <= -limit
        if breached and not self.sig_alert_active:
            await self._alert(
                "SIG-valued P&L dropped (alert only)",
                f"SIG's own P&L fell {-drop:,.0f} in the last 60 min (alert at "
                f"{limit:,.0f}). Loss stops use our fair value and did NOT fire on this. "
                "Check whether SIG's marks moved (VWAP) or we really lost money.",
                level=AlertLevel.WARN)
        self.sig_alert_active = breached
        return drop

    async def _alert(self, title: str, body: str,
                     level: AlertLevel = AlertLevel.CRITICAL) -> None:
        event = AlertEvent(level=level, title=title, body=body)
        if level is AlertLevel.CRITICAL:
            log.critical("loss.alert", title=title, body=body)
        else:
            log.warning("loss.alert", title=title, body=body)
        if self._bus is not None:
            await self._bus.publish(event)
        if self._on_alert is not None:
            await self._on_alert(event)

    async def tick(self) -> LossStatus:
        inputs = self._book.pnl_inputs(self._mark)
        realized = inputs.realized
        if not self.fv_basis:
            ext = self._external_total
            if ext is not None and ext < realized + inputs.unrealized:
                realized = ext - inputs.unrealized  # take SIG's (worse) total
        else:
            # Cash/position consistency only: SIG's cash + OUR marks of our positions.
            # Used only once the balance read has settled (CASH_CHECK_SETTLE_S): a fill
            # executed just before the read may not be in our book yet, which would look
            # like a loss of its whole cost for a moment.
            cash = self._book.cash_estimate(conservative=False)
            snap = self._book.cash_snapshot
            settled = snap is not None and (
                self._clock.now() - snap[1]).total_seconds() >= CASH_CHECK_SETTLE_S
            self.last_cash_total = None
            if cash is not None and settled and self.initial_balance is not None:
                # Positions valued from SIG's latest REST positions snapshot (+ fills
                # applied since), so cash and positions come from the SAME source: a
                # fill our book missed (SIG's fills list lags for hours) is in SIG's
                # cash AND SIG's positions, not a "loss" of its whole cost (Montana
                # 10-02: a 64k catch missing from the book > the 60k daily stop -> false
                # kill). No snapshot yet: our book's positions (the old rule).
                rest_value = getattr(self._book, "rest_position_value", None)
                pos_value = (rest_value(self._mark, poll=self._poll_snapshot())
                             if rest_value is not None else None)
                if pos_value is None:
                    pos_value = inputs.position_value
                cash_total = cash + pos_value - self.initial_balance
                self.last_cash_total = cash_total
                if cash_total < realized + inputs.unrealized:
                    realized = cash_total - inputs.unrealized
            await self.check_sig_pnl()
        point = PnlPoint(self._clock.now(), realized, inputs.unrealized,
                         inputs.sniper_unrealized)
        self.last_point = point
        status = self._monitor.observe(point)
        self.last = status
        if inputs.missing_marks:
            log.warning("loss.missing_marks", exchanges=inputs.missing_marks[:20],
                        count=len(inputs.missing_marks))
        if status.daily_breached and not self._state.killed:
            reason = (f"daily loss stop: {status.daily_pnl:,.0f} <= "
                      f"{self._monitor.limits.daily_loss_stop:,.0f}")
            self._kill.trigger(reason, "auto:daily_loss")
        if status.hourly_breached and not self._state.paused:
            reason = (f"hourly loss stop: {status.hourly_pnl:,.0f} <= "
                      f"{self._monitor.limits.hourly_loss_stop:,.0f}")
            try:
                self._state.set_paused(reason, "auto:hourly_loss")
            except OSError:
                log.critical("loss.pause_persist_failed")  # in-memory pause still holds
            if self._bus is not None:
                await self._bus.publish(PauseEvent(active=True, scope="all", reason=reason))
            await self._alert("Hourly loss stop: all bots paused",
                              f"{reason}. Risk-reducing orders still allowed. "
                              "Nate must re-enable (sigcup enable --reason ...).")
        return status
