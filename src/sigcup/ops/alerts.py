"""Alerts: plain-English templates, a coalescing Telegram dispatcher, the bus router,
and the day-1 heartbeat.

Wiring (app startup)::

    tg = TelegramClient(settings.telegram_bot_token, settings.telegram_chat_id)
    dispatcher = AlertDispatcher(tg)
    router = AlertRouter(bus, dispatcher)
    heartbeat = Heartbeat(dispatcher, snapshot=my_async_snapshot_fn)
    tasks = [dispatcher.run(), router.run(), heartbeat.run()]

Every alert is ALWAYS written to the console log (structlog) at its level, so nothing
is lost if Telegram is unconfigured or down. Telegram delivery failures are logged at
ERROR/CRITICAL with the alert text.

Telegram limits: about 1 message/second per chat. Bursts are coalesced into a single
message (critical first) and multi-chunk messages are paced at ``min_interval_s``.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol

import structlog
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import ET
from sigcup.core.config import PROJECT_ROOT
from sigcup.core.models import AlertEvent, AlertLevel, Event, KillEvent, PauseEvent, utcnow
from sigcup.ops.telegram import MAX_MESSAGE_CHARS, TelegramClient, TelegramError, split_message

log = structlog.get_logger(__name__)

_LEVEL_ORDER = {AlertLevel.CRITICAL: 0, AlertLevel.WARN: 1, AlertLevel.INFO: 2}


# --------------------------------------------------------------------------------------
# Number formatting
# --------------------------------------------------------------------------------------


def fmt_money(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:+,.0f}" if signed else f"{x:,.0f}"


def fmt_pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x * 100:.{digits}f}%"


# --------------------------------------------------------------------------------------
# Templates: bus events -> (level, text)
# --------------------------------------------------------------------------------------


def format_kill(event: KillEvent) -> tuple[AlertLevel, str]:
    if event.active:
        return AlertLevel.CRITICAL, (
            "KILL SWITCH ENGAGED\n"
            f"Why: {event.reason}\n"
            f"Triggered by: {event.actor}\n"
            "What is happening: every open order is being cancelled, all bots are "
            "stopped or paused, and no new orders can be sent.\n"
            "Nothing trades again until Nate re-enables it with a recorded reason."
        )
    return AlertLevel.WARN, (
        "Kill switch RELEASED\n"
        f"By: {event.actor}\n"
        f"Reason given: {event.reason}\n"
        "New orders are allowed again. The bucket bot and the recycler resume on "
        "their own (no restart); other bots that exited still need a restart."
    )


def format_pause(event: PauseEvent) -> tuple[AlertLevel, str]:
    who = "all bots" if event.scope == "all" else f"'{event.scope}'"
    if event.active:
        return AlertLevel.WARN, (
            f"PAUSED: {who}\n"
            f"Why: {event.reason}\n"
            "Paused bots send no new orders. This is not the kill switch: existing "
            "orders are not force-cancelled by the pause itself."
        )
    return AlertLevel.INFO, f"Resumed: {who}\nReason: {event.reason}"


def format_alert(event: AlertEvent) -> tuple[AlertLevel, str]:
    text = event.title if not event.body else f"{event.title}\n{event.body}"
    return event.level, text


def format_event(event: Event) -> tuple[AlertLevel, str] | None:
    if isinstance(event, KillEvent):
        return format_kill(event)
    if isinstance(event, PauseEvent):
        return format_pause(event)
    if isinstance(event, AlertEvent):
        return format_alert(event)
    return None


# --------------------------------------------------------------------------------------
# Templates for producers: build an AlertEvent and publish it on the bus.
# --------------------------------------------------------------------------------------


def loss_stop_alert(
    window: Literal["hourly", "daily"], pnl: float, limit: float, action: str | None = None
) -> AlertEvent:
    if action is None:
        action = (
            "All bots are paused for the rest of the hour."
            if window == "hourly"
            else "The kill switch has been engaged."
        )
    level = AlertLevel.WARN if window == "hourly" else AlertLevel.CRITICAL
    return AlertEvent(
        level=level,
        title=f"{window.capitalize()} loss stop hit",
        body=(
            f"P&L this {'hour' if window == 'hourly' else 'day'}: {fmt_money(pnl, signed=True)} "
            "SUSQies "
            f"(limit {fmt_money(limit, signed=True)}).\n{action}"
        ),
    )


def recon_drift_alert(
    detail: str,
    drift_frac: float | None = None,
    unknown_orders: int = 0,
    kill: bool = True,
) -> AlertEvent:
    lines = [
        "Our records and SIG's records disagree.",
        f"Size of the gap: {fmt_pct(drift_frac)}" if drift_frac is not None else "",
        f"Orders on SIG we do not recognise: {unknown_orders}" if unknown_orders else "",
        f"Details: {detail}",
        "Kill switch engaged until a human checks." if kill else "Watching; no action yet.",
    ]
    return AlertEvent(
        level=AlertLevel.CRITICAL if kill else AlertLevel.WARN,
        title="Reconciliation drift",
        body="\n".join(x for x in lines if x),
    )


def probe_failed_alert(probe: str, detail: str) -> AlertEvent:
    return AlertEvent(
        level=AlertLevel.WARN,
        title=f"Probe {probe} failed",
        body=f"{detail}\nThe probe's question stays unanswered; dependent strategies stay off.",
    )


def sniper_summary_alert(
    *,
    placed: int,
    filled: int,
    spent: float,
    budget: float,
    rejected: int = 0,
    errors: int = 0,
    top_fills: list[str] | None = None,
) -> AlertEvent:
    lines = [
        f"Orders sent: {placed}, filled: {filled}, blocked by risk: {rejected}, errors: {errors}",
        f"Spent {fmt_money(spent)} of the {fmt_money(budget)} SUSQie sniper budget "
        f"({fmt_pct(spent / budget if budget else None, 0)}).",
    ]
    if top_fills:
        lines.append("Biggest fills:")
        lines.extend(f"  - {f}" for f in top_fills[:5])
    return AlertEvent(level=AlertLevel.INFO, title="Opening sniper summary", body="\n".join(lines))


def error_alert(component: str, error: str, critical: bool = False) -> AlertEvent:
    return AlertEvent(
        level=AlertLevel.CRITICAL if critical else AlertLevel.WARN,
        title=f"Error in {component}",
        body=error[:1500],
    )


# --------------------------------------------------------------------------------------
# Dispatcher: coalesce + rate-limit + console fallback
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Pending:
    level: AlertLevel
    text: str
    at: float


@dataclass
class DispatcherStats:
    submitted: int = 0
    messages_sent: int = 0
    failures: int = 0
    dropped: int = 0
    deduped: int = 0
    last_error: str | None = None  # TelegramError text: never contains the bot token
    extra: dict[str, Any] = field(default_factory=dict)
    # Delivery health (2026-10-03: a 2 h halt went unnoticed). Wall-clock times.
    consecutive_failures: int = 0
    last_error_at: datetime | None = None
    last_sent_at: datetime | None = None
    failing_since: datetime | None = None  # first failure of the current streak


def coalesce(items: list[_Pending], dropped: int = 0) -> str:
    """One message for a burst: critical first, otherwise in arrival order."""
    if len(items) == 1 and not dropped:
        it = items[0]
        return it.text if it.level is AlertLevel.INFO else f"[{it.level.value.upper()}] {it.text}"
    ordered = sorted(items, key=lambda p: (_LEVEL_ORDER[p.level], p.at))
    top = ordered[0].level.value.upper() if ordered else "INFO"
    header = f"{len(items)} alerts (most severe: {top})"
    body = "\n\n".join(f"[{p.level.value.upper()}] {p.text}" for p in ordered)
    tail = f"\n\n({dropped} older info alerts dropped to stay within limits)" if dropped else ""
    return f"{header}\n\n{body}{tail}"


def _dedupe_key(text: str) -> str:
    first = text.split("\n", 1)[0].strip()
    if first.startswith("Kill: cancel-all on "):
        return "Kill: cancel-all on <key>" + (" failing" if "failing" in first else first[-20:])
    if first.startswith("Heartbeat "):
        return "Heartbeat"
    lines = text.split("\n")
    # Title + first body line (e.g. a kill's reason), so a NEW reason is never muted.
    return "\n".join(x.strip() for x in lines[:2])


class AlertDispatcher:
    """Non-blocking ``submit``; a background ``run`` loop delivers to Telegram."""

    def __init__(
        self,
        telegram: TelegramClient | None,
        *,
        min_interval_s: float = 1.0,
        coalesce_window_s: float = 0.5,
        max_pending: int = 200,
        monotonic: Callable[[], float] = time.monotonic,
        dedupe_window_s: float = 600.0,
        fail_critical_after: int = 3,
        wall_clock: Callable[[], datetime] = utcnow,
    ) -> None:
        # Telegram de-dupe (Nate 2026-10-02 "a million notifications"): an alert whose
        # key (first line; "Kill: cancel-all on '<key>' failing" collapses across keys)
        # was sent within dedupe_window_s is logged but not re-sent.
        self._dedupe_window = dedupe_window_s
        self._last_by_key: dict[str, float] = {}
        self._tg = telegram
        self._min_interval = min_interval_s
        self._window = coalesce_window_s
        self._max_pending = max_pending
        self._mono = monotonic
        self._pending: list[_Pending] = []
        self._dropped = 0
        self._wake = asyncio.Event()
        self._last_sent = float("-inf")
        self.stats = DispatcherStats()
        self._warned_unconfigured = False
        # N failed sends in a row = Telegram delivery is DOWN: CRITICAL log + dashboard.
        self.fail_critical_after = max(1, fail_critical_after)
        self._wall = wall_clock

    @property
    def telegram_enabled(self) -> bool:
        return self._tg is not None and self._tg.configured

    def submit(self, level: AlertLevel, text: str, *, force: bool = False) -> None:
        """Queue an alert. Always logs to the console immediately. ``force`` bypasses the
        de-dupe window (halt reminders must repeat)."""
        self.stats.submitted += 1
        if level is AlertLevel.CRITICAL:
            log.critical("alert", level=level.value, text=text)
        elif level is AlertLevel.WARN:
            log.warning("alert", level=level.value, text=text)
        else:
            log.info("alert", level=level.value, text=text)
        key = _dedupe_key(text)
        now = self._mono()
        last = self._last_by_key.get(key)
        if not force and last is not None and now - last < self._dedupe_window:
            self.stats.deduped += 1
            return
        self._last_by_key[key] = now
        if not self.telegram_enabled:
            if not self._warned_unconfigured:
                self._warned_unconfigured = True
                log.warning("alert.telegram_not_configured", note="alerts go to console only")
            return
        self._pending.append(_Pending(level, text, self._mono()))
        if len(self._pending) > self._max_pending:
            # Drop the oldest INFO first; never drop WARN/CRITICAL.
            for i, p in enumerate(self._pending):
                if p.level is AlertLevel.INFO:
                    del self._pending[i]
                    self._dropped += 1
                    self.stats.dropped += 1
                    break
        self._wake.set()

    def submit_event(self, event: Event) -> bool:
        formatted = format_event(event)
        if formatted is None:
            return False
        self.submit(*formatted)
        return True

    @property
    def pending(self) -> int:
        return len(self._pending)

    async def _pace(self) -> None:
        wait = self._last_sent + self._min_interval - self._mono()
        if wait > 0:
            await asyncio.sleep(wait)

    async def flush(self) -> None:
        """Deliver everything pending now as one coalesced message (paced chunks)."""
        if not self._pending:
            self._wake.clear()
            return
        items, dropped = self._pending, self._dropped
        self._pending, self._dropped = [], 0
        self._wake.clear()
        text = coalesce(items, dropped)
        assert self._tg is not None
        for chunk in split_message(text, MAX_MESSAGE_CHARS):
            await self._pace()
            try:
                await self._tg.send_message(chunk)
            except TelegramError as exc:
                worst = min(items, key=lambda p: _LEVEL_ORDER[p.level]).level
                self._record_failure(str(exc), chunk, worst)
            else:
                self._record_success()
            finally:
                self._last_sent = self._mono()

    # ------------------------------------------------------------ delivery health

    @property
    def delivery_degraded(self) -> bool:
        return self.stats.consecutive_failures >= self.fail_critical_after

    def _record_failure(self, error: str, chunk: str, worst: AlertLevel) -> None:
        st = self.stats
        now = self._wall()
        st.failures += 1
        st.consecutive_failures += 1
        st.last_error = error
        st.last_error_at = now
        if st.failing_since is None:
            st.failing_since = now
        if self.delivery_degraded:
            log.critical("alert.telegram_delivery_down", error=error,
                         consecutive_failures=st.consecutive_failures,
                         failing_since=st.failing_since.isoformat(),
                         note="Telegram alerts are NOT reaching Nate; check the dashboard")
        logger = log.critical if worst is AlertLevel.CRITICAL else log.error
        logger("alert.telegram_failed", error=error, text=chunk)

    def _record_success(self) -> None:
        st = self.stats
        st.messages_sent += 1
        st.last_sent_at = self._wall()
        lost, since = st.consecutive_failures, st.failing_since
        was_down = self.delivery_degraded
        st.consecutive_failures = 0
        st.failing_since = None
        if lost and since is not None:
            log.warning("alert.telegram_delivery_recovered", failed_sends=lost,
                        failing_since=since.isoformat())
            if was_down:
                # Tell Nate what he missed (the lost texts are in the console log).
                self.submit(AlertLevel.WARN, (
                    "Telegram alerts were FAILING\n"
                    f"{lost} message(s) could not be delivered since "
                    f"{since.astimezone(ET).strftime('%H:%M ET')}. They are in the app log; "
                    "check the dashboard for the current state."), force=True)

    def delivery_status(self) -> dict[str, Any]:
        """For ``/status`` and the dashboard. Never contains the bot token."""
        st = self.stats

        def iso(d: datetime | None) -> str | None:
            return d.isoformat() if d is not None else None

        return {
            "telegram_configured": self.telegram_enabled,
            "sent": st.messages_sent,
            "failed": st.failures,
            "consecutive_failures": st.consecutive_failures,
            "fail_critical_after": self.fail_critical_after,
            "degraded": self.delivery_degraded,
            "failing_since": iso(st.failing_since),
            "last_error": st.last_error,
            "last_error_at": iso(st.last_error_at),
            "last_sent_at": iso(st.last_sent_at),
            "submitted": st.submitted,
            "deduped": st.deduped,
            "dropped": st.dropped,
            "pending": self.pending,
        }

    async def run(self) -> None:
        while True:
            await self._wake.wait()
            if self._window > 0:
                await asyncio.sleep(self._window)
            await self._pace()
            try:
                await self.flush()
            except Exception as exc:  # never let the alert loop die
                log.exception("alert.dispatch_loop_error", error=type(exc).__name__)

    async def drain(self, timeout_s: float = 5.0) -> None:
        """Best-effort final flush (shutdown, kill switch)."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.flush(), timeout=timeout_s)


# --------------------------------------------------------------------------------------
# Router: bus -> dispatcher
# --------------------------------------------------------------------------------------


class AlertRouter:
    def __init__(self, bus: EventBus, dispatcher: AlertDispatcher) -> None:
        self._dispatcher = dispatcher
        self._sub: Subscription = bus.subscribe(
            AlertEvent, KillEvent, PauseEvent, name="alert_router"
        )

    def handle(self, event: Event) -> None:
        try:
            self._dispatcher.submit_event(event)
        except Exception as exc:
            log.exception("alert_router.error", error=type(exc).__name__)

    async def run(self) -> None:
        try:
            async for event in self._sub:
                self.handle(event)
        finally:
            self._sub.close()


# --------------------------------------------------------------------------------------
# Heartbeat
# --------------------------------------------------------------------------------------


class HeartbeatSnapshot(BaseModel):
    """What the 30-minute heartbeat reports. Fields left as None print as n/a."""

    model_config = ConfigDict(extra="forbid")

    ts: datetime = Field(default_factory=utcnow)
    mode: str | None = None  # "paper" / "live"
    kill_active: bool | None = None
    paused: bool | None = None
    balance: float | None = None  # cash (SUSQies)
    portfolio_value: float | None = None
    pnl_day: float | None = None
    pnl_total: float | None = None
    open_orders: int | None = None
    positions: int | None = None
    my_rank: int | None = None
    sniper_status: str | None = None
    health: Mapping[str, Any] | None = None  # HealthMonitor.summary()
    notes: list[str] = Field(default_factory=list)


def format_heartbeat(s: HeartbeatSnapshot) -> str:
    from sigcup.ops.health import health_line  # local import: health imports nothing here

    when = s.ts.astimezone(ET).strftime("%H:%M ET")
    mode = f" ({s.mode.upper()})" if s.mode else ""
    kill = "n/a" if s.kill_active is None else ("ENGAGED" if s.kill_active else "off")
    lines = [
        f"Heartbeat {when}{mode}",
        f"Kill switch: {kill}" + (" | bots PAUSED" if s.paused else ""),
        f"Cash: {fmt_money(s.balance)} | Portfolio value: {fmt_money(s.portfolio_value)}",
        f"P&L today: {fmt_money(s.pnl_day, True)} | All-time: {fmt_money(s.pnl_total, True)}",
        f"Open orders: {s.open_orders if s.open_orders is not None else 'n/a'}"
        f" | Positions: {s.positions if s.positions is not None else 'n/a'}",
        f"Leaderboard rank: {s.my_rank if s.my_rank is not None else 'unranked/n/a'}",
        f"Sniper: {s.sniper_status or 'n/a'}",
        f"Health: {health_line(s.health) if s.health is not None else 'n/a'}",
    ]
    lines.extend(s.notes)
    return "\n".join(lines)


class Heartbeat:
    def __init__(
        self,
        dispatcher: AlertDispatcher,
        snapshot: Callable[[], Awaitable[HeartbeatSnapshot]],
        *,
        interval_s: float = 1800.0,
        send_on_start: bool = True,
    ) -> None:
        self._dispatcher = dispatcher
        self._snapshot = snapshot
        self._interval = interval_s
        self._send_on_start = send_on_start

    async def beat(self) -> None:
        try:
            snap = await self._snapshot()
        except Exception as exc:
            log.exception("heartbeat.snapshot_failed", error=type(exc).__name__)
            self._dispatcher.submit(
                AlertLevel.WARN,
                f"Heartbeat could not collect status ({type(exc).__name__}). "
                "The system may be partly down; check the dashboard.",
            )
            return
        level = AlertLevel.INFO
        status = str((snap.health or {}).get("status", "ok"))
        if snap.kill_active or status == "critical":
            level = AlertLevel.WARN
        self._dispatcher.submit(level, format_heartbeat(snap))

    async def run(self) -> None:
        if self._send_on_start:
            await self.beat()
        while True:
            await asyncio.sleep(self._interval)
            await self.beat()


# --------------------------------------------------------------------------------------
# Halt nagger: repeat a CRITICAL reminder while trading is halted (kill or pause)
# --------------------------------------------------------------------------------------

DEFAULT_REENABLE_HINT = (
    "On the server (cd /opt/sigcup):\n"
    "  docker compose -f infra/docker-compose.yml exec app python -m sigcup.cli enable "
    "--yes --reason \"<why it is safe>\"\n"
    "then restart the app so the bots start again:\n"
    "  docker compose -f infra/docker-compose.yml restart app"
)


class AlertSettings(BaseSettings):
    """Alert tuning from the environment / ``.env`` (all optional).

    - ``HALT_NAG_INTERVAL_S`` (300): CRITICAL "still halted" reminder period.
    - ``HALT_NAG_PAUSE_INTERVAL_S`` (1800): the same while only PAUSED (loss stop).
    - ``HALT_NAG_POLL_S`` (15): how often the kill/pause state is checked.
    - ``HALT_REENABLE_HINT``: the re-enable instructions printed in each reminder.
    - ``ALERT_FAIL_CRITICAL_AFTER`` (3): failed Telegram sends in a row before delivery
      counts as DOWN (CRITICAL log, dashboard banner).
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"), env_file_encoding="utf-8", extra="ignore"
    )
    halt_nag_interval_s: float = Field(default=300.0, ge=30.0)
    # Pause-only halts (loss stop / risk-crash pause, kill switch OFF): expected and
    # less urgent, so nagged less often (10-03 review: every 5 min alongside
    # halt_watch was noise). ROLLBACK: 300.
    halt_nag_pause_interval_s: float = Field(default=1_800.0, ge=30.0)
    halt_nag_poll_s: float = Field(default=15.0, gt=0.0)
    halt_reenable_hint: str = DEFAULT_REENABLE_HINT
    alert_fail_critical_after: int = Field(default=3, ge=1)


class HaltState(Protocol):
    """What the nagger reads (``sigcup.risk.state.RiskState`` satisfies it)."""

    def refresh(self) -> bool: ...

    def as_dict(self) -> dict[str, Any]: ...


def parse_dt(v: Any) -> datetime | None:
    if isinstance(v, datetime):
        return v if v.tzinfo is not None else v.replace(tzinfo=UTC)
    if isinstance(v, str) and v:
        try:
            d = datetime.fromisoformat(v)
        except ValueError:
            return None
        return d if d.tzinfo is not None else d.replace(tzinfo=UTC)
    return None


def fmt_duration(seconds: float) -> str:
    m = max(0, int(seconds // 60))
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def halt_info(d: Mapping[str, Any]) -> dict[str, Any]:
    """Kill/pause facts from a ``KillFile`` dict: halted?, since when (earliest)."""
    killed, paused = bool(d.get("killed")), bool(d.get("paused"))
    k_at = parse_dt(d.get("killed_at")) if killed else None
    p_at = parse_dt(d.get("paused_at")) if paused else None
    times = [t for t in (k_at, p_at) if t is not None]
    return {"killed": killed, "paused": paused, "halted": killed or paused,
            "killed_at": k_at, "paused_at": p_at, "since": min(times) if times else None}


def _et(at: datetime | None) -> str:
    return at.astimezone(ET).strftime("%H:%M ET") if at is not None else "unknown time"


class HaltNagger:
    """While the kill switch is engaged or trading is paused, send a CRITICAL reminder
    every ``interval_s`` (kill switch engaged) or ``pause_interval_s`` (paused only:
    loss stop / risk-crash pause; default 30 min, 10-03 review) (bypassing de-dupe)
    with how long, why, and how to re-enable.
    Once released: one "trading resumed after N min" message.

    Reads the persisted state (``refresh`` + ``as_dict``), so a kill made by the CLI or
    present at startup is covered. The halt clock starts at ``killed_at``/``paused_at``
    from the state file (true duration across restarts), else when first seen. Never
    changes any state."""

    def __init__(
        self,
        dispatcher: AlertDispatcher,
        state: HaltState,
        *,
        interval_s: float = 300.0,
        pause_interval_s: float = 1_800.0,
        poll_s: float = 15.0,
        reenable_hint: str = DEFAULT_REENABLE_HINT,
        now: Callable[[], datetime] = utcnow,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._dispatcher = dispatcher
        self._state = state
        self.interval_s = interval_s
        self.pause_interval_s = pause_interval_s
        self.poll_s = poll_s
        self.reenable_hint = reenable_hint
        self._now = now
        self._sleep = sleep
        self.halt_started: datetime | None = None
        self.next_nag: datetime | None = None
        self.last_nag: datetime | None = None
        self.nags = 0

    def interval_for(self, info: Mapping[str, Any]) -> float:
        return self.interval_s if info["killed"] else self.pause_interval_s

    def _message(self, info: Mapping[str, Any], d: Mapping[str, Any], now: datetime) -> str:
        assert self.halt_started is not None
        lines = [f"STILL HALTED: no trading for "
                 f"{fmt_duration((now - self.halt_started).total_seconds())}"]
        if info["killed"]:
            lines.append(f"Kill switch ENGAGED since {_et(info['killed_at'])} "
                         f"(by {d.get('kill_actor') or 'unknown'})")
            lines.append(f"Why: {d.get('kill_reason') or 'no reason recorded'}")
        if info["paused"]:
            lines.append(f"Bots PAUSED since {_et(info['paused_at'])}")
            lines.append(f"Pause reason: {d.get('pause_reason') or 'no reason recorded'}")
        lines.append("Nothing trades until Nate re-enables. To re-enable (Nate only):")
        lines.append(self.reenable_hint)
        lines.append(f"This reminder repeats every {fmt_duration(self.interval_for(info))} "
                     "until trading resumes.")
        return "\n".join(lines)

    def check(self) -> None:
        """One step: refresh the state, nag if due, announce a resume."""
        try:
            self._state.refresh()
        except Exception:
            log.exception("halt_nagger.refresh_failed")
        d = self._state.as_dict()
        info = halt_info(d)
        now = self._now()
        if not info["halted"]:
            if self.halt_started is not None:
                mins = fmt_duration((now - self.halt_started).total_seconds())
                self._dispatcher.submit(
                    AlertLevel.WARN,
                    f"Trading RESUMED after {mins} halted\n"
                    "Kill switch and pause are both off. Check that the bots are trading "
                    "(dashboard).", force=True)
                log.warning("halt_nagger.resumed", halted_for=mins, nags=self.nags)
            self.halt_started = self.next_nag = self.last_nag = None
            self.nags = 0
            return
        since = info["since"] or now
        if self.halt_started is None or since < self.halt_started:
            self.halt_started = since
        # Due one interval (of the halt in force NOW: a pause turning into a kill
        # tightens it) after the last reminder, else after the halt started.
        interval = timedelta(seconds=self.interval_for(info))
        self.next_nag = (self.last_nag or self.halt_started) + interval
        if now >= self.next_nag:
            self._dispatcher.submit(AlertLevel.CRITICAL, self._message(info, d, now),
                                    force=True)
            self.nags += 1
            self.last_nag = now
            self.next_nag = now + interval

    def status(self) -> dict[str, Any]:
        now = self._now()
        started = self.halt_started
        return {
            "halted_since": started.isoformat() if started else None,
            "halted_s": (now - started).total_seconds() if started else None,
            "nags_sent": self.nags,
            "next_nag": self.next_nag.isoformat() if self.next_nag else None,
            "interval_s": self.interval_s,
            "pause_interval_s": self.pause_interval_s,
        }

    async def run(self) -> None:
        while True:
            try:
                self.check()
            except Exception:  # never let the reminder loop die
                log.exception("halt_nagger.error")
            await self._sleep(self.poll_s)


def build_halt_nagger(dispatcher: AlertDispatcher, state: HaltState,
                      settings: AlertSettings | None = None) -> HaltNagger:
    """App wiring: settings from the environment; also applies the dispatcher's
    failure threshold (``ALERT_FAIL_CRITICAL_AFTER``)."""
    s = settings or AlertSettings()
    dispatcher.fail_critical_after = s.alert_fail_critical_after
    return HaltNagger(dispatcher, state, interval_s=s.halt_nag_interval_s,
                      pause_interval_s=s.halt_nag_pause_interval_s,
                      poll_s=s.halt_nag_poll_s, reenable_hint=s.halt_reenable_hint)
