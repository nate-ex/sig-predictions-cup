"""Kill switch (policy section 4).

``engage(reason, actor)`` performs, in order:

1. **Block** every new intent: in-memory flag first, then the persisted state file
   (``Settings.kill_switch_state_file``) so a restart stays killed.
2. **Cancel-all** with ``{tournamentId}`` on EVERY key concurrently, each retried until
   SIG returns 200 (the client retries 503/429 inside its time budget; on
   ``CancelAllIncomplete`` or any other error we alert and keep retrying with backoff,
   forever). If orders were in flight when the kill landed, a second cancel round runs
   once they have settled, so an order that lands after the first round is caught.
3. **Stop bots**: publish ``KillEvent(active=True)`` with ``cancel_all_confirmed`` (bots
   then close their live orders locally instead of cancelling each one; 10-03 review).
   A cancel-all that confirms only after this publishes a second, confirmed KillEvent.
4. **Snapshot** state to storage.
5. **CRITICAL alert**.

Optional (EXTRA*) keys: SIG's cancel-all is account-wide, so if an extra key is REJECTED
by SIG (401/403: invalid or revoked) the kill switch stops retrying on that key (CRITICAL
alert) instead of never confirming. The core keys keep retrying until 200, so a
confirmation always means a real cancel-all succeeded on a working key.

Steps 3-5 do not wait forever on step 2: they run as soon as every key confirmed, or
after ``confirm_wait_s``, whichever comes first (new intents are already blocked by step
1; the cancels keep retrying in the background and a follow-up alert confirms them).

``enable(reason, actor)``: Nate only (CLI / authenticated control API). Records the
reason. The CLI ``sigcup kill`` builds its own clients from ``.env`` (``build_cli_kill``)
so it works even when the main process is down.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import structlog

from sigcup.clients._sig_write import SigWriteClient
from sigcup.clients.sig_client import SigHttp, bootstrap
from sigcup.clients.sig_errors import CancelAllIncomplete, SigApiError, SigError
from sigcup.core.bus import EventBus
from sigcup.core.clock import Clock, SystemClock
from sigcup.core.config import Settings
from sigcup.core.interfaces import Storage
from sigcup.core.models import EXTRA_KEYS, AlertEvent, AlertLevel, KeyName, KillEvent
from sigcup.core.ratelimit import AccountBudget, KeyRateLimiter
from sigcup.execution.executor import CancelAllClient
from sigcup.risk.state import RiskState

log = structlog.get_logger(__name__)

SleepFn = Callable[[float], Awaitable[None]]
# Keys whose 401/403 on cancel-all is not retried forever (see module docstring).
OPTIONAL_KEYS: frozenset[str] = frozenset(k.value for k in EXTRA_KEYS)


@dataclass
class KillReport:
    reason: str
    actor: str
    engaged_at: datetime
    cancelled: dict[str, int] = field(default_factory=dict)  # key -> orders cancelled
    confirmed: bool = False  # every key returned 200 before the alert went out
    state_persisted: bool = True
    event_published: bool = False  # step 3's KillEvent is out


class KillSwitch:
    def __init__(
        self,
        *,
        state: RiskState,
        clients: Mapping[str, CancelAllClient],
        tournament_id: str | None,
        clock: Clock | None = None,
        bus: EventBus | None = None,
        storage: Storage | None = None,
        snapshot: Callable[[], dict[str, Any]] | None = None,
        in_flight: Callable[[], int] | None = None,
        on_cancelled: Callable[[], None] | None = None,
        sleep: SleepFn = asyncio.sleep,
        confirm_wait_s: float = 10.0,
        attempt_budget_s: float = 60.0,
        backoff_s: float = 1.0,
        backoff_max_s: float = 30.0,
        in_flight_wait_s: float = 200.0,
        poll_s: float = 0.5,
        optional_keys: frozenset[str] = OPTIONAL_KEYS,
    ) -> None:
        self.state = state
        self._clients = dict(clients)
        self.optional_keys = optional_keys
        self.tournament_id = tournament_id
        self._clock = clock or SystemClock()
        self._bus = bus
        self._storage = storage
        self._snapshot = snapshot
        self._in_flight = in_flight or (lambda: 0)
        self._on_cancelled = on_cancelled
        self._sleep = sleep
        self.confirm_wait_s = confirm_wait_s
        self.attempt_budget_s = attempt_budget_s
        self.backoff_s = backoff_s
        self.backoff_max_s = backoff_max_s
        self.in_flight_wait_s = in_flight_wait_s
        self.poll_s = poll_s
        self._cancel_task: asyncio.Task[dict[str, int]] | None = None
        self._engage_task: asyncio.Task[KillReport] | None = None
        self.last_report: KillReport | None = None
        self._current: KillReport | None = None  # the engagement in progress / last one

    # ------------------------------------------------------------------ queries

    @property
    def active(self) -> bool:
        self.state.refresh()
        return self.state.killed

    def is_blocked(self) -> bool:
        return self.active

    # ------------------------------------------------------------------ helpers

    async def _alert(self, level: AlertLevel, title: str, body: str = "") -> None:
        log.critical("kill.alert", level=level.value, title=title, body=body)
        event = AlertEvent(level=level, title=title, body=body)
        if self._bus is not None:
            await self._bus.publish(event)
        if self._storage is not None:
            try:
                await self._storage.record_event(event)
            except Exception:
                log.exception("kill.alert_store_failed")

    def _block(self, reason: str, actor: str) -> bool:
        """Step 1. Returns False if the state file could not be written (the in-memory
        block still holds)."""
        try:
            self.state.set_killed(reason, actor)
            return True
        except OSError:
            log.critical("kill.state_file_write_failed", path=str(self.state.path))
            return False

    async def _cancel_key(self, key: str, client: CancelAllClient) -> int:
        """Retry cancel-all on one key until it returns 200. Never gives up."""
        attempt = 0
        total = 0
        while True:
            attempt += 1
            try:
                n = await client.cancel_all(self.tournament_id,
                                            max_total_s=self.attempt_budget_s)
                total += n
                log.info("kill.cancel_all_ok", key=key, cancelled=n, attempts=attempt)
                return total
            except CancelAllIncomplete as exc:
                total += exc.cancelled_so_far
                wait = self.backoff_s
                detail = f"incomplete (cancelled so far {exc.cancelled_so_far})"
            except SigApiError as exc:
                if (exc.status in (401, 403) and key in self.optional_keys
                        and any(k not in self.optional_keys for k in self._clients)):
                    log.critical("kill.optional_key_rejected", key=key, status=exc.status)
                    await self._alert(
                        AlertLevel.CRITICAL, f"Kill: extra key '{key}' rejected by SIG",
                        f"{exc.status} {exc.code}; not retrying on it (cancel-all is "
                        "account-wide: the core keys cover it). Remove or fix the key.")
                    return total
                wait = exc.retry_after if exc.status == 429 and exc.retry_after else min(
                    self.backoff_max_s, self.backoff_s * 2 ** min(attempt, 6))
                detail = f"{exc.status} {exc.code}"
            except Exception as exc:
                wait = min(self.backoff_max_s, self.backoff_s * 2 ** min(attempt, 6))
                detail = exc.__class__.__name__
            if attempt == 1 or attempt % 5 == 0:
                await self._alert(AlertLevel.CRITICAL, f"Kill: cancel-all on '{key}' failing",
                                  f"attempt {attempt}: {detail}; still retrying")
            await self._sleep(wait)

    async def _cancel_round(self) -> dict[str, int]:
        keys = list(self._clients)
        counts = await asyncio.gather(*[self._cancel_key(k, self._clients[k]) for k in keys])
        return dict(zip(keys, counts, strict=True))

    async def cancel_all_keys(self) -> dict[str, int]:
        in_flight_at_start = self._in_flight()
        result = await self._cancel_round()
        if in_flight_at_start > 0 or self._in_flight() > 0:
            waited = 0.0
            while self._in_flight() > 0 and waited < self.in_flight_wait_s:
                await self._sleep(self.poll_s)
                waited += self.poll_s
            second = await self._cancel_round()
            result = {k: result.get(k, 0) + second.get(k, 0) for k in self._clients}
        if self._on_cancelled is not None:
            try:
                self._on_cancelled()
            except Exception:  # must not abort engage() before bots stop + alert
                log.exception("kill.on_cancelled_failed")
        return result

    # ------------------------------------------------------------------ actions

    def trigger(self, reason: str, actor: str) -> asyncio.Task[KillReport]:
        """Synchronous entry point for automatic triggers: blocks new intents NOW, then
        schedules the rest of ``engage``. Repeated triggers share one engagement."""
        self._block(reason, actor)
        if self._engage_task is None or self._engage_task.done():
            self._engage_task = asyncio.get_running_loop().create_task(
                self.engage(reason, actor))
        return self._engage_task

    async def engage(self, reason: str, actor: str) -> KillReport:
        report = KillReport(reason=reason, actor=actor, engaged_at=self._clock.now())
        self._current = report
        # 1. block
        report.state_persisted = self._block(reason, actor)
        log.critical("kill.engaged", reason=reason, actor=actor)
        # 2. cancel-all on every key (shared task if one is already running)
        if self._cancel_task is None or self._cancel_task.done():
            self._cancel_task = asyncio.get_running_loop().create_task(self.cancel_all_keys())
            self._cancel_task.add_done_callback(self._on_cancel_done)
        done, _ = await asyncio.wait({self._cancel_task}, timeout=self.confirm_wait_s)
        if done:
            report.cancelled = self._cancel_task.result()
            report.confirmed = True
        # 3. stop bots (confirmed: they close their live orders locally, no per-order
        # cancels; not yet: a confirmed KillEvent follows when cancel-all completes)
        event = KillEvent(active=True, reason=reason, actor=actor,
                          cancel_all_confirmed=report.confirmed)
        if self._bus is not None:
            await self._bus.publish(event)
        report.event_published = True
        self._maybe_confirm_late()
        # 4. snapshot
        if self._storage is not None:
            try:
                snap: dict[str, Any] = self._snapshot() if self._snapshot else {}
                detail = {"at": report.engaged_at.isoformat(), "state": self.state.as_dict(),
                          "cancelled": report.cancelled, "confirmed": report.confirmed,
                          "snapshot": snap}
                record_kill = getattr(self._storage, "record_kill", None)
                if record_kill is not None:
                    await record_kill(event, detail)
                else:
                    await self._storage.record_event(event)
                    await self._storage.record_api_call({"kind": "kill_snapshot", **detail})
            except Exception:
                log.exception("kill.snapshot_failed")
        # 5. alert
        cancel_txt = (f"all open orders cancelled ({sum(report.cancelled.values())})"
                      if report.confirmed else
                      "cancel-all NOT yet confirmed on every key; still retrying")
        persist_txt = "" if report.state_persisted else (
            " WARNING: state file write failed; a restart would NOT stay killed.")
        await self._alert(AlertLevel.CRITICAL, "KILL SWITCH ENGAGED",
                          f"Reason: {reason} (by {actor}). {cancel_txt}. All bots stopped "
                          f"(bucket bot and recycler paused: they resume on re-enable). "
                          f"Nate must re-enable: sigcup enable --reason '...'.{persist_txt}")
        self.last_report = report
        return report

    def _on_cancel_done(self, task: asyncio.Task[dict[str, int]]) -> None:
        self._maybe_confirm_late()

    def _maybe_confirm_late(self) -> None:
        """The cancel-all finished AFTER step 3 published an unconfirmed KillEvent:
        record it, alert, and publish ``KillEvent(cancel_all_confirmed=True)`` so the
        bots close their live orders locally. Called from the task's done callback and
        right after step 3 (whichever sees both conditions first; idempotent)."""
        report, task = self._current, self._cancel_task
        if report is None or report.confirmed or not report.event_published:
            return
        if task is None or not task.done() or task.cancelled() or task.exception() is not None:
            return
        report.cancelled = task.result()
        report.confirmed = True
        with contextlib.suppress(RuntimeError):
            asyncio.get_running_loop().create_task(self._late_confirmed(report))

    async def _late_confirmed(self, report: KillReport) -> None:
        await self._alert(AlertLevel.CRITICAL, "Kill: cancel-all now confirmed on every key",
                          f"cancelled {sum(report.cancelled.values())} orders")
        if self._bus is not None and self.active:
            await self._bus.publish(KillEvent(active=True, reason=report.reason,
                                              actor=report.actor, cancel_all_confirmed=True))

    async def wait_cancels(self) -> dict[str, int]:
        if self._cancel_task is None:
            return {}
        return await self._cancel_task

    async def enable(self, reason: str, actor: str) -> None:
        """Nate only. Clears kill + pause + runtime disables; records the reason."""
        self.state.enable_all(reason, actor)
        log.warning("kill.enabled", reason=reason, actor=actor)
        event = KillEvent(active=False, reason=reason, actor=actor)
        if self._bus is not None:
            await self._bus.publish(event)
        if self._storage is not None:
            try:
                await self._storage.record_event(event)
            except Exception:
                log.exception("kill.enable_store_failed")
        await self._alert(AlertLevel.WARN, "Trading re-enabled",
                          f"by {actor}: {reason}")

    # ------------------------------------------------------------------ triggers

    def check_clock_drift(self, drift_s: float, max_drift_s: float = 2.0) -> bool:
        """Kill if |clock drift| exceeds ``max_drift_s`` (policy: 2 s)."""
        if abs(drift_s) > max_drift_s:
            self.trigger(f"clock drift {drift_s:+.3f}s > {max_drift_s:.1f}s", "auto:clock_drift")
            return True
        return False

    async def watch_state_file(self, interval_s: float = 1.0) -> None:
        """React to kill/enable done by another process (the CLI) on the state file.

        Compares the killed flag with the last value THIS watcher acted on, not the
        return value of ``refresh()``: the risk manager and the executor blocker also
        call ``refresh()`` and would otherwise swallow the change (no in-process engage:
        bots not stopped, no in-flight-aware second cancel round)."""
        seen_killed = self.state.killed
        while True:
            try:
                self.state.refresh()
                killed = self.state.killed
                if killed and not seen_killed:
                    seen_killed = True
                    await self.engage(self.state.kill_reason or "external kill",
                                      "external:state_file")
                elif not killed and seen_killed:
                    seen_killed = False
                    if self._bus is not None:
                        await self._bus.publish(KillEvent(
                            active=False, reason="re-enabled via state file",
                            actor="external:state_file"))
            except asyncio.CancelledError:
                raise
            except Exception:  # the watcher must never die silently
                log.exception("kill.watch_state_file_error")
            await self._sleep(interval_s)


class ConsecutiveUnknownMonitor:
    """Kill trigger: more than ``threshold`` consecutive ORDER_STATUS_UNKNOWN outcomes
    (each ``OrderStatusUnknown`` raised by the write client = one, after its own
    same-key retries). Any definitive outcome resets the count."""

    def __init__(self, kill: KillSwitch, threshold: int = 5, *, kill_enabled: bool = True,
                 alert: Callable[[str], None] | None = None) -> None:
        self._kill = kill
        self.threshold = threshold
        self.count = 0
        # False (RiskLimits.unknown_status_kill, Nate 10-03): over the threshold only
        # ``alert`` (once per streak); reconciliation resolves UNKNOWN orders.
        self.kill_enabled = kill_enabled
        self._alert = alert
        self._alerted = False

    def record_unknown(self, context: str) -> None:
        self.count += 1
        log.warning("kill.unknown_count", count=self.count, context=context)
        if self.count > self.threshold and not self.kill_enabled:
            if not self._alerted and self._alert is not None:
                self._alerted = True
                self._alert(f"{self.count} consecutive ORDER_STATUS_UNKNOWN "
                            f"(> {self.threshold}); kill disabled, reconciliation resolves "
                            f"them. Last: {context}")
            return
        if self.count > self.threshold:
            self._kill.trigger(
                f"{self.count} consecutive ORDER_STATUS_UNKNOWN (> {self.threshold})",
                "auto:order_status_unknown",
            )

    def record_definitive(self) -> None:
        self.count = 0
        self._alerted = False


# ------------------------------------------------------------------ CLI construction


class _DefaultScopeCancel:
    """Fallback when the tournament id cannot be resolved: cancel-all with an empty
    body (the org-bound key's default tournament). Same retry contract."""

    def __init__(self, http: SigHttp) -> None:
        self.http = http

    async def cancel_all(
        self,
        tournament_id: str | None = None,
        *,
        exchange_id: str | None = None,
        market_id: str | None = None,
        max_total_s: float = 120.0,
    ) -> int:
        start = self.http.monotonic()
        total = 0
        last: Exception | None = None
        while self.http.monotonic() - start < max_total_s:
            try:
                raw = await self.http.send("POST", "/orders/cancel-all", json_body={},
                                           acquire_timeout_s=max_total_s)
            except SigError as exc:
                last = exc
                await self.http.sleep(1.0)
                continue
            if raw.ok:
                return total + int((raw.body or {}).get("cancelled") or 0)
            err = raw.error()
            last = err
            if raw.status == 503:
                total += int(err.details.get("cancelled") or 0)
            elif raw.status == 429:
                self.http.penalize(raw.retry_after)
            await self.http.sleep(1.0)
        raise CancelAllIncomplete(total, last)


@dataclass
class CliKill:
    kill_switch: KillSwitch
    https: list[SigHttp]

    async def aclose(self) -> None:
        for h in self.https:
            await h.aclose()


KILL_WRITES_PER_MIN = 25.0  # + burst 5 = 30 worst-case window, SIG's real per-key limit


def build_kill_clients(
    settings: Settings, *, tournament_id: str | None, base_url: str | None = None,
    transport: Any = None, sleep: SleepFn = asyncio.sleep,
    keys: list[KeyName] | None = None, account: AccountBudget | None = None,
) -> tuple[dict[str, CancelAllClient], list[SigHttp]]:
    """DEDICATED cancel-all clients, one per key in ``.env``, each with its OWN SigHttp and
    token bucket, so the kill switch is never queued behind bots' write traffic (e.g.
    sniper retries on the shared OPS key). Use these for the in-process KillSwitch too,
    never the bots' clients. Server 429s still apply (handled with Retry-After).
    ``keys``: restrict to these (the app passes its verified keys); default every key set
    in .env. ``account``: the app's shared account budget; these clients BYPASS its soft
    target (they send at once and are only charged afterwards), so a kill is never
    queued behind anything. SIG's own limit is the only bound."""
    https: list[SigHttp] = []
    clients: dict[str, CancelAllClient] = {}
    present = settings.available_keys()
    for k in present if keys is None else [k for k in present if k in keys]:
        http = SigHttp(key_name=k, api_key=settings.sig_key(k),
                       base_url=base_url or settings.sig_base_url, transport=transport,
                       sleep=sleep, account=account, account_bypass=True,
                       limiter=KeyRateLimiter(k.value, writes_per_min=KILL_WRITES_PER_MIN))
        https.append(http)
        clients[k.value] = SigWriteClient(http, tournament_id) if tournament_id else (
            _DefaultScopeCancel(http))
    return clients, https


async def build_cli_kill(
    settings: Settings, *, state: RiskState | None = None, transport: Any = None,
    sleep: SleepFn = asyncio.sleep,
) -> CliKill:
    """Stand-alone kill switch for the CLI: one dedicated cancel client per key."""
    keys: list[KeyName] = settings.available_keys()
    if not keys:
        raise RuntimeError("no SIG API keys in .env: cannot cancel orders")
    state = state or RiskState(settings.kill_switch_state_file)
    base_url = settings.sig_base_url
    tid = settings.sig_tournament_id
    if not tid:
        try:
            ctx = await bootstrap(settings, keys[0], transport=transport, sleep=sleep)
            tid, base_url = ctx.tournament_id, ctx.base_url
        except Exception as exc:  # cancel with the key's default scope instead
            log.critical("kill.cli_tournament_unresolved", error=exc.__class__.__name__)
    clients, https = build_kill_clients(settings, tournament_id=tid, base_url=base_url,
                                        transport=transport, sleep=sleep)
    ks = KillSwitch(state=state, clients=clients, tournament_id=tid, sleep=sleep)
    return CliKill(ks, https)
