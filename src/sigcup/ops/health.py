"""Health checks: clock drift (SNTP), API error rate / 429s / rate-limit headroom,
websocket gaps and resyncs, plus a ``/healthz``-style summary dict.

Policy hooks (policy-risk-and-autonomy-2026-10-01.md section 4):
- clock drift > 2 s  -> ``on_kill(drift_s, detail)`` (the kill switch wires this)
- clock drift > 100 ms -> WARN alert

Kill on drift is only fired when it is confirmed: either two or more NTP servers agree
in one round, or two consecutive rounds exceed the limit. One bad NTP reply must never
stop trading. When a single server reports > 2 s we re-check after ``recheck_s``.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import statistics
import struct
import time
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

import structlog

from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import Clock, SystemClock
from sigcup.core.models import AlertEvent, AlertLevel, Event, ResyncRequired
from sigcup.core.ratelimit import KeyRateLimiter, Kind

log = structlog.get_logger(__name__)

# --------------------------------------------------------------------------------------
# SNTP (RFC 4330) client
# --------------------------------------------------------------------------------------

NTP_EPOCH_OFFSET = 2_208_988_800  # seconds from 1900-01-01 to 1970-01-01
NTP_PORT = 123
DEFAULT_NTP_SERVERS: tuple[str, ...] = ("time.google.com", "time.cloudflare.com", "pool.ntp.org")
_PACKET = struct.Struct("!BBbbII4sQQQQ")  # 48 bytes


class SntpError(Exception):
    pass


def to_ntp(unix_s: float) -> int:
    """Unix seconds -> 64-bit NTP timestamp (32.32 fixed point)."""
    ntp = unix_s + NTP_EPOCH_OFFSET
    sec = int(ntp)
    frac = int((ntp - sec) * (1 << 32)) & 0xFFFFFFFF
    return (sec << 32) | frac


def from_ntp(ts: int) -> float:
    """64-bit NTP timestamp -> Unix seconds."""
    return (ts >> 32) - NTP_EPOCH_OFFSET + (ts & 0xFFFFFFFF) / (1 << 32)


def build_sntp_request(t1_unix: float) -> tuple[bytes, int]:
    """Client request (LI=0, VN=4, mode=3). The transmit timestamp is a random nonce
    blended with T1; the server echoes it as 'originate', which we verify."""
    nonce = to_ntp(t1_unix) ^ int.from_bytes(os.urandom(2), "big")
    packet = _PACKET.pack(0x23, 0, 0, 0, 0, 0, b"\x00" * 4, 0, 0, 0, nonce)
    return packet, nonce


@dataclass(frozen=True)
class SntpSample:
    server: str
    offset_s: float  # server_time - local_time; local clock is behind if positive
    delay_s: float  # round trip minus server processing
    stratum: int


def parse_sntp_response(
    data: bytes, *, t1_unix: float, t4_unix: float, nonce: int, server: str = "?"
) -> SntpSample:
    """Validate a server reply and compute offset/delay.

    offset = ((T2 - T1) + (T3 - T4)) / 2,  delay = (T4 - T1) - (T3 - T2)
    """
    if len(data) < _PACKET.size:
        raise SntpError(f"short packet ({len(data)} bytes)")
    (li_vn_mode, stratum, _poll, _prec, _rd, _rdisp, _ref_id, _ref_ts, orig_ts, recv_ts,
     xmit_ts) = _PACKET.unpack(data[: _PACKET.size])
    li, mode = li_vn_mode >> 6, li_vn_mode & 0x7
    if mode != 4:
        raise SntpError(f"unexpected mode {mode}")
    if li == 3:
        raise SntpError("server clock not synchronized (LI=3)")
    if stratum == 0 or stratum > 15:
        raise SntpError(f"kiss-of-death or invalid stratum {stratum}")
    if orig_ts != nonce:
        raise SntpError("originate timestamp mismatch (stale or spoofed reply)")
    if xmit_ts == 0 or recv_ts == 0:
        raise SntpError("zero server timestamp")
    t2, t3 = from_ntp(recv_ts), from_ntp(xmit_ts)
    offset = ((t2 - t1_unix) + (t3 - t4_unix)) / 2
    delay = (t4_unix - t1_unix) - (t3 - t2)
    return SntpSample(server=server, offset_s=offset, delay_s=max(delay, 0.0), stratum=stratum)


class SntpTransport(Protocol):
    async def exchange(self, server: str, packet: bytes, timeout_s: float) -> bytes: ...


class _UdpOnce(asyncio.DatagramProtocol):
    def __init__(self) -> None:
        self.future: asyncio.Future[bytes] = asyncio.get_running_loop().create_future()

    def datagram_received(self, data: bytes, addr: tuple[str | Any, int]) -> None:
        if not self.future.done():
            self.future.set_result(data)

    def error_received(self, exc: Exception) -> None:
        if not self.future.done():
            self.future.set_exception(exc)


class UdpSntpTransport:
    """Real UDP transport (asyncio datagram endpoint, port 123)."""

    async def exchange(self, server: str, packet: bytes, timeout_s: float) -> bytes:
        loop = asyncio.get_running_loop()
        transport, protocol = await loop.create_datagram_endpoint(
            _UdpOnce, remote_addr=(server, NTP_PORT)
        )
        try:
            transport.sendto(packet)
            return await asyncio.wait_for(protocol.future, timeout=timeout_s)
        finally:
            transport.close()


async def query_sntp(
    server: str,
    *,
    transport: SntpTransport | None = None,
    timeout_s: float = 2.0,
    wall: Callable[[], float] = time.time,
) -> SntpSample:
    t1 = wall()
    packet, nonce = build_sntp_request(t1)
    data = await (transport or UdpSntpTransport()).exchange(server, packet, timeout_s)
    t4 = wall()
    return parse_sntp_response(data, t1_unix=t1, t4_unix=t4, nonce=nonce, server=server)


# --------------------------------------------------------------------------------------
# Clock drift monitor
# --------------------------------------------------------------------------------------

KillCallback = Callable[[float, str], Awaitable[None]]
Publish = Callable[[Event], Awaitable[None]]


@dataclass
class DriftReading:
    drift_s: float | None  # median |offset| of successful samples; None if none
    samples: list[SntpSample]
    errors: dict[str, str]
    at: datetime


class ClockDriftMonitor:
    def __init__(
        self,
        *,
        on_kill: KillCallback | None = None,
        publish: Publish | None = None,
        servers: Sequence[str] = DEFAULT_NTP_SERVERS,
        transport: SntpTransport | None = None,
        interval_s: float = 300.0,
        recheck_s: float = 30.0,
        warn_s: float = 0.100,
        kill_s: float = 2.0,
        warn_repeat_s: float = 1800.0,
        timeout_s: float = 2.0,
        clock: Clock | None = None,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self._on_kill = on_kill
        self._publish = publish
        self._servers = list(servers)
        self._transport = transport
        self.interval_s = interval_s
        self.recheck_s = recheck_s
        self.warn_s = warn_s
        self.kill_s = kill_s
        self._warn_repeat_s = warn_repeat_s
        self._timeout_s = timeout_s
        self._clock = clock or SystemClock()
        self._wall = wall
        self.last: DriftReading | None = None
        self._prev_over_kill = False
        self._kill_fired = False
        self._last_warn_at: datetime | None = None
        self._last_unreachable_at: datetime | None = None

    async def measure(self) -> DriftReading:
        results = await asyncio.gather(
            *(
                query_sntp(s, transport=self._transport, timeout_s=self._timeout_s,
                           wall=self._wall)
                for s in self._servers
            ),
            return_exceptions=True,
        )
        samples: list[SntpSample] = []
        errors: dict[str, str] = {}
        for server, res in zip(self._servers, results, strict=True):
            if isinstance(res, SntpSample):
                samples.append(res)
            else:
                errors[server] = f"{type(res).__name__}: {res}"[:200]
        drift = statistics.median(abs(s.offset_s) for s in samples) if samples else None
        return DriftReading(drift_s=drift, samples=samples, errors=errors, at=self._clock.now())

    async def _alert(self, level: AlertLevel, title: str, body: str) -> None:
        if self._publish is None:
            log.warning("clock.alert", level=level.value, title=title, body=body)
            return
        try:
            await self._publish(AlertEvent(level=level, title=title, body=body))
        except Exception as exc:
            log.exception("clock.alert_publish_failed", error=type(exc).__name__)

    async def check(self) -> DriftReading:
        """One measurement + policy evaluation. Returns the reading."""
        r = await self.measure()
        self.last = r
        now = r.at
        if r.drift_s is None:
            log.warning("clock.ntp_unreachable", errors=r.errors)
            if (
                self._last_unreachable_at is None
                or (now - self._last_unreachable_at).total_seconds() >= self._warn_repeat_s
            ):
                self._last_unreachable_at = now
                await self._alert(
                    AlertLevel.WARN,
                    "Cannot check the server clock",
                    "No NTP server answered, so clock drift is unknown. Trading continues; "
                    "check chrony/NTP on the server.",
                )
            return r
        drift_ms = r.drift_s * 1000
        log.info("clock.drift", drift_ms=round(drift_ms, 2), n=len(r.samples),
                 errors=len(r.errors))
        over_kill = r.drift_s > self.kill_s
        if over_kill:
            confirmed = len(r.samples) >= 2 or self._prev_over_kill
            self._prev_over_kill = True
            if confirmed and not self._kill_fired:
                self._kill_fired = True
                detail = (
                    f"Server clock is off by {r.drift_s:.3f} s (limit {self.kill_s:.1f} s), "
                    f"from {len(r.samples)} NTP server(s)."
                )
                log.critical("clock.drift_kill", drift_s=r.drift_s)
                if self._on_kill is not None:
                    try:
                        await self._on_kill(r.drift_s, detail)
                    except Exception as exc:
                        log.exception("clock.kill_callback_failed", error=type(exc).__name__)
                else:
                    await self._alert(AlertLevel.CRITICAL, "Clock drift over kill limit", detail)
            elif not confirmed:
                await self._alert(
                    AlertLevel.CRITICAL,
                    "Clock drift over 2 s reported by one NTP server",
                    f"{r.drift_s:.3f} s. Re-checking in {self.recheck_s:.0f} s; the kill "
                    "switch fires if it is confirmed.",
                )
            return r
        self._prev_over_kill = False
        if self._kill_fired:
            # Back under the limit: re-arm (re-enabling trading is still Nate's call).
            self._kill_fired = False
        if r.drift_s > self.warn_s and (
            self._last_warn_at is None
            or (now - self._last_warn_at).total_seconds() >= self._warn_repeat_s
        ):
            self._last_warn_at = now
            await self._alert(
                AlertLevel.WARN,
                "Server clock drifting",
                f"Clock is off by {drift_ms:.0f} ms (warn at {self.warn_s * 1000:.0f} ms, "
                f"kill at {self.kill_s * 1000:.0f} ms). Opening-bell timing may be off.",
            )
        return r

    def next_delay(self) -> float:
        return self.recheck_s if self._prev_over_kill else self.interval_s

    async def run(self) -> None:
        while True:
            try:
                await self.check()
            except Exception as exc:
                log.exception("clock.check_failed", error=type(exc).__name__)
            await asyncio.sleep(self.next_delay())

    def summary(self) -> dict[str, Any]:
        r = self.last
        if r is None:
            return {"status": "unknown", "drift_ms": None, "checked_at": None}
        if r.drift_s is None:
            status = "unknown"
        elif r.drift_s > self.kill_s:
            status = "critical"
        elif r.drift_s > self.warn_s:
            status = "warn"
        else:
            status = "ok"
        return {
            "status": status,
            "drift_ms": None if r.drift_s is None else round(r.drift_s * 1000, 2),
            "servers_ok": [s.server for s in r.samples],
            "servers_failed": sorted(r.errors),
            "checked_at": r.at.isoformat(),
        }


# --------------------------------------------------------------------------------------
# API health (error rate, 429s, rate-limit headroom)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Call:
    at: float
    key: str
    status: int | None  # None = transport error / timeout


class ApiHealth:
    """Rolling window over API call outcomes. Feed it from wherever API calls are
    logged (the SIG client's api-call callback): ``observe`` or ``observe_row``."""

    def __init__(
        self,
        *,
        window_s: float = 300.0,
        limiters: Callable[[], Iterable[KeyRateLimiter]] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._window = window_s
        self._limiters = limiters
        self._mono = monotonic
        self._calls: deque[_Call] = deque()
        self.total_429 = 0
        self.total_calls = 0

    def observe(self, key_name: str, status: int | None) -> None:
        self._calls.append(_Call(self._mono(), key_name, status))
        self.total_calls += 1
        if status == 429:
            self.total_429 += 1
        self._trim()

    def observe_row(self, row: Mapping[str, Any]) -> None:
        """Accepts an api_calls row dict (keys tried: key_name|key, status|http_status)."""
        key = row.get("key_name") or row.get("key") or "unknown"
        status = row.get("status", row.get("http_status"))
        self.observe(str(key), int(status) if isinstance(status, int | float) else None)

    async def on_api_call(self, row: dict[str, Any]) -> None:
        """Drop-in ``ApiCallHook`` for ``SigClient(on_api_call=...)``; chain it with
        storage via ``chain_api_hooks(storage.record_api_call, api_health.on_api_call)``."""
        self.observe_row(row)

    def _trim(self) -> None:
        cutoff = self._mono() - self._window
        while self._calls and self._calls[0].at < cutoff:
            self._calls.popleft()

    def summary(self) -> dict[str, Any]:
        self._trim()
        n = len(self._calls)
        errors = sum(1 for c in self._calls if c.status is None or c.status >= 500)
        client_err = sum(
            1 for c in self._calls if c.status is not None and 400 <= c.status < 500
            and c.status != 429
        )
        n429 = sum(1 for c in self._calls if c.status == 429)
        per_key: Counter[str] = Counter(c.key for c in self._calls)
        return {
            "window_s": self._window,
            "calls": n,
            "server_errors": errors,  # 5xx + transport failures
            "client_errors": client_err,  # 4xx except 429
            "http_429": n429,
            "error_rate": (errors + client_err + n429) / n if n else 0.0,
            "calls_by_key": dict(per_key),
            "rate_limits": self.headroom(),
        }

    def headroom(self) -> dict[str, dict[str, float]]:
        if self._limiters is None:
            return {}
        out: dict[str, dict[str, float]] = {}
        for lim in self._limiters():
            entry: dict[str, float] = {}
            for kind in (Kind.READ, Kind.WRITE):
                b = lim.buckets[kind]
                entry[f"{kind.value}_available"] = round(b.available, 2)
                entry[f"{kind.value}_capacity"] = b.capacity
                entry[f"{kind.value}_per_min"] = round(b.rate * 60, 2)
                entry[f"{kind.value}_utilization"] = round(b.utilization, 3)
                entry[f"{kind.value}_wait_s"] = round(b.wait_time(), 2)
            out[lim.key_name] = entry
        return out


def chain_api_hooks(
    *hooks: Callable[[dict[str, Any]], Awaitable[None]],
) -> Callable[[dict[str, Any]], Awaitable[None]]:
    """Fan one api-call row out to several hooks; one failing hook never blocks others."""

    async def hook(row: dict[str, Any]) -> None:
        for h in hooks:
            try:
                await h(row)
            except Exception as exc:
                log.exception("health.api_hook_failed", error=type(exc).__name__)

    return hook


# --------------------------------------------------------------------------------------
# Websocket gap/resync tracking + overall monitor
# --------------------------------------------------------------------------------------


class HealthMonitor:
    """Aggregates clock, API and websocket health; ``summary()`` backs ``/healthz``
    and the heartbeat. ``run()`` counts ResyncRequired events and raises API alerts."""

    def __init__(
        self,
        *,
        bus: EventBus | None = None,
        clock_monitor: ClockDriftMonitor | None = None,
        api: ApiHealth | None = None,
        ws_stats: Callable[[], Mapping[str, Any]] | None = None,
        publish: Publish | None = None,
        clock: Clock | None = None,
        error_rate_warn: float = 0.10,
        min_calls_for_rate: int = 20,
        alert_repeat_s: float = 600.0,
        resync_warn: int = 20,
    ) -> None:
        self.clock_monitor = clock_monitor
        self.api = api or ApiHealth()
        self._ws_stats = ws_stats
        self._publish = publish
        self._clock = clock or SystemClock()
        self._error_rate_warn = error_rate_warn
        self._min_calls = min_calls_for_rate
        self._alert_repeat_s = alert_repeat_s
        self._resync_warn = resync_warn
        self.resyncs: Counter[str] = Counter()  # by reason
        self._last_alert: dict[str, datetime] = {}
        self._last_429_total = 0
        self._sub: Subscription | None = (
            bus.subscribe(ResyncRequired, name="health") if bus is not None else None
        )

    def on_resync(self, event: ResyncRequired) -> None:
        self.resyncs[event.reason] += 1

    def ws_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "resyncs": sum(self.resyncs.values()),
            "resyncs_by_reason": dict(self.resyncs),
        }
        if self._ws_stats is not None:
            try:
                out["feeds"] = dict(self._ws_stats())
            except Exception as exc:
                out["feeds_error"] = type(exc).__name__
        return out

    def summary(self) -> dict[str, Any]:
        clock = self.clock_monitor.summary() if self.clock_monitor else {"status": "unknown"}
        api = self.api.summary()
        ws = self.ws_summary()
        problems: list[str] = []
        status = "ok"
        if clock.get("status") == "critical":
            status = "critical"
            problems.append("clock drift over kill limit")
        elif clock.get("status") == "warn":
            problems.append("clock drift over 100 ms")
        elif self.clock_monitor is not None and clock.get("status") == "unknown":
            problems.append("clock drift unknown (NTP not checked/unreachable)")
        if api["http_429"]:
            problems.append(f"{api['http_429']} rate-limit (429) responses")
        if api["calls"] >= self._min_calls and api["error_rate"] > self._error_rate_warn:
            problems.append(f"API error rate {api['error_rate']:.0%}")
        if ws["resyncs"] >= self._resync_warn:
            problems.append(f"{ws['resyncs']} websocket resyncs")
        if problems and status == "ok":
            status = "warn"
        return {
            "status": status,
            "problems": problems,
            "clock": clock,
            "api": api,
            "ws": ws,
            "checked_at": self._clock.now().isoformat(),
        }

    async def _alert_once(self, key: str, level: AlertLevel, title: str, body: str) -> None:
        now = self._clock.now()
        last = self._last_alert.get(key)
        if last is not None and (now - last).total_seconds() < self._alert_repeat_s:
            return
        self._last_alert[key] = now
        if self._publish is None:
            log.warning("health.alert", title=title, body=body)
            return
        await self._publish(AlertEvent(level=level, title=title, body=body))

    async def evaluate(self) -> dict[str, Any]:
        s = self.summary()
        api = s["api"]
        if self.api.total_429 > self._last_429_total:
            new = self.api.total_429 - self._last_429_total
            self._last_429_total = self.api.total_429
            await self._alert_once(
                "429", AlertLevel.WARN, "SIG rate limit hit",
                f"{new} request(s) got HTTP 429. That key is backed off for 60 s. "
                f"Calls by key (last {api['window_s']:.0f} s): {api['calls_by_key']}",
            )
        if api["calls"] >= self._min_calls and api["error_rate"] > self._error_rate_warn:
            await self._alert_once(
                "error_rate", AlertLevel.WARN, "SIG API errors elevated",
                f"{api['error_rate']:.0%} of {api['calls']} calls failed in the last "
                f"{api['window_s']:.0f} s (5xx/timeouts: {api['server_errors']}, "
                f"4xx: {api['client_errors']}).",
            )
        return s

    async def _consume(self) -> None:
        assert self._sub is not None
        async for event in self._sub:
            if isinstance(event, ResyncRequired):
                self.on_resync(event)

    async def run(self, every_s: float = 60.0) -> None:
        consumer = asyncio.create_task(self._consume()) if self._sub is not None else None
        try:
            while True:
                try:
                    await self.evaluate()
                except Exception as exc:
                    log.exception("health.evaluate_failed", error=type(exc).__name__)
                await asyncio.sleep(every_s)
        finally:
            if consumer is not None:
                consumer.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await consumer
            if self._sub is not None:
                self._sub.close()


def health_line(summary: Mapping[str, Any]) -> str:
    """One plain-English line for the heartbeat."""
    status = str(summary.get("status", "unknown")).upper()
    clock = summary.get("clock") or {}
    api = summary.get("api") or {}
    ws = summary.get("ws") or {}
    drift = clock.get("drift_ms")
    parts = [
        f"clock drift {drift:.0f} ms" if isinstance(drift, int | float) else "clock drift n/a",
        f"API errors {float(api.get('error_rate', 0.0)):.1%}",
        f"429s {api.get('http_429', 0)}",
        f"ws resyncs {ws.get('resyncs', 0)}",
    ]
    problems = summary.get("problems") or []
    tail = f" | problems: {'; '.join(problems)}" if problems else ""
    return f"{status} ({', '.join(parts)}){tail}"
