from __future__ import annotations

import struct
from datetime import UTC, datetime

import pytest

from sigcup.core.clock import FakeClock
from sigcup.core.models import AlertEvent, AlertLevel, Event, ResyncRequired
from sigcup.core.ratelimit import KeyRateLimiter, Kind
from sigcup.ops.health import (
    ApiHealth,
    ClockDriftMonitor,
    HealthMonitor,
    SntpError,
    build_sntp_request,
    chain_api_hooks,
    from_ntp,
    health_line,
    parse_sntp_response,
    query_sntp,
    to_ntp,
)

PKT = struct.Struct("!BBbbII4sQQQQ")
T0 = 1_790_000_000.0  # Unix seconds, ~2026


def reply(request: bytes, t2: float, t3: float, *, mode: int = 4, stratum: int = 1,
          li: int = 0, echo: bool = True) -> bytes:
    nonce = PKT.unpack(request)[-1]
    return PKT.pack((li << 6) | (4 << 3) | mode, stratum, 0, -20, 0, 0, b"GOOG", 0,
                    nonce if echo else 0, to_ntp(t2), to_ntp(t3))


class FakeTransport:
    """Fake UDP socket: server clock = local clock + offset[server]; 20 ms each way."""

    def __init__(self, wall: FakeWall, offsets: dict[str, float | Exception]) -> None:
        self.wall = wall
        self.offsets = offsets
        self.sent: list[tuple[str, bytes]] = []

    async def exchange(self, server: str, packet: bytes, timeout_s: float) -> bytes:
        self.sent.append((server, packet))
        off = self.offsets[server]
        if isinstance(off, Exception):
            raise off
        self.wall.t += 0.020
        t2 = self.wall.t + off
        t3 = t2 + 0.001
        self.wall.t += 0.021
        return reply(packet, t2, t3)


class FakeWall:
    def __init__(self) -> None:
        self.t = T0

    def __call__(self) -> float:
        return self.t


def test_ntp_timestamp_roundtrip() -> None:
    assert abs(from_ntp(to_ntp(T0 + 0.123456)) - (T0 + 0.123456)) < 1e-6


def test_request_format() -> None:
    pkt, nonce = build_sntp_request(T0)
    assert len(pkt) == 48 and pkt[0] == 0x23  # LI 0, VN 4, mode 3
    assert PKT.unpack(pkt)[-1] == nonce


def test_parse_offset_and_delay() -> None:
    req, nonce = build_sntp_request(T0)
    # Server is 1.5 s ahead; 10 ms each way; 1 ms processing.
    data = reply(req, T0 + 0.010 + 1.5, T0 + 0.011 + 1.5)
    s = parse_sntp_response(data, t1_unix=T0, t4_unix=T0 + 0.021, nonce=nonce)
    assert s.offset_s == pytest.approx(1.5, abs=1e-6)
    assert s.delay_s == pytest.approx(0.020, abs=1e-6)


@pytest.mark.parametrize(
    "kw,msg",
    [
        ({"mode": 3}, "mode"),
        ({"stratum": 0}, "stratum"),
        ({"li": 3}, "LI=3"),
        ({"echo": False}, "originate"),
    ],
)
def test_parse_rejects_bad_replies(kw: dict[str, int | bool], msg: str) -> None:
    req, nonce = build_sntp_request(T0)
    data = reply(req, T0, T0, **kw)  # type: ignore[arg-type]
    with pytest.raises(SntpError, match=msg):
        parse_sntp_response(data, t1_unix=T0, t4_unix=T0, nonce=nonce)


def test_parse_rejects_short() -> None:
    with pytest.raises(SntpError, match="short"):
        parse_sntp_response(b"\x24" * 10, t1_unix=T0, t4_unix=T0, nonce=0)


async def test_query_sntp_with_fake_socket() -> None:
    wall = FakeWall()
    t = FakeTransport(wall, {"a": -0.25})
    s = await query_sntp("a", transport=t, wall=wall)
    assert s.offset_s == pytest.approx(-0.25, abs=0.002)
    assert t.sent[0][0] == "a"


class Recorder:
    def __init__(self) -> None:
        self.kills: list[tuple[float, str]] = []
        self.events: list[Event] = []

    async def kill(self, drift: float, detail: str) -> None:
        self.kills.append((drift, detail))

    async def publish(self, e: Event) -> None:
        self.events.append(e)

    def alerts(self, level: AlertLevel | None = None) -> list[AlertEvent]:
        return [e for e in self.events if isinstance(e, AlertEvent)
                and (level is None or e.level is level)]


def monitor(offsets: dict[str, float | Exception]) -> tuple[ClockDriftMonitor, Recorder,
                                                            FakeClock]:
    wall = FakeWall()
    rec = Recorder()
    clock = FakeClock(datetime(2026, 10, 1, 15, 0, tzinfo=UTC))
    m = ClockDriftMonitor(on_kill=rec.kill, publish=rec.publish, servers=list(offsets),
                          transport=FakeTransport(wall, offsets), wall=wall, clock=clock)
    return m, rec, clock


async def test_drift_ok() -> None:
    m, rec, _ = monitor({"a": 0.003, "b": -0.004, "c": 0.002})
    r = await m.check()
    assert r.drift_s is not None and r.drift_s < 0.01
    assert not rec.events and not rec.kills
    assert m.summary()["status"] == "ok"


async def test_drift_warn_over_100ms_debounced() -> None:
    m, rec, clock = monitor({"a": 0.3, "b": 0.31})
    await m.check()
    await m.check()
    assert len(rec.alerts(AlertLevel.WARN)) == 1 and not rec.kills
    clock.advance(1801)
    await m.check()
    assert len(rec.alerts(AlertLevel.WARN)) == 2
    assert m.summary()["status"] == "warn"


async def test_drift_kill_when_two_servers_agree() -> None:
    m, rec, _ = monitor({"a": 2.5, "b": -2.6, "c": OSError("timeout")})
    await m.check()
    assert len(rec.kills) == 1 and rec.kills[0][0] > 2
    await m.check()  # same episode: no second kill
    assert len(rec.kills) == 1
    assert m.summary()["status"] == "critical"
    assert m.summary()["servers_failed"] == ["c"]


async def test_single_server_needs_confirmation() -> None:
    m, rec, _ = monitor({"a": 3.0, "b": OSError("x")})
    await m.check()
    assert not rec.kills and rec.alerts(AlertLevel.CRITICAL)
    assert m.next_delay() == m.recheck_s
    await m.check()
    assert len(rec.kills) == 1


async def test_single_spike_then_recovery_does_not_kill() -> None:
    offsets: dict[str, float | Exception] = {"a": 3.0, "b": OSError("x")}
    m, rec, _ = monitor(offsets)
    await m.check()
    offsets["a"] = 0.001
    await m.check()
    offsets["a"] = 3.0
    await m.check()
    assert not rec.kills
    assert m.next_delay() == m.recheck_s


async def test_all_servers_unreachable_warns_not_kills() -> None:
    m, rec, _ = monitor({"a": OSError("x"), "b": TimeoutError()})
    r = await m.check()
    assert r.drift_s is None and not rec.kills
    assert len(rec.alerts(AlertLevel.WARN)) == 1
    assert m.summary()["status"] == "unknown"


# --- API + ws health ------------------------------------------------------------------


class Mono:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_api_health_window_and_rates() -> None:
    mono = Mono()
    lim = KeyRateLimiter("sniper", clock=mono, read_burst=80)
    for _ in range(20):
        lim.try_acquire(Kind.READ)
    api = ApiHealth(window_s=300, limiters=lambda: [lim], monotonic=mono)
    for s in [200] * 6 + [500, None, 404, 429]:
        api.observe_row({"key_name": "sniper", "status": s})
    out = api.summary()
    assert out["calls"] == 10 and out["server_errors"] == 2 and out["client_errors"] == 1
    assert out["http_429"] == 1 and out["error_rate"] == pytest.approx(0.4)
    rl = out["rate_limits"]["sniper"]
    assert rl["read_capacity"] == 80 and rl["read_available"] == 60
    assert rl["read_utilization"] == pytest.approx(0.25)
    mono.t += 301
    assert api.summary()["calls"] == 0
    assert api.total_429 == 1


async def test_health_monitor_summary_and_alerts() -> None:
    rec = Recorder()
    clock = FakeClock(datetime(2026, 10, 1, 15, 0, tzinfo=UTC))
    api = ApiHealth()
    hm = HealthMonitor(api=api, publish=rec.publish, clock=clock, min_calls_for_rate=5,
                       ws_stats=lambda: {"connected": True, "connects": 2})
    for _ in range(4):
        api.observe("ops", 200)
    api.observe("ops", 429)
    hm.on_resync(ResyncRequired(reason="gap"))
    s = await hm.evaluate()
    assert s["status"] == "warn"
    assert s["ws"]["resyncs"] == 1 and s["ws"]["feeds"]["connects"] == 2
    titles = [a.title for a in rec.alerts()]
    assert "SIG rate limit hit" in titles and "SIG API errors elevated" in titles
    await hm.evaluate()  # no new 429s, error alert debounced
    assert len(rec.alerts()) == 2
    line = health_line(s)
    assert line.startswith("WARN (") and "429s 1" in line and "ws resyncs 1" in line


def test_health_line_clock_critical() -> None:
    hm = HealthMonitor()
    s = hm.summary()
    assert s["status"] == "ok" and s["clock"]["status"] == "unknown"


async def test_unchecked_clock_is_a_problem_and_hooks_chain() -> None:
    m, _, _ = monitor({"a": 0.0})
    hm = HealthMonitor(clock_monitor=m)
    assert hm.summary()["status"] == "warn"
    await m.check()
    assert hm.summary()["status"] == "ok"
    seen: list[dict[str, object]] = []

    async def boom(row: dict[str, object]) -> None:
        raise RuntimeError("db down")

    async def keep(row: dict[str, object]) -> None:
        seen.append(row)

    await chain_api_hooks(boom, hm.api.on_api_call, keep)({"key_name": "ops", "status": 200})
    assert seen and hm.api.summary()["calls"] == 1
