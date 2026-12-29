"""Watchdog: crash -> restart with backoff, frozen -> terminate + restart, killed -> alert
only, restart cap, never two instances. Fake process ops, fake clock, no real processes
(except one OsProcessOps lock-probe test on a temp file)."""

from __future__ import annotations

import fcntl
import json
import os
import signal
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.core.clock import ET, FakeClock
from sigcup.core.models import AlertLevel
from sigcup.ops.watchdog import (
    OsProcessOps,
    Phase,
    Watchdog,
    WatchdogConfig,
    read_cmd,
    read_pid,
)

T0 = datetime(2026, 10, 1, 14, 0, tzinfo=ET)
CMD = ["/venv/bin/python", "-m", "sigcup.app", "--live", "--live-trading"]


class FakeOps:
    def __init__(self, run_dir: Path) -> None:
        self.alive: set[int] = set()
        self.lock_holder: int | None = None  # pid holding the app lock
        self.signals: list[tuple[int, int]] = []
        self.spawned: list[tuple[list[str], str | None]] = []
        self.next_pid = 5000
        self.run_dir = run_dir
        self.ignore_sigterm = False
        self.spawn_writes_pidfile = True

    def is_alive(self, pid: int) -> bool:
        return pid in self.alive

    def lock_held(self, path: Path) -> bool:
        return self.lock_holder is not None and self.lock_holder in self.alive

    def signal(self, pid: int, sig: int) -> None:
        self.signals.append((pid, sig))
        if sig == signal.SIGKILL or (sig == signal.SIGTERM and not self.ignore_sigterm):
            self.alive.discard(pid)

    def spawn(self, argv: Sequence[str], cwd: str | None, log_file: Path | None) -> int:
        # The real app refuses to start if the lock is held: model that.
        assert not self.lock_held(Path()), "spawned while the lock was held"
        live = [p for p in self.alive if p == self.lock_holder]
        assert not live, "second instance"
        pid = self.next_pid
        self.next_pid += 1
        self.spawned.append((list(argv), cwd))
        self.alive.add(pid)
        self.lock_holder = pid
        return pid

    def crash(self, pid: int) -> None:
        self.alive.discard(pid)


class Rig:
    def __init__(self, tmp_path: Path, **cfg_kw: Any) -> None:
        self.dir = tmp_path
        self.clock = FakeClock(T0)
        self.ops = FakeOps(tmp_path)
        self.alerts: list[tuple[AlertLevel, str]] = []
        self.api_up = True
        self.status: dict[str, Any] = {"killed": False, "paused": False}
        cfg = WatchdogConfig(run_dir=tmp_path, **cfg_kw)
        self.dog = Watchdog(cfg=cfg, ops=self.ops, fetch_status=self.fetch,
                            alert=lambda lv, t: self.alerts.append((lv, t)), clock=self.clock)
        (tmp_path / "sigcup-app.cmd").write_text(json.dumps({"argv": CMD, "cwd": "/proj"}))

    async def fetch(self) -> dict[str, Any]:
        if not self.api_up:
            raise ConnectionError("refused")
        return dict(self.status)

    def start_app(self, pid: int = 4242) -> None:
        self.ops.alive.add(pid)
        self.ops.lock_holder = pid
        (self.dir / "sigcup-app.pid").write_text(f"{pid}\n")

    async def run_for(self, seconds: float, step: float = 10.0) -> None:
        t = 0.0
        while t < seconds:
            await self.dog.tick()
            self.clock.advance(step)
            t += step

    def texts(self, level: AlertLevel | None = None) -> list[str]:
        return [t for lv, t in self.alerts if level is None or lv is level]


def ph(r: Rig) -> Phase:
    """Read the phase through a call (stops mypy narrowing across awaits)."""
    return r.dog.phase


# --------------------------------------------------------------------------- crash


async def test_crash_restarts_with_backoff(tmp_path: Path) -> None:
    r = Rig(tmp_path)
    r.start_app()
    r.dog.initial()
    await r.run_for(20)
    assert ph(r) is Phase.MONITORING and not r.ops.spawned
    r.ops.crash(4242)
    await r.dog.tick()
    assert ph(r) is Phase.RESTART_PENDING
    assert any("CRASHED" in t for t in r.texts(AlertLevel.CRITICAL))
    r.clock.advance(9)
    await r.dog.tick()
    assert not r.ops.spawned  # 10 s backoff not over
    r.clock.advance(1)
    await r.dog.tick()
    assert r.ops.spawned == [(CMD, "/proj")]
    new = r.ops.lock_holder
    assert read_pid(tmp_path / "sigcup-app.pid") == new
    assert ph(r) is Phase.MONITORING and r.dog.pid == new
    # second crash -> 30 s backoff
    assert new is not None
    r.ops.crash(new)
    await r.dog.tick()
    r.clock.advance(29)
    await r.dog.tick()
    assert len(r.ops.spawned) == 1
    r.clock.advance(1)
    await r.dog.tick()
    assert len(r.ops.spawned) == 2
    # third -> 60 s
    r.ops.crash(r.ops.lock_holder or 0)
    await r.dog.tick()
    r.clock.advance(59)
    await r.dog.tick()
    assert len(r.ops.spawned) == 2
    r.clock.advance(1)
    await r.dog.tick()
    assert len(r.ops.spawned) == 3


async def test_clean_stop_is_not_restarted(tmp_path: Path) -> None:
    r = Rig(tmp_path)
    r.start_app()
    r.dog.initial()
    await r.dog.tick()
    r.ops.crash(4242)
    (tmp_path / "sigcup-app.pid").unlink()  # the app removes it on a requested stop
    await r.run_for(300)
    assert not r.ops.spawned and ph(r) is Phase.IDLE
    assert any("stopped on purpose" in t for t in r.texts())
    r.start_app(777)  # Nate starts it again by hand -> supervised again
    await r.dog.tick()
    assert ph(r) is Phase.MONITORING and r.dog.pid == 777


async def test_not_running_at_start_waits_unless_start_if_down(tmp_path: Path) -> None:
    r = Rig(tmp_path)
    r.dog.initial()
    await r.run_for(120)
    assert not r.ops.spawned and ph(r) is Phase.IDLE
    (tmp_path / "b").mkdir()
    r2 = Rig(tmp_path / "b", start_if_down=True)
    r2.dog.initial()
    await r2.run_for(30)
    assert len(r2.ops.spawned) == 1


# --------------------------------------------------------------------------- frozen


async def test_frozen_terminate_then_restart(tmp_path: Path) -> None:
    r = Rig(tmp_path)
    r.start_app()
    r.dog.initial()
    await r.dog.tick()
    r.api_up = False
    await r.run_for(50)
    assert not r.ops.signals  # < 60 s unreachable
    await r.run_for(20)
    assert (4242, signal.SIGTERM) in r.ops.signals
    assert any("FROZEN" in t for t in r.texts(AlertLevel.CRITICAL))
    r.api_up = True
    await r.run_for(30)
    assert len(r.ops.spawned) == 1 and (4242, signal.SIGKILL) not in r.ops.signals


async def test_frozen_ignoring_sigterm_gets_sigkill(tmp_path: Path) -> None:
    r = Rig(tmp_path)
    r.start_app()
    r.ops.ignore_sigterm = True
    r.dog.initial()
    await r.dog.tick()
    r.api_up = False
    await r.run_for(70)
    assert (4242, signal.SIGTERM) in r.ops.signals
    assert ph(r) is Phase.TERMINATING
    await r.run_for(40)
    assert (4242, signal.SIGKILL) not in r.ops.signals  # term grace (60 s) not over
    await r.run_for(30)
    assert (4242, signal.SIGKILL) in r.ops.signals
    assert not r.ops.spawned or 4242 not in r.ops.alive
    await r.run_for(30)
    assert len(r.ops.spawned) == 1


async def test_startup_grace_for_restarted_app(tmp_path: Path) -> None:
    r = Rig(tmp_path, startup_grace_s=240)
    r.start_app()
    r.dog.initial()
    r.ops.crash(4242)
    await r.run_for(20)
    assert len(r.ops.spawned) == 1
    r.api_up = False  # new app still bootstrapping: control API not up yet
    await r.run_for(200)
    assert not r.ops.signals
    await r.run_for(60)
    assert r.ops.signals  # past the grace and still silent -> frozen


# --------------------------------------------------------------------------- kill / pause


async def test_killed_state_alerts_once_and_never_restarts(tmp_path: Path) -> None:
    r = Rig(tmp_path)
    r.start_app()
    r.dog.initial()
    r.status = {"killed": True, "kill_reason": "daily loss stop", "paused": False}
    await r.run_for(600)
    killed = [t for t in r.texts(AlertLevel.WARN) if "kill switch is ENGAGED" in t]
    assert len(killed) == 1 and "daily loss stop" in killed[0]
    assert not r.ops.spawned and not r.ops.signals
    r.status = {"killed": False, "paused": True, "pause_reason": "hourly"}
    await r.run_for(30)
    assert sum("PAUSED" in t for t in r.texts()) == 1
    r.status = {"killed": False, "paused": False}
    await r.run_for(30)
    assert any("enabled again" in t for t in r.texts(AlertLevel.INFO))
    assert not r.ops.spawned and not r.ops.signals


# --------------------------------------------------------------------------- caps / safety


async def test_restart_cap_per_hour(tmp_path: Path) -> None:
    r = Rig(tmp_path)
    r.start_app()
    r.dog.initial()
    for _ in range(6):
        pid = r.dog.pid
        assert pid is not None
        r.ops.crash(pid)
        await r.run_for(70)
    assert len(r.ops.spawned) == 5
    assert ph(r) is Phase.GAVE_UP
    assert any("GIVING UP" in t for t in r.texts(AlertLevel.CRITICAL))
    await r.run_for(600)
    assert len(r.ops.spawned) == 5


async def test_never_two_instances_when_lock_held(tmp_path: Path) -> None:
    r = Rig(tmp_path)
    r.start_app()
    r.dog.initial()
    r.ops.crash(4242)
    # Someone else's process (not in the pidfile) holds the app lock.
    r.ops.alive.add(9999)
    r.ops.lock_holder = 9999
    await r.run_for(300)
    assert not r.ops.spawned
    assert sum("holds the app lock" in t for t in r.texts()) == 1
    # It goes away -> watchdog restarts exactly once.
    r.ops.crash(9999)
    await r.run_for(30)
    assert len(r.ops.spawned) == 1


async def test_adopts_app_started_by_hand_during_backoff(tmp_path: Path) -> None:
    r = Rig(tmp_path)
    r.start_app()
    r.dog.initial()
    r.ops.crash(4242)
    await r.dog.tick()
    assert ph(r) is Phase.RESTART_PENDING
    r.start_app(8888)  # Nate restarted it himself
    await r.run_for(60)
    assert not r.ops.spawned and r.dog.pid == 8888


async def test_no_cmd_file_alerts_and_does_not_spawn(tmp_path: Path) -> None:
    r = Rig(tmp_path)
    (tmp_path / "sigcup-app.cmd").unlink()
    r.start_app()
    r.dog.initial()
    r.ops.crash(4242)
    await r.run_for(120)
    assert not r.ops.spawned
    assert sum("cannot restart" in t for t in r.texts(AlertLevel.CRITICAL)) == 1


async def test_cmd_override(tmp_path: Path) -> None:
    r = Rig(tmp_path, cmd=["python", "-m", "sigcup.app", "--mock"], cwd="/x")
    r.start_app()
    r.dog.initial()
    r.ops.crash(4242)
    await r.run_for(20)
    assert r.ops.spawned == [(["python", "-m", "sigcup.app", "--mock"], "/x")]


# --------------------------------------------------------------------------- OS helpers


def test_read_helpers(tmp_path: Path) -> None:
    p = tmp_path / "x.pid"
    assert read_pid(p) is None
    p.write_text("garbage")
    assert read_pid(p) is None
    p.write_text("123\n")
    assert read_pid(p) == 123
    c = tmp_path / "x.cmd"
    c.write_text("{bad")
    assert read_cmd(c) is None
    c.write_text(json.dumps({"argv": ["a", "b"], "cwd": "/w"}))
    assert read_cmd(c) == (["a", "b"], "/w")


def test_os_lock_probe_and_alive(tmp_path: Path) -> None:
    ops = OsProcessOps()
    lock = tmp_path / "sigcup-app.lock"
    assert not ops.lock_held(lock)  # missing file
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        assert not ops.lock_held(lock)
        # Another open file description holding the flock = "held" (same as another
        # process: flock locks belong to the open file description).
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert ops.lock_held(lock)
        fcntl.flock(fd, fcntl.LOCK_UN)
        assert not ops.lock_held(lock)
    finally:
        os.close(fd)
    assert not ops.is_alive(2**22 + 12345)
    assert not ops.is_alive(1) and not ops.is_alive(0)
    # Alive only if the command line is the app (pid reuse / container pid guard).
    assert OsProcessOps(cmdline=lambda _p: "python -m sigcup.app --live").is_alive(os.getpid())
    assert not OsProcessOps(cmdline=lambda _p: "python -m pytest").is_alive(os.getpid())


def test_os_signal_refuses_non_app_and_pid1(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append((pid, sig)))
    OsProcessOps(cmdline=lambda _p: "/sbin/launchd").signal(1, signal.SIGTERM)
    OsProcessOps(cmdline=lambda _p: "python -m pytest").signal(4321, signal.SIGTERM)
    assert sent == []
    OsProcessOps(cmdline=lambda _p: "python -m sigcup.app --live").signal(4321, signal.SIGTERM)
    assert sent == [(4321, signal.SIGTERM)]


# --------------------------------------------------------------------------- docker mode


class FakeDocker:
    def __init__(self) -> None:
        self.up: bool | None = True
        self.restarts: list[float] = []

    async def running(self) -> bool | None:
        return self.up

    async def restart(self, timeout_s: float) -> bool:
        self.restarts.append(timeout_s)
        return True


def docker_rig(tmp_path: Path) -> tuple[Rig, FakeDocker]:
    r = Rig(tmp_path, docker_service="app", compose_file=tmp_path / "c.yml")
    d = FakeDocker()
    r.dog.docker = d
    r.dog.initial()
    return r, d


async def test_docker_frozen_restarts_container(tmp_path: Path) -> None:
    r, d = docker_rig(tmp_path)
    await r.run_for(30)
    assert not d.restarts
    r.api_up = False
    await r.run_for(50)
    assert not d.restarts
    await r.run_for(20)
    assert d.restarts == [60.0] and not r.ops.spawned and not r.ops.signals
    assert any("FROZEN" in t for t in r.texts(AlertLevel.CRITICAL))
    await r.run_for(200)  # startup grace for the restarted container
    assert len(d.restarts) == 1


async def test_docker_container_down_alerts_only(tmp_path: Path) -> None:
    r, d = docker_rig(tmp_path)
    d.up = False
    await r.run_for(600)
    assert not d.restarts and not r.ops.spawned
    assert sum("NOT running" in t for t in r.texts(AlertLevel.CRITICAL)) == 1


async def test_docker_killed_alert_only_and_cap(tmp_path: Path) -> None:
    r, d = docker_rig(tmp_path)
    r.status = {"killed": True, "kill_reason": "manual", "paused": False}
    await r.run_for(300)
    assert not d.restarts and sum("ENGAGED" in t for t in r.texts()) == 1
    r.api_up = False
    await r.run_for(3_000)  # keeps freezing: 5 restarts, then give up
    assert len(d.restarts) == 5
    assert any("GIVING UP" in t for t in r.texts(AlertLevel.CRITICAL))


@pytest.mark.parametrize("pid_text", ["0", "-5"])
def test_read_pid_rejects_nonpositive(tmp_path: Path, pid_text: str) -> None:
    p = tmp_path / "p"
    p.write_text(pid_text)
    assert read_pid(p) is None


# --------------------------------------------------------------------------- startup grace
# Incident 14:36 ET: a deploy restarted the container; the control API binds ~80 s into
# startup and the watchdog (60 s freeze threshold) restarted it mid-startup.


class StartedDocker(FakeDocker):
    """FakeDocker that reports State.StartedAt (set by tests or by our own restarts)."""

    def __init__(self, clock: FakeClock, started: datetime | None) -> None:
        super().__init__()
        self.clock = clock
        self.started = started
        self.inspects = 0

    async def started_at(self) -> datetime | None:
        self.inspects += 1
        return self.started

    async def restart(self, timeout_s: float) -> bool:
        self.started = self.clock.now()
        return await super().restart(timeout_s)


def started_docker_rig(tmp_path: Path, started_s_ago: float) -> tuple[Rig, StartedDocker]:
    r = Rig(tmp_path, docker_service="app", compose_file=tmp_path / "c.yml")
    d = StartedDocker(r.clock, r.clock.now() - timedelta(seconds=started_s_ago))
    r.dog.docker = d
    r.dog.initial()
    return r, d


async def test_docker_external_restart_30s_ago_is_not_restarted(tmp_path: Path) -> None:
    r, d = started_docker_rig(tmp_path, started_s_ago=3_600)
    await r.run_for(30)  # healthy for a while (last_ok is recent)
    # A deploy restarts the container (not us): started 30 s ago, API not bound yet.
    d.started = r.clock.now() - timedelta(seconds=30)
    r.api_up = False
    await r.run_for(200)  # up to 230 s after the start: still inside the 240-s grace
    assert not d.restarts
    assert not any("FROZEN" in t for t in r.texts())
    assert d.inspects > 0
    r.api_up = True  # the control API binds ~80 s in (here: later); all good
    await r.run_for(60)
    assert not d.restarts


async def test_docker_frozen_70s_after_300s_old_start_restarts(tmp_path: Path) -> None:
    r, d = started_docker_rig(tmp_path, started_s_ago=300)
    await r.dog.tick()  # answers once
    r.api_up = False
    await r.run_for(60)
    assert not d.restarts  # < 60 s unreachable
    await r.run_for(20)  # 70 s unreachable, container 370 s old -> frozen
    assert d.restarts == [60.0]
    assert any("FROZEN" in t for t in r.texts(AlertLevel.CRITICAL))
    await r.run_for(170)  # our own restart: the new start time gives a fresh grace
    assert len(d.restarts) == 1


async def test_docker_never_answering_after_grace_is_frozen(tmp_path: Path) -> None:
    r, d = started_docker_rig(tmp_path, started_s_ago=10)
    r.api_up = False
    await r.run_for(220)  # 230 s since start: grace
    assert not d.restarts
    await r.run_for(30)  # past 240 s and never answered -> frozen
    assert len(d.restarts) == 1


async def test_process_external_start_30s_ago_is_not_signalled(tmp_path: Path) -> None:
    r = Rig(tmp_path, startup_grace_s=240)
    ages: dict[int, float] = {}
    r.ops.age_s = lambda pid: ages.get(pid)  # type: ignore[attr-defined]
    r.start_app()
    ages[4242] = 3_600.0
    r.dog.initial()
    await r.dog.tick()
    # Someone restarts the app by hand: new pid, started 30 s ago; API not up yet. The
    # watchdog's initial() already used up its own grace, so only the real start time
    # protects it.
    r.ops.crash(4242)
    r.start_app(pid=4300)
    ages[4300] = 30.0
    r.api_up = False
    for _ in range(20):  # 200 s
        await r.dog.tick()
        r.clock.advance(10)
        ages[4300] += 10
    assert not r.ops.signals and not r.ops.spawned


async def test_process_frozen_70s_after_300s_old_start_is_signalled(tmp_path: Path) -> None:
    r = Rig(tmp_path, startup_grace_s=240)
    r.ops.age_s = lambda pid: 300.0  # type: ignore[attr-defined]
    r.start_app()
    r.dog.initial()
    await r.dog.tick()
    r.api_up = False
    await r.run_for(70)
    assert (4242, signal.SIGTERM) in r.ops.signals


def test_parse_docker_time_and_etime() -> None:
    from datetime import UTC

    from sigcup.ops.watchdog import parse_docker_time, parse_etime

    got = parse_docker_time("2026-10-01T18:36:12.123456789Z\n")
    assert got == datetime(2026, 10, 1, 18, 36, 12, 123456, tzinfo=UTC)
    assert parse_docker_time("'2026-10-01T18:36:12Z'") == datetime(2026, 10, 1, 18, 36, 12,
                                                                  tzinfo=UTC)
    assert parse_docker_time("0001-01-01T00:00:00Z") is None
    assert parse_docker_time("garbage") is None
    assert parse_etime("01:05") == 65
    assert parse_etime("02:01:05") == 7265
    assert parse_etime("3-02:01:05") == 3 * 86_400 + 7265
    assert parse_etime("") is None and parse_etime("x:1") is None


def test_os_process_age_uses_ps(monkeypatch: pytest.MonkeyPatch) -> None:
    ops = OsProcessOps(cmdline=lambda pid: "python -m sigcup.app", age=lambda pid: 42.0)
    assert ops.age_s(1234) == 42.0
    assert ops.age_s(1) is None
    real = OsProcessOps()
    age = real.age_s(os.getpid())
    assert age is not None and age >= 0
