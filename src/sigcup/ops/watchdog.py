"""Watchdog: a small separate process that supervises the trading app.

    sigcup watchdog                      # supervise; restart on crash / freeze
    sigcup watchdog --start-if-down      # also start the app if it is not running

Every ``poll_s`` (10 s) it reads the app's pidfile (``data/sigcup-app.pid``, written by
the app after it holds its InstanceLock, removed only on a REQUESTED stop) and calls the
control API ``GET /status``.

- **Crashed** (pidfile present, process gone): CRITICAL alert, restart.
- **Frozen** (process alive, ``/status`` unreachable for >= ``frozen_after_s`` = 60 s,
  after a ``startup_grace_s`` for a freshly started process): CRITICAL alert, SIGTERM,
  SIGKILL after ``term_grace_s`` (60 s) if still alive, then restart.
- **Startup grace, whoever started it** (incident 14:36 ET: a deploy restarted the
  container, the control API binds ~80 s into startup, and the watchdog restarted it
  mid-startup): every poll the watchdog reads the app's real start time (docker:
  ``docker inspect -f '{{.State.StartedAt}}'``; process mode: the pid's elapsed time via
  ``ps -o etime=``). While the app started less than ``startup_grace_s`` (240 s) ago it is
  NEVER declared frozen. A new start time (external restart) also resets the freeze
  clock.
- **Stopped on purpose** (pidfile removed = Ctrl-C / SIGTERM handled cleanly): INFO
  alert, no restart.
- **Killed / paused** (``/status``): alert once per state change, nothing else. The
  watchdog NEVER re-enables trading; restarting the app never clears the kill/pause
  state either (it lives in ``data/kill_switch.json``).

Restarts use the app's own command line (``data/sigcup-app.cmd``, written by the app at
startup, or ``--cmd``) with backoff 10 s, 30 s, 60 s (then 60 s), at most 5 restarts
per rolling hour; after that it stops restarting and sends a CRITICAL alert (it resumes
supervising if a human starts the app). A restart happens only once the old process is
CONFIRMED gone: pid dead AND the app's InstanceLock free. The InstanceLock is the final
guarantee: a second app process refuses to start.

Note: a LIVE app restart cancels all open orders at startup (existing behaviour) and
starts the auto-scaler back at 1.0x.

**ladder_sync supervision** (incident 10-11 -> 10-20: the disk filled, the app and the
hand-started ``infra/ladder_sync.py`` died; the app came back on 10-15 but nobody
restarted ladder_sync, so the bucket bot sat with ZERO rungs for 4.5 days). The
``LadderSupervisor`` runs on every watchdog tick, after the app check:

- **Restart**: if no ``python ... ladder_sync.py`` process exists (``ps``) AND this tick's
  ``/status`` answered with a LIVE app running the bucket bot, not killed, not paused, it
  starts ``<python> infra/ladder_sync.py <args>`` (default ``--skip 963``) in its own
  session, appending to ``logs/ladder_sync.log``, with a Telegram alert per restart.
  Never a second copy: it only starts when ``ps`` shows none (ladder_sync also takes a
  flock of its own). Backoff between restarts that do not stick: 60, 120, 300, 600, 900 s;
  it resets after the process has run for 15 min. It never kills a ladder_sync process.
- **No rungs** alert: app LIVE + bucket bot + not halted, and ``sweep_buckets.manual.count``
  or ``sweep_buckets.live_orders`` is 0 for > ``stale_after_s`` (10 min).
- **ladder_sync stale** alert: in the same app state, the log's last successful pass line
  (``<ts> cash=... sides=...``) is older than ``stale_after_s``.
- Both alerts repeat every ``realert_s`` (1 h) while the condition holds and send a
  recovery message when it clears.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import re
import signal
import subprocess
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import httpx
import structlog

from sigcup.core.clock import Clock, SystemClock
from sigcup.core.models import AlertLevel

log = structlog.get_logger(__name__)

PIDFILE_NAME = "sigcup-app.pid"
CMDFILE_NAME = "sigcup-app.cmd"
LOCKFILE_NAME = "sigcup-app.lock"


class Phase(StrEnum):
    MONITORING = "monitoring"
    TERMINATING = "terminating"  # frozen: SIGTERM sent, waiting for exit
    RESTART_PENDING = "restart_pending"  # waiting out the backoff delay
    IDLE = "idle"  # app not running (stopped on purpose / never started)
    GAVE_UP = "gave_up"  # restart cap hit


@dataclass(frozen=True)
class WatchdogConfig:
    run_dir: Path  # where the pidfile, cmd file and lock live (data/)
    poll_s: float = 10.0
    frozen_after_s: float = 60.0
    term_grace_s: float = 60.0
    startup_grace_s: float = 240.0  # bootstrap + reconcile before the control API is up
    backoff_s: tuple[float, ...] = (10.0, 30.0, 60.0)
    max_restarts_per_hour: int = 5
    healthy_reset_s: float = 900.0  # backoff index resets after 15 min healthy
    start_if_down: bool = False
    check_api: bool = True
    cmd: Sequence[str] | None = None  # overrides the cmd file
    cwd: str | None = None
    log_file: Path | None = None  # child stdout/stderr (append)
    # Docker mode (server: app runs under docker compose, restart: unless-stopped).
    # Crashes are restarted by docker's own policy; the watchdog handles FREEZES with
    # ``docker compose restart -t <term_grace_s>`` (SIGTERM, then SIGKILL) under the same
    # restart cap, and the kill/pause alerts. Host pids/pidfile are not used.
    docker_service: str | None = None
    compose_file: Path | None = None

    @property
    def pidfile(self) -> Path:
        return self.run_dir / PIDFILE_NAME

    @property
    def cmdfile(self) -> Path:
        return self.run_dir / CMDFILE_NAME

    @property
    def lockfile(self) -> Path:
        return self.run_dir / LOCKFILE_NAME


# --------------------------------------------------------------------------------------
# OS seams (faked in tests)
# --------------------------------------------------------------------------------------


class ProcessOps(Protocol):
    def is_alive(self, pid: int) -> bool: ...

    def lock_held(self, path: Path) -> bool: ...

    def signal(self, pid: int, sig: int) -> None: ...

    def spawn(self, argv: Sequence[str], cwd: str | None, log_file: Path | None) -> int: ...

    # Optional: ``age_s(pid) -> float | None`` (seconds since the process started; None =
    # unknown). Looked up with getattr so simple fakes need not implement it.


APP_MARKER = "sigcup.app"


def parse_etime(text: str) -> float | None:
    """``ps -o etime`` (``[[dd-]hh:]mm:ss``, macOS + Linux) -> seconds."""
    text = text.strip()
    if not text:
        return None
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        if not d.isdigit():
            return None
        days = int(d)
    parts = text.split(":")
    if not 1 <= len(parts) <= 3 or not all(x.isdigit() for x in parts):
        return None
    secs = 0
    for x in parts:
        secs = secs * 60 + int(x)
    return float(days * 86_400 + secs)


def ps_age_s(pid: int) -> float | None:
    """Seconds since ``pid`` started (``ps -o etime=``), None if unknown."""
    try:
        out = subprocess.run(["ps", "-p", str(pid), "-o", "etime="], capture_output=True,
                             text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_etime(out.stdout) if out.returncode == 0 else None


def parse_docker_time(text: str) -> datetime | None:
    """Docker's RFC 3339 ``State.StartedAt`` (nanoseconds, ``Z``) -> aware datetime.
    The zero time (container never started) -> None."""
    text = text.strip().strip("'\"")
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d+)?(Z|[+-]\d{2}:\d{2})", text)
    if m is None:
        return None
    frac = (m.group(2) or "")[:7]  # "." + at most 6 digits
    tz = "+00:00" if m.group(3) == "Z" else m.group(3)
    try:
        dt = datetime.fromisoformat(m.group(1) + frac + tz)
    except ValueError:
        return None
    return None if dt.year < 2000 else dt


def ps_cmdline(pid: int) -> str | None:
    """Command line of ``pid`` via ``ps`` (macOS + Linux), None if unknown."""
    try:
        out = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True,
                             text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


class OsProcessOps:
    """Real implementation. Children are started in their own session so they survive
    the watchdog; our own children are reaped (a zombie would look alive to kill(0)).

    Safety: a pid only counts as the app if its command line contains ``sigcup.app``
    (guards against pid reuse and against a container-namespace pid in the pidfile), and
    no signal is ever sent to pid <= 1 or to a process that is not the app."""

    def __init__(self, cmdline: Callable[[int], str | None] = ps_cmdline,
                 age: Callable[[int], float | None] = ps_age_s) -> None:
        self._children: dict[int, subprocess.Popen[bytes]] = {}
        self._cmdline = cmdline
        self._age = age

    def age_s(self, pid: int) -> float | None:
        return self._age(pid) if pid > 1 else None

    def _exists(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def looks_like_app(self, pid: int) -> bool:
        cmd = self._cmdline(pid)
        return cmd is not None and APP_MARKER in cmd

    def is_alive(self, pid: int) -> bool:
        if pid <= 1:
            return False
        child = self._children.get(pid)
        if child is not None:
            if child.poll() is None:
                return True
            del self._children[pid]
            return False
        return self._exists(pid) and self.looks_like_app(pid)

    def lock_held(self, path: Path) -> bool:
        """True if another process holds the app's flock. Probes with a non-blocking
        exclusive lock that is released immediately."""
        try:
            fd = os.open(path, os.O_RDONLY)
        except FileNotFoundError:
            return False
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        finally:
            os.close(fd)

    def signal(self, pid: int, sig: int) -> None:
        if pid <= 1 or (pid not in self._children and not self.looks_like_app(pid)):
            log.error("watchdog.signal_refused", pid=pid, sig=sig,
                      note="not the sigcup app; never signalled")
            return
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, sig)

    def spawn(self, argv: Sequence[str], cwd: str | None, log_file: Path | None) -> int:
        out: Any = subprocess.DEVNULL
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            out = log_file.open("ab")
        try:
            child = subprocess.Popen(  # our own app command line
                list(argv), cwd=cwd, stdin=subprocess.DEVNULL, stdout=out,
                stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            if log_file is not None:
                out.close()
        self._children[child.pid] = child
        return child.pid


class DockerOps(Protocol):
    async def running(self) -> bool | None:
        """True/False = container running or not; None = docker did not answer."""
        ...

    async def restart(self, timeout_s: float) -> bool: ...

    # Optional: ``async started_at() -> datetime | None`` (the container's
    # State.StartedAt). Looked up with getattr so simple fakes need not implement it.


class ComposeDockerOps:
    def __init__(self, compose_file: Path, service: str) -> None:
        self._base = ["docker", "compose", "-f", str(compose_file)]
        self._service = service

    async def _run(self, *args: str, timeout_s: float) -> tuple[int, str]:
        proc = await asyncio.create_subprocess_exec(
            *self._base, *args, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT)
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            return -1, "timeout"
        return proc.returncode or 0, out.decode(errors="replace").strip()

    async def running(self) -> bool | None:
        try:
            rc, out = await self._run("ps", "--status", "running", "-q", self._service,
                                      timeout_s=20)
        except OSError:
            return None
        return None if rc != 0 else bool(out)

    async def started_at(self) -> datetime | None:
        """``docker inspect -f '{{.State.StartedAt}}' <container>`` (container id from
        ``docker compose ps -q <service>``). None if docker did not answer."""
        try:
            rc, cid = await self._run("ps", "-q", self._service, timeout_s=20)
            if rc != 0 or not cid:
                return None
            proc = await asyncio.create_subprocess_exec(
                "docker", "inspect", "-f", "{{.State.StartedAt}}", cid.splitlines()[0].strip(),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            try:
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=20)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                return None
        except OSError:
            return None
        if proc.returncode != 0:
            return None
        return parse_docker_time(out.decode(errors="replace"))

    async def restart(self, timeout_s: float) -> bool:
        try:
            rc, out = await self._run("restart", "-t", str(int(timeout_s)), self._service,
                                      timeout_s=timeout_s + 60)
        except OSError as exc:
            log.error("watchdog.docker_restart_failed", error=repr(exc))
            return False
        if rc != 0:
            log.error("watchdog.docker_restart_failed", rc=rc, output=out[-500:])
        return rc == 0


StatusFetcher = Callable[[], Awaitable[dict[str, Any]]]
AlertFn = Callable[[AlertLevel, str], None]


def http_status_fetcher(port: int, timeout_s: float = 5.0) -> StatusFetcher:
    url = f"http://127.0.0.1:{port}/status"

    async def fetch() -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=timeout_s) as c:
            r = await c.get(url)
            r.raise_for_status()
            data = r.json()
            if not isinstance(data, dict):
                raise ValueError("status is not a JSON object")
            return data
    return fetch


def read_pid(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except FileNotFoundError:
        return None
    except OSError:
        return None
    try:
        pid = int(text)
    except ValueError:
        return None
    return pid if pid > 0 else None


def read_cmd(path: Path) -> tuple[list[str], str | None] | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    argv = data.get("argv") if isinstance(data, dict) else None
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
        return None
    cwd = data.get("cwd")
    return argv, cwd if isinstance(cwd, str) else None


# --------------------------------------------------------------------------------------
# Watchdog
# --------------------------------------------------------------------------------------


@dataclass
class Watchdog:
    cfg: WatchdogConfig
    ops: ProcessOps
    fetch_status: StatusFetcher
    alert: AlertFn
    clock: Clock = field(default_factory=SystemClock)
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    docker: DockerOps | None = None  # required when cfg.docker_service is set

    phase: Phase = Phase.MONITORING
    pid: int | None = None
    restarts: deque[datetime] = field(default_factory=deque)
    consecutive: int = 0
    last_ok: datetime | None = None
    seen_at: datetime | None = None  # when we first saw the current pid (grace start)
    term_at: datetime | None = None
    sigkill_sent: bool = False
    restart_at: datetime | None = None
    healthy_since: datetime | None = None
    kill_state: tuple[bool, bool] | None = None  # (killed, paused) last alerted
    app_started_at: datetime | None = None  # real start time of the app (docker / pid)
    ladder: LadderSupervisor | None = None  # optional ladder_sync supervision
    tick_status: dict[str, Any] | None = None  # /status of THIS tick (None = no answer)
    _alerted: set[str] = field(default_factory=set)
    events: list[str] = field(default_factory=list)

    # ------------------------------------------------------------- helpers

    def _event(self, name: str, **kw: Any) -> None:
        self.events.append(name)
        log.info(f"watchdog.{name}", phase=self.phase.value, pid=self.pid, **kw)

    def _once(self, key: str, level: AlertLevel, text: str) -> None:
        if key not in self._alerted:
            self._alerted.add(key)
            self.alert(level, text)

    def _adopt(self, pid: int, now: datetime) -> None:
        if pid != self.pid:
            self.pid = pid
            self.seen_at = now
            self.last_ok = None
            self.healthy_since = None
        self.phase = Phase.MONITORING
        self._alerted.discard("idle")
        self._alerted.discard("lock_busy")

    def _in_startup_grace(self, now: datetime, started: datetime | None) -> bool:
        """True while the app's REAL start time is less than ``startup_grace_s`` ago."""
        if started is None:
            return False
        age = (now - started).total_seconds()
        if age < self.cfg.startup_grace_s:
            log.info("watchdog.startup_grace", pid=self.pid, started_s_ago=round(age, 1),
                     grace_s=self.cfg.startup_grace_s)
            return True
        return False

    def _note_start(self, started: datetime | None) -> None:
        """A new real start time (e.g. a deploy restarted the container): the previous
        ``last_ok`` belongs to the old process, so the freeze clock restarts from it."""
        if started is None or started == self.app_started_at:
            return
        if self.app_started_at is not None:
            self._event("app_start_detected", started_at=started.isoformat())
        self.app_started_at = started
        self.last_ok = None
        self.healthy_since = None
        self.seen_at = started

    def _pid_started_at(self, now: datetime) -> datetime | None:
        age_fn = getattr(self.ops, "age_s", None)
        if age_fn is None or self.pid is None:
            return None
        try:
            age = age_fn(self.pid)
        except Exception:
            log.exception("watchdog.pid_age_failed")
            return None
        return now - timedelta(seconds=float(age)) if age is not None else None

    async def _container_started_at(self) -> datetime | None:
        fn = getattr(self.docker, "started_at", None)
        if fn is None:
            return None
        try:
            got = await fn()
        except Exception:
            log.exception("watchdog.docker_started_at_failed")
            return None
        return got if isinstance(got, datetime) else None

    def _alive_pid(self) -> int | None:
        pid = read_pid(self.cfg.pidfile)
        return pid if pid is not None and self.ops.is_alive(pid) else None

    # ------------------------------------------------------------- one step

    async def tick(self) -> None:
        now = self.clock.now()
        self.tick_status = None
        try:
            await self._tick_app(now)
        finally:
            if self.ladder is not None:
                try:
                    self.ladder.step(now, self.tick_status)
                except Exception:  # never let the sidecar check break app supervision
                    log.exception("watchdog.ladder_step_failed")

    async def _tick_app(self, now: datetime) -> None:
        if self.cfg.docker_service:
            await self._tick_docker(now)
            return
        if self.phase is Phase.TERMINATING:
            self._tick_terminating(now)
        elif self.phase is Phase.RESTART_PENDING:
            self._tick_restart(now)
        elif self.phase in (Phase.IDLE, Phase.GAVE_UP):
            self._tick_idle(now)
        else:
            await self._tick_monitor(now)

    def _tick_idle(self, now: datetime) -> None:
        pid = self._alive_pid()
        if pid is not None:
            self._event("app_detected", new_pid=pid)
            self.alert(AlertLevel.INFO, f"Watchdog: trading app is running (pid {pid}); "
                                        "supervising it again.")
            self._adopt(pid, now)
            return
        if self.phase is Phase.IDLE and self.cfg.start_if_down:
            self._schedule_restart(now, "app not running and --start-if-down is set")

    async def _tick_monitor(self, now: datetime) -> None:
        file_pid = read_pid(self.cfg.pidfile)
        if file_pid is None:
            if self.pid is not None and self.ops.is_alive(self.pid):
                # pidfile vanished but our process lives (e.g. deleted by hand): keep going
                pass
            else:
                self._go_idle(now)
                return
        elif file_pid != self.pid:
            self._adopt(file_pid, now)
        assert self.pid is not None
        if not self.ops.is_alive(self.pid):
            self._event("crashed")
            self.alert(AlertLevel.CRITICAL,
                       f"Watchdog: the trading app CRASHED (pid {self.pid} is gone). "
                       "Restarting it with the same command. Kill/pause state is kept; "
                       "a live restart cancels all open orders first.")
            self._schedule_restart(now, "crash")
            return
        if not self.cfg.check_api:
            self._mark_healthy(now)
            return
        try:
            status = await self.fetch_status()
        except Exception as exc:
            started = self._pid_started_at(now)
            if self._in_startup_grace(now, started):
                return
            self._api_down(now, exc)
            return
        self.last_ok = now
        self.tick_status = status
        self._mark_healthy(now)
        self._check_kill_state(status)

    def _go_idle(self, now: datetime) -> None:
        was = self.pid
        self.phase = Phase.IDLE
        self.pid = None
        if was is not None:
            self._event("stopped_cleanly", old_pid=was)
            self.alert(AlertLevel.INFO,
                       f"Watchdog: the trading app (pid {was}) was stopped on purpose "
                       "(clean shutdown). Not restarting. Start it again by hand when ready.")
        else:
            self._once("idle", AlertLevel.WARN,
                       "Watchdog: the trading app is NOT running. Waiting for it to be "
                       "started (use --start-if-down to let the watchdog start it).")

    def _mark_healthy(self, now: datetime) -> None:
        if self.healthy_since is None:
            self.healthy_since = now
        elif (self.consecutive and (now - self.healthy_since).total_seconds()
              >= self.cfg.healthy_reset_s):
            self.consecutive = 0

    def _down_s(self, now: datetime, exc: BaseException) -> float:
        self.healthy_since = None
        start = self.last_ok
        if start is None:
            # Never answered yet: the clock starts after the startup grace.
            seen = self.seen_at or now
            start = seen + timedelta(seconds=self.cfg.startup_grace_s
                                     - self.cfg.frozen_after_s)
        down_s = (now - start).total_seconds()
        log.warning("watchdog.api_unreachable", pid=self.pid, down_s=round(down_s, 1),
                    error=type(exc).__name__)
        return down_s

    def _api_down(self, now: datetime, exc: BaseException) -> None:
        down_s = self._down_s(now, exc)
        if down_s < self.cfg.frozen_after_s:
            return
        self._event("frozen", down_s=down_s)
        self.alert(AlertLevel.CRITICAL,
                   f"Watchdog: the trading app looks FROZEN (pid {self.pid} alive but its "
                   f"control API has not answered for {down_s:.0f} s). Stopping it "
                   "(SIGTERM, then SIGKILL after "
                   f"{self.cfg.term_grace_s:.0f} s) and restarting it.")
        assert self.pid is not None
        self.ops.signal(self.pid, signal.SIGTERM)
        self.phase = Phase.TERMINATING
        self.term_at = now
        self.sigkill_sent = False

    def _tick_terminating(self, now: datetime) -> None:
        assert self.pid is not None and self.term_at is not None
        if not self.ops.is_alive(self.pid):
            self._event("terminated")
            self._schedule_restart(now, "frozen")
            return
        if (not self.sigkill_sent
                and (now - self.term_at).total_seconds() >= self.cfg.term_grace_s):
            self._event("sigkill")
            self.ops.signal(self.pid, signal.SIGKILL)
            self.sigkill_sent = True

    # ------------------------------------------------------------- docker mode

    async def _tick_docker(self, now: datetime) -> None:
        assert self.docker is not None, "docker mode needs DockerOps"
        running = await self.docker.running()
        if running is None:
            log.warning("watchdog.docker_unknown")
            return
        if not running:
            self.seen_at = None
            self.last_ok = None
            self._once("container_down", AlertLevel.CRITICAL,
                       f"Watchdog: the app container '{self.cfg.docker_service}' is NOT "
                       "running. Docker's restart policy restarts crashes by itself; if it "
                       "was stopped on purpose there is nothing to do.")
            return
        if "container_down" in self._alerted:
            self._alerted.discard("container_down")
            self.alert(AlertLevel.INFO, "Watchdog: the app container is running again.")
        if self.seen_at is None:
            self.seen_at = now
        started = await self._container_started_at()
        self._note_start(started)
        if not self.cfg.check_api:
            return
        try:
            status = await self.fetch_status()
        except Exception as exc:
            if self._in_startup_grace(now, started):
                return
            down_s = self._down_s(now, exc)
            if down_s >= self.cfg.frozen_after_s:
                await self._docker_restart(now, down_s)
            return
        self.last_ok = now
        self.tick_status = status
        self._mark_healthy(now)
        self._check_kill_state(status)

    async def _docker_restart(self, now: datetime, down_s: float) -> None:
        if self.phase is Phase.GAVE_UP:
            return
        hour_ago = now - timedelta(hours=1)
        while self.restarts and self.restarts[0] < hour_ago:
            self.restarts.popleft()
        if len(self.restarts) >= self.cfg.max_restarts_per_hour:
            self.phase = Phase.GAVE_UP
            self._event("gave_up", restarts=len(self.restarts))
            self.alert(AlertLevel.CRITICAL,
                       f"Watchdog: GIVING UP. The app froze and was restarted "
                       f"{len(self.restarts)} times in the last hour; not restarting again. "
                       "A human must look at the logs.")
            return
        self._event("frozen", down_s=down_s)
        self.alert(AlertLevel.CRITICAL,
                   f"Watchdog: the trading app looks FROZEN (container running but its "
                   f"control API has not answered for {down_s:.0f} s). Restarting the "
                   f"container (SIGTERM, SIGKILL after {self.cfg.term_grace_s:.0f} s).")
        self.restarts.append(now)
        self.consecutive += 1
        ok = await self.docker.restart(self.cfg.term_grace_s) if self.docker else False
        self.seen_at = self.clock.now()  # fresh startup grace for the new process
        self.last_ok = None
        self._event("restarted" if ok else "restart_failed")
        if not ok:
            self.alert(AlertLevel.CRITICAL, "Watchdog: 'docker compose restart' FAILED. "
                                            "Check the server now.")

    def _check_kill_state(self, status: dict[str, Any]) -> None:
        state = (bool(status.get("killed")), bool(status.get("paused")))
        if state == self.kill_state:
            return
        prev, self.kill_state = self.kill_state, state
        killed, paused = state
        if killed:
            self.alert(AlertLevel.WARN,
                       f"Watchdog: kill switch is ENGAGED ({status.get('kill_reason') or '?'})."
                       " The watchdog will not re-enable trading; that is Nate's call "
                       "(sigcup enable --reason ...).")
        elif paused:
            self.alert(AlertLevel.WARN,
                       f"Watchdog: trading is PAUSED ({status.get('pause_reason') or '?'})."
                       " The watchdog will not resume it; that is Nate's call.")
        elif prev is not None:
            self.alert(AlertLevel.INFO, "Watchdog: trading is enabled again (no kill, no "
                                        "pause).")

    # ------------------------------------------------------------- restarts

    def _schedule_restart(self, now: datetime, why: str) -> None:
        hour_ago = now - timedelta(hours=1)
        while self.restarts and self.restarts[0] < hour_ago:
            self.restarts.popleft()
        if len(self.restarts) >= self.cfg.max_restarts_per_hour:
            self.phase = Phase.GAVE_UP
            self.pid = None
            self._event("gave_up", restarts=len(self.restarts))
            self.alert(AlertLevel.CRITICAL,
                       f"Watchdog: GIVING UP. The app needed {len(self.restarts)} restarts "
                       "in the last hour; not restarting again. Nothing is trading. A "
                       "human must look at the logs and start it by hand.")
            return
        delay = self.cfg.backoff_s[min(self.consecutive, len(self.cfg.backoff_s) - 1)]
        self.phase = Phase.RESTART_PENDING
        self.restart_at = now + timedelta(seconds=delay)
        self._event("restart_scheduled", why=why, delay_s=delay)

    def _command(self) -> tuple[list[str], str | None] | None:
        if self.cfg.cmd:
            return list(self.cfg.cmd), self.cfg.cwd
        got = read_cmd(self.cfg.cmdfile)
        if got is None:
            return None
        argv, cwd = got
        return argv, self.cfg.cwd or cwd

    def _tick_restart(self, now: datetime) -> None:
        assert self.restart_at is not None
        if now < self.restart_at:
            return
        # Someone (Nate) may have started it meanwhile: adopt, never start a second one.
        live = self._alive_pid()
        if live is not None and live != self.pid:
            self._event("adopted_running_app", new_pid=live)
            self._adopt(live, now)
            return
        if self.pid is not None and self.ops.is_alive(self.pid):
            self._once("old_alive", AlertLevel.CRITICAL,
                       f"Watchdog: old app process {self.pid} is still alive; not "
                       "restarting until it is gone.")
            if self.term_at is not None and not self.sigkill_sent:
                self.ops.signal(self.pid, signal.SIGKILL)
                self.sigkill_sent = True
            return
        if self.ops.lock_held(self.cfg.lockfile):
            self._once("lock_busy", AlertLevel.WARN,
                       "Watchdog: another process holds the app lock; not starting a "
                       "second instance. Waiting.")
            return
        cmd = self._command()
        if cmd is None:
            self._once("no_cmd", AlertLevel.CRITICAL,
                       f"Watchdog: cannot restart: no command line ({self.cfg.cmdfile} "
                       "missing or invalid, and no --cmd given).")
            return
        argv, cwd = cmd
        try:
            pid = self.ops.spawn(argv, cwd, self.cfg.log_file)
        except OSError as exc:
            self._event("spawn_failed", error=repr(exc))
            self.alert(AlertLevel.CRITICAL, f"Watchdog: restart FAILED to launch: {exc}")
            self.consecutive += 1
            self.restarts.append(now)
            self._schedule_restart(now, "spawn failed")
            return
        # The old pid is confirmed dead: point the pidfile at the child right away (the
        # app rewrites the same pid once it holds the lock).
        with contextlib.suppress(OSError):
            self.cfg.pidfile.write_text(f"{pid}\n")
        self.restarts.append(now)
        self.consecutive += 1
        self._alerted.discard("old_alive")
        self._alerted.discard("lock_busy")
        self._alerted.discard("no_cmd")
        self.term_at = None
        self.sigkill_sent = False
        self._event("restarted", new_pid=pid, restarts_last_hour=len(self.restarts))
        self.alert(AlertLevel.CRITICAL if len(self.restarts) > 1 else AlertLevel.WARN,
                   f"Watchdog: trading app restarted (new pid {pid}; "
                   f"{len(self.restarts)} restart(s) in the last hour, cap "
                   f"{self.cfg.max_restarts_per_hour}).")
        self.pid = None
        self._adopt(pid, now)

    # ------------------------------------------------------------- loop

    def initial(self) -> None:
        now = self.clock.now()
        if self.cfg.docker_service:
            self.phase = Phase.MONITORING
            self.seen_at = now - timedelta(seconds=self.cfg.startup_grace_s)
            self._event("start", docker=self.cfg.docker_service)
            self.alert(AlertLevel.INFO,
                       f"Watchdog started (docker mode, service '{self.cfg.docker_service}'):"
                       " restarts the app if it freezes, max "
                       f"{self.cfg.max_restarts_per_hour}/hour; docker restarts crashes; "
                       "never re-enables trading.")
            return
        pid = read_pid(self.cfg.pidfile)
        if pid is not None:
            self.pid = pid
            # An already-running app should already answer: no extra startup grace.
            self.seen_at = now - timedelta(seconds=self.cfg.startup_grace_s)
            self.phase = Phase.MONITORING
            alive = self.ops.is_alive(pid)
            self._event("start", alive=alive)
            self.alert(AlertLevel.INFO,
                       f"Watchdog started: supervising the trading app (pid {pid}, "
                       f"{'alive' if alive else 'NOT alive'}). Restarts on crash/freeze, "
                       f"max {self.cfg.max_restarts_per_hour}/hour; never re-enables "
                       "trading.")
        else:
            self.phase = Phase.IDLE
            self._event("start", alive=False)
            self._once("idle", AlertLevel.WARN,
                       "Watchdog started, but the trading app is NOT running "
                       f"(no {self.cfg.pidfile.name})."
                       + (" Starting it." if self.cfg.start_if_down else
                          " Waiting for it to be started."))

    async def run(self, stop: asyncio.Event | None = None) -> None:
        self.initial()
        while stop is None or not stop.is_set():
            try:
                await self.tick()
            except Exception:
                log.exception("watchdog.tick_error")
            if stop is None:
                await self.sleep(self.cfg.poll_s)
            else:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=self.cfg.poll_s)

    def status(self) -> dict[str, Any]:
        return {"phase": self.phase.value, "pid": self.pid,
                "restarts_last_hour": len(self.restarts), "consecutive": self.consecutive}


# --------------------------------------------------------------------------------------
# ladder_sync supervision (sidecar that places the bucket bot's manual rungs)
# --------------------------------------------------------------------------------------

# A python interpreter running ladder_sync.py (not ``vim``/``grep``/``tail`` of it).
LADDER_PROC_RE = re.compile(
    r"^\S*python[\d.]*(?:\s+-\S+)*\s+\S*ladder_sync\.py(?:\s|$)")
# A successful pass: ``2026-10-20T16:34:33Z cash=174201 sides=30 kept=0 ...``
LADDER_OK_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z) cash=\d+ sides=\d+")


def find_ladder_pids(ps_output: str, own_pid: int | None = None) -> list[int]:
    """Pids of ladder_sync processes in ``ps -eo pid=,args=`` output."""
    pids: list[int] = []
    for line in ps_output.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        if pid != own_pid and LADDER_PROC_RE.search(parts[1]):
            pids.append(pid)
    return pids


def last_ladder_success(log_text: str) -> datetime | None:
    """Timestamp of the last successful pass line in (the tail of) ladder_sync's log."""
    last: datetime | None = None
    for line in log_text.splitlines():
        m = LADDER_OK_RE.match(line)
        if m is not None:
            with contextlib.suppress(ValueError):
                last = datetime.fromisoformat(m.group(1).replace("Z", "+00:00"))
    return last


def bucket_app_ok(status: dict[str, Any] | None) -> tuple[bool, str]:
    """(True, "") when the app answered and is LIVE with the bucket bot running, not
    killed and not paused; else (False, why)."""
    if status is None:
        return False, "control API did not answer"
    if status.get("killed"):
        return False, "kill switch engaged"
    if status.get("paused"):
        return False, "trading paused"
    mode = str(status.get("mode") or "")
    live = mode.split(":", 1)[1].split(",") if mode.startswith("live:") else []
    if "bucket" not in live:
        return False, f"bucket bot not live (mode {mode or '?'})"
    if not isinstance(status.get("sweep_buckets"), dict):
        return False, "bucket bot not running"
    return True, ""


class LadderOps(Protocol):
    def find_pids(self) -> list[int] | None:
        """ladder_sync pids; None = could not tell (``ps`` failed)."""
        ...

    def spawn(self, argv: Sequence[str], cwd: str | None, log_file: Path) -> int: ...

    def read_log_tail(self, path: Path) -> str | None: ...

    def append_log(self, path: Path, line: str) -> None: ...


class OsLadderOps:
    """Real implementation: ``ps`` for detection, Popen in a new session (survives the
    watchdog; the systemd unit uses KillMode=process so a watchdog restart keeps it)."""

    def __init__(self, tail_bytes: int = 65_536) -> None:
        self._children: list[subprocess.Popen[bytes]] = []
        self._tail = tail_bytes

    def find_pids(self) -> list[int] | None:
        self._children = [c for c in self._children if c.poll() is None]  # reap ours
        try:
            out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True,
                                 text=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        if out.returncode != 0:
            return None
        return find_ladder_pids(out.stdout, own_pid=os.getpid())

    def spawn(self, argv: Sequence[str], cwd: str | None, log_file: Path) -> int:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("ab") as out:
            child = subprocess.Popen(  # our own stdlib sidecar, fixed command line
                list(argv), cwd=cwd, stdin=subprocess.DEVNULL, stdout=out,
                stderr=subprocess.STDOUT, start_new_session=True)
        self._children.append(child)
        return child.pid

    def read_log_tail(self, path: Path) -> str | None:
        try:
            with path.open("rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - self._tail))
                return f.read().decode(errors="replace")
        except OSError:
            return None

    def append_log(self, path: Path, line: str) -> None:
        with contextlib.suppress(OSError), path.open("a") as f:
            f.write(line.rstrip("\n") + "\n")


@dataclass
class ConditionAlert:
    """One alert condition: fires after ``after_s`` of continuous bad, repeats every
    ``realert_s`` while bad, sends a recovery message when good again. ``bad=None``
    (cannot evaluate) holds the alert state; before an alert it restarts the clock."""

    name: str
    after_s: float
    realert_s: float
    alert: AlertFn
    bad_since: datetime | None = None
    alerted_at: datetime | None = None

    def update(self, now: datetime, bad: bool | None, text: str = "",
               recovery: str = "") -> None:
        if bad is None:
            if self.alerted_at is None:
                self.bad_since = None
            return
        if not bad:
            if self.alerted_at is not None:
                self.alert(AlertLevel.INFO, recovery)
                log.info(f"watchdog.{self.name}_recovered")
            self.bad_since = self.alerted_at = None
            return
        if self.bad_since is None:
            self.bad_since = now
        if self.alerted_at is None:
            if (now - self.bad_since).total_seconds() >= self.after_s:
                self.alerted_at = now
                self.alert(AlertLevel.CRITICAL, text)
                log.warning(f"watchdog.{self.name}")
        elif (now - self.alerted_at).total_seconds() >= self.realert_s:
            self.alerted_at = now
            self.alert(AlertLevel.CRITICAL, "STILL: " + text)


@dataclass(frozen=True)
class LadderConfig:
    cwd: Path  # repo root (/opt/sigcup)
    script: str = "infra/ladder_sync.py"
    args: Sequence[str] = ("--skip", "963")
    python: str = "python3"
    log_file: Path = Path("logs/ladder_sync.log")  # relative to cwd unless absolute
    backoff_s: tuple[float, ...] = (60.0, 120.0, 300.0, 600.0, 900.0)
    healthy_reset_s: float = 900.0  # running this long since the last start = healthy
    stale_after_s: float = 600.0  # no rungs / no successful pass for this long = alert
    realert_s: float = 3600.0

    @property
    def log_path(self) -> Path:
        return self.log_file if self.log_file.is_absolute() else self.cwd / self.log_file

    def argv(self) -> list[str]:
        return [self.python, self.script, *self.args]


@dataclass
class LadderSupervisor:
    cfg: LadderConfig
    ops: LadderOps
    alert: AlertFn
    started: datetime | None = None  # watchdog start: grace reference for the log check
    starts: int = 0  # consecutive starts that did not stick (backoff index)
    last_spawn: datetime | None = None
    last_pid: int | None = None
    events: list[str] = field(default_factory=list)
    _alerted: set[str] = field(default_factory=set)
    no_rungs: ConditionAlert = field(init=False)
    stale_log: ConditionAlert = field(init=False)

    def __post_init__(self) -> None:
        self.no_rungs = ConditionAlert("no_rungs", self.cfg.stale_after_s,
                                       self.cfg.realert_s, self.alert)
        # The log age itself is the timer (bad = last pass older than stale_after_s).
        self.stale_log = ConditionAlert("ladder_stale", 0.0, self.cfg.realert_s, self.alert)

    def _event(self, name: str, **kw: Any) -> None:
        self.events.append(name)
        log.info(f"watchdog.ladder_{name}", **kw)

    def next_start_at(self) -> datetime | None:
        """Earliest time the next (re)start is allowed; None = now."""
        if self.last_spawn is None or self.starts == 0:
            return None
        delay = self.cfg.backoff_s[min(self.starts - 1, len(self.cfg.backoff_s) - 1)]
        return self.last_spawn + timedelta(seconds=delay)

    def step(self, now: datetime, status: dict[str, Any] | None) -> None:
        if self.started is None:
            self.started = now
        ok, why = bucket_app_ok(status)
        pids = self.ops.find_pids()
        self._supervise(now, pids, ok, why)
        self._check_rungs(now, status if ok else None)
        self._check_log(now, ok)

    # ------------------------------------------------------------- restart

    def _supervise(self, now: datetime, pids: list[int] | None, app_ok: bool,
                   why: str) -> None:
        if pids is None:
            log.warning("watchdog.ladder_ps_failed")
            return
        if pids:
            self._alerted.discard("spawn_failed")
            if len(pids) > 1:
                if "two" not in self._alerted:
                    self._alerted.add("two")
                    self.alert(AlertLevel.WARN,
                               f"Watchdog: {len(pids)} ladder_sync copies are running (pids "
                               f"{', '.join(map(str, sorted(pids)))}). They fight over the "
                               "same rungs; stop the extra one(s) by hand.")
            else:
                self._alerted.discard("two")
            if (self.starts and self.last_spawn is not None
                    and (now - self.last_spawn).total_seconds() >= self.cfg.healthy_reset_s):
                self.starts = 0
            return
        if not app_ok:
            log.info("watchdog.ladder_not_running_wait", reason=why)
            return
        at = self.next_start_at()
        if at is not None and now < at:
            log.info("watchdog.ladder_backoff", until=at.isoformat(), starts=self.starts)
            return
        argv = self.cfg.argv()
        stamp = now.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.ops.append_log(self.cfg.log_path,
                            f"{stamp} restart (watchdog): ladder_sync was not running")
        try:
            pid = self.ops.spawn(argv, str(self.cfg.cwd), self.cfg.log_path)
        except OSError as exc:
            self.starts += 1
            self.last_spawn = now
            self._event("spawn_failed", error=repr(exc))
            if "spawn_failed" not in self._alerted:
                self._alerted.add("spawn_failed")
                self.alert(AlertLevel.CRITICAL,
                           f"Watchdog: could NOT start ladder_sync ({exc}). The bucket bot "
                           "gets no new rungs until it runs. Start it by hand.")
            return
        self.starts += 1
        self.last_spawn = now
        self.last_pid = pid
        self._event("restarted", pid=pid, starts=self.starts, argv=argv)
        nxt = self.cfg.backoff_s[min(self.starts - 1, len(self.cfg.backoff_s) - 1)]
        self.alert(AlertLevel.WARN if self.starts == 1 else AlertLevel.CRITICAL,
                   f"Watchdog: ladder_sync was NOT running; started it (pid {pid}: "
                   f"{' '.join(argv)}, log {self.cfg.log_file}). Start #{self.starts} in a "
                   f"row; if it dies again the next try waits {nxt:.0f} s.")

    # ------------------------------------------------------------- alerts

    def _check_rungs(self, now: datetime, status: dict[str, Any] | None) -> None:
        if status is None:
            self.no_rungs.update(now, None)
            return
        sb: dict[str, Any] = status.get("sweep_buckets") or {}
        m = sb.get("manual")
        manual: dict[str, Any] = m if isinstance(m, dict) else {}
        rungs = int(manual.get("count") or 0)
        orders = int(sb.get("live_orders") or 0)
        extra = "; ".join(f"{k}: {sb[k]}" for k in ("stop_reason", "no_place_reason")
                          if sb.get(k))
        mins = self.cfg.stale_after_s / 60
        self.no_rungs.update(
            now, rungs == 0 or orders == 0,
            f"Watchdog: the app is LIVE with the bucket bot but has {rungs} manual rung(s) "
            f"and {orders} live bucket order(s) for > {mins:.0f} min. Nothing is resting to "
            "catch sweeps. Check ladder_sync (logs/ladder_sync.log) and the bucket bot."
            + (f" ({extra})" if extra else ""),
            f"Watchdog: bucket rungs are back ({rungs} rungs, {orders} live orders).")

    def _check_log(self, now: datetime, app_ok: bool) -> None:
        if not app_ok:
            self.stale_log.update(now, None)
            return
        text = self.ops.read_log_tail(self.cfg.log_path)
        last = last_ladder_success(text) if text is not None else None
        refs = [t for t in (last, self.last_spawn, self.started) if t is not None]
        ref = max(refs)
        age_s = (now - ref).total_seconds()
        seen = (f"last successful pass {last.strftime('%Y-%m-%d %H:%M:%SZ')}"
                if last is not None else "no successful pass in the log tail")
        self.stale_log.update(
            now, age_s > self.cfg.stale_after_s,
            f"Watchdog: ladder_sync has had no successful pass for > "
            f"{self.cfg.stale_after_s / 60:.0f} min ({seen}; log {self.cfg.log_file}"
            + ("" if text is not None else ", UNREADABLE") + "). Rungs are not being kept up "
            "to date; look at the log's 'skip:' / 'error:' lines.",
            "Watchdog: ladder_sync is completing passes again.")


# --------------------------------------------------------------------------------------
# Entry point (``sigcup watchdog``)
# --------------------------------------------------------------------------------------


async def run_watchdog(cfg: WatchdogConfig, *, port: int,
                       telegram_token: Any = None, telegram_chat_id: str | None = None,
                       telegram: bool = True, ladder: LadderConfig | None = None) -> None:
    """Build the real watchdog (OS process ops, HTTP status, Telegram) and run it until
    SIGINT/SIGTERM. Stopping the watchdog never stops the app."""
    from sigcup.ops.alerts import AlertDispatcher
    from sigcup.ops.telegram import TelegramClient

    tg = TelegramClient(telegram_token, telegram_chat_id) if telegram else None
    dispatcher = AlertDispatcher(tg)
    docker: DockerOps | None = None
    if cfg.docker_service:
        if cfg.compose_file is None:
            raise ValueError("docker mode needs compose_file")
        docker = ComposeDockerOps(cfg.compose_file, cfg.docker_service)
    sup = (LadderSupervisor(cfg=ladder, ops=OsLadderOps(), alert=dispatcher.submit)
           if ladder is not None else None)
    dog = Watchdog(cfg=cfg, ops=OsProcessOps(), fetch_status=http_status_fetcher(port),
                   alert=dispatcher.submit, docker=docker, ladder=sup)
    if ladder is not None:
        log.info("watchdog.ladder_supervision", argv=ladder.argv(), cwd=str(ladder.cwd),
                 log_file=str(ladder.log_path), stale_after_s=ladder.stale_after_s)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)
    sender = asyncio.create_task(dispatcher.run(), name="watchdog_alerts")
    try:
        await dog.run(stop)
    finally:
        dispatcher.submit(AlertLevel.WARN, "Watchdog stopped: the trading app is no longer "
                                           "supervised (the app itself keeps running).")
        await dispatcher.drain(timeout_s=5.0)
        sender.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await sender
        if tg is not None:
            await tg.aclose()
