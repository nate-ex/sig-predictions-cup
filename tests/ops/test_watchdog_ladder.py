"""Watchdog's ladder_sync supervision (incident 10-11 -> 10-20: ladder_sync died with the app
and nobody restarted it; the bucket bot sat with zero rungs for 4.5 days).

Process detection, restart decision (only when the app is LIVE with the bucket bot and
not halted; never a second copy), backoff, and the two alert conditions (no rungs, stale
ladder_sync log) with rate limiting + recovery. Fakes only: no processes, no network."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.core.clock import FakeClock
from sigcup.core.models import AlertLevel
from sigcup.ops.watchdog import (
    ConditionAlert,
    LadderConfig,
    LadderSupervisor,
    OsLadderOps,
    Watchdog,
    WatchdogConfig,
    bucket_app_ok,
    find_ladder_pids,
    last_ladder_success,
)

T0 = datetime(2026, 10, 20, 16, 0, tzinfo=UTC)

PS = """\
      1 /sbin/init
    444 /opt/sigcup/.venv/bin/python -m sigcup.cli watchdog --ladder-args --skip 963
   1074 python3 infra/ladder_sync.py --skip 963
   1075 /usr/bin/python3.12 -u /opt/sigcup/infra/ladder_sync.py
   1076 grep ladder_sync.py
   1077 vim infra/ladder_sync.py
   1078 tail -f logs/ladder_sync.log
   1079 python3 infra/thin_sync.py
   1080 python3 infra/ladder_sync.pyc
"""


def live_status(rungs: int = 30, orders: int = 30, **kw: Any) -> dict[str, Any]:
    st: dict[str, Any] = {
        "killed": False, "paused": False, "mode": "live:bucket,probe,recycler",
        "sweep_buckets": {"live_orders": orders, "manual": {"count": rungs},
                          "stop_reason": "", "no_place_reason": ""}}
    st.update(kw)
    return st


def ok_line(t: datetime) -> str:
    return (f"{t.strftime('%Y-%m-%dT%H:%M:%SZ')} cash=174201 sides=30 kept=30 deleted=0 "
            "added=0 rejected=[]")


class FakeLadderOps:
    def __init__(self) -> None:
        self.pids: list[int] | None = []
        self.spawned: list[tuple[list[str], str | None, Path]] = []
        self.next_pid = 7000
        self.log = ""
        self.appended: list[str] = []
        self.fail_spawn = False
        self.spawn_stays = True  # spawned process shows up in ps afterwards

    def find_pids(self) -> list[int] | None:
        return None if self.pids is None else list(self.pids)

    def spawn(self, argv: Sequence[str], cwd: str | None, log_file: Path) -> int:
        assert not self.pids, "second copy started"
        if self.fail_spawn:
            raise FileNotFoundError("python3")
        pid = self.next_pid
        self.next_pid += 1
        self.spawned.append((list(argv), cwd, log_file))
        if self.spawn_stays:
            assert self.pids is not None
            self.pids.append(pid)
        return pid

    def read_log_tail(self, path: Path) -> str | None:
        return self.log

    def append_log(self, path: Path, line: str) -> None:
        self.appended.append(line)


class LRig:
    def __init__(self, **cfg_kw: Any) -> None:
        self.ops = FakeLadderOps()
        self.alerts: list[tuple[AlertLevel, str]] = []
        self.now = T0
        cfg = LadderConfig(cwd=Path("/opt/sigcup"), **cfg_kw)
        self.sup = LadderSupervisor(cfg=cfg, ops=self.ops,
                                    alert=lambda lv, t: self.alerts.append((lv, t)))

    def step(self, status: dict[str, Any] | None, advance_s: float = 10.0) -> None:
        self.sup.step(self.now, status)
        self.now += timedelta(seconds=advance_s)

    def texts(self) -> list[str]:
        return [t for _, t in self.alerts]


# ------------------------------------------------------------------ pure helpers


def test_find_ladder_pids_only_python_running_the_script() -> None:
    assert find_ladder_pids(PS) == [1074, 1075]
    assert find_ladder_pids(PS, own_pid=1074) == [1075]
    assert find_ladder_pids("") == []
    assert find_ladder_pids("garbage\n  x y\n") == []


def test_last_ladder_success_ignores_skip_error_and_restart_lines() -> None:
    t1, t2 = T0, T0 + timedelta(minutes=2)
    text = "\n".join([
        ok_line(t1),
        ok_line(t2),
        "2026-10-20T16:04:00Z skip: rows=0 cash=0 cash_src=status",
        "2026-10-20T16:06:00Z error: thinness: URLError(ConnectionRefusedError(111))",
        "2026-10-20T16:07:00Z restart (watchdog): ladder_sync was not running",
        "2026-10-20T16:08:00Z DRY cash=1 sides=2",
        "2026-10-11T19:00:12Z error: URL2026-10-20T16:34:20Z restart (Nate 10-20)",
    ])
    assert last_ladder_success(text) == t2
    assert last_ladder_success("") is None


@pytest.mark.parametrize(("status", "ok", "why"), [
    (live_status(), True, ""),
    (None, False, "control API did not answer"),
    (live_status(killed=True), False, "kill switch engaged"),
    (live_status(paused=True), False, "trading paused"),
    (live_status(mode="paper"), False, "bucket bot not live (mode paper)"),
    (live_status(mode="live:probe,recycler"), False, "bucket bot not live"),
    (live_status(mode="live:bucketx"), False, "bucket bot not live"),
    (live_status(sweep_buckets=None), False, "bucket bot not running"),
])
def test_bucket_app_ok(status: dict[str, Any] | None, ok: bool, why: str) -> None:
    got_ok, got_why = bucket_app_ok(status)
    assert got_ok is ok and got_why.startswith(why)


# ------------------------------------------------------------------ restart decision


def test_restarts_missing_ladder_with_same_command_and_alerts() -> None:
    r = LRig()
    r.step(live_status())
    assert r.ops.spawned == [(["python3", "infra/ladder_sync.py", "--skip", "963"],
                              "/opt/sigcup", Path("/opt/sigcup/logs/ladder_sync.log"))]
    assert r.ops.appended and "restart (watchdog)" in r.ops.appended[0]
    assert len(r.alerts) == 1 and r.alerts[0][0] is AlertLevel.WARN
    assert "ladder_sync was NOT running; started it (pid 7000" in r.alerts[0][1]
    # it is running now: nothing more
    for _ in range(5):
        r.step(live_status())
    assert len(r.ops.spawned) == 1 and len(r.alerts) == 1


def test_running_ladder_is_left_alone() -> None:
    r = LRig()
    r.ops.pids = [1074]
    for _ in range(3):
        r.step(live_status())
    assert r.ops.spawned == [] and r.alerts == []


@pytest.mark.parametrize("status", [
    None, live_status(killed=True), live_status(paused=True), live_status(mode="paper"),
    live_status(sweep_buckets=None)])
def test_not_started_unless_app_live_with_bucket_and_not_halted(
        status: dict[str, Any] | None) -> None:
    r = LRig()
    for _ in range(3):
        r.step(status)
    assert r.ops.spawned == []


def test_ps_failure_never_starts_a_copy() -> None:
    r = LRig()
    r.ops.pids = None
    r.step(live_status())
    assert r.ops.spawned == []


def test_two_copies_alert_once_never_kill() -> None:
    r = LRig()
    r.ops.pids = [1074, 1075]
    r.step(live_status())
    r.step(live_status())
    assert len(r.alerts) == 1 and "2 ladder_sync copies" in r.alerts[0][1]
    assert r.ops.spawned == []


def test_backoff_between_restarts_that_do_not_stick() -> None:
    r = LRig(backoff_s=(60.0, 120.0, 300.0))
    r.ops.spawn_stays = False  # it dies right away every time
    starts: list[float] = []
    for _ in range(int(1800 / 10)):
        before = len(r.ops.spawned)
        r.step(live_status())
        if len(r.ops.spawned) > before:
            starts.append((r.now - T0).total_seconds() - 10)
    gaps = [b - a for a, b in itertools.pairwise(starts)]
    assert starts[0] == 0
    assert gaps[:3] == [60.0, 120.0, 300.0] and all(g == 300.0 for g in gaps[3:])
    levels = [lv for lv, _ in r.alerts if "started it" in _]
    assert levels[0] is AlertLevel.WARN and set(levels[1:]) == {AlertLevel.CRITICAL}


def test_backoff_resets_after_running_healthy() -> None:
    r = LRig(backoff_s=(60.0, 600.0), healthy_reset_s=900.0)
    r.step(live_status())  # start #1
    assert r.sup.starts == 1
    for _ in range(int(900 / 10) + 1):
        r.step(live_status())
    assert r.sup.starts == 0
    r.ops.pids = []  # it dies after running 15 min: restart at once, no backoff
    r.step(live_status())
    assert len(r.ops.spawned) == 2


def test_spawn_failure_alerts_once_and_backs_off() -> None:
    r = LRig(backoff_s=(60.0,))
    r.ops.fail_spawn = True
    for _ in range(12):  # 120 s
        r.step(live_status())
    crit = [t for lv, t in r.alerts if lv is AlertLevel.CRITICAL]
    assert len(crit) == 1 and "could NOT start ladder_sync" in crit[0]
    assert r.sup.starts == 2  # t=0 and t=60


# ------------------------------------------------------------------ alerts


def test_condition_alert_threshold_realert_recovery() -> None:
    got: list[tuple[AlertLevel, str]] = []
    c = ConditionAlert("x", after_s=600, realert_s=3600, alert=lambda lv, t: got.append((lv, t)))
    t = T0
    c.update(t, True, "bad", "good")
    c.update(t + timedelta(seconds=599), True, "bad", "good")
    assert got == []
    c.update(t + timedelta(seconds=600), True, "bad", "good")
    assert got == [(AlertLevel.CRITICAL, "bad")]
    c.update(t + timedelta(seconds=1800), True, "bad", "good")
    assert len(got) == 1  # rate limited
    c.update(t + timedelta(seconds=4200), True, "bad", "good")
    assert got[-1] == (AlertLevel.CRITICAL, "STILL: bad")
    c.update(t + timedelta(seconds=4300), None, "bad", "good")  # unknown: holds
    assert len(got) == 2
    c.update(t + timedelta(seconds=4400), False, "bad", "good")
    assert got[-1] == (AlertLevel.INFO, "good")
    c.update(t + timedelta(seconds=4500), False, "bad", "good")
    assert len(got) == 3


def test_condition_alert_unknown_before_alert_restarts_clock_and_blip_resets() -> None:
    got: list[Any] = []
    c = ConditionAlert("x", after_s=600, realert_s=3600, alert=lambda lv, t: got.append(t))
    c.update(T0, True, "bad")
    c.update(T0 + timedelta(seconds=500), None, "bad")
    c.update(T0 + timedelta(seconds=700), True, "bad")
    assert got == []  # clock restarted at 700
    c.update(T0 + timedelta(seconds=1000), False, "bad")
    assert got == []  # never alerted: no recovery message either
    c.update(T0 + timedelta(seconds=1100), True, "bad")
    c.update(T0 + timedelta(seconds=1699), True, "bad")
    assert got == []


def fresh_log(r: LRig) -> None:
    r.ops.log = ok_line(r.now)


def test_no_rungs_alert_after_10_min_then_recovery() -> None:
    r = LRig()
    r.ops.pids = [1074]
    for _ in range(int(600 / 10)):
        fresh_log(r)
        r.step(live_status(rungs=0, orders=0))
    assert not any("manual rung" in t for t in r.texts())
    fresh_log(r)
    r.step(live_status(rungs=0, orders=0))
    hits = [t for t in r.texts() if "0 manual rung(s)" in t]
    assert len(hits) == 1
    for _ in range(30):  # 5 more min: no spam
        fresh_log(r)
        r.step(live_status(rungs=0, orders=0))
    assert len([t for t in r.texts() if "manual rung" in t]) == 1
    fresh_log(r)
    r.step(live_status(rungs=30, orders=30))
    assert r.texts()[-1].startswith("Watchdog: bucket rungs are back (30 rungs")


def test_zero_orders_with_rungs_also_alerts() -> None:
    r = LRig()
    r.ops.pids = [1074]
    for _ in range(62):
        fresh_log(r)
        r.step(live_status(rungs=30, orders=0))
    assert any("30 manual rung(s) and 0 live bucket order(s)" in t for t in r.texts())


def test_no_rungs_not_alerted_while_killed() -> None:
    r = LRig()
    r.ops.pids = [1074]
    for _ in range(120):
        r.step(live_status(rungs=0, orders=0, killed=True))
    assert r.alerts == []


def test_stale_log_alert_and_recovery() -> None:
    r = LRig()
    r.ops.pids = [1074]
    r.ops.log = ok_line(T0 - timedelta(days=4))  # old success only
    for _ in range(int(600 / 10) + 1):  # grace: measured from the watchdog's start
        r.step(live_status())
    assert not any("no successful pass" in t for t in r.texts())  # exactly 10 min: not yet
    for _ in range(3):
        r.step(live_status())
    stale = [t for t in r.texts() if "no successful pass" in t]
    assert len(stale) == 1 and "last successful pass 2026-10-16" in stale[0]
    fresh_log(r)
    r.step(live_status())
    assert r.texts()[-1] == "Watchdog: ladder_sync is completing passes again."


def test_stale_log_grace_after_restart() -> None:
    r = LRig()
    r.ops.log = "2026-10-20T15:00:00Z error: thinness: URLError(x)"
    r.step(live_status())  # restarted now
    assert len(r.ops.spawned) == 1
    for _ in range(55):  # < 10 min after the restart: no stale alert
        r.step(live_status())
    assert not any("no successful pass" in t for t in r.texts())


def test_unreadable_log_counts_as_stale() -> None:
    r = LRig()
    r.ops.pids = [1074]
    r.ops.log = None  # type: ignore[assignment]
    for _ in range(62):
        r.step(live_status())
    assert any("UNREADABLE" in t for t in r.texts())


# ------------------------------------------------------------------ real OS ops


def test_os_ladder_ops_log_tail_and_append(tmp_path: Path) -> None:
    ops = OsLadderOps(tail_bytes=100)
    p = tmp_path / "logs" / "ladder_sync.log"
    assert ops.read_log_tail(p) is None
    p.parent.mkdir()
    p.write_text("x" * 500 + "\n" + ok_line(T0) + "\n")
    ops.append_log(p, "2026-10-20T16:00:10Z restart (watchdog): ladder_sync was not running")
    tail = ops.read_log_tail(p)
    assert tail is not None and len(tail) == 100 and "restart (watchdog)" in tail


def test_os_ladder_ops_find_pids_parses_ps(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    class Out:
        returncode = 0
        stdout = PS

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Out())
    assert OsLadderOps().find_pids() == [1074, 1075]
    Out.returncode = 1
    assert OsLadderOps().find_pids() is None


# ------------------------------------------------------------------ wired into the watchdog


class FakeDocker:
    async def running(self) -> bool | None:
        return True

    async def restart(self, timeout_s: float) -> bool:
        return True


class NoOps:
    def is_alive(self, pid: int) -> bool:
        return False

    def lock_held(self, path: Path) -> bool:
        return False

    def signal(self, pid: int, sig: int) -> None:
        raise AssertionError

    def spawn(self, argv: Sequence[str], cwd: str | None, log_file: Path | None) -> int:
        raise AssertionError


def make_dog(tmp_path: Path, status: list[Any], ladder: LadderSupervisor | Any) -> Watchdog:
    async def fetch() -> dict[str, Any]:
        if isinstance(status[0], Exception):
            raise status[0]
        assert isinstance(status[0], dict)
        return status[0]

    cfg = WatchdogConfig(run_dir=tmp_path, docker_service="app",
                         compose_file=tmp_path / "c.yml")
    dog = Watchdog(cfg=cfg, ops=NoOps(), fetch_status=fetch, alert=lambda lv, t: None,
                   clock=FakeClock(T0), docker=FakeDocker(), ladder=ladder)
    dog.initial()
    return dog


async def test_watchdog_tick_passes_this_ticks_status_to_the_ladder(tmp_path: Path) -> None:
    r = LRig()
    status: list[Any] = [ConnectionError("down")]
    dog = make_dog(tmp_path, status, r.sup)
    await dog.tick()
    assert r.ops.spawned == []  # app not answering: never start ladder_sync
    status[0] = live_status()
    await dog.tick()
    assert len(r.ops.spawned) == 1


async def test_ladder_failure_never_breaks_app_supervision(tmp_path: Path) -> None:
    class Boom:
        def step(self, now: datetime, status: Any) -> None:
            raise RuntimeError("boom")

    dog = make_dog(tmp_path, [live_status()], Boom())
    await dog.tick()
    assert dog.last_ok is not None and dog.tick_status is not None


# ------------------------------------------------------------------ CLI wiring


@pytest.mark.parametrize(("extra", "want_args"), [
    ([], ("--skip", "963")),
    (["--ladder-args", "--skip 963,1001"], ("--skip", "963,1001")),
    (["--ladder-args=--skip 963 --top 20"], ("--skip", "963", "--top", "20")),
])
def test_cli_watchdog_builds_ladder_config(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str],
        want_args: tuple[str, ...]) -> None:
    from pydantic import SecretStr
    from typer.testing import CliRunner

    import sigcup.cli as cli_mod
    import sigcup.ops.watchdog as wd
    from sigcup.core.config import PROJECT_ROOT, Settings

    settings = Settings(_env_file=None, sig_api_key_sniper=SecretStr("k1"),
                        sig_tournament_id="t-1", sig_base_url="https://mock.invalid/api/v1",
                        kill_switch_state_file=str(tmp_path / "k.json"), control_api_port=1)
    monkeypatch.setattr(cli_mod, "_settings", lambda: settings)
    seen: dict[str, Any] = {}

    async def fake_run(cfg: WatchdogConfig, **kw: Any) -> None:
        seen.update(kw, cfg=cfg)

    monkeypatch.setattr(wd, "run_watchdog", fake_run)
    r = CliRunner().invoke(cli_mod.app, ["watchdog", "--docker-service", "app", *extra])
    assert r.exit_code == 0, r.output
    lad = seen["ladder"]
    assert isinstance(lad, LadderConfig) and tuple(lad.args) == want_args
    assert lad.cwd == PROJECT_ROOT and lad.log_path == PROJECT_ROOT / "logs/ladder_sync.log"
    assert lad.argv()[:2] == ["python3", "infra/ladder_sync.py"]
    r = CliRunner().invoke(cli_mod.app, ["watchdog", "--no-ladder"])
    assert r.exit_code == 0, r.output
    assert seen["ladder"] is None
