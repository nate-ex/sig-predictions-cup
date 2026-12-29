"""Halt nagging + Telegram delivery health (2026-10-03: a 2 h halt went unnoticed)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from sigcup.core.models import AlertLevel
from sigcup.ops.alerts import (
    AlertDispatcher,
    AlertSettings,
    HaltNagger,
    build_halt_nagger,
    fmt_duration,
    halt_info,
)
from sigcup.ops.control_api import create_app, halt_fields
from sigcup.ops.kill_switch import KillSwitch
from sigcup.ops.telegram import TelegramError
from sigcup.risk.state import RiskState

T0 = datetime(2026, 10, 3, 1, 0, tzinfo=UTC)  # 21:00 ET


class FakeTG:
    configured = True

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.fail = False

    async def send_message(self, text: str) -> None:
        if self.fail:
            raise TelegramError("telegram sendMessage failed: HTTP 502 Bad Gateway")
        self.sent.append(text)


class Clock:
    def __init__(self) -> None:
        self.t = T0

    def __call__(self) -> datetime:
        return self.t


def dispatcher(tg: FakeTG | None = None, **kw: Any) -> AlertDispatcher:
    return AlertDispatcher(tg or FakeTG(), min_interval_s=0, coalesce_window_s=0,  # type: ignore[arg-type]
                           **kw)


# ------------------------------------------------------------------ dispatcher


def test_force_bypasses_dedupe() -> None:
    d = dispatcher()
    d.submit(AlertLevel.CRITICAL, "STILL HALTED\nWhy: x")
    d.submit(AlertLevel.CRITICAL, "STILL HALTED\nWhy: x")
    assert d.pending == 1 and d.stats.deduped == 1
    d.submit(AlertLevel.CRITICAL, "STILL HALTED\nWhy: x", force=True)
    assert d.pending == 2


async def test_delivery_health_counts_streak_and_recovery() -> None:
    tg, clock = FakeTG(), Clock()
    d = dispatcher(tg, fail_critical_after=2, wall_clock=clock)
    tg.fail = True
    d.submit(AlertLevel.CRITICAL, "a")
    await d.flush()
    st = d.delivery_status()
    assert st["failed"] == 1 and st["consecutive_failures"] == 1 and not st["degraded"]
    assert "502" in st["last_error"] and st["failing_since"] == T0.isoformat()
    clock.t = T0 + timedelta(minutes=1)
    d.submit(AlertLevel.WARN, "b")
    await d.flush()
    st = d.delivery_status()
    assert st["degraded"] and st["consecutive_failures"] == 2
    assert st["failing_since"] == T0.isoformat()  # start of the streak, not the last one
    tg.fail = False
    d.submit(AlertLevel.INFO, "c")
    await d.flush()
    st = d.delivery_status()
    assert st["consecutive_failures"] == 0 and not st["degraded"] and st["sent"] == 1
    assert st["last_sent_at"] is not None and st["failing_since"] is None
    # A recovery notice is queued for Nate (lost messages count).
    await d.flush()
    assert "Telegram alerts were FAILING" in tg.sent[-1] and "2 message(s)" in tg.sent[-1]


async def test_short_failure_streak_sends_no_recovery_notice() -> None:
    tg = FakeTG()
    d = dispatcher(tg, fail_critical_after=3)
    tg.fail = True
    d.submit(AlertLevel.INFO, "a")
    await d.flush()
    tg.fail = False
    d.submit(AlertLevel.INFO, "b")
    await d.flush()
    assert d.pending == 0 and tg.sent == ["b"]


def test_delivery_status_unconfigured() -> None:
    d = AlertDispatcher(None)
    st = d.delivery_status()
    assert st["telegram_configured"] is False and st["sent"] == 0 and not st["degraded"]


# ------------------------------------------------------------------ nagger


class FakeState:
    def __init__(self) -> None:
        self.d: dict[str, Any] = {"killed": False, "paused": False}
        self.refreshes = 0

    def refresh(self) -> bool:
        self.refreshes += 1
        return False

    def as_dict(self) -> dict[str, Any]:
        return dict(self.d)


def nagger(state: FakeState, clock: Clock, d: AlertDispatcher | None = None,
           interval_s: float = 300) -> tuple[HaltNagger, AlertDispatcher]:
    d = d or dispatcher()
    return HaltNagger(d, state, interval_s=interval_s, now=clock,
                      reenable_hint="RUN: sigcup enable"), d


def texts(d: AlertDispatcher) -> list[tuple[AlertLevel, str]]:
    return [(p.level, p.text) for p in d._pending]


def test_nags_every_interval_while_killed_then_resumes_once() -> None:
    st, clock = FakeState(), Clock()
    n, d = nagger(st, clock)
    n.check()
    assert d.pending == 0  # nothing while trading
    st.d = {"killed": True, "kill_reason": "recon drift 1062", "kill_actor": "auto:recon",
            "killed_at": T0.isoformat(), "paused": False}
    n.check()
    assert d.pending == 0  # the kill switch's own alert covers the first minutes
    clock.t = T0 + timedelta(minutes=4, seconds=59)
    n.check()
    assert d.pending == 0
    clock.t = T0 + timedelta(minutes=5)
    n.check()
    [(lvl, txt)] = texts(d)
    assert lvl is AlertLevel.CRITICAL
    assert txt.startswith("STILL HALTED: no trading for 5 min")
    assert "Kill switch ENGAGED since 21:00 ET (by auto:recon)" in txt
    assert "Why: recon drift 1062" in txt and "RUN: sigcup enable" in txt
    # Identical-looking reminders are NOT de-duped.
    clock.t = T0 + timedelta(minutes=10)
    n.check()
    clock.t = T0 + timedelta(minutes=12)
    n.check()  # not due yet
    clock.t = T0 + timedelta(minutes=135)
    n.check()
    msgs = texts(d)
    assert len(msgs) == 3 and "for 2 h 15 min" in msgs[-1][1]
    assert n.status()["nags_sent"] == 3
    st.d = {"killed": False, "paused": False}
    clock.t = T0 + timedelta(minutes=137)
    n.check()
    lvl, txt = texts(d)[-1]
    assert txt.startswith("Trading RESUMED after 2 h 17 min halted")
    n.check()
    assert len(texts(d)) == 4  # resume announced once
    assert n.status()["halted_since"] is None


def test_restart_while_long_killed_nags_immediately_with_true_duration() -> None:
    st, clock = FakeState(), Clock()
    st.d = {"killed": True, "kill_reason": "x", "killed_at": T0.isoformat()}
    clock.t = T0 + timedelta(hours=2)
    n, d = nagger(st, clock)
    n.check()
    [(_, txt)] = texts(d)
    assert "no trading for 2 h 00 min" in txt


def test_paused_only_and_missing_timestamp() -> None:
    st, clock = FakeState(), Clock()
    st.d = {"killed": False, "paused": True, "pause_reason": "hourly loss stop",
            "paused_at": None}
    n, d = nagger(st, clock)
    n.check()  # no timestamp: clock starts when first seen
    clock.t = T0 + timedelta(minutes=5)
    n.check()
    assert d.pending == 0  # pause only: every 30 min, not 5 (10-03 review)
    clock.t = T0 + timedelta(minutes=30)
    n.check()
    [(_, txt)] = texts(d)
    assert "Bots PAUSED since unknown time" in txt and "hourly loss stop" in txt
    assert "Kill switch" not in txt and "repeats every 30 min" in txt


def test_pause_nags_every_30_min_kill_tightens_to_5() -> None:
    st, clock = FakeState(), Clock()
    st.d = {"killed": False, "paused": True, "pause_reason": "hourly loss stop",
            "paused_at": T0.isoformat()}
    n, d = nagger(st, clock)
    for m in (5, 10, 29):
        clock.t = T0 + timedelta(minutes=m)
        n.check()
    assert d.pending == 0
    clock.t = T0 + timedelta(minutes=30)
    n.check()
    assert len(texts(d)) == 1 and n.status()["pause_interval_s"] == 1800
    # The kill switch engages on top: reminders every 5 min from the last one.
    st.d = {**st.d, "killed": True, "killed_at": (T0 + timedelta(minutes=31)).isoformat()}
    clock.t = T0 + timedelta(minutes=34)
    n.check()
    assert len(texts(d)) == 1
    clock.t = T0 + timedelta(minutes=35)
    n.check()
    msgs = texts(d)
    assert len(msgs) == 2 and "ENGAGED" in msgs[-1][1] and "every 5 min" in msgs[-1][1]


def test_build_halt_nagger_pause_interval_setting() -> None:
    from sigcup.ops.alerts import AlertSettings, build_halt_nagger

    n = build_halt_nagger(dispatcher(), FakeState(),
                          AlertSettings(_env_file=None,
                                        halt_nag_pause_interval_s=900))
    assert n.pause_interval_s == 900 and n.interval_s == 300


def test_kill_after_pause_uses_earliest_start() -> None:
    st, clock = FakeState(), Clock()
    st.d = {"paused": True, "paused_at": T0.isoformat(), "killed": True,
            "killed_at": (T0 + timedelta(minutes=3)).isoformat()}
    clock.t = T0 + timedelta(minutes=5)
    n, d = nagger(st, clock)
    n.check()
    [(_, txt)] = texts(d)
    assert "for 5 min" in txt and "PAUSED" in txt and "ENGAGED" in txt


def test_nag_with_real_risk_state_file(tmp_path: Path) -> None:
    rs = RiskState(tmp_path / "kill.json")
    clock = Clock()
    d = dispatcher()
    n = HaltNagger(d, rs, interval_s=300, now=clock)
    rs.set_killed("manual", "nate")
    # killed_at comes from the system clock; nag 6 min after it.
    clock.t = datetime.now(UTC) + timedelta(minutes=6)
    n.check()
    assert n.nags == 1
    rs.enable_all("ok", "nate")
    n.check()
    assert n.halt_started is None and "RESUMED" in texts(d)[-1][1]


async def test_run_survives_errors() -> None:
    class Boom(FakeState):
        def as_dict(self) -> dict[str, Any]:
            raise RuntimeError("x")

    sleeps: list[float] = []

    async def sleep(s: float) -> None:
        sleeps.append(s)
        if len(sleeps) >= 2:
            raise StopAsyncIteration

    n = HaltNagger(dispatcher(), Boom(), poll_s=7, sleep=sleep)
    with pytest.raises(StopAsyncIteration):
        await n.run()
    assert sleeps == [7, 7]


def test_build_from_settings_applies_threshold() -> None:
    d = dispatcher()
    n = build_halt_nagger(d, FakeState(), AlertSettings(
        halt_nag_interval_s=120, halt_nag_poll_s=5, halt_reenable_hint="H",
        alert_fail_critical_after=7))
    assert d.fail_critical_after == 7
    assert n.interval_s == 120 and n.poll_s == 5 and n.reenable_hint == "H"


def test_settings_defaults() -> None:
    s = AlertSettings(_env_file=None)  # type: ignore[call-arg]
    assert s.halt_nag_interval_s == 300 and s.alert_fail_critical_after == 3
    assert "sigcup.cli enable" in s.halt_reenable_hint


def test_helpers() -> None:
    assert fmt_duration(59) == "0 min" and fmt_duration(3600 + 120) == "1 h 02 min"
    info = halt_info({"killed": False, "killed_at": T0.isoformat()})
    assert not info["halted"] and info["since"] is None


# ------------------------------------------------------------------ control API


class _FW:
    async def cancel_all(self, **kw: Any) -> int:
        return 0


def test_status_reports_halt_times_and_alert_health(tmp_path: Path) -> None:
    rs = RiskState(tmp_path / "k.json")
    ks = KillSwitch(state=rs, clients={"ops": _FW()}, tournament_id="t")  # type: ignore[dict-item]
    d = dispatcher()
    app = create_app(kill_switch=ks, token=None, alerts=d.delivery_status)
    c = TestClient(app)
    j = c.get("/status").json()
    assert j["killed"] is False and j["killed_at"] is None and j["halted_s"] is None
    assert j["alerts"]["telegram_configured"] is True and j["alerts"]["failed"] == 0
    rs.set_killed("drift", "auto:recon")
    j = c.get("/status").json()
    assert j["killed"] is True and j["kill_actor"] == "auto:recon"
    assert j["killed_at"] is not None and j["halted_s"] >= 0


def test_status_alerts_errors_do_not_break_status(tmp_path: Path) -> None:
    ks = KillSwitch(state=RiskState(tmp_path / "k.json"), clients={},
                    tournament_id="t")

    def boom() -> dict[str, Any]:
        raise RuntimeError("x")

    j = TestClient(create_app(kill_switch=ks, token=None, alerts=boom)).get("/status").json()
    assert j["alerts"] == {"error": "RuntimeError"} and j["killed"] is False


def test_halt_fields() -> None:
    f = halt_fields({"killed": True, "killed_at": T0.isoformat(), "kill_actor": "a",
                     "paused": True, "paused_at": (T0 - timedelta(minutes=1)).isoformat()},
                    now=T0 + timedelta(minutes=9))
    assert f["halted_s"] == 600 and f["kill_actor"] == "a"
