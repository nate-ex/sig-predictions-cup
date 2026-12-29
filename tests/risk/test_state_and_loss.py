"""Persistent risk state, ledger, and loss stops (hourly/daily, D3 boundary)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from sigcup.core.bus import EventBus
from sigcup.core.clock import ET, OPEN_AT, FakeClock
from sigcup.core.config import RiskLimits
from sigcup.core.models import AlertEvent, PauseEvent
from sigcup.risk.loss import LossGuard, LossMonitor, PnlPoint
from sigcup.risk.state import Ledger, RiskState, resolve_state_path

# ------------------------------------------------------------------------- state


def test_kill_state_survives_restart(tmp_path: Path) -> None:
    p = tmp_path / "k.json"
    s = RiskState(p)
    assert not s.killed
    s.set_killed("drift", "auto:test")
    s.set_paused("hourly", "auto:test")
    s2 = RiskState(p)
    assert s2.killed and s2.kill_reason == "drift" and s2.paused
    assert [h["action"] for h in s2.as_dict()["history"]] == ["kill", "pause"]


def test_corrupt_state_fails_closed(tmp_path: Path) -> None:
    p = tmp_path / "k.json"
    p.write_text("{not json")
    s = RiskState(p)
    assert s.killed and s.load_error


def test_external_change_detected(tmp_path: Path) -> None:
    p = tmp_path / "k.json"
    main, cli = RiskState(p), RiskState(p)
    assert not main.refresh()
    cli.set_killed("cli", "manual:cli")
    assert main.refresh() and main.killed
    assert not main.refresh()
    cli.enable_all("ok now", "manual:cli")
    assert main.refresh() and not main.killed


def test_enable_requires_reason_and_clears_everything(tmp_path: Path) -> None:
    s = RiskState(tmp_path / "k.json")
    s.set_killed("x", "t")
    s.disable_bot("sniper", "r", "t")
    s.disable_bot("sniper", "r", "t")
    s.disable_strategy("probe", "r", "t")
    s.disable_strategy("probe", "r", "t")
    assert not s.is_bot_enabled("sniper") and not s.is_strategy_enabled("probe")
    with pytest.raises(ValueError):
        s.enable_all("  ", "t")
    s.enable_all("Nate checked", "manual:cli")
    assert not s.killed and s.is_bot_enabled("sniper") and s.is_strategy_enabled("probe")
    assert s.as_dict()["history"][-1]["reason"] == "Nate checked"


def test_write_failure_keeps_in_memory_block(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    s = RiskState(blocker / "sub" / "k.json")  # parent is a file -> OSError on write
    with pytest.raises(OSError):
        s.set_killed("x", "t")
    assert s.killed


def test_resolve_relative_path() -> None:
    assert resolve_state_path("data/k.json").is_absolute()


def test_ledger_roundtrip_and_corrupt(tmp_path: Path) -> None:
    led = Ledger.beside(tmp_path / "k.json")
    led.add_spend("sniper", "1", 10)
    led.add_spend("sniper", "2", 5)
    led.add_spend("sniper", "2", 0)
    led.add_realized(-3)
    led.add_realized(0)
    led.set_daily_baseline("2026-10-01", 7)
    again = Ledger(tmp_path / "risk_ledger.json")
    assert again.spend("sniper") == 15 and again.spend("sniper", "2") == 5
    assert again.data.realized_pnl == -3 and again.data.daily_baseline_pnl == 7
    (tmp_path / "risk_ledger.json").write_text("garbage")
    with pytest.raises(RuntimeError):
        Ledger(tmp_path / "risk_ledger.json")


# ------------------------------------------------------------------------- loss

# These tests pin the day-1 stops (-4k/h, -10k/day); production is the 80% package.
DAY1_STOPS = RiskLimits(hourly_loss_stop=-4_000, daily_loss_stop=-10_000)
DAY1_NO_D3 = DAY1_STOPS.model_copy(update={"hourly_stop_sniper_spread_exclusion": timedelta(0)})
DAY1_SIG = DAY1_STOPS.model_copy(update={"loss_mark_basis": "sig"})
DAILY_ONLY = RiskLimits(hourly_loss_stop=-1e9, daily_loss_stop=-10_000)


def pt(minutes: float, total: float, sniper: float = 0.0, base=OPEN_AT) -> PnlPoint:  # type: ignore[no-untyped-def]
    return PnlPoint(base + timedelta(minutes=minutes), 0.0, total, sniper)


@pytest.mark.parametrize(("drop", "breach"), [(-4000.0, True), (-3999.99, False)])
def test_hourly_boundary(drop: float, breach: bool) -> None:
    m = LossMonitor(DAY1_STOPS, open_at=OPEN_AT - timedelta(days=1))
    m.observe(pt(0, 0))
    st = m.observe(pt(30, drop))
    assert st.hourly_breached is breach and st.hourly_pnl == pytest.approx(drop)


def test_hourly_is_peak_to_now_within_window() -> None:
    m = LossMonitor(DAY1_STOPS, open_at=OPEN_AT - timedelta(days=1))
    m.observe(pt(0, 0))
    m.observe(pt(20, 3000))
    st = m.observe(pt(40, -1000))
    assert st.hourly_pnl == pytest.approx(-4000) and st.hourly_breached


def test_hourly_window_rolls_off() -> None:
    m = LossMonitor(DAY1_STOPS, open_at=OPEN_AT - timedelta(days=1))
    m.observe(pt(0, 3000))
    st = m.observe(pt(60.01, -900))
    assert st.hourly_pnl == pytest.approx(0)
    st = m.observe(pt(61, -999))
    assert st.hourly_pnl == pytest.approx(-99)


def test_d3_excludes_sniper_mtm_until_exactly_two_hours() -> None:
    m = LossMonitor(DAY1_STOPS, open_at=OPEN_AT)
    m.observe(pt(100, 0, 0))
    just_before = m.observe(pt(119.999, -5000, -5000))
    assert just_before.sniper_exclusion_active and not just_before.hourly_breached
    assert just_before.daily_pnl == pytest.approx(-5000)  # daily counts everything
    at_two_hours = m.observe(pt(120, -5000, -5000))
    assert not at_two_hours.sniper_exclusion_active
    assert at_two_hours.hourly_breached and at_two_hours.hourly_pnl == pytest.approx(-5000)


def test_d3_non_sniper_losses_still_count() -> None:
    m = LossMonitor(DAY1_STOPS, open_at=OPEN_AT)
    m.observe(pt(0, 0, 0))
    st = m.observe(pt(10, -6000, -1000))
    assert st.hourly_pnl == pytest.approx(-5000) and st.hourly_breached


def test_d3_disabled_by_zero_timedelta() -> None:
    m = LossMonitor(DAY1_NO_D3, open_at=OPEN_AT)
    m.observe(pt(0, 0, 0))
    assert m.observe(pt(10, -4000, -4000)).hourly_breached


@pytest.mark.parametrize(("pnl", "breach"), [(-10000.0, True), (-9999.99, False)])
def test_daily_boundary(pnl: float, breach: bool) -> None:
    lim = DAILY_ONLY
    m = LossMonitor(lim, open_at=OPEN_AT)
    day = OPEN_AT.replace(hour=0, minute=30)
    m.observe(PnlPoint(day, 0, 0, 0))
    st = m.observe(PnlPoint(day + timedelta(hours=20), 0, pnl, 0))
    assert st.daily_breached is breach


def test_daily_resets_at_et_midnight_and_persists(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.json")
    m = LossMonitor(DAILY_ONLY, open_at=OPEN_AT, ledger=led)
    m.observe(PnlPoint(OPEN_AT.replace(hour=23, minute=0), 0, -8000, 0))
    st = m.observe(PnlPoint(OPEN_AT.replace(hour=23, minute=59, second=59), 0, -9000, 0))
    assert st.daily_pnl == pytest.approx(-1000)
    nxt = OPEN_AT.replace(day=2, hour=0, minute=0, second=1)
    st = m.observe(PnlPoint(nxt, 0, -9500, 0))
    assert st.daily_pnl == pytest.approx(-500)
    assert led.data.daily_baseline_day == "2026-10-02" and led.data.daily_baseline_pnl == -9000
    m2 = LossMonitor(DAILY_ONLY, open_at=OPEN_AT, ledger=led)
    st = m2.observe(PnlPoint(nxt + timedelta(hours=1), 0, -19_000, 0))
    assert st.daily_pnl == pytest.approx(-10_000) and st.daily_breached


class _Marks:
    def __init__(self) -> None:
        self.m: dict[str, float | None] = {}

    def mark(self, exchange_id: str) -> float | None:
        return self.m.get(exchange_id)


class _Kill:
    def __init__(self, state: RiskState) -> None:
        self.calls: list[tuple[str, str]] = []
        self.state = state

    def trigger(self, reason: str, actor: str) -> None:
        self.calls.append((reason, actor))
        self.state.set_killed(reason, actor)


async def test_loss_guard_pauses_and_kills(tmp_path: Path) -> None:
    from tests.risk.fakes import intent, make_env

    env = make_env(tmp_path)
    clock = FakeClock(OPEN_AT + timedelta(hours=3))
    env.book._clock = clock
    marks = _Marks()
    bus = EventBus()
    sub = bus.subscribe(PauseEvent, AlertEvent)
    kill = _Kill(env.state)
    alerts: list[AlertEvent] = []

    async def on_alert(e: AlertEvent) -> None:
        alerts.append(e)

    guard = LossGuard(monitor=LossMonitor(DAY1_STOPS, open_at=OPEN_AT, ledger=env.ledger),
                      book=env.book, marks=marks, state=env.state, kill=kill, clock=clock,
                      bus=bus, on_alert=on_alert)
    from sigcup.core.models import Fill, Side

    env.book.apply_fill(Fill(fill_id="f1", order_id=None, exchange_id="100", market_id="m100",
                             side=Side.YES, price=0.5, quantity=20_000, executed_at=clock.now()))
    marks.m["100"] = 0.5
    st = await guard.tick()
    assert not st.hourly_breached
    marks.m["100"] = 0.3  # -4000
    clock.advance(60)
    st = await guard.tick()
    assert st.hourly_breached and env.state.paused
    assert isinstance(sub.get_nowait(), PauseEvent) and alerts
    assert env.manager.decide(intent()).reasons[0].value == "loss_stop_paused"
    marks.m["100"] = None  # missing mark -> last known 0.3 is used
    clock.advance(60)
    st = await guard.tick()
    assert st.hourly_pnl == pytest.approx(-4000) and not kill.calls
    marks.m["100"] = 0.0  # -10,000 on the day
    clock.advance(60)
    st = await guard.tick()
    assert st.daily_breached and kill.calls and kill.calls[0][1] == "auto:daily_loss"
    await guard.tick()
    assert len(kill.calls) == 1  # already killed


async def test_loss_guard_missing_marks_logged(tmp_path: Path) -> None:
    from tests.risk.fakes import make_env, position

    env = make_env(tmp_path)
    clock = FakeClock(OPEN_AT.astimezone(ET) + timedelta(hours=3))
    env.book.load_positions([position("100", 10, 4)], clock.now())
    guard = LossGuard(monitor=LossMonitor(DAY1_STOPS), book=env.book, marks=_Marks(),
                      state=env.state, kill=_Kill(env.state), clock=clock)
    st = await guard.tick()
    assert st.hourly_pnl == 0 and guard.last is st


async def test_loss_guard_uses_worse_of_ours_and_sig(tmp_path: Path) -> None:
    from tests.risk.fakes import make_env

    env = make_env(tmp_path)
    clock = FakeClock(OPEN_AT)

    class _Marks:
        def mark(self, exchange_id: str) -> float | None:
            return None

    class _Kill:
        def __init__(self) -> None:
            self.reasons: list[str] = []

        def trigger(self, reason: str, actor: str) -> object:
            self.reasons.append(reason)
            return None

    kill = _Kill()
    # Pre-reform rule (rollback switch): SIG's total P&L feeds the stops.
    guard = LossGuard(monitor=LossMonitor(DAY1_SIG), book=env.book,
                      marks=_Marks(),
                      state=env.state, kill=kill, clock=clock)
    assert (await guard.tick()).daily_pnl == 0
    guard.set_external_total(-10_500)  # SIG sees a loss our book missed
    clock.advance(30)
    st = await guard.tick()
    assert st.daily_pnl == -10_500 and st.daily_breached and kill.reasons
    guard.set_external_total(+5_000)  # SIG better than ours: ours (0) is used
    clock.advance(30)
    assert (await guard.tick()).daily_pnl == 0


async def test_paper_mode_gateway_never_cancels(tmp_path: Path) -> None:
    from sigcup.core.models import ExecMode
    from tests.risk.fakes import make_env

    env = make_env(tmp_path, mode=ExecMode.PAPER)
    assert await env.gateway.cancel_all(reason="dry run") == 0
    assert await env.gateway.cancel_order("55", reason="dry run") is False
    assert not env.client.calls["cancel_all"] and not env.client.calls["cancel_order"]
