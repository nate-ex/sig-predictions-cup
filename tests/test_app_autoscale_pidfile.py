"""App wiring for the watchdog (pidfile + launch command) and the auto-scaler, against
the in-process mock SIG server (no network, no real keys)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest

from sigcup.app import App, AppOptions, mock_settings, options_from_args, parse_args
from sigcup.core.models import ExecMode
from sigcup.mock.scenario import build_scenario, mock_state_for
from sigcup.mock.server import create_app
from sigcup.risk.autoscale import AutoscaleConfig
from tests.bots.test_catcher import _base_cfg


def _app(tmp_path: Path, autoscale: AutoscaleConfig | None) -> App:
    sc = build_scenario(open_in_s=-60.0, plan=((0.50, 0.50), (0.30, 0.30)))
    state = mock_state_for(sc)
    settings = mock_settings("http://mock/api/v1",
                             state_file=str(tmp_path / "kill_switch.json"))
    opts = AppOptions(
        target="mock", mode=ExecMode.LIVE, live_strategies=frozenset({"catcher"}),
        bots=frozenset({"catcher"}), storage="memory",
        transport=httpx.ASGITransport(app=create_app(state)), control_api=False,
        telegram=False, heartbeat=False, reads_per_min=6_000, seed_reads_per_min=6_000,
        install_signal_handlers=False, mapping=sc.mapping, open_at=sc.open_at,
        sniper_report_path=None, rest_fill_poll_s=0.3, loss_tick_s=1.0,
        catcher_config=_base_cfg(), autoscale=autoscale,
        launch_cmd=["python", "-m", "sigcup.app", "--mock"],
    )
    return App(settings=settings, options=opts)


async def test_pidfile_cmdfile_and_live_autoscale(tmp_path: Path) -> None:
    app = _app(tmp_path, AutoscaleConfig(ceiling_multiplier=2.0, audit_dir=None))
    try:
        await app.start()
        pid = tmp_path / "sigcup-app.pid"
        assert pid.read_text().strip() == str(os.getpid())
        cmd = json.loads((tmp_path / "sigcup-app.cmd").read_text())
        assert cmd["argv"] == ["python", "-m", "sigcup.app", "--mock"]
        sc, mgr, cat = app.autoscaler, app.manager, app.catcher
        assert sc is not None and mgr is not None and cat is not None
        base_cost = mgr.config.limits.max_capital_at_risk  # order cap is fixed (80% pkg)
        base_order = cat.cfg.per_order_notional
        assert app.status()["autoscale"]["multiplier"] == 1.0
        assert sc.set_multiplier(1.5, factor=1.5, reason="test")
        assert mgr.config.limits.max_capital_at_risk == pytest.approx(base_cost * 1.5)
        assert cat.cfg.per_order_notional == pytest.approx(base_order * 1.5)
        assert cat.planner.cfg is cat.cfg
        # never scaled (AGGRESSIVE defaults, Nate ~17:45 ET 10-01)
        assert mgr.config.limits.hourly_loss_stop == -30_000
        assert mgr.config.limits.daily_loss_stop == -60_000
        # per-order cap: never scaled (Nate 10-02 ~10:45 ET: cap removed, 10M)
        assert mgr.config.limits.max_order_cost == 10_000_000
        assert app.status()["autoscale"]["multiplier"] == 1.5
    finally:
        app.request_stop()  # a REQUESTED stop removes the pidfile
        await app.shutdown()
    assert not (tmp_path / "sigcup-app.pid").exists()


async def test_crash_exit_keeps_pidfile_and_autoscale_off_by_default(tmp_path: Path) -> None:
    app = _app(tmp_path, None)
    try:
        await app.start()
        assert app.autoscaler is None
    finally:
        await app.shutdown()  # no stop requested = abnormal exit
    assert (tmp_path / "sigcup-app.pid").read_text().strip() == str(os.getpid())


def test_cli_autoscale_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SIGCUP_AUTOSCALE_CEILING", raising=False)
    _, opts = options_from_args(parse_args(["--mock", "--autoscale-ceiling", "2.0"]))
    assert opts.autoscale is not None and opts.autoscale.ceiling_multiplier == 2.0
    assert opts.autoscale.audit_dir is None  # mock runs never write the audit file
    _, opts = options_from_args(parse_args(["--mock", "--no-autoscale"]))
    assert opts.autoscale is not None and not opts.autoscale.enabled
    with pytest.raises(SystemExit):
        options_from_args(parse_args(["--mock", "--autoscale-ceiling", "3"]))


async def test_live_limits_tune_reaches_every_holder_and_survives_restart(
        tmp_path: Path) -> None:
    """POST /tune target ``limits`` (Nate 10-02 ~10:45 ET): the running risk manager,
    exposure book, loss guard and settings all get the new limits, the auto-scaler keeps
    them at its next swap, and a restart re-applies them from the saved overrides."""
    from sigcup.ops.runtime_tuning import TuneError

    app = _app(tmp_path, AutoscaleConfig(ceiling_multiplier=2.0, audit_dir=None))
    try:
        await app.start()
        tuner, mgr, sc = app.tuner, app.manager, app.autoscaler
        assert tuner is not None and mgr is not None and sc is not None
        assert app.exposure is not None and app.loss_guard is not None
        res = tuner.tune("limits", {"hourly_loss_stop": -40_000, "daily_loss_stop": -80_000,
                                    "max_order_cost": 7_000, "bankroll_race_frac": 0.3},
                         reason="test")
        assert res["persisted"]
        lim = mgr.config.limits
        assert (lim.hourly_loss_stop, lim.daily_loss_stop) == (-40_000, -80_000)
        assert lim.max_order_cost == 7_000 and lim.bankroll_race_frac == 0.3
        assert app.settings.limits.max_order_cost == 7_000
        assert app.exposure.limits is lim
        assert app.loss_guard._monitor.limits.hourly_loss_stop == -40_000
        # The auto-scaler's next swap is built from the tuned baseline.
        assert sc.set_multiplier(1.5, factor=1.5, reason="test")
        assert mgr.config.limits.hourly_loss_stop == -40_000
        assert mgr.config.limits.max_order_cost == 7_000
        with pytest.raises(TuneError, match="restart-only"):
            tuner.tune("limits", {"recon_drift_frac": 0.9}, reason="test")
        with pytest.raises(TuneError, match="not running"):
            tuner.tune("bucket", {"max_buckets": 1}, reason="test")
        assert set(json.loads((tmp_path / "runtime_overrides.json").read_text())) == {"limits"}
    finally:
        app.request_stop()
        await app.shutdown()
    # Restart: defaults first, then the saved overrides.
    app2 = _app(tmp_path, None)
    assert app2.settings.limits.max_order_cost == 10_000_000
    try:
        await app2.start()
        assert app2.manager is not None and app2.loss_guard is not None
        assert app2.manager.config.limits.max_order_cost == 7_000
        assert app2.manager.config.limits.daily_loss_stop == -80_000
        assert app2.loss_guard._monitor.limits.hourly_loss_stop == -40_000
        assert app2.status() is not None
    finally:
        app2.request_stop()
        await app2.shutdown()
