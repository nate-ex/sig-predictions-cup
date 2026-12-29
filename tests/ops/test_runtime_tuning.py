"""Runtime tuning (Nate 10-02 ~10:45 ET; ops/runtime_tuning.py, POST /tune): a valid
change applies to the RUNNING bot and persists; unknown / invalid / restart-only fields
are rejected; saved overrides are re-applied at startup."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from sigcup.bots.recycler import RECYCLER_RESTART_ONLY, RecyclerConfig
from sigcup.bots.sweep_buckets import BUCKET_RESTART_ONLY
from sigcup.bots.sweep_buckets import BucketConfig as LiveBucketConfig
from sigcup.core.config import LIMITS_RESTART_ONLY, RiskLimits
from sigcup.ops.control_api import create_app
from sigcup.ops.kill_switch import KillSwitch
from sigcup.ops.runtime_tuning import RuntimeTuner, TuneError, TuneTarget
from sigcup.risk.loss import LossMonitor
from sigcup.risk.state import RiskState
from tests.bots.test_sweep_buckets import Env
from tests.risk.fakes import FakeWriteClient, no_sleep


class Holder:
    """Stands in for the app's limits holder (the real swap is tested in test_app_*)."""

    def __init__(self) -> None:
        self.limits = RiskLimits()
        self.monitor = LossMonitor(self.limits)

    def apply(self, new: BaseModel) -> None:
        assert isinstance(new, RiskLimits)
        self.limits = new
        self.monitor.set_limits(new)


def _tuner(path: Path, env: Env, holder: Holder | None = None,
           alerts: list[tuple[str, str]] | None = None) -> RuntimeTuner:
    t = RuntimeTuner(path, now=env.clock.now,
                     alert=(lambda title, body: alerts.append((title, body)))
                     if alerts is not None else None)

    def set_bucket(cfg: BaseModel) -> None:
        assert isinstance(cfg, LiveBucketConfig)
        env.bot.set_config(cfg)

    t.register(TuneTarget("bucket", LiveBucketConfig, lambda: env.bot.config, set_bucket,
                          BUCKET_RESTART_ONLY))
    h = holder or Holder()
    t.register(TuneTarget("limits", RiskLimits, lambda: h.limits, h.apply,
                          LIMITS_RESTART_ONLY))
    t.register(TuneTarget("recycler", RecyclerConfig, lambda: None, lambda _c: None,
                          RECYCLER_RESTART_ONLY))
    return t


async def test_valid_change_applies_live_and_persists(tmp_path: Path) -> None:
    env = Env()
    env.add()
    path = tmp_path / "runtime_overrides.json"
    alerts: list[tuple[str, str]] = []
    holder = Holder()
    t = _tuner(path, env, holder, alerts)
    old_writes = env.bot.cfg.writes_per_min
    res = t.tune("bucket", {"min_ev_per_hour": 7.5, "writes_per_min": 11,
                            "near_levels": [0.07, 0.09], "near_level_costs": [400, 600],
                            "expiry_grace_s": 9.0, "forecast_lead_s": 45},
                 reason="test", actor="nate")
    assert res["ok"] and res["persisted"]
    assert res["changes"]["writes_per_min"] == {"old": old_writes, "new": 11}
    cfg = env.bot.cfg
    assert cfg.min_ev_per_hour == 7.5 and cfg.near_levels == (0.07, 0.09)
    # Every holder of the config sees the SAME new object, and derived state follows.
    assert env.bot.planner.cfg is cfg
    assert all(ln.pacer.per_min == 11 for ln in env.bot.lanes)
    assert env.bot._grace == timedelta(seconds=9.0) and env.bot.forecasts.lead_s == 45
    # Untouched fields keep their values (the test Env's own settings included).
    assert cfg.size_model == "shares" and cfg.near_ladder_enabled is False
    saved = json.loads(path.read_text())
    assert saved["bucket"]["min_ev_per_hour"] == 7.5 and saved["bucket"]["writes_per_min"] == 11
    assert len(alerts) == 1 and "min_ev_per_hour" in alerts[0][1] and "nate" in alerts[0][1]
    # A second change merges into the saved file.
    t.tune("limits", {"hourly_loss_stop": -45_000, "daily_loss_stop": -90_000},
           reason="loss stops are tunable")
    assert holder.limits.hourly_loss_stop == -45_000
    assert holder.monitor.limits.daily_loss_stop == -90_000
    saved = json.loads(path.read_text())
    assert saved["limits"] == {"hourly_loss_stop": -45_000, "daily_loss_stop": -90_000}
    assert saved["bucket"]["min_ev_per_hour"] == 7.5
    vals = t.values()
    assert vals["bucket"]["tunable"]["min_ev_per_hour"] == 7.5
    assert "key" in vals["bucket"]["restart_only"] and vals["recycler"] == {"running": False}
    json.dumps(vals, allow_nan=False)  # strict JSON (inf is sent as "inf")
    assert vals["bucket"]["tunable"]["high_conf_max_order_cost"] == "inf"
    assert len(t.history) == 2 and t.history[0]["reason"] == "test"


async def test_swap_waits_for_the_tick_to_end(tmp_path: Path) -> None:
    env = Env()
    env.add()
    t = _tuner(tmp_path / "o.json", env)
    env.bot._in_step = True  # a tick is in progress (awaiting a write)
    t.tune("bucket", {"max_buckets": 3}, reason="mid-tick")
    assert env.bot.cfg.max_buckets != 3 and env.bot.config.max_buckets == 3
    # A second change in the same tick builds on the pending one.
    t.tune("bucket", {"min_bucket_cost": 55.0}, reason="mid-tick 2")
    env.bot._in_step = False
    await env.bot.step()
    assert env.bot.cfg.max_buckets == 3 and env.bot.cfg.min_bucket_cost == 55.0
    assert env.bot.planner.cfg is env.bot.cfg


@pytest.mark.parametrize(("target", "changes", "msg"), [
    ("bucket", {"no_such_field": 1}, "unknown bucket field"),
    ("bucket", {"cash_fraction_per_bucket": 2.0}, "must be in [0, 1]"),
    ("bucket", {"max_buckets": "many"}, "invalid bucket value"),
    ("bucket", {"near_levels": [0.05]}, "same length"),
    ("bucket", {}, "nothing to change"),
    ("limits", {"hourly_loss_stop": "soon"}, "invalid limits value"),
    ("limits", {"car_mode": "weird"}, "invalid limits value"),
    ("nope", {"x": 1}, "unknown target"),
    ("recycler", {"min_profit": 0.01}, "not running"),
    # restart-only
    ("bucket", {"key": "extra5"}, "restart-only"),
    ("bucket", {"tick_s": 1.0}, "restart-only"),
    ("bucket", {"model": {"history_h": 5}}, "restart-only"),
    ("bucket", {"min_ev_per_hour": 2.0, "forecast_path": "/tmp/x"}, "restart-only"),
    ("limits", {"recon_drift_frac": 0.5}, "restart-only"),
    ("limits", {"max_consecutive_unknown": 99}, "restart-only"),
])
def test_rejected_changes_leave_everything_untouched(
        tmp_path: Path, target: str, changes: dict[str, Any], msg: str) -> None:
    env = Env()
    path = tmp_path / "o.json"
    holder = Holder()
    t = _tuner(path, env, holder)
    before, lim_before = env.bot.cfg, holder.limits
    with pytest.raises(TuneError, match=msg.replace("[", r"\[").replace("]", r"\]")):
        t.tune(target, changes, reason="test")
    assert env.bot.cfg is before and holder.limits is lim_before
    assert not path.exists() and t.history == []


async def test_overrides_reapplied_at_startup(tmp_path: Path) -> None:
    path = tmp_path / "runtime_overrides.json"
    env = Env()
    t = _tuner(path, env)
    t.tune("bucket", {"min_ev_per_hour": 3.0, "manual_min_through": 0.15}, reason="a")
    t.tune("limits", {"hourly_loss_stop": -50_000}, reason="b")
    # A field that became invalid / restart-only / unknown since it was saved is skipped.
    saved = json.loads(path.read_text())
    saved["bucket"].update({"cash_fraction_per_bucket": 9, "tick_s": 2.0, "gone": 1})
    path.write_text(json.dumps(saved))
    # "Restart": new objects with the code defaults, then the saved overrides on top.
    env2, holder2 = Env(), Holder()
    alerts: list[tuple[str, str]] = []
    t2 = _tuner(path, env2, holder2, alerts)
    assert env2.bot.cfg.min_ev_per_hour != 3.0
    done = t2.apply_overrides(only={"limits"})
    assert [(d["target"], d["field"]) for d in done] == [("limits", "hourly_loss_stop")]
    assert holder2.limits.hourly_loss_stop == -50_000 and env2.bot.cfg.min_ev_per_hour != 3.0
    done = t2.apply_overrides(only={"bucket", "recycler"})
    assert sorted(d["field"] for d in done) == ["manual_min_through", "min_ev_per_hour"]
    cfg = env2.bot.cfg
    assert cfg.min_ev_per_hour == 3.0 and cfg.manual_min_through == 0.15
    assert cfg.cash_fraction_per_bucket == env.bot.cfg.cash_fraction_per_bucket
    assert len(alerts) == 2 and "re-applied at startup" in alerts[0][0]
    # Re-applying never rewrites the file.
    assert json.loads(path.read_text()) == saved


def test_no_overrides_file_is_fine(tmp_path: Path) -> None:
    env = Env()
    assert _tuner(tmp_path / "missing.json", env).apply_overrides() == []
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert _tuner(bad, env).apply_overrides() == []


def test_control_api_tune(tmp_path: Path) -> None:
    env = Env()
    ks = KillSwitch(state=RiskState(tmp_path / "k.json"), clients={"ops": FakeWriteClient()},
                    tournament_id="t-1", sleep=no_sleep)
    t = _tuner(tmp_path / "o.json", env)
    c = TestClient(create_app(kill_switch=ks, token=None, tuner=t))
    r = c.get("/tune")
    assert r.status_code == 200 and "min_ev_per_hour" in r.json()["bucket"]["tunable"]
    assert "hourly_loss_stop" in r.json()["limits"]["tunable"]
    ok = {"target": "bucket", "set": {"max_buckets": 200}, "reason": "more buckets"}
    r = c.post("/tune", json=ok)
    assert r.status_code == 200 and r.json()["changes"]["max_buckets"]["new"] == 200
    assert env.bot.cfg.max_buckets == 200
    for body, msg in [
        ({**ok, "set": {"bogus": 1}}, "unknown bucket field"),
        ({**ok, "set": {"key": "sniper"}}, "restart-only"),
        ({**ok, "set": {"topup_frac": 5}}, "must be in [0, 1]"),
        ({"target": "bucket", "set": {"max_buckets": 1}}, "'reason' is required"),
        ({**ok, "set": [1]}, "'set' must be an object"),
        ({**ok, "extra": 1}, "unknown key"),
    ]:
        r = c.post("/tune", json=body)
        assert r.status_code == 422 and msg in r.json()["detail"], (body, r.text)
    assert env.bot.cfg.max_buckets == 200
    # Token configured -> POST needs it; no tuner wired -> 404.
    c2 = TestClient(create_app(kill_switch=ks, token="s3cret", tuner=t))
    assert c2.post("/tune", json=ok).status_code == 401
    assert c2.post("/tune", json=ok, headers={"X-Control-Token": "s3cret"}).status_code == 200
    assert TestClient(create_app(kill_switch=ks, token=None)).get("/tune").status_code == 404
