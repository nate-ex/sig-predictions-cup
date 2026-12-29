"""App wiring of the account-wide SIG budget: one object shared by every key's client
and the kill switch, paced book seeding, slower leaderboard, ``/status`` exposure."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import yaml

from sigcup.app import SEED_BUDGET_SHARE, App, AppOptions, mock_settings
from sigcup.core.config import Settings
from sigcup.core.models import ExecMode
from sigcup.core.ratelimit import Kind
from sigcup.mock.scenario import build_scenario, mock_state_for
from sigcup.mock.server import create_app

BASE = "http://mock/api/v1"
ROOT = Path(__file__).resolve().parents[1]


def _app(tmp_path: Path, *, account_budget: bool | None, mode: ExecMode = ExecMode.PAPER,
         settings: Settings | None = None, leaderboard: bool = False) -> App:
    sc = build_scenario(open_in_s=-60.0, plan=((0.50, 0.50),))
    state = mock_state_for(sc)
    settings = settings or mock_settings(BASE, state_file=str(tmp_path / "kill_switch.json"))
    opts = AppOptions(
        target="mock", mode=mode, bots=frozenset(), storage="memory",
        transport=httpx.ASGITransport(app=create_app(state)), control_api=False,
        telegram=False, heartbeat=False, leaderboard=leaderboard, reads_per_min=6_000,
        seed_reads_per_min=6_000, install_signal_handlers=False, mapping=sc.mapping,
        open_at=sc.open_at, sniper_report_path=None, rest_fill_poll_s=0,
        quote_refresh_s=0, seed_books=False, account_budget=account_budget)
    return App(settings=settings, options=opts)


def test_settings_defaults_are_80_percent_minus_external() -> None:
    s = Settings(_env_file=None)
    assert (s.sig_account_reads_per_min, s.sig_account_writes_per_min) == (80.0, 24.0)
    assert (s.sig_external_reads_per_min, s.sig_external_writes_per_min) == (18.0, 0.0)


def test_account_budget_is_on_for_live_off_for_mock_by_default() -> None:
    assert AppOptions(target="live").flag(AppOptions().account_budget) is True
    assert AppOptions(target="mock").flag(AppOptions().account_budget) is False


def test_compose_snapshot_interval_matches_the_external_read_budget() -> None:
    """account_snapshot is another PROCESS on the same account: 3 GETs per cycle. Its
    compose interval and Settings.sig_external_reads_per_min must stay in step."""
    compose = yaml.safe_load((ROOT / "infra" / "docker-compose.yml").read_text())
    cmd = compose["services"]["account_snapshot"]["command"]
    interval = float(cmd[cmd.index("--interval") + 1])
    assert interval == 10.0
    gets_per_cycle = 3  # ops/account_snapshot.snapshot_once: pnl, tournament, positions
    used = gets_per_cycle * 60.0 / interval
    assert used <= Settings(_env_file=None).sig_external_reads_per_min


async def test_app_shares_one_budget_across_keys_and_kill_clients(tmp_path: Path) -> None:
    app = _app(tmp_path, account_budget=True, leaderboard=True)
    try:
        await app.start()
        b = app.account_budget
        assert b is not None
        assert b.per_min[Kind.READ] == 62.0 and b.per_min[Kind.WRITE] == 24.0
        assert len(app.https) >= 2
        assert all(h.account is b and not h.account_bypass for h in app.https.values())
        # the kill switch's dedicated clients share it and bypass the soft target
        assert app._kill_https and all(h.account is b and h.account_bypass
                                       for h in app._kill_https)
        # per-key limiters are still there, one per key
        assert len({id(h.limiter) for h in app.https.values()}) == len(app.https)
        # the seeding pool as a whole offers 90% of the in-app read budget
        assert app.seeder is not None
        offered = sum(s._bucket.rate * 60.0 for s in app.seeder.seeders)
        assert abs(offered - SEED_BUDGET_SHARE * 62.0) < 1e-6
        # leaderboard: 60 s on an idle key is no longer free
        assert app.leaderboard is not None
        assert app.leaderboard.interval_s >= 60.0 and app.leaderboard.min_gap_s >= 60.0
        st = app.status()["account_budget"]
        json.dumps(st)  # the control API serves /status as JSON
        assert st["reads"]["used_last_min"] >= 2  # bootstrap + universe went through it
        assert st["reads"]["in_app_target_per_min"] == 62.0
        assert st["writes"]["in_app_target_per_min"] == 24.0
        assert set(st["reads"]["waiting"]) == {"urgent", "high", "normal", "low"}
        assert st["http_429_total"] == 0
    finally:
        await app.shutdown()


async def test_app_without_account_budget_is_unchanged(tmp_path: Path) -> None:
    app = _app(tmp_path, account_budget=None)
    try:
        await app.start()
        assert app.account_budget is None
        assert all(h.account is None for h in app.https.values())
        assert app.status()["account_budget"] is None
    finally:
        await app.shutdown()


async def test_settings_override_the_targets(tmp_path: Path) -> None:
    base = mock_settings(BASE, state_file=str(tmp_path / "kill_switch.json"))
    s = base.model_copy(update={"sig_account_reads_per_min": 6_006.0,
                                "sig_external_reads_per_min": 6.0,
                                "sig_account_writes_per_min": 20.0})
    app = _app(tmp_path, account_budget=True, settings=s)
    try:
        await app.start()
        assert app.account_budget is not None
        assert app.account_budget.per_min == {Kind.READ: 6_000.0, Kind.WRITE: 20.0}
    finally:
        await app.shutdown()
