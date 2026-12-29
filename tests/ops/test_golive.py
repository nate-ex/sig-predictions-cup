"""Tests for the go-live checklist (``sigcup check``) and the preview mapping wrapper.

SIG is the in-process mock server (ASGI transport); NTP, Postgres and disk are fakes."""

from __future__ import annotations

import csv
from collections import namedtuple
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from sigcup import cli
from sigcup.app import mock_settings
from sigcup.core.config import PROJECT_ROOT, Settings
from sigcup.core.models import MappingStatus
from sigcup.data.mapping import MappingTable
from sigcup.mock.server import ME, MockConfig, MockState, create_app
from sigcup.ops import golive
from sigcup.ops.golive import (
    UNVERIFIED_LABEL,
    CheckDeps,
    CheckResult,
    PreviewMapping,
    Status,
    format_results,
    overall_ok,
    run_checks,
)
from sigcup.risk.state import RiskState

REAL_MAP = PROJECT_ROOT / "data" / "mappings" / "race_map.csv"
DU = namedtuple("DU", "total used free")
GOOD_TOKEN = "123456789:" + "A" * 35


def verified_map(tmp_path: Path, n: int = 1) -> Path:
    """Copy of the real race map with the first ``n`` rows marked verified."""
    lines = REAL_MAP.read_text().splitlines()
    out = [lines[0]]
    for i, ln in enumerate(lines[1:]):
        out.append(ln.replace(",auto,", ",verified,", 1) if i < n else ln)
    p = tmp_path / "race_map.csv"
    p.write_text("\n".join(out) + "\n")
    return p


def settings(tmp_path: Path, **kw: Any) -> Settings:
    s = mock_settings("http://mock/api/v1", state_file=str(tmp_path / "kill.json"))
    update: dict[str, Any] = {
        "telegram_bot_token": SecretStr(GOOD_TOKEN), "telegram_chat_id": "42",
        "kalshi_private_key_path": str(tmp_path / "missing.pem"),
        **kw,
    }
    return s.model_copy(update=update)


def deps(tmp_path: Path, state: MockState, **kw: Any) -> CheckDeps:
    async def drift() -> float | None:
        return 0.012

    async def pg(_dsn: str) -> None:
        return None

    ids = [e.exchange_id for m in state.universe.markets for e in m.exchanges][:30]
    base: dict[str, Any] = dict(
        transport=httpx.ASGITransport(app=create_app(state)),
        measure_drift=drift, pg_ping=pg,
        disk_usage=lambda _p: DU(100e9, 40e9, 60e9),
        now=lambda: datetime(2026, 10, 1, 8, 0, tzinfo=UTC),
        mapping_path=verified_map(tmp_path), price_ids=ids, disk_path=tmp_path,
    )
    base.update(kw)
    return CheckDeps(**base)


def by_name(results: list[CheckResult]) -> dict[str, CheckResult]:
    return {r.name: r for r in results}


async def test_all_good_is_ready(tmp_path: Path) -> None:
    state = MockState(MockConfig())
    res = by_name(await run_checks(settings(tmp_path), deps(tmp_path, state)))
    assert res["SIG API keys"].status is Status.PASS
    assert res["Balance"].status is Status.PASS
    assert res["Tournament"].status is Status.PASS
    assert state.tournament_id in res["Tournament"].detail
    assert res["Books / prices"].status is Status.PASS
    assert res["Open orders on SIG"].status is Status.PASS
    assert res["Mapping (race_map.csv)"].status is Status.PASS
    assert res["Kill switch"].status is Status.PASS
    assert res["Clock drift"].status is Status.PASS
    assert res["Postgres"].status is Status.PASS
    assert res["Telegram alerts"].status is Status.PASS
    assert res["Kalshi key"].status is Status.WARN  # file missing
    assert res["Disk space"].status is Status.PASS
    assert res["Time to open"].status is Status.INFO
    assert "8h 00m" in res["Time to open"].detail
    assert overall_ok(list(res.values()))


async def test_bad_key_and_foreign_key_fail_without_printing_key(tmp_path: Path) -> None:
    cfg = MockConfig()
    cfg.api_keys["mock-probes"] = "someone-else"
    state = MockState(cfg)
    s = settings(tmp_path, sig_api_key_logger=SecretStr("totally-wrong-secret-key"))
    results = await run_checks(s, deps(tmp_path, state))
    keys = by_name(results)["SIG API keys"]
    assert keys.status is Status.FAIL
    assert "probes: belongs to a DIFFERENT account" in keys.detail
    assert "logger:" in keys.detail
    assert all("totally-wrong-secret-key" not in r.detail for r in results)
    assert not overall_ok(results)


async def test_missing_ops_key_fails_fast(tmp_path: Path) -> None:
    state = MockState(MockConfig())
    res = by_name(await run_checks(settings(tmp_path, sig_api_key_ops=None),
                                   deps(tmp_path, state)))
    assert res["SIG API keys"].status is Status.FAIL
    assert "Balance" not in res


async def test_open_orders_warn(tmp_path: Path) -> None:
    state = MockState(MockConfig())
    ex = state.universe.markets[0].exchanges[0].exchange_id
    state.engine.place(ME, state.engine.parse_order(
        {"exchangeId": ex, "side": "yes", "action": "buy", "quantity": 5, "price": 0.01}),
        enforce_open=False)
    res = by_name(await run_checks(settings(tmp_path), deps(tmp_path, state)))
    assert res["Open orders on SIG"].status is Status.WARN
    assert "1 open order" in res["Open orders on SIG"].detail


async def test_zero_verified_mapping_fails(tmp_path: Path) -> None:
    state = MockState(MockConfig())
    res = by_name(await run_checks(settings(tmp_path),
                                   deps(tmp_path, state, mapping_path=REAL_MAP)))
    m = res["Mapping (race_map.csv)"]
    if MappingTable.load(REAL_MAP).counts().get("verified", 0) == 0:
        assert m.status is Status.FAIL and "0 verified" in m.detail


async def test_missing_mapping_fails(tmp_path: Path) -> None:
    state = MockState(MockConfig())
    res = by_name(await run_checks(settings(tmp_path),
                                   deps(tmp_path, state, mapping_path=tmp_path / "nope.csv",
                                        price_ids=None)))
    assert res["Mapping (race_map.csv)"].status is Status.FAIL
    assert res["Books / prices"].status is Status.FAIL


@pytest.mark.parametrize("action", ["kill", "pause"])
async def test_killed_or_paused_fails(tmp_path: Path, action: str) -> None:
    state = MockState(MockConfig())
    s = settings(tmp_path)
    rs = RiskState(s.kill_switch_state_file)
    if action == "kill":
        rs.set_killed("test", "test")
    else:
        rs.set_paused("test", "test")
    res = by_name(await run_checks(s, deps(tmp_path, state)))
    assert res["Kill switch"].status is Status.FAIL


@pytest.mark.parametrize(("drift", "status"), [
    (0.05, Status.PASS), (0.3, Status.WARN), (2.5, Status.FAIL), (None, Status.WARN)])
async def test_clock_thresholds(tmp_path: Path, drift: float | None, status: Status) -> None:
    async def measure() -> float | None:
        return drift

    state = MockState(MockConfig())
    res = by_name(await run_checks(settings(tmp_path),
                                   deps(tmp_path, state, measure_drift=measure)))
    assert res["Clock drift"].status is status


async def test_postgres_down_is_warn_only(tmp_path: Path) -> None:
    async def down(_dsn: str) -> None:
        raise ConnectionRefusedError("nope")

    state = MockState(MockConfig())
    results = await run_checks(settings(tmp_path), deps(tmp_path, state, pg_ping=down))
    assert by_name(results)["Postgres"].status is Status.WARN
    assert overall_ok(results)


@pytest.mark.parametrize(("token", "chat", "status"), [
    (GOOD_TOKEN, "42", Status.PASS),
    ("short-token-18char", "42", Status.WARN),
    (GOOD_TOKEN, None, Status.WARN),
    (None, None, Status.WARN),
])
def test_telegram_format(tmp_path: Path, token: str | None, chat: str | None,
                         status: Status) -> None:
    s = settings(tmp_path, telegram_bot_token=SecretStr(token) if token else None,
                 telegram_chat_id=chat)
    r = golive._telegram_check(s)
    assert r.status is status
    if token:
        assert token not in r.detail


def test_kalshi_key_present(tmp_path: Path) -> None:
    pem = tmp_path / "k.pem"
    pem.write_text("-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----\n")
    s = settings(tmp_path, kalshi_private_key_path=str(pem),
                 kalshi_api_key_id=SecretStr("kid-123456"))
    assert golive._kalshi_check(s).status is Status.PASS
    s2 = settings(tmp_path, kalshi_private_key_path=str(pem), kalshi_api_key_id=None)
    assert golive._kalshi_check(s2).status is Status.WARN


@pytest.mark.parametrize(("free", "status"), [(60e9, Status.PASS), (3e9, Status.WARN),
                                              (0.5e9, Status.FAIL)])
def test_disk(tmp_path: Path, free: float, status: Status) -> None:
    d = CheckDeps(disk_usage=lambda _p: DU(100e9, 100e9 - free, free), disk_path=tmp_path)
    assert golive._disk_check(d).status is status


def test_time_after_open() -> None:
    d = CheckDeps(now=lambda: datetime(2026, 10, 1, 16, 30, tzinfo=UTC))
    assert "open for 30m" in golive._time_check(d).detail


def test_redact() -> None:
    assert golive._redact("x supersecret y", ["supersecret"]) == "x *** y"


def test_format_results() -> None:
    rs = [CheckResult("A", Status.PASS, "ok"), CheckResult("B", Status.FAIL, "bad")]
    out = format_results(rs)
    assert "NOT READY: 1 FAIL" in out and "FAIL    B" in out
    assert "READY: no FAILs" in format_results(rs[:1])


def mixed_map(tmp_path: Path) -> Path:
    """Two rows of the real race map: the first verified, the second auto (unverified).
    Self-contained: the live map may have every row verified."""
    with REAL_MAP.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = [r for _, r in zip(range(2), reader, strict=False)]
    assert len(rows) == 2
    rows[0]["status"] = "verified"
    rows[1]["status"] = "auto"
    rows[1]["notes"] = ""
    p = tmp_path / "race_map_mixed.csv"
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return p


def test_preview_mapping_labels_unverified(tmp_path: Path) -> None:
    table = MappingTable.load(mixed_map(tmp_path))
    rows = table.rows()
    verified, auto = rows[0].sig_exchange_id, rows[1].sig_exchange_id
    assert rows[1].status is MappingStatus.AUTO
    strict = PreviewMapping(table, include_unverified=False)
    assert strict.is_verified(verified) and not strict.is_verified(auto)
    loose = PreviewMapping(table, include_unverified=True)
    assert loose.is_verified(auto)
    row = loose.get(auto)
    assert row is not None and row.title.startswith(f"[{UNVERIFIED_LABEL}]")
    vrow = loose.get(verified)
    assert vrow is not None and UNVERIFIED_LABEL not in vrow.title
    # The real table is untouched.
    assert not table.is_verified(auto)
    assert loose.party(auto) == table.party(auto)
    assert len(loose.rows()) == len(rows)


def test_preview_settings_strip_bot_keys(tmp_path: Path) -> None:
    s = golive.preview_settings(settings(tmp_path), tmp_path)
    assert s.sig_api_key_sniper is None and s.sig_api_key_logger is None
    assert s.sig_api_key_probes is None and s.sig_api_key_ops is not None
    assert s.telegram_bot_token is None
    assert s.kill_switch_state_file.startswith(str(tmp_path))


def test_cli_check_exit_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_fail(_s: Settings) -> list[CheckResult]:
        return [CheckResult("X", Status.FAIL, "broken")]

    async def fake_ok(_s: Settings) -> list[CheckResult]:
        return [CheckResult("X", Status.PASS, "fine")]

    monkeypatch.setattr(cli, "_settings", lambda: mock_settings("http://mock/api/v1"))
    monkeypatch.setattr(cli, "_quiet_logs", lambda: None)  # keep global logging untouched
    monkeypatch.setattr(golive, "run_checks", fake_fail)
    r = CliRunner().invoke(cli.app, ["check"])
    assert r.exit_code == 1 and "NOT READY" in r.output
    monkeypatch.setattr(golive, "run_checks", fake_ok)
    r = CliRunner().invoke(cli.app, ["check"])
    assert r.exit_code == 0 and "READY" in r.output


async def test_preview_runs_read_only_against_mock(tmp_path: Path) -> None:
    state = MockState(MockConfig(seed_market_maker=False))
    lines: list[str] = []
    text = await golive.run_preview(
        settings(tmp_path), seconds=0.05, include_unverified=True, top=5,
        mapping_path=verified_map(tmp_path, n=0), target="mock",
        transport=httpx.ASGITransport(app=create_app(state)), progress=lines.append,
        app_overrides={"seed_books": False},
    )
    assert "Sniper preview:" in text
    assert UNVERIFIED_LABEL in text  # the explanatory note
    assert any("no orders possible" in ln for ln in lines)
    assert not state.engine.state.orders  # nothing was placed
