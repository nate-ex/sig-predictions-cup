"""Control API auth + CLI kill/enable/status (no network, no real .env)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from typer.testing import CliRunner

import sigcup.cli as cli_mod
from sigcup.core.config import Settings
from sigcup.ops import control_api
from sigcup.ops.control_api import TOKEN_HEADER, create_app
from sigcup.ops.kill_switch import KillSwitch, build_cli_kill
from sigcup.risk.state import RiskState
from tests.risk.fakes import FakeWriteClient, no_sleep


def make_client(tmp_path: Path, token: str | None = "s3cret") -> tuple[TestClient, KillSwitch,
                                                                         FakeWriteClient]:
    fw = FakeWriteClient()
    ks = KillSwitch(state=RiskState(tmp_path / "k.json"), clients={"ops": fw},
                    tournament_id="t-1", sleep=no_sleep)
    app = create_app(kill_switch=ks, token=token, status=lambda: {"capital_at_risk": 12.5})
    return TestClient(app), ks, fw


def test_status_and_kill(tmp_path: Path) -> None:
    c, ks, fw = make_client(tmp_path)
    r = c.get("/status")
    assert r.status_code == 200 and r.json()["killed"] is False
    assert r.json()["capital_at_risk"] == 12.5
    r = c.post("/kill", json={"reason": "dashboard button"})
    assert r.status_code == 200 and r.json()["killed"] is True and r.json()["confirmed"]
    assert ks.state.killed and ks.state.kill_reason == "dashboard button"
    assert fw.calls["cancel_all"]
    assert c.post("/kill").status_code == 200  # body optional


@pytest.mark.parametrize(("headers", "code"), [
    ({}, 401), ({TOKEN_HEADER: "wrong"}, 401), ({TOKEN_HEADER: "s3cret"}, 200)])
def test_enable_requires_token(tmp_path: Path, headers: dict[str, str], code: int) -> None:
    c, ks, _ = make_client(tmp_path)
    c.post("/kill")
    r = c.post("/enable", json={"reason": "Nate approved"}, headers=headers)
    assert r.status_code == code
    assert ks.state.killed is (code != 200)


def test_enable_fails_closed_without_configured_token(tmp_path: Path) -> None:
    c, ks, _ = make_client(tmp_path, token=None)
    c.post("/kill")
    r = c.post("/enable", json={"reason": "Nate approved"}, headers={TOKEN_HEADER: ""})
    assert r.status_code == 403 and ks.state.killed


def test_enable_requires_reason(tmp_path: Path) -> None:
    c, _, _ = make_client(tmp_path)
    r = c.post("/enable", json={"reason": "x"}, headers={TOKEN_HEADER: "s3cret"})
    assert r.status_code == 422


def test_token_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONTROL_API_TOKEN", "abc")
    assert control_api.control_token_from_env() == "abc"
    monkeypatch.setenv("CONTROL_API_TOKEN", "")
    assert control_api.control_token_from_env() is None


# ------------------------------------------------------------------------------- CLI


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append({"auth": req.headers["authorization"],
                     "body": json.loads(req.content or b"{}")})
        return httpx.Response(200, json={"cancelled": 2})

    settings = Settings(_env_file=None, sig_api_key_sniper=SecretStr("k1"),  # type: ignore[call-arg]
                        sig_api_key_probes=SecretStr("k2"), sig_tournament_id="t-1",
                        sig_base_url="https://mock.invalid/api/v1",
                        kill_switch_state_file=str(tmp_path / "k.json"), control_api_port=1)
    monkeypatch.setattr(cli_mod, "_settings", lambda: settings)

    async def fake_build(s: Settings, *, state: RiskState | None = None) -> Any:
        return await build_cli_kill(s, state=state, transport=httpx.MockTransport(handler),
                                    sleep=no_sleep)

    monkeypatch.setattr(cli_mod, "build_cli_kill", fake_build)

    def no_live(*a: Any, **k: Any) -> Any:
        raise httpx.ConnectError("not running")

    monkeypatch.setattr(cli_mod.httpx, "get", no_live)
    return {"seen": seen, "settings": settings, "path": tmp_path / "k.json"}


def test_cli_kill_cancels_and_persists(cli_env: dict[str, Any]) -> None:
    r = CliRunner().invoke(cli_mod.app, ["kill", "--reason", "test kill"])
    assert r.exit_code == 0, r.output
    assert "KILLED" in r.output
    st = RiskState(cli_env["path"])
    assert st.killed and st.kill_reason == "test kill"
    assert sorted(x["auth"] for x in cli_env["seen"]) == ["Bearer k1", "Bearer k2"]
    assert all(x["body"] == {"tournamentId": "t-1"} for x in cli_env["seen"])


def test_cli_kill_without_keys_still_blocks(cli_env: dict[str, Any],
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    s = Settings(_env_file=None, kill_switch_state_file=str(cli_env["path"]))  # type: ignore[call-arg]
    monkeypatch.setattr(cli_mod, "_settings", lambda: s)
    monkeypatch.setattr(cli_mod, "build_cli_kill", build_cli_kill)
    r = CliRunner().invoke(cli_mod.app, ["kill"])
    assert r.exit_code == 1 and RiskState(cli_env["path"]).killed


def test_cli_kill_state_write_failure(cli_env: dict[str, Any], tmp_path: Path,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "file"
    f.write_text("x")
    s = cli_env["settings"].model_copy(update={"kill_switch_state_file": str(f / "k.json")})
    monkeypatch.setattr(cli_mod, "_settings", lambda: s)
    r = CliRunner().invoke(cli_mod.app, ["kill"])
    assert "WARNING" in r.output and r.exit_code == 0


def test_cli_enable(cli_env: dict[str, Any]) -> None:
    RiskState(cli_env["path"]).set_killed("x", "t")
    runner = CliRunner()
    r = runner.invoke(cli_mod.app, ["enable", "--reason", "ok"])
    assert r.exit_code == 2
    r = runner.invoke(cli_mod.app, ["enable", "--reason", "drift explained"], input="n\n")
    assert r.exit_code == 1 and RiskState(cli_env["path"]).killed
    r = runner.invoke(cli_mod.app, ["enable", "--reason", "drift explained"], input="y\n")
    assert r.exit_code == 0 and not RiskState(cli_env["path"]).killed
    RiskState(cli_env["path"]).set_killed("x", "t")
    r = runner.invoke(cli_mod.app, ["enable", "--reason", "drift explained", "--yes"])
    assert r.exit_code == 0 and not RiskState(cli_env["path"]).killed


def test_cli_status(cli_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    RiskState(cli_env["path"]).set_killed("why", "t")
    r = CliRunner().invoke(cli_mod.app, ["status"])
    assert r.exit_code == 0 and '"killed": true' in r.output and "not reachable" in r.output

    class Resp:
        def json(self) -> dict[str, Any]:
            return {"killed": True}

    monkeypatch.setattr(cli_mod.httpx, "get", lambda *a, **k: Resp())
    r = CliRunner().invoke(cli_mod.app, ["status"])
    assert "live process" in r.output and "not reachable" not in r.output


def test_cli_settings_loader() -> None:
    assert isinstance(cli_mod._settings(), Settings)
