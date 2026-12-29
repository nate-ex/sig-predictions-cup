"""infra/deploy/halt_watch.py: the stdlib-only server-side halt / app-down check."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "infra" / "deploy" / "halt_watch.py"
T0 = datetime(2026, 10, 3, 1, 0, tzinfo=UTC)  # 21:00 ET
NOW = T0.timestamp()


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("halt_watch", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["halt_watch"] = mod
    spec.loader.exec_module(mod)
    return mod


hw = _load()
KW: dict[str, float] = {"down_after_s": 180, "halt_after_s": 300, "repeat_s": 600}


def test_stdlib_only() -> None:
    src = SCRIPT.read_text()
    assert "sigcup" not in src.split('"""', 2)[2].split("ROOT =")[0]  # no sigcup imports
    for line in src.splitlines():
        if line.startswith(("import ", "from ")) and "__future__" not in line:
            mod = line.split()[1].split(".")[0]
            assert mod in sys.stdlib_module_names, line


def test_app_down_alerts_after_3_min_and_rate_limits() -> None:
    st: dict[str, Any] = {}
    ok = {"killed": False, "paused": False}
    assert hw.evaluate(st, ok, None, NOW, **KW) == []
    assert hw.evaluate(st, None, ok, NOW + 60, **KW) == []  # down 0 s (first miss)
    assert hw.evaluate(st, None, ok, NOW + 200, **KW) == []  # down 140 s
    [(cond, msg)] = hw.evaluate(st, None, ok, NOW + 250, **KW)
    assert cond == "down" and "NOT answered for 3 min" in msg
    hw.commit(st, cond, NOW + 250)
    assert hw.evaluate(st, None, ok, NOW + 400, **KW) == []  # within repeat window
    [(cond, _)] = hw.evaluate(st, None, ok, NOW + 851, **KW)
    assert cond == "down"
    hw.commit(st, cond, NOW + 851)
    [(cond, msg)] = hw.evaluate(st, ok, None, NOW + 900, **KW)
    assert cond == "down_ok" and "answers again" in msg
    hw.commit(st, cond, NOW + 900)
    assert st["active"] == [] and hw.evaluate(st, ok, None, NOW + 960, **KW) == []


def test_kill_over_5_min_alerts_with_reason_and_command() -> None:
    st: dict[str, Any] = {}
    status = {"killed": True, "kill_reason": "recon drift 963", "paused": False,
              "killed_at": T0.isoformat()}
    assert hw.evaluate(st, status, None, NOW + 299, **KW) == []
    [(cond, msg)] = hw.evaluate(st, status, None, NOW + 301, **KW)
    assert cond == "halt" and "TRADING HALTED for 5 min" in msg
    assert "KILL SWITCH ENGAGED since 21:00 ET" in msg and "recon drift 963" in msg
    assert "sigcup.cli enable" in msg and "state file" not in msg
    hw.commit(st, cond, NOW + 301)
    assert hw.evaluate(st, status, None, NOW + 600, **KW) == []
    [(cond, msg)] = hw.evaluate(st, status, None, NOW + 7200, **KW)
    assert "2 h 00 min" in msg
    hw.commit(st, cond, NOW + 7200)
    [(cond, _)] = hw.evaluate(st, {"killed": False, "paused": False}, None, NOW + 7300, **KW)
    assert cond == "halt_ok"


def test_kill_read_from_state_file_when_app_down() -> None:
    st: dict[str, Any] = {"down_since": NOW - 1000}
    kf = {"killed": True, "kill_reason": "manual", "killed_at": T0.isoformat()}
    msgs = dict(hw.evaluate(st, None, kf, NOW + 400, **KW))
    assert set(msgs) == {"down", "halt"} and "read from the state file" in msgs["halt"]


def test_old_app_without_killed_at_uses_first_seen() -> None:
    st: dict[str, Any] = {}
    status = {"killed": True, "kill_reason": "x"}
    assert hw.evaluate(st, status, None, NOW, **KW) == []
    [(cond, _)] = hw.evaluate(st, status, None, NOW + 301, **KW)
    assert cond == "halt"


def test_parse_env_file(tmp_path: Path) -> None:
    p = tmp_path / ".env"
    p.write_text("# c\nexport TELEGRAM_BOT_TOKEN='123:abc'\nTELEGRAM_CHAT_ID=42 # me\n"
                 "EMPTY=\nX=\"q v\"\nnot a line\n")
    assert hw.parse_env_file(p) == {"TELEGRAM_BOT_TOKEN": "123:abc", "TELEGRAM_CHAT_ID": "42",
                                    "EMPTY": "", "X": "q v"}
    assert hw.parse_env_file(tmp_path / "missing") == {}


def _args(tmp_path: Path, **kw: Any) -> Any:
    argv = ["--status-url", "http://127.0.0.1:9/status", "--env-file", str(tmp_path / ".env"),
            "--kill-file", str(tmp_path / "kill_switch.json"),
            "--state-file", str(tmp_path / "state.json")]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}"] + ([] if v is True else [str(v)])
    return hw.build_parser().parse_args(argv)


def test_run_sends_redacts_and_persists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / ".env").write_text("TELEGRAM_BOT_TOKEN=123456:SECRETTOKEN\nTELEGRAM_CHAT_ID=77\n")
    killed = {"killed": True, "kill_reason": "drift",
              "killed_at": (T0 - timedelta(minutes=30)).isoformat()}
    monkeypatch.setattr(hw, "fetch_status", lambda url, timeout_s=5.0: killed)
    sent: list[str] = []
    assert hw.run(_args(tmp_path), send=sent.append, now=NOW, env={}) == 0
    assert len(sent) == 1 and "TRADING HALTED for 30 min" in sent[0]
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["active"] == ["halt"] and state["last_sent"]["halt"] == NOW
    # Rate-limited on the next minute.
    assert hw.run(_args(tmp_path), send=sent.append, now=NOW + 60, env={}) == 0
    assert len(sent) == 1

    def boom(text: str) -> None:
        raise RuntimeError("failed for 123456:SECRETTOKEN")

    assert hw.run(_args(tmp_path), send=boom, now=NOW + 700, env={}) == 1
    err = capsys.readouterr().err
    assert "SECRETTOKEN" not in err and "***" in err
    # A failed send is not recorded: it retries next minute.
    assert json.loads((tmp_path / "state.json").read_text())["last_sent"]["halt"] == NOW


def test_run_missing_credentials_and_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(hw, "fetch_status", lambda url, timeout_s=5.0: None)
    assert hw.run(_args(tmp_path), now=NOW, env={}) == 2
    # Dry run: app down for a while (state file says so), prints, never writes state.
    (tmp_path / "state.json").write_text(json.dumps({"down_since": NOW - 600}))
    assert hw.run(_args(tmp_path, dry_run=True), now=NOW, env={}) == 0
    out = capsys.readouterr().out
    assert "would send (down)" in out
    assert json.loads((tmp_path / "state.json").read_text()) == {"down_since": NOW - 600}


def test_fetch_status_unreachable_and_kill_file(tmp_path: Path) -> None:
    assert hw.fetch_status("http://127.0.0.1:9/status", timeout_s=0.5) is None
    assert hw.read_kill_file(tmp_path / "nope.json") == {"killed": False, "paused": False}
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert hw.read_kill_file(bad)["killed"] is True  # unreadable fails closed


def test_unit_files_point_at_the_script() -> None:
    svc = (SCRIPT.parent / "sigcup-halt-watch.service").read_text()
    timer = (SCRIPT.parent / "sigcup-halt-watch.timer").read_text()
    assert "ExecStart=/usr/bin/python3 /opt/sigcup/infra/deploy/halt_watch.py" in svc
    assert "Type=oneshot" in svc and "OnUnitActiveSec=60s" in timer
