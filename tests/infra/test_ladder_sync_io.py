"""infra/ladder_sync.py I/O (10-20): cash from the control API's /status (the dashboard is a
slow fallback with a longer timeout), failed passes name their stage, the success line
keeps the format the watchdog parses, and the loop's flock refuses a second copy.
No network: ``call`` is replaced by a fake router."""

from __future__ import annotations

import importlib.util
import sys
import urllib.error
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from sigcup.ops.watchdog import LADDER_OK_RE

PATH = Path(__file__).resolve().parents[2] / "infra" / "ladder_sync.py"


@pytest.fixture
def ls() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ladder_sync_io_under_test", PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def orders(*lasts: float) -> dict[str, Any]:
    return {k: {"last": v, "exhausted": False}
            for k, v in zip(("25000", "50000", "100000"), lasts, strict=True)}


ROW = {"exchange_id": "900", "fair": 0.02, "verified": True, "fair_fresh": True,
       "confidence": 0.95, "mid": 0.03,
       "buy": {"orders": orders(0.30, 0.40, 0.50)},
       "sell": {"orders": orders(0.015, 0.01, 0.005)}}


class Router:
    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], Any] = {}
        self.calls: list[tuple[str, str, str, float]] = []

    def __call__(self, path: str, body: Any = None, method: str = "GET",
                 base: str = "http://127.0.0.1:8787", timeout: float = 20.0) -> Any:
        self.calls.append((method, base, path, timeout))
        got = self.routes.get((method, path))
        if got is None and method == "DELETE":
            got = {"ok": True}
        if isinstance(got, BaseException):
            raise got
        if got is None:
            raise AssertionError(f"unexpected call {method} {path}")
        return got


@pytest.fixture
def router(ls: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Router:
    r = Router()
    monkeypatch.setattr(ls, "call", r)
    return r


def status(cash: Any) -> dict[str, Any]:
    return {"killed": False, "sweep_buckets": {"cash": cash}}


def test_cash_comes_from_status_not_the_dashboard(ls: ModuleType, router: Router) -> None:
    router.routes[("GET", "/status")] = status(174201.2)
    assert ls.fetch_cash() == (174201.2, "status")
    assert all(c[2] != "/api/snapshot" for c in router.calls)


@pytest.mark.parametrize("st", [status(None), {"sweep_buckets": None},
                                {"ok": False, "http": 500, "body": "x"}])
def test_cash_falls_back_to_dashboard_with_long_timeout(
        ls: ModuleType, router: Router, st: dict[str, Any]) -> None:
    router.routes[("GET", "/status")] = st
    router.routes[("GET", "/api/snapshot")] = {"money": {"cash": 5000.0}}
    assert ls.fetch_cash() == (5000.0, "dashboard")
    dash = [c for c in router.calls if c[2] == "/api/snapshot"]
    assert dash and dash[0][1] == ls.DASH and dash[0][3] == ls.DASH_TIMEOUT_S >= 40


def test_cash_status_down_and_dashboard_timeout_is_a_clear_error(
        ls: ModuleType, router: Router) -> None:
    router.routes[("GET", "/status")] = urllib.error.URLError("refused")
    router.routes[("GET", "/api/snapshot")] = TimeoutError("timed out")
    with pytest.raises(ls.StageError, match=r"^cash: /status: .*refused.*dashboard fallback"):
        ls.fetch_cash()


def test_sync_success_line_keeps_the_format_the_watchdog_parses(
        ls: ModuleType, router: Router) -> None:
    router.routes[("GET", "/thinness")] = {"rows": [ROW]}
    router.routes[("GET", "/status")] = status(100000.0)
    router.routes[("GET", "/bucket/manual")] = {"count": 0, "buckets": []}
    router.routes[("POST", "/bucket/manual")] = {"ok": True, "added": [{}, {}], "rejected": []}
    msg = ls.sync()
    assert msg.startswith("cash=100000 sides=") and msg.endswith("cash_src=status")
    assert LADDER_OK_RE.match("2026-10-20T16:34:33Z " + msg)
    assert not LADDER_OK_RE.match("2026-10-20T16:34:33Z skip: rows=0 cash=0")


def test_sync_skip_line_says_why(ls: ModuleType, router: Router) -> None:
    router.routes[("GET", "/thinness")] = {"ok": False, "http": 404, "body": "nope"}
    router.routes[("GET", "/status")] = status(100000.0)
    assert ls.sync() == "skip: rows=0 cash=100000 cash_src=status thinness_http=404"


def test_sync_thinness_down_names_the_stage(ls: ModuleType, router: Router) -> None:
    router.routes[("GET", "/thinness")] = urllib.error.URLError("Connection refused")
    with pytest.raises(ls.StageError, match=r"^thinness: URLError"):
        ls.sync()


def test_sync_manual_http_error_never_re_adds_everything(
        ls: ModuleType, router: Router) -> None:
    router.routes[("GET", "/thinness")] = {"rows": [ROW]}
    router.routes[("GET", "/status")] = status(100000.0)
    router.routes[("GET", "/bucket/manual")] = {"ok": False, "http": 404, "body": "no bot"}
    with pytest.raises(ls.StageError, match=r"^manual: GET /bucket/manual http 404"):
        ls.sync()
    assert not [c for c in router.calls if c[0] == "POST"]


def test_lock_refuses_a_second_copy(ls: ModuleType, tmp_path: Path) -> None:
    lock = tmp_path / "logs" / "ladder_sync.lock"
    first = ls.take_lock(lock)
    assert first not in (None, False)
    assert ls.take_lock(lock) is False
    first.close()
    again = ls.take_lock(lock)
    assert again not in (None, False)
    again.close()


def test_main_exits_when_another_copy_holds_the_lock(
        ls: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    lock = tmp_path / "ladder_sync.lock"
    held = ls.take_lock(lock)
    monkeypatch.setattr(ls, "LOCK_PATH", lock)
    monkeypatch.setattr(sys, "argv", ["ladder_sync.py", "--skip", "963"])
    with pytest.raises(SystemExit) as ei:
        ls.main()
    assert ei.value.code == 1
    assert "another ladder_sync holds" in capsys.readouterr().out
    held.close()


def test_main_once_logs_stage_errors_and_returns(
        ls: ModuleType, router: Router, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    router.routes[("GET", "/thinness")] = urllib.error.URLError("refused")
    monkeypatch.setattr(sys, "argv", ["ladder_sync.py", "--once"])
    ls.main()
    out = capsys.readouterr().out.strip()
    assert " error: thinness: URLError(" in out
