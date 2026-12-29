"""Guardrail 2: only the risk-gated executor (and the kill switch) may import the SIG
write module. Scans every module under src/sigcup with the AST, so comments and
docstrings that merely mention the name do not count, but ``import``, ``from ... import``
and ``importlib.import_module("..._sig_write")`` / ``__import__`` all do."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "sigcup"
WRITE_MODULE = "_sig_write"

ALLOWED_DIRS = (SRC / "execution",)
ALLOWED_FILES = (
    SRC / "clients" / "_sig_write.py",  # the module itself
    SRC / "ops" / "kill_switch.py",  # kill switch must be able to cancel-all
)


def _mentions(name: str | None) -> bool:
    return name is not None and WRITE_MODULE in name.split(".")


def violations_in_source(source: str) -> list[str]:
    tree = ast.parse(source)
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if _mentions(a.name)]
        elif isinstance(node, ast.ImportFrom):
            if _mentions(node.module):
                found.append(f"from {'.' * node.level}{node.module}")
            found += [f"from {node.module} import {a.name}" for a in node.names
                      if a.name == WRITE_MODULE]
        elif isinstance(node, ast.Call):
            fn = node.func
            fname = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            if fname in ("import_module", "__import__"):
                for arg in node.args:
                    if (isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                            and WRITE_MODULE in arg.value):
                        found.append(f"{fname}({arg.value!r})")
    return found


def _allowed(path: Path) -> bool:
    return path in ALLOWED_FILES or any(d in path.parents for d in ALLOWED_DIRS)


def test_only_executor_and_kill_switch_import_sig_write() -> None:
    offenders: dict[str, list[str]] = {}
    for path in sorted(SRC.rglob("*.py")):
        if _allowed(path):
            continue
        v = violations_in_source(path.read_text(encoding="utf-8"))
        if v:
            offenders[str(path.relative_to(SRC.parent))] = v
    assert not offenders, f"forbidden imports of {WRITE_MODULE}: {offenders}"


def test_guard_detects_all_import_forms() -> None:
    bad = [
        "from sigcup.clients._sig_write import SigWriteClient",
        "from sigcup.clients import _sig_write",
        "import sigcup.clients._sig_write as w",
        "from ._sig_write import SigWriteClient",
        "from . import _sig_write",
        "import importlib\nimportlib.import_module('sigcup.clients._sig_write')",
        "__import__('sigcup.clients._sig_write')",
    ]
    for src in bad:
        assert violations_in_source(src), src
    ok = [
        '"""mentions _sig_write in a docstring"""',
        "# from sigcup.clients._sig_write import x",
        "from sigcup.clients.sig_client import SigClient",
        "from sigcup.clients import sig_write_helpers",
    ]
    for src in ok:
        assert not violations_in_source(src), src


def test_whitelist_paths_are_exact() -> None:
    assert _allowed(SRC / "execution" / "executor.py")
    assert _allowed(SRC / "ops" / "kill_switch.py")
    assert not _allowed(SRC / "ops" / "health.py")
    assert not _allowed(SRC / "bots" / "sniper.py")
    assert not _allowed(SRC / "risk" / "manager.py")


# Raw write calls (bypassing _sig_write through the public SigHttp transport or a bare
# HTTP client) are just as forbidden as importing the module.
_WRITE_PATHS = ("/orders/batch", "/orders/multi-leg", "/orders/cancel-all")
RAW_WRITE_ALLOWED = (*ALLOWED_FILES, SRC / "clients" / "sig_realtime.py")
RAW_WRITE_ALLOWED_DIRS = (*ALLOWED_DIRS, SRC / "mock")


def raw_write_calls(source: str) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if any(node.value.startswith(p) for p in _WRITE_PATHS):
                found.append(f"path literal {node.value!r}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "send" and node.args:
                a = node.args[0]
                if (isinstance(a, ast.Constant) and isinstance(a.value, str)
                        and a.value.upper() in ("POST", "PUT", "PATCH", "DELETE")):
                    found.append(f".send({a.value!r}, ...)")
    return found


def test_no_raw_order_writes_outside_executor() -> None:
    offenders: dict[str, list[str]] = {}
    for path in sorted(SRC.rglob("*.py")):
        if path in RAW_WRITE_ALLOWED or any(d in path.parents for d in RAW_WRITE_ALLOWED_DIRS):
            continue
        v = raw_write_calls(path.read_text(encoding="utf-8"))
        if v:
            offenders[str(path.relative_to(SRC.parent))] = v
    assert not offenders, f"raw SIG write calls outside the executor: {offenders}"


def test_raw_write_detector() -> None:
    assert raw_write_calls('await http.send("POST", "/orders", json_body={})')
    assert raw_write_calls('url = "/orders/cancel-all"')
    assert not raw_write_calls('await http.send("GET", "/orders")')
