"""Guardrail: the agents package can never reach the order path or the SIG API."""

from __future__ import annotations

import ast
from pathlib import Path

AGENTS = Path(__file__).resolve().parents[2] / "src" / "sigcup" / "agents"
FORBIDDEN = ("sigcup.clients", "sigcup.execution", "sigcup.ops.kill_switch",
             "sigcup.risk.manager", "sigcup.risk.gateway", "sigcup.bots")


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.append(node.module)
    return out


def test_agents_never_import_order_path_or_sig_clients() -> None:
    offenders = {
        p.name: bad
        for p in sorted(AGENTS.glob("*.py"))
        if (bad := [m for m in _imports(p) if m.startswith(FORBIDDEN) or "_sig_write" in m])
    }
    assert not offenders, offenders


def test_agents_only_reach_risk_state_through_gateway() -> None:
    users = [p.name for p in AGENTS.glob("*.py") if "sigcup.risk.state" in _imports(p)]
    assert users == ["gateway.py"]
