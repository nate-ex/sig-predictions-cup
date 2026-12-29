"""Engage the kill switch from outside the trading process (dashboard button, Telegram).

1. ``POST {control_url}/kill`` on the running trading app (it cancels every order on
   every key, retried until 200, stops bots, and blocks new orders).
2. If the trading app does not answer, fall back to the CLI kill path
   (``python -m sigcup.cli kill``), which writes the kill state file first and then
   runs cancel-all itself. This works even if the trading app has crashed.

There is deliberately NO enable here: re-enabling increases risk, so Nate does it at the
terminal with ``sigcup enable --reason ...``.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx
import structlog

from sigcup.core.config import PROJECT_ROOT

log = structlog.get_logger(__name__)


@dataclass
class KillResult:
    ok: bool
    via: str  # "trading app" | "command line" | "none"
    message: str


CliRunner = Callable[[str], Awaitable[tuple[int, str]]]


async def run_cli_kill(reason: str, timeout_s: float = 180.0) -> tuple[int, str]:
    """Run ``python -m sigcup.cli kill --reason ...`` and return (exit code, last lines)."""
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "sigcup.cli", "kill", "--reason", reason,
        cwd=str(PROJECT_ROOT), stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout_s)
    except TimeoutError:
        # Leave it running: the CLI keeps retrying cancel-all until it gets a 200.
        return -1, "the command-line kill is still retrying cancel-all in the background"
    text = out.decode("utf-8", errors="replace").strip().splitlines()
    return proc.returncode if proc.returncode is not None else -1, "\n".join(text[-4:])


async def engage_kill(
    control_url: str,
    reason: str,
    *,
    http: httpx.AsyncClient | None = None,
    cli: CliRunner = run_cli_kill,
    timeout_s: float = 30.0,
) -> KillResult:
    url = f"{control_url.rstrip('/')}/kill"
    owns = http is None
    client = http or httpx.AsyncClient(timeout=timeout_s)
    try:
        r = await client.post(url, json={"reason": reason})
        if r.status_code == 200:
            body = r.json()
            confirmed = bool(body.get("confirmed")) if isinstance(body, dict) else False
            cancelled = body.get("cancelled") if isinstance(body, dict) else None
            msg = ("STOPPED. The trading app cancelled all open orders and halted the bots."
                   if confirmed else
                   "STOPPED. New orders are blocked; the trading app is still retrying "
                   "cancel-all until SIG confirms.")
            if isinstance(cancelled, dict) and cancelled:
                msg += f" Cancelled per key: {cancelled}."
            log.warning("remote_kill.ok", via="control_api", confirmed=confirmed)
            return KillResult(True, "trading app", msg)
        log.error("remote_kill.control_api_status", status=r.status_code)
    except (httpx.HTTPError, ValueError) as exc:
        log.error("remote_kill.control_api_unreachable", error=type(exc).__name__)
    finally:
        if owns:
            await client.aclose()
    # Fallback: the CLI path (works with the trading app down).
    try:
        code, tail = await cli(reason)
    except Exception as exc:
        log.critical("remote_kill.cli_failed", error=type(exc).__name__)
        return KillResult(False, "none",
                          "KILL FAILED: the trading app did not answer and the command-line "
                          f"kill could not start ({type(exc).__name__}). Run `sigcup kill` "
                          "in a terminal NOW.")
    if code == 0:
        log.warning("remote_kill.ok", via="cli")
        return KillResult(True, "command line",
                          "STOPPED via the command-line kill (the trading app did not "
                          f"answer). {tail}")
    log.critical("remote_kill.cli_exit", code=code)
    return KillResult(code == -1, "command line",
                      f"The trading app did not answer; the command-line kill returned "
                      f"code {code}. {tail} Check a terminal: run `sigcup status`.")
