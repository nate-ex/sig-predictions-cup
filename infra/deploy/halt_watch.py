#!/usr/bin/env python3
"""halt_watch: independent "is trading halted / is the app dead?" check (stdlib only).

Runs ON THE SERVER, OUTSIDE the app container, once a minute from a systemd timer
(``sigcup-halt-watch.timer``) or cron. It needs no virtualenv and imports nothing from
sigcup, so it keeps working when the app, its image or the watchdog is broken.

Each run:

1. ``GET http://127.0.0.1:8787/status`` (the app's control API, host networking).
2. App unreachable for more than ``--down-after-s`` (180 s): Telegram message.
3. Kill switch (or pause) active for more than ``--halt-after-s`` (300 s): Telegram
   message with the minutes halted, the reason and the re-enable command. When the app is
   unreachable, the kill state is read from ``data/kill_switch.json`` instead.
4. Each condition repeats at most every ``--repeat-s`` (600 s); one "OK again" message
   when it clears. Rate limiting lives in a small JSON state file.

Telegram: ``TELEGRAM_BOT_TOKEN`` and ``TELEGRAM_CHAT_ID`` from the process environment,
else from the app's env file (``/opt/sigcup/.env``). Secrets are never printed: errors
are redacted before they reach stdout/journald.

Exit code: 0 = ran (alerts sent or nothing to say), 1 = a Telegram send failed,
2 = configuration problem (no token / chat id).

    python3 infra/deploy/halt_watch.py --dry-run     # print what it would send
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Python >= 3.10 (the server's system python3); no datetime.UTC (3.11+) on purpose.
UTC = timezone.utc  # noqa: UP017
try:
    from zoneinfo import ZoneInfo

    ET: Any = ZoneInfo("America/New_York")
except Exception:  # no tz database: fixed EDT
    ET = timezone(timedelta(hours=-4))

ROOT = Path("/opt/sigcup")
STATUS_URL = "http://127.0.0.1:8787/status"
TELEGRAM_API = "https://api.telegram.org"
REENABLE = (
    "cd /opt/sigcup && docker compose -f infra/docker-compose.yml exec app "
    "python -m sigcup.cli enable --yes --reason \"<why it is safe>\"\n"
    "then: docker compose -f infra/docker-compose.yml restart app"
)

SendFn = Callable[[str], None]


# ----------------------------------------------------------------------------- helpers


def parse_env_file(path: Path) -> dict[str, str]:
    """Minimal ``.env`` reader: KEY=VALUE, optional ``export``, quotes, # comments."""
    out: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        out[key] = val
    return out


def redact(text: str, *secrets: str | None) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text


def parse_ts(v: Any) -> float | None:
    """ISO-8601 (``Z`` or offset) -> epoch seconds."""
    if not isinstance(v, str) or not v:
        return None
    try:
        d = datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=UTC)
    return float(d.timestamp())


def minutes(seconds: float) -> str:
    m = max(0, int(seconds // 60))
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def fetch_status(url: str, timeout_s: float = 5.0) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as r:
            data = json.loads(r.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_kill_file(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"killed": False, "paused": False}  # never killed
    except (OSError, ValueError):
        return {"killed": True, "kill_reason": "kill state file unreadable", "paused": False}
    return data if isinstance(data, dict) else None


def load_state(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_state(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def telegram_sender(token: str, chat_id: str, timeout_s: float = 10.0) -> SendFn:
    def send(text: str) -> None:
        body = urllib.parse.urlencode({"chat_id": chat_id, "text": text[:4000],
                                       "disable_web_page_preview": "true"}).encode()
        url = f"{TELEGRAM_API}/bot{token}/sendMessage"
        try:
            with urllib.request.urlopen(url, data=body, timeout=timeout_s) as r:
                ok = json.loads(r.read().decode("utf-8")).get("ok")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"telegram HTTP {exc.code}") from None
        except (OSError, ValueError) as exc:
            raise RuntimeError(redact(f"telegram {type(exc).__name__}: {exc}",
                                      token, chat_id)) from None
        if not ok:
            raise RuntimeError("telegram answered ok=false")
    return send


# ----------------------------------------------------------------------------- logic


def halt_facts(st: Mapping[str, Any], now: float) -> dict[str, Any]:
    killed, paused = bool(st.get("killed")), bool(st.get("paused"))
    k_at = parse_ts(st.get("killed_at")) if killed else None
    p_at = parse_ts(st.get("paused_at")) if paused else None
    times = [t for t in (k_at, p_at) if t is not None]
    return {"killed": killed, "paused": paused, "halted": killed or paused,
            "since": min(times) if times else None, "killed_at": k_at, "paused_at": p_at,
            "reason": str(st.get("kill_reason") or st.get("pause_reason") or "")}


def _et(ts: float | None) -> str:
    if ts is None:
        return "unknown time"
    return datetime.fromtimestamp(ts, tz=ET).strftime("%H:%M ET")


def evaluate(state: dict[str, Any], status: Mapping[str, Any] | None,
             kill_file: Mapping[str, Any] | None, now: float, *, down_after_s: float,
             halt_after_s: float, repeat_s: float) -> list[tuple[str, str]]:
    """Update ``state`` in place; return (condition, message) pairs to send now.
    Condition keys: ``down``, ``halt``, ``down_ok``, ``halt_ok``."""
    out: list[tuple[str, str]] = []
    sent: dict[str, float] = state.setdefault("last_sent", {})
    active: list[str] = state.setdefault("active", [])

    def due(cond: str) -> bool:
        last = sent.get(cond)
        return last is None or now - float(last) >= repeat_s

    # --- app reachability
    if status is not None:
        state["last_ok"] = now
        state.pop("down_since", None)
        if "down" in active:
            out.append(("down_ok", "halt_watch: the trading app's control API answers "
                                   "again."))
    else:
        down_since = float(state.setdefault("down_since", now))
        down_for = now - down_since
        if down_for > down_after_s and due("down"):
            out.append(("down", (
                f"CRITICAL halt_watch: the trading app has NOT answered for "
                f"{minutes(down_for)} ({STATUS_URL}).\n"
                "It may be crashed, frozen or stuck restarting. Check the server:\n"
                "cd /opt/sigcup && docker compose -f infra/docker-compose.yml ps; "
                "docker compose -f infra/docker-compose.yml logs --tail 50 app")))

    # --- halt (kill switch / pause)
    src = status if status is not None else kill_file
    facts = halt_facts(src, now) if src is not None else None
    if facts is not None and facts["halted"]:
        since = facts["since"]
        if since is None:
            since = float(state.setdefault("halt_seen", now))
        halted_for = now - since
        if halted_for > halt_after_s and due("halt"):
            what = "KILL SWITCH ENGAGED" if facts["killed"] else "BOTS PAUSED"
            origin = "" if status is not None else " (app down: read from the state file)"
            out.append(("halt", (
                f"CRITICAL halt_watch: TRADING HALTED for {minutes(halted_for)}{origin}\n"
                f"{what} since {_et(since)}\n"
                f"Why: {facts['reason'] or 'no reason recorded'}\n"
                f"To re-enable (Nate only), on the server:\n{REENABLE}")))
    elif facts is not None:
        state.pop("halt_seen", None)
        if "halt" in active:
            out.append(("halt_ok", "halt_watch: trading is no longer halted (kill switch "
                                   "and pause are off)."))
    return out


def commit(state: dict[str, Any], cond: str, now: float) -> None:
    """Record a successfully sent message."""
    active: list[str] = state.setdefault("active", [])
    if cond in ("down", "halt"):
        state.setdefault("last_sent", {})[cond] = now
        if cond not in active:
            active.append(cond)
    else:
        base = cond.removesuffix("_ok")
        if base in active:
            active.remove(base)
        state.setdefault("last_sent", {}).pop(base, None)


def run(args: argparse.Namespace, *, send: SendFn | None = None,
        now: float | None = None, env: Mapping[str, str] | None = None) -> int:
    now = time.time() if now is None else now
    env_vals = {**parse_env_file(Path(args.env_file)), **(env if env is not None
                                                          else os.environ)}
    token = env_vals.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = env_vals.get("TELEGRAM_CHAT_ID", "").strip()
    if send is None and not args.dry_run:
        if not token or not chat_id:
            print("halt_watch: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing "
                  f"(env or {args.env_file})", file=sys.stderr)
            return 2
        send = telegram_sender(token, chat_id)
    status = fetch_status(args.status_url)
    kill_file = read_kill_file(Path(args.kill_file)) if status is None else None
    state_path = Path(args.state_file)
    state = load_state(state_path)
    msgs = evaluate(state, status, kill_file, now, down_after_s=args.down_after_s,
                    halt_after_s=args.halt_after_s, repeat_s=args.repeat_s)
    rc = 0
    host = socket.gethostname()
    for cond, text in msgs:
        text = f"[{host}] {text}"
        if args.dry_run:
            print(f"--- would send ({cond}) ---\n{text}")
            continue
        assert send is not None
        try:
            send(text)
        except Exception as exc:
            print(redact(f"halt_watch: send failed ({cond}): {exc}", token, chat_id),
                  file=sys.stderr)
            rc = 1
        else:
            print(f"halt_watch: sent {cond}")
            commit(state, cond, now)
    if args.dry_run:
        return rc  # a dry run never touches the rate-limit state
    try:
        save_state(state_path, state)
    except OSError as exc:
        print(f"halt_watch: cannot write {state_path}: {type(exc).__name__}",
              file=sys.stderr)
    return rc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else "")
    p.add_argument("--status-url", default=STATUS_URL)
    p.add_argument("--env-file", default=str(ROOT / ".env"))
    p.add_argument("--kill-file", default=str(ROOT / "data" / "kill_switch.json"))
    p.add_argument("--state-file", default=str(ROOT / "data" / "halt_watch_state.json"))
    p.add_argument("--down-after-s", type=float, default=180.0)
    p.add_argument("--halt-after-s", type=float, default=300.0)
    p.add_argument("--repeat-s", type=float, default=600.0)
    p.add_argument("--dry-run", action="store_true",
                   help="print the messages instead of sending them")
    return p


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
