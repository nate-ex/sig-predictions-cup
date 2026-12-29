"""Runtime tuning: change bot / risk settings on the RUNNING app (Nate 10-02 ~10:45 ET:
"a new way to implement code changes without restarting"; a restart cancels every
resting order and takes ~6 minutes).

``RuntimeTuner`` knows a set of targets (``bucket`` = BucketConfig, ``recycler`` =
RecyclerConfig, ``limits`` = RiskLimits). A change is validated by REBUILDING the
target's pydantic model from the current values + the change (so every validator runs),
then handed to the target's ``apply`` callable, which swaps the config on the live
object. Unknown fields and restart-only fields (read once at construction) are rejected.

Every accepted change is logged (``tune.changed``: who / when / old / new / reason),
alerted once per call (INFO, the alert path stores it in Postgres and sends it to
Telegram) and persisted to ``data/runtime_overrides.json`` (atomic write), which is
re-applied at startup AFTER the code defaults and the command-line flags.

This module never places or cancels an order.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog
from pydantic import BaseModel, ValidationError

log = structlog.get_logger(__name__)

OVERRIDES_FILE = "data/runtime_overrides.json"


class TuneError(ValueError):
    """A rejected change (the control API answers 422 with this text)."""


@dataclass(frozen=True)
class TuneTarget:
    name: str
    model: type[BaseModel]
    get: Callable[[], BaseModel | None]  # None = that bot is not running
    apply: Callable[[BaseModel], None]
    restart_only: frozenset[str] = frozenset()
    restart_only_why: str = "it is read once when the bot starts"


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _plain(v: Any) -> Any:
    """JSON-friendly copy of a config value (for logs, alerts and GET /tune). Non-finite
    floats become the strings "inf" / "-inf" / "nan" (strict JSON has no infinity);
    POST /tune accepts those strings back for a float field."""
    return _finite(json.loads(json.dumps(v, default=_default)))


def _finite(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    if isinstance(v, list):
        return [_finite(x) for x in v]
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    return v


def _default(v: Any) -> Any:
    if isinstance(v, frozenset | set):
        return sorted(str(x) for x in v)
    if isinstance(v, BaseModel):
        return v.model_dump(mode="json")
    return str(v)


def dump_config(cfg: BaseModel) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in type(cfg).model_fields:
        out[name] = _plain(getattr(cfg, name))
    return out


class RuntimeTuner:
    def __init__(self, path: Path | str | None = None, *,
                 now: Callable[[], datetime] | None = None,
                 alert: Callable[[str, str], None] | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._now = now or (lambda: datetime.now(UTC))
        self._alert = alert
        self.targets: dict[str, TuneTarget] = {}
        self.history: list[dict[str, Any]] = []

    def register(self, target: TuneTarget) -> None:
        self.targets[target.name] = target

    # ------------------------------------------------------------------ read

    def overrides(self) -> dict[str, dict[str, Any]]:
        if self.path is None:
            return {}
        try:
            raw = read_json(self.path)
        except (OSError, ValueError) as exc:
            log.error("tune.overrides_unreadable", path=str(self.path), error=repr(exc))
            return {}
        if not isinstance(raw, dict):
            return {}
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}

    def values(self) -> dict[str, Any]:
        """``GET /tune``: every tunable with its current value, per target."""
        out: dict[str, Any] = {}
        for name, t in self.targets.items():
            cfg = t.get()
            if cfg is None:
                out[name] = {"running": False}
                continue
            vals = dump_config(cfg)
            out[name] = {
                "running": True,
                "tunable": {k: v for k, v in vals.items() if k not in t.restart_only},
                "restart_only": {k: v for k, v in vals.items() if k in t.restart_only},
            }
        out["overrides"] = self.overrides()
        out["overrides_file"] = str(self.path) if self.path is not None else None
        out["recent_changes"] = self.history[-20:]
        return out

    # ------------------------------------------------------------------ write

    def _build(self, t: TuneTarget, cur: BaseModel, changes: Mapping[str, Any]) -> BaseModel:
        if not changes:
            raise TuneError("'set' is empty: nothing to change")
        fields = t.model.model_fields
        unknown = sorted(k for k in changes if k not in fields)
        if unknown:
            raise TuneError(f"unknown {t.name} field(s): {', '.join(unknown)}")
        locked = sorted(k for k in changes if k in t.restart_only)
        if locked:
            raise TuneError(
                f"restart-only {t.name} field(s): {', '.join(locked)} ({t.restart_only_why}; "
                "change it in the code / server args and restart)")
        data = {name: getattr(cur, name) for name in fields}
        data.update(changes)
        try:
            return t.model.model_validate(data)
        except ValidationError as exc:
            errs = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or t.name}: {e['msg']}"
                             for e in exc.errors())
            raise TuneError(f"invalid {t.name} value(s): {errs}") from None

    def tune(self, target: str, changes: Mapping[str, Any], *, reason: str,
             actor: str = "api", persist: bool = True, alert: bool = True
             ) -> dict[str, Any]:
        """Validate, apply to the running object, log, persist. Raises ``TuneError``."""
        t = self.targets.get(str(target))
        if t is None:
            raise TuneError(f"unknown target '{target}' (one of: "
                            f"{', '.join(sorted(self.targets))})")
        cur = t.get()
        if cur is None:
            raise TuneError(f"target '{target}' is not running")
        if not isinstance(changes, Mapping):
            raise TuneError("'set' must be an object {field: value}")
        new = self._build(t, cur, changes)
        diff = {k: {"old": _plain(getattr(cur, k)), "new": _plain(getattr(new, k))}
                for k in changes}
        t.apply(new)
        when = self._now().isoformat()
        entry = {"ts": when, "target": t.name, "actor": actor, "reason": reason,
                 "changes": diff}
        self.history.append(entry)
        del self.history[:-200]
        log.warning("tune.changed", target=t.name, actor=actor, reason=reason, ts=when,
                    changes=diff)
        persisted = False
        if persist and self.path is not None:
            try:
                allv = self.overrides()
                allv.setdefault(t.name, {}).update({k: _plain(v) for k, v in changes.items()})
                write_json_atomic(self.path, allv)
                persisted = True
            except OSError as exc:
                log.error("tune.persist_failed", path=str(self.path), error=repr(exc))
        if alert and self._alert is not None:
            lines = [f"{k}: {d['old']} -> {d['new']}" for k, d in diff.items()]
            note = "" if persisted or not persist else " NOT SAVED: lost at the next restart."
            self._alert(f"Live setting changed ({t.name})",
                        "\n".join(lines) + f"\nBy {actor}. Reason: {reason}.{note}")
        return {"ok": True, "target": t.name, "changes": diff, "persisted": persisted,
                "applied_at": when}

    def apply_overrides(self, only: set[str] | None = None) -> list[dict[str, Any]]:
        """Startup: re-apply the saved overrides on top of the defaults. A field that no
        longer validates is skipped (logged), the rest still apply."""
        done: list[dict[str, Any]] = []
        for name, changes in self.overrides().items():
            if only is not None and name not in only:
                continue
            if name not in self.targets or self.targets[name].get() is None:
                log.warning("tune.override_skipped", target=name, why="target not running",
                            fields=sorted(changes))
                continue
            for field, value in changes.items():
                try:
                    res = self.tune(name, {field: value}, reason="saved override re-applied "
                                    "at startup", actor="startup", persist=False, alert=False)
                except TuneError as exc:
                    log.error("tune.override_rejected", target=name, field=field,
                              value=value, error=str(exc))
                    continue
                log.warning("tune.override_applied", target=name, field=field,
                            **res["changes"][field])
                done.append({"target": name, "field": field, **res["changes"][field]})
        if done and self._alert is not None:
            self._alert("Saved live settings re-applied at startup",
                        "\n".join(f"{d['target']}.{d['field']}: {d['old']} -> {d['new']}"
                                  for d in done))
        return done
