"""Persistent risk state: kill switch, loss-stop pause, disabled bots/strategies, and a
small ledger (strategy spend, realized P&L, daily baseline) that must survive restarts.

Two files:

- ``kill_switch.json`` (``Settings.kill_switch_state_file``): written by the main process
  AND by the ``sigcup`` CLI (which works even if the main process is down). Every write
  is read-modify-write under an exclusive ``fcntl`` lock and lands atomically
  (tmp file + fsync + ``os.replace``). The main process re-reads it whenever its mtime
  changes, so ``sigcup kill`` from a shell takes effect in the running process.
  An unreadable/corrupt file FAILS CLOSED (treated as killed). A missing file means
  "never killed" (first run).
- ``risk_ledger.json`` (same directory): written only by the main process.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import structlog
from pydantic import BaseModel, Field, ValidationError

from sigcup.core.clock import Clock, SystemClock
from sigcup.core.config import PROJECT_ROOT

log = structlog.get_logger(__name__)

HISTORY_MAX = 200


def resolve_state_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class HistoryEntry(BaseModel):
    ts: datetime
    action: str
    reason: str
    actor: str


class KillFile(BaseModel):
    """On-disk schema of the kill-switch state file."""

    killed: bool = False
    kill_reason: str = ""
    kill_actor: str = ""
    killed_at: datetime | None = None
    paused: bool = False
    pause_reason: str = ""
    paused_at: datetime | None = None
    disabled_bots: list[str] = Field(default_factory=list)
    disabled_strategies: list[str] = Field(default_factory=list)
    history: list[HistoryEntry] = Field(default_factory=list)


class RiskState:
    """Kill / pause / enable flags. In-memory flags flip FIRST, then the file is written,
    so a failing disk can never delay blocking new intents."""

    def __init__(self, path: str | Path, clock: Clock | None = None) -> None:
        self.path = resolve_state_path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self._clock = clock or SystemClock()
        self._mtime_ns: tuple[int, int, int] | None = None
        self._data = KillFile()
        self.load_error: str | None = None
        self._load()

    # ----------------------------------------------------------------- file I/O

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _read_file(self) -> KillFile:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return KillFile()
        except OSError as exc:
            return self._fail_closed(exc)
        try:
            data = KillFile.model_validate(json.loads(raw))
        except (ValueError, ValidationError) as exc:
            return self._fail_closed(exc)
        self.load_error = None
        return data

    def _fail_closed(self, exc: Exception) -> KillFile:
        """An unreadable state file means we cannot prove we are not killed."""
        self.load_error = f"kill state file unreadable: {exc.__class__.__name__}"
        log.critical("risk_state.unreadable", path=str(self.path))
        return KillFile(
            killed=True,
            kill_reason=self.load_error,
            kill_actor="auto:state_file",
            killed_at=self._clock.now(),
        )

    def _current_mtime(self) -> tuple[int, int, int] | None:
        """File signature (inode, mtime, size). Every write is an ``os.replace`` of a new
        file, so the inode changes even on filesystems with coarse mtimes."""
        try:
            st = self.path.stat()
        except OSError:
            return None
        return (st.st_ino, st.st_mtime_ns, st.st_size)

    def _load(self) -> None:
        self._data = self._read_file()
        self._mtime_ns = self._current_mtime()

    def refresh(self) -> bool:
        """Re-read the file if another process changed it. Returns True if the kill or
        pause flag changed (callers then publish Kill/Pause events)."""
        mtime = self._current_mtime()
        if mtime == self._mtime_ns:
            return False
        before = (self._data.killed, self._data.paused)
        self._load()
        return before != (self._data.killed, self._data.paused)

    def _mutate(self, fn: Callable[[KillFile], None], action: str, reason: str,
                actor: str) -> None:
        # In-memory first (the block must not wait on the disk).
        fn(self._data)
        entry = HistoryEntry(ts=self._clock.now(), action=action, reason=reason, actor=actor)
        try:
            with self._locked():
                disk = self._read_file()
                fn(disk)
                disk.history = [*disk.history, entry][-HISTORY_MAX:]
                _atomic_write(self.path, disk.model_dump_json(indent=2))
                self._data = disk
                self._mtime_ns = self._current_mtime()
        except OSError:
            log.critical("risk_state.write_failed", path=str(self.path), action=action)
            raise

    # ------------------------------------------------------------------ queries

    @property
    def killed(self) -> bool:
        return self._data.killed

    @property
    def kill_reason(self) -> str:
        return self._data.kill_reason

    @property
    def paused(self) -> bool:
        return self._data.paused

    @property
    def pause_reason(self) -> str:
        return self._data.pause_reason

    def is_bot_enabled(self, bot: str) -> bool:
        return bot not in self._data.disabled_bots

    def is_strategy_enabled(self, family: str) -> bool:
        return family not in self._data.disabled_strategies

    def as_dict(self) -> dict[str, Any]:
        return self._data.model_dump(mode="json")

    # ---------------------------------------------------------------- mutations

    def set_killed(self, reason: str, actor: str) -> None:
        now = self._clock.now()

        def fn(d: KillFile) -> None:
            if not d.killed:
                d.killed_at = now
            d.killed = True
            d.kill_reason = reason
            d.kill_actor = actor

        self._mutate(fn, "kill", reason, actor)

    def set_paused(self, reason: str, actor: str) -> None:
        now = self._clock.now()

        def fn(d: KillFile) -> None:
            if not d.paused:
                d.paused_at = now
            d.paused = True
            d.pause_reason = reason

        self._mutate(fn, "pause", reason, actor)

    def disable_bot(self, bot: str, reason: str, actor: str) -> None:
        def fn(d: KillFile) -> None:
            if bot not in d.disabled_bots:
                d.disabled_bots = [*d.disabled_bots, bot]

        self._mutate(fn, f"disable_bot:{bot}", reason, actor)

    def disable_strategy(self, family: str, reason: str, actor: str) -> None:
        def fn(d: KillFile) -> None:
            if family not in d.disabled_strategies:
                d.disabled_strategies = [*d.disabled_strategies, family]

        self._mutate(fn, f"disable_strategy:{family}", reason, actor)

    def enable_all(self, reason: str, actor: str) -> None:
        """Nate only (CLI / authenticated control API): clears kill, pause, and every
        runtime disable, recording the reason."""
        if not reason.strip():
            raise ValueError("re-enabling requires a reason")

        def fn(d: KillFile) -> None:
            d.killed = False
            d.kill_reason = ""
            d.kill_actor = ""
            d.killed_at = None
            d.paused = False
            d.pause_reason = ""
            d.paused_at = None
            d.disabled_bots = []
            d.disabled_strategies = []

        self._mutate(fn, "enable", reason, actor)


class LedgerFile(BaseModel):
    closed_spend: dict[str, float] = Field(default_factory=dict)  # "family|exchange"
    realized_pnl: float = 0.0
    daily_baseline_day: str | None = None
    daily_baseline_pnl: float | None = None


class Ledger:
    """Restart-safe accumulators. Single writer (main process)."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = resolve_state_path(path) if path is not None else None
        self.data = LedgerFile()
        if self.path is not None and self.path.exists():
            try:
                self.data = LedgerFile.model_validate_json(self.path.read_text("utf-8"))
            except (ValueError, ValidationError) as exc:
                # Losing the ledger would reset strategy budgets: refuse to start.
                raise RuntimeError(f"risk ledger unreadable at {self.path}") from exc

    @classmethod
    def beside(cls, kill_state_path: str | Path) -> Ledger:
        return cls(resolve_state_path(kill_state_path).with_name("risk_ledger.json"))

    def save(self) -> None:
        if self.path is not None:
            _atomic_write(self.path, self.data.model_dump_json(indent=2))

    def add_spend(self, family: str, exchange_id: str, amount: float) -> None:
        if amount == 0:
            return
        k = f"{family}|{exchange_id}"
        self.data.closed_spend[k] = self.data.closed_spend.get(k, 0.0) + amount
        self.save()

    def spend(self, family: str, exchange_id: str | None = None) -> float:
        if exchange_id is not None:
            return self.data.closed_spend.get(f"{family}|{exchange_id}", 0.0)
        prefix = f"{family}|"
        return sum(v for k, v in self.data.closed_spend.items() if k.startswith(prefix))

    def add_realized(self, amount: float) -> None:
        if amount == 0:
            return
        self.data.realized_pnl += amount
        self.save()

    def set_daily_baseline(self, day: str, pnl: float) -> None:
        self.data.daily_baseline_day = day
        self.data.daily_baseline_pnl = pnl
        self.save()
