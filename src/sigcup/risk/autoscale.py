"""Deterministic auto-scaler: scales strategy SIZE within a ceiling Nate approved.

No LLM anywhere in here. Every ``interval_s`` (15 min) it looks at the last 2 h of
sniper + catcher fills and the last 60 min of account P&L and picks one multiplier
``m`` that applies to every size knob at once:

- UP   ``m *= 1.25`` if fills >= 20 AND mean 5-min FV markout > 0 AND 60-min P&L > 0
       (and at least ``min_pnl_coverage_s`` of P&L history, so a fresh restart cannot
       scale up on a 2-minute window).
- DOWN ``m *= 0.5``  if any strategy's mean markout < -0.01 OR 60-min P&L < -1,000.
- otherwise HOLD.  DOWN wins over UP.

``m`` is clamped to ``[1.0, ceiling]``: the floor is the baseline (the limits the app
started with = Nate's 13:00 settings), the ceiling is ``ceiling_multiplier`` (default
1.0 = never above baseline until Nate approves; ``SIGCUP_AUTOSCALE_CEILING`` in ``.env``
or ``--autoscale-ceiling``; hard maximum ``HARD_MAX_CEILING``).

What scales (same ``m``): ``RiskLimits.max_capital_at_risk``, ``max_order_cost``,
``max_exchange_position_cost``, ``sniper_budget``, ``sniper_exchange_cap``; the sniper
and catcher ``StrategyConfig.budget`` / ``exchange_cap``; the catcher's
``per_order_notional``, ``resting_budget``, ``strategy_budget``, ``exchange_cap`` and
``capital_limit``. NEVER scaled: loss stops, min edges, D-delta, confidence/staleness,
kill triggers, the probe budget, ``max_shares``, ``capital_reserve``.

Live application: the RiskManager, the catcher and the sniper already re-read their
(frozen) config objects on every decision, so a change is an atomic swap of those
objects (``RiskManager.config = ...``, ``Catcher.set_config``, ``OpeningSniper.set_limits``)
built from the BASELINE copies (never compounding rounding). asyncio is single-threaded
and the swap never awaits, so a decision sees either the old or the new limits, never a
mix. Only NEW intents are affected; existing reservations and resting orders stay.

Kill or pause (bus event or the shared state file) -> immediate reset to 1.0 and no
scaling while blocked. A restart also starts at 1.0 (nothing is persisted).
"""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import structlog
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import ET, Clock
from sigcup.core.config import PROJECT_ROOT, RiskLimits
from sigcup.core.interfaces import FairValueProvider
from sigcup.core.models import AlertEvent, AlertLevel, Fill, KillEvent, PauseEvent, Side
from sigcup.risk.limits import RiskConfig, StrategyConfig

log = structlog.get_logger(__name__)

HARD_MAX_CEILING = 2.0
"""Nate approved up to 2.0x (option A, 2026-10-01). Anything above is refused at startup."""

SCALED_LIMIT_FIELDS: tuple[str, ...] = (
    "max_capital_at_risk",
    "max_order_cost",
    "max_exchange_position_cost",
    "sniper_budget",
    "sniper_exchange_cap",
)
SCALED_STRATEGIES: tuple[str, ...] = ("sniper", "sniper:sweep", "catcher")
SCALED_CATCHER_FIELDS: tuple[str, ...] = (
    "per_order_notional", "resting_budget", "strategy_budget", "exchange_cap",
)
EPS = 1e-9


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------


def _check_ceiling(v: float) -> float:
    if not math.isfinite(v) or v < 1.0 - EPS or v > HARD_MAX_CEILING + EPS:
        raise ValueError(f"autoscale ceiling must be between 1.0 and {HARD_MAX_CEILING} "
                         f"(Nate-approved maximum), got {v!r}")
    return float(v)


class AutoscaleConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    ceiling_multiplier: float = 1.0  # 1.0 = never above baseline (until Nate approves)
    interval_s: float = 900.0  # evaluate every 15 min
    poll_s: float = 1.0  # bus check cadence (kill/pause reset latency)
    sample_s: float = 15.0  # markout + P&L sampling, state-file check
    fills_window_s: float = 7_200.0  # fills counted over the last 2 h
    pnl_window_s: float = 3_600.0  # P&L change over the last 60 min
    min_pnl_coverage_s: float = 3_000.0  # need >= 50 min of P&L history to scale UP
    markout_horizon_s: float = 300.0  # 5-min FV markout
    markout_give_up_s: float = 300.0
    up_factor: float = 1.25
    down_factor: float = 0.5
    up_min_fills: int = 20
    down_markout: float = -0.01
    down_pnl: float = -1_000.0
    audit_dir: Path | None = PROJECT_ROOT / "reports"  # None: no audit file (mock/tests)

    @field_validator("ceiling_multiplier")
    @classmethod
    def _ceiling(cls, v: float) -> float:
        return _check_ceiling(v)


class _AutoscaleEnv(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"), env_file_encoding="utf-8", extra="ignore"
    )
    ceiling: float | None = Field(default=None, validation_alias=AliasChoices(
        "SIGCUP_AUTOSCALE_CEILING", "sigcup_autoscale_ceiling"))
    enabled: bool | None = Field(default=None, validation_alias=AliasChoices(
        "SIGCUP_AUTOSCALE_ENABLED", "sigcup_autoscale_enabled"))


def load_autoscale_config(*, cli_ceiling: float | None = None, cli_disabled: bool = False,
                          env_file: str | Path | None = PROJECT_ROOT / ".env",
                          **overrides: Any) -> AutoscaleConfig:
    """``.env`` / environment (``SIGCUP_AUTOSCALE_CEILING``, ``SIGCUP_AUTOSCALE_ENABLED``),
    then CLI flags (win). Raises ``ValueError`` on a ceiling outside [1.0, 2.0]."""
    env = _AutoscaleEnv(_env_file=str(env_file) if env_file is not None else None)
    data: dict[str, Any] = dict(overrides)
    if env.ceiling is not None:
        data["ceiling_multiplier"] = env.ceiling
    if env.enabled is not None:
        data["enabled"] = env.enabled
    if cli_ceiling is not None:
        data["ceiling_multiplier"] = cli_ceiling
    if cli_disabled:
        data["enabled"] = False
    return AutoscaleConfig(**data)


# --------------------------------------------------------------------------------------
# Pure scaling of the config objects
# --------------------------------------------------------------------------------------


BANKROLL_FIXED_FIELDS: frozenset[str] = frozenset({"max_order_cost"})
"""80% package (Nate 16:00): the 5,000 per-order cap is a hard cap, never scaled. Capital
at risk / per-exchange are bankroll-scaled by ``RiskLimits.scaled`` (their autoscaled
values only apply while the bankroll is unknown)."""


def scale_limits(base: RiskLimits, m: float) -> RiskLimits:
    fields = [f for f in SCALED_LIMIT_FIELDS
              if not (base.bankroll_mode and f in BANKROLL_FIXED_FIELDS)]
    return base.model_copy(update={f: getattr(base, f) * m for f in fields})


def scale_strategy(base: StrategyConfig, m: float) -> StrategyConfig:
    return base.model_copy(update={
        "budget": base.budget * m if base.budget is not None else None,
        "exchange_cap": base.exchange_cap * m if base.exchange_cap is not None else None,
    })


def scale_risk_config(base: RiskConfig, m: float) -> RiskConfig:
    strategies = dict(base.strategies)
    for name in SCALED_STRATEGIES:
        if name in strategies:
            strategies[name] = scale_strategy(strategies[name], m)
    return base.model_copy(update={"limits": scale_limits(base.limits, m),
                                   "strategies": strategies})


def scale_catcher_config(base: Any, m: float, limits: RiskLimits) -> Any:
    """``base``: a ``CatcherConfig``. The per-exchange cap never exceeds the (scaled)
    account per-exchange limit; ``capital_limit`` follows the scaled capital at risk."""
    cap = base.exchange_cap
    new_cap = None if cap is None else min(cap * m, limits.max_exchange_position_cost)
    return base.model_copy(update={
        "per_order_notional": base.per_order_notional * m,
        "resting_budget": base.resting_budget * m,
        "strategy_budget": (base.strategy_budget * m
                            if base.strategy_budget is not None else None),
        "exchange_cap": new_cap,
        "capital_limit": limits.max_capital_at_risk,
    })


def clamp(m: float, ceiling: float) -> float:
    return max(1.0, min(ceiling, m))


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FillRef:
    """One bot fill to measure: FV markout = FV(fill + 5 min) - ``ref_fv`` (side-relative)."""

    key: str
    strategy: str
    exchange_id: str
    side: Side
    executed_at: datetime
    ref_fv: float | None  # YES-terms fair value the order was priced at


FillSource = Callable[[], Iterable[FillRef]]


def sniper_fill_source(sniper: Any) -> FillSource:
    """Reads ``OpeningSniper.markouts.fills`` (``TrackedFill``: fill + FV at send)."""

    def refs() -> Iterable[FillRef]:
        for tf in list(sniper.markouts.fills):
            f: Fill = tf.fill
            yield FillRef(f.dedupe_key, "sniper", f.exchange_id, f.side, f.executed_at,
                          tf.fair_value)
    return refs


def catcher_fill_source(catcher: Any) -> FillSource:
    """Reads ``Catcher.markouts.fills`` (``TrackedCatch``: fill + FV at fill time)."""

    def refs() -> Iterable[FillRef]:
        for t in list(catcher.markouts.fills):
            f: Fill = t.fill
            yield FillRef(f.dedupe_key, "catcher", f.exchange_id, t.side, f.executed_at,
                          t.ref_fv)
    return refs


@dataclass
class _Tracked:
    ref: FillRef
    markout: float | None = None
    unmeasurable: bool = False


@dataclass(frozen=True)
class StrategyStats:
    strategy: str
    fills: int
    measured: int
    mean_markout: float | None


class FvMarkoutSampler:
    """5-minute markout of each fill on OUR fair value (the existing catcher logic,
    applied to every strategy). Sampled every ``sample_s``, so a markout is measured at
    most ``sample_s`` late."""

    def __init__(self, sources: Mapping[str, FillSource], fair_values: FairValueProvider,
                 *, horizon_s: float = 300.0, give_up_s: float = 300.0,
                 window_s: float = 7_200.0) -> None:
        self._sources = dict(sources)
        self._fv = fair_values
        self.horizon = timedelta(seconds=horizon_s)
        self.give_up = timedelta(seconds=give_up_s)
        self.window = timedelta(seconds=window_s)
        self.tracked: dict[str, _Tracked] = {}

    def sample(self, now: datetime) -> None:
        oldest = now - self.window - self.horizon - self.give_up
        for src in self._sources.values():
            for ref in src():
                if ref.key not in self.tracked and ref.executed_at >= oldest:
                    self.tracked[ref.key] = _Tracked(ref)
        for key in [k for k, t in self.tracked.items() if t.ref.executed_at < oldest]:
            del self.tracked[key]
        for t in self.tracked.values():
            if t.markout is not None or t.unmeasurable:
                continue
            due = t.ref.executed_at + self.horizon
            if now < due:
                continue
            fv = self._fv.get(t.ref.exchange_id)
            if t.ref.ref_fv is None or not math.isfinite(t.ref.ref_fv):
                t.unmeasurable = True
                continue
            if fv is None or not math.isfinite(fv.p):
                if now >= due + self.give_up:
                    t.unmeasurable = True
                continue
            move = fv.p - t.ref.ref_fv
            t.markout = move if t.ref.side is Side.YES else -move

    def stats(self, now: datetime) -> dict[str, StrategyStats]:
        since = now - self.window
        out: dict[str, StrategyStats] = {}
        for name in self._sources:
            rows = [t for t in self.tracked.values()
                    if t.ref.strategy == name and t.ref.executed_at >= since]
            m = [t.markout for t in rows if t.markout is not None]
            out[name] = StrategyStats(name, len(rows), len(m),
                                      sum(m) / len(m) if m else None)
        return out

    def all_markouts(self, now: datetime) -> list[float]:
        since = now - self.window
        return [t.markout for t in self.tracked.values()
                if t.markout is not None and t.ref.executed_at >= since]


class PnlHistory:
    """Account P&L (realized + mark-to-market, from the LossGuard) sampled over time."""

    def __init__(self, window_s: float = 3_600.0) -> None:
        self.window = timedelta(seconds=window_s)
        self.points: deque[tuple[datetime, float]] = deque()

    def add(self, now: datetime, total: float | None) -> None:
        if total is None or not math.isfinite(total):
            return
        self.points.append((now, total))
        while self.points and self.points[0][0] < now - self.window:
            self.points.popleft()

    def change(self) -> tuple[float | None, float]:
        """(P&L now - P&L at the start of the window, seconds of history covered)."""
        if not self.points:
            return None, 0.0
        (t0, v0), (t1, v1) = self.points[0], self.points[-1]
        return v1 - v0, (t1 - t0).total_seconds()


@dataclass(frozen=True)
class Metrics:
    per_strategy: Mapping[str, StrategyStats]
    mean_markout: float | None  # over every measured fill (all strategies)
    pnl_change: float | None
    pnl_coverage_s: float

    @property
    def fills(self) -> int:
        return sum(s.fills for s in self.per_strategy.values())

    def summary(self) -> str:
        mk = f"{self.mean_markout * 100:+.1f}c" if self.mean_markout is not None else "n/a"
        pnl = f"{self.pnl_change:+,.0f}" if self.pnl_change is not None else "n/a"
        per = ", ".join(
            f"{s.strategy} {s.fills} fills"
            + (f" {s.mean_markout * 100:+.1f}c" if s.mean_markout is not None else "")
            for s in self.per_strategy.values())
        return (f"{self.fills} fills, markout {mk}, P&L {pnl} last hour"
                + (f" ({per})" if per else ""))

    def as_dict(self) -> dict[str, Any]:
        return {
            "fills": self.fills,
            "mean_markout": self.mean_markout,
            "pnl_change_60m": self.pnl_change,
            "pnl_coverage_s": round(self.pnl_coverage_s, 1),
            "per_strategy": {k: {"fills": v.fills, "measured": v.measured,
                                 "mean_markout": v.mean_markout}
                             for k, v in self.per_strategy.items()},
        }


def decide(metrics: Metrics, cfg: AutoscaleConfig) -> tuple[float, str]:
    """(factor, reason). factor is ``down_factor``, ``up_factor`` or 1.0 (hold)."""
    bad = [s for s in metrics.per_strategy.values()
           if s.mean_markout is not None and s.mean_markout < cfg.down_markout]
    pnl = metrics.pnl_change
    down: list[str] = []
    if bad:
        down.append("markout " + ", ".join(
            f"{s.strategy} {s.mean_markout * 100:+.1f}c" for s in bad if s.mean_markout
            is not None) + f" < {cfg.down_markout * 100:+.1f}c")
    if pnl is not None and pnl < cfg.down_pnl:
        down.append(f"P&L {pnl:+,.0f} < {cfg.down_pnl:+,.0f} last hour")
    if down:
        return cfg.down_factor, "; ".join(down)
    mk = metrics.mean_markout
    if (metrics.fills >= cfg.up_min_fills and mk is not None and mk > 0
            and pnl is not None and pnl > 0
            and metrics.pnl_coverage_s >= cfg.min_pnl_coverage_s - EPS):
        return cfg.up_factor, "all UP conditions met"
    return 1.0, "hold"


# --------------------------------------------------------------------------------------
# The scaler
# --------------------------------------------------------------------------------------


class _Manager(Protocol):
    config: RiskConfig


class _State(Protocol):
    def refresh(self) -> bool: ...

    @property
    def killed(self) -> bool: ...

    @property
    def paused(self) -> bool: ...


@dataclass
class ScaleChange:
    at: datetime
    old: float
    new: float
    factor: float
    reason: str


@dataclass
class _Baseline:
    risk: RiskConfig
    catcher: Any | None
    sniper_limits: RiskLimits | None


def fmt_mult(m: float) -> str:
    return f"{m:.2f}".rstrip("0").rstrip(".") + "x" if m != int(m) else f"{m:.1f}x"


@dataclass
class AutoScaler:
    """Owns the multiplier; swaps the live config objects. See module docstring."""

    cfg: AutoscaleConfig
    manager: _Manager
    state: _State
    clock: Clock
    fair_values: FairValueProvider
    pnl_total: Callable[[], float | None]
    catcher: Any | None = None  # bots.catcher.Catcher (needs .cfg, .set_config, .markouts)
    sniper: Any | None = None  # bots.sniper.OpeningSniper (.limits, .set_limits, .markouts)
    bus: EventBus | None = None
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep

    multiplier: float = 1.0
    changes: list[ScaleChange] = field(default_factory=list)
    last_eval_at: datetime | None = None
    last_decision: str = ""
    last_metrics: Metrics | None = None

    def __post_init__(self) -> None:
        self.base = _Baseline(
            risk=self.manager.config,
            catcher=self.catcher.cfg if self.catcher is not None else None,
            sniper_limits=self.sniper.limits if self.sniper is not None else None,
        )
        sources: dict[str, FillSource] = {}
        if self.sniper is not None:
            sources["sniper"] = sniper_fill_source(self.sniper)
        if self.catcher is not None:
            sources["catcher"] = catcher_fill_source(self.catcher)
        self.sampler = FvMarkoutSampler(
            sources, self.fair_values, horizon_s=self.cfg.markout_horizon_s,
            give_up_s=self.cfg.markout_give_up_s, window_s=self.cfg.fills_window_s)
        self.pnl = PnlHistory(self.cfg.pnl_window_s)
        self._sub: Subscription | None = (
            self.bus.subscribe(KillEvent, PauseEvent, name="autoscale")
            if self.bus is not None else None)
        self._next_eval = self.clock.now() + timedelta(seconds=self.cfg.interval_s)
        self._next_sample = self.clock.now()

    # ------------------------------------------------------------- application

    def _apply(self, m: float) -> None:
        """Atomic swap (no await) of every live config object, built from the baseline."""
        risk = scale_risk_config(self.base.risk, m)
        self.manager.config = risk
        if self.catcher is not None and self.base.catcher is not None:
            self.catcher.set_config(scale_catcher_config(self.base.catcher, m, risk.limits))
        if self.sniper is not None and self.base.sniper_limits is not None:
            self.sniper.set_limits(scale_limits(self.base.sniper_limits, m))

    def blocked(self) -> str | None:
        with contextlib.suppress(OSError):
            self.state.refresh()
        if self.state.killed:
            return "kill switch engaged"
        if self.state.paused:
            return "trading paused"
        return None

    def set_multiplier(self, target: float, *, factor: float, reason: str,
                       metrics: Metrics | None = None) -> bool:
        new = clamp(target, self.cfg.ceiling_multiplier)
        old = self.multiplier
        if abs(new - old) < EPS:
            return False
        self._apply(new)
        self.multiplier = new
        now = self.clock.now()
        self.changes.append(ScaleChange(now, old, new, factor, reason))
        self._announce(now, old, new, factor, reason, metrics)
        return True

    def reset(self, reason: str) -> bool:
        """Back to baseline (kill/pause). Idempotent."""
        return self.set_multiplier(1.0, factor=1.0 / self.multiplier if self.multiplier else 1.0,
                                   reason=f"reset to baseline: {reason}")

    def _limits_line(self) -> str:
        risk = self.manager.config
        lim = risk.limits
        parts = [f"capital at risk {lim.max_capital_at_risk:,.0f}",
                 f"max order {lim.max_order_cost:,.0f}",
                 f"per-exchange {lim.max_exchange_position_cost:,.0f}"]
        for name in SCALED_STRATEGIES:
            s = risk.strategies.get(name)
            if s is not None and s.budget is not None:
                parts.append(f"{name} budget {s.budget:,.0f}")
        if self.catcher is not None:
            parts.append(f"catcher per order {self.catcher.cfg.per_order_notional:,.0f}, "
                         f"resting {self.catcher.cfg.resting_budget:,.0f}")
        return "; ".join(parts)

    def _announce(self, now: datetime, old: float, new: float, factor: float, reason: str,
                  metrics: Metrics | None) -> None:
        ceiling = self.cfg.ceiling_multiplier
        log.warning("autoscale.change", old=old, new=new, factor=factor, reason=reason,
                    ceiling=ceiling, metrics=metrics.as_dict() if metrics else None,
                    limits=self._limits_line())
        direction = f"x{factor:g}" if not reason.startswith("reset") else "reset"
        why = f"{metrics.summary()}" if metrics is not None else reason
        title = (f"Auto-scaler: catcher/sniper size {direction} -> now {fmt_mult(new)} "
                 f"baseline (ceiling {fmt_mult(ceiling)})")
        body = f"Reason: {why}" + (f" [{reason}]" if metrics is not None else "")
        body += f"\nLimits now: {self._limits_line()}. Loss stops unchanged."
        if self.bus is not None:
            self.bus.publish_nowait(AlertEvent(level=AlertLevel.INFO, title=title, body=body))
        self._audit(now, old, new, why if metrics is None else f"{why} [{reason}]")

    def _audit(self, now: datetime, old: float, new: float, reason: str) -> None:
        if self.cfg.audit_dir is None:
            return
        et = now.astimezone(ET)
        path = self.cfg.audit_dir / f"autoscale-log-{et.date().isoformat()}.md"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            new_file = not path.exists()
            with path.open("a", encoding="utf-8") as fh:
                if new_file:
                    fh.write(f"# Auto-scaler Log, {et.date().isoformat()}\n\n"
                             "Every automatic size change (deterministic rules, "
                             "risk/autoscale.py). Ceiling approved by Nate; loss stops, "
                             "min edges, D-delta and kill triggers are never scaled.\n\n"
                             "| Time (ET) | Multiplier | Ceiling | Reason | Limits after |\n"
                             "|---|---|---|---|---|\n")
                fh.write(f"| {et.strftime('%H:%M:%S')} | {fmt_mult(old)} -> {fmt_mult(new)} "
                         f"| {fmt_mult(self.cfg.ceiling_multiplier)} | "
                         f"{reason.replace('|', '/')} | {self._limits_line()} |\n")
        except OSError:
            log.exception("autoscale.audit_write_failed", path=str(path))

    # ------------------------------------------------------------- evaluation

    def metrics(self, now: datetime) -> Metrics:
        per = self.sampler.stats(now)
        allm = self.sampler.all_markouts(now)
        pnl, cov = self.pnl.change()
        return Metrics(per, sum(allm) / len(allm) if allm else None, pnl, cov)

    def sample(self, now: datetime) -> None:
        self.sampler.sample(now)
        try:
            total = self.pnl_total()
        except Exception:
            log.exception("autoscale.pnl_read_failed")
            total = None
        self.pnl.add(now, total)

    def evaluate(self, now: datetime | None = None) -> float:
        """One 15-min decision. Returns the multiplier after it."""
        now = now or self.clock.now()
        self.sample(now)
        self.last_eval_at = now
        blocked = self.blocked()
        if blocked is not None:
            self.reset(blocked)
            self.last_decision = f"blocked ({blocked})"
            log.info("autoscale.blocked", reason=blocked, multiplier=self.multiplier)
            return self.multiplier
        m = self.metrics(now)
        self.last_metrics = m
        factor, reason = decide(m, self.cfg)
        self.last_decision = reason
        if factor == 1.0:
            log.info("autoscale.hold", multiplier=self.multiplier, metrics=m.as_dict())
            return self.multiplier
        changed = self.set_multiplier(self.multiplier * factor, factor=factor, reason=reason,
                                      metrics=m)
        if not changed:
            log.info("autoscale.clamped", multiplier=self.multiplier, factor=factor,
                     ceiling=self.cfg.ceiling_multiplier, reason=reason, metrics=m.as_dict())
        return self.multiplier

    def handle_event(self, event: object) -> None:
        if isinstance(event, KillEvent) and event.active:
            self._blocked_reset(f"kill switch ({event.reason})")
        elif isinstance(event, PauseEvent) and event.active:
            self._blocked_reset(f"pause ({event.reason})")

    def _blocked_reset(self, reason: str) -> None:
        """Reset to baseline and restart the 15-min clock: no scaling decision until a
        full interval after the last kill/pause (then only if no longer blocked)."""
        self.reset(reason)
        self._next_eval = self.clock.now() + timedelta(seconds=self.cfg.interval_s)

    def poll(self, now: datetime | None = None) -> None:
        """One loop iteration: kill/pause events first, then sampling, then evaluation."""
        now = now or self.clock.now()
        if self._sub is not None:
            while (ev := self._sub.get_nowait()) is not None:
                self.handle_event(ev)
        if now >= self._next_sample:
            self._next_sample = now + timedelta(seconds=self.cfg.sample_s)
            blocked = self.blocked()
            if blocked is not None:
                self._blocked_reset(blocked)
            self.sample(now)
        if now >= self._next_eval:
            self._next_eval = now + timedelta(seconds=self.cfg.interval_s)
            self.evaluate(now)

    async def run(self) -> None:
        log.info("autoscale.start", ceiling=self.cfg.ceiling_multiplier,
                 interval_s=self.cfg.interval_s, enabled=self.cfg.enabled)
        try:
            while True:
                try:
                    self.poll()
                except Exception:
                    # Fail safe: an unexpected error puts every size back to baseline.
                    log.exception("autoscale.error")
                    with contextlib.suppress(Exception):
                        self.reset("auto-scaler error")
                await self.sleep(self.cfg.poll_s)
        finally:
            if self._sub is not None:
                self._sub.close()

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.cfg.enabled,
            "multiplier": round(self.multiplier, 4),
            "ceiling": self.cfg.ceiling_multiplier,
            "last_eval_at": self.last_eval_at.isoformat() if self.last_eval_at else None,
            "next_eval_at": self._next_eval.isoformat(),
            "last_decision": self.last_decision,
            "last_metrics": self.last_metrics.as_dict() if self.last_metrics else None,
            "changes": len(self.changes),
        }
