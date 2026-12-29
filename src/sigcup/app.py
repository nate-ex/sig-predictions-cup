"""The runnable trading application: wires every component into one supervised process.

    python -m sigcup.app --mock --paper              # against the local mock server
    python -m sigcup.app --live --paper              # live SIG data, orders paper-logged
    python -m sigcup.app --live --live-trading --live-strategies sniper,probe   # GO-LIVE
    python -m sigcup.app --live --live-trading --live-strategies sniper,probe,catcher \
        --bots sniper,catcher --sniper-until 23:59 --sniper-interval 10  # + catcher quotes
    python -m sigcup.app --live --live-trading --live-strategies sniper,probe,catcher,recycler \
        --bots sniper,catcher,recycler ...  # + recycler (closing sells at/above fair)
    ... --live-strategies ...,newmkt,mm --bots ...,newmkt,mm  # + new-market sniper (EXTRA5)
        # and market maker (EXTRA8)
    ... --live-strategies ...,bucket --bots ...,bucket  # + sweep buckets (EXTRA4)

Startup order (each step logs ``app.step``):
  logging -> storage (DB down = buffered) -> bootstrap SIG (ops key) -> universe + mapping
  -> one SigHttp/SigClient per key (api calls -> storage + ApiHealth) -> bus consumers
  (alerts, recorder, logger) -> REST seed (bulk prices now; orderbooks paced in the
  background on the logger key) -> fair values -> risk stack (RiskManager, ExposureBook,
  Executor, per-key RiskGatedExecutors, KillSwitch; LIVE only: startup cancel-all;
  Reconciler bootstrap + SIG P&L cross-check; LossGuard; control API) -> realtime (logger
  key) -> external feeds -> leaderboard, clock drift, health, heartbeat -> bots.

SIG keys (one per role; SIG rate limits are per key, Nate ~14:40 ET):
  sniper: SNIPER + OPS + EXTRA4 | catcher: PROBES + EXTRA1 (own pacer each) | probes:
  PROBES | recycler: EXTRA2 (else SNIPER) | realtime token, quote refresh: LOGGER |
  REST book seeding (startup, full AND single-market resyncs): a POOL of read keys,
  EXTRA3 + EXTRA6 + EXTRA7 + LOGGER, each paced at its own 70/min (else LOGGER alone) |
  new-market sniper (``--bots newmkt``): EXTRA5 only | market maker (``--bots mm``):
  EXTRA8 only (no fallback to another bot's key for either) | sweep buckets (``--bots
  bucket``): EXTRA4 only (then the sniper no longer uses EXTRA4) |
  arb (--arb): EXTRA3 writes (else LOGGER) | news guard cancels (--news-guard): LOGGER +
  EXTRA3 (see ``sigcup.app_wiring`` for the write-rate math) |
  bootstrap, universe, reconciliation, P&L, leaderboard: OPS. ``AppOptions.keys``
  (``KeyAssignment``) configures it. Every EXTRA key is verified at startup with one
  ``GET /account`` (must be OUR account); a missing or failing extra key is dropped
  (alert) and its role falls back to the old assignment.

Safety:
- Execution mode is PAPER unless ``--live-trading`` AND the strategy is listed in
  ``--live-strategies`` (``RiskConfig.mode_for``). The mode is logged loudly at startup.
- Bots get only ``RiskGatedExecutor`` gateways. Write clients come from
  ``sigcup.execution.factory`` (this module never imports the SIG write module).
- Every background task runs under ``Supervisor``: a crash is logged, raises a CRITICAL
  alert and is restarted with backoff. A crash in a risk-path task also PAUSES trading
  (risk-reducing; Nate re-enables with ``sigcup enable``).
- One process per state dir (``InstanceLock``). A PAPER run against live SIG uses its own
  state dir (``data/paper/``), has NO executor write clients, and its AUTOMATIC kill
  triggers block only itself (``LocalOnlyKill``: no account-wide cancel-all of the live
  process's orders). Explicit kills (control API, ``sigcup kill``) always cancel.
- Realtime token failure at startup degrades to REST fill polling + background retry.
- Shutdown first DRAINS the executor: new orders are rejected (``shutting_down``) and the
  app waits (``drain_timeout_s``, default 60 s) until no order request is in flight, so
  every sent order's ack is recorded before the process exits (incident 18:56 10-01).
  Then the bots get ``bot_stop_grace_s`` (5 s) for their own wind-down before they are
  stopped hard, and a LIVE process sends ONE cancel-all per key (``shutdown_cancel_all``,
  ``--no-shutdown-cancel-all`` to skip; 2026-10-03: the bots' one-write-per-order
  wind-down of ~700 resting orders outlasted compose's 150 s grace, so every stop was a
  SIGKILL). A LIVE start cancels every open order before reconciliation and bots (a
  crash leaves them). ``sigcup kill`` stops AND blocks.
- Startup phases are timed: ``app.startup_phase`` per phase and an ``app.startup_timing``
  summary (seconds since start) at "started", "books_seeded" and the first accepted
  order ("first_order", "first_order:<key>"); also in ``/status`` "startup".
- A LIVE start inherits the previous process's in-flight order rows (pending/sent/
  unknown, created within ``inherit_window_s``) into the Reconciler BEFORE the startup
  reconciliation closes stale rows: a late fill / late resting order of theirs is
  adopted with a WARN instead of tripping the kill (``ops/reconcile.py``).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import json
import logging
import os
import signal
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
import structlog
from pydantic import BaseModel, SecretStr

from sigcup.app_adapters import (
    BookMarkSource,
    BookSeeder,
    BookSeederPool,
    ExposureFeeder,
    QuoteCache,
    RestFillPoller,
    SigProbeReader,
    candidate_sink,
    fetch_universe,
    heartbeat_snapshot_fn,
    make_limiter,
    probe_result_saver,
    realtime_token_minter,
)
from sigcup.app_wiring import (
    WIRED_STRATEGIES,
    WiredModules,
    WiringOptions,
    add_wiring_args,
    start_intel,
    start_thinness,
    start_wired_bots,
    thinness_table,
    wired_status,
    wiring_from_args,
    with_wired_strategies,
)
from sigcup.bots.catcher import Catcher, CatcherConfig
from sigcup.bots.catcher import RiskCaps as CatcherRiskCaps
from sigcup.bots.logger import QuoteLogger
from sigcup.bots.market_maker import (
    MarketMaker,
    MMConfig,
    build_market_maker,
    resting_from_exposure,
)
from sigcup.bots.new_markets import (
    DEFAULT_INBOX,
    NewMarketConfig,
    NewMarketSniper,
    build_new_market_sniper,
    telegram_command,
)
from sigcup.bots.probes import ProbeConfig, ProbesBot
from sigcup.bots.recycler import RECYCLER_RESTART_ONLY, Recycler, RecyclerConfig
from sigcup.bots.sniper import OpeningSniper, SniperConfig
from sigcup.bots.sweep_buckets import (
    BUCKET_RESTART_ONLY,
    DEFAULT_FORECAST_PATH,
    MANUAL_FILE,
    BucketConfig,
    SweepBuckets,
    start_sweep_buckets,
)
from sigcup.clients.external_common import ExternalContract, load_contracts
from sigcup.clients.external_feeds import KALSHI_JSON, POLY_JSON, ExternalFeeds, discover_all
from sigcup.clients.realtime_protocol import ResyncReason
from sigcup.clients.sig_client import SigClient, SigContext, SigHttp, bootstrap, is_transient
from sigcup.clients.sig_realtime import BookCache, SigRealtime
from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import ET, OPEN_AT, Clock, SystemClock
from sigcup.core.config import (
    LIMITS_RESTART_ONLY,
    PROJECT_ROOT,
    RiskLimits,
    Settings,
    load_settings,
)
from sigcup.core.interfaces import Storage as StorageProtocol
from sigcup.core.logging import configure_logging
from sigcup.core.models import (
    EXTRA_KEYS,
    AlertEvent,
    AlertLevel,
    BookUpdate,
    CollateralChangeEvent,
    Event,
    ExecMode,
    ExternalQuoteEvent,
    Fill,
    KeyName,
    KillEvent,
    MappingStatus,
    OrderBook,
    OrderRecordEvent,
    OrderStatus,
    OrderUpdateEvent,
    PauseEvent,
    ResyncRequired,
    SettlementEvent,
    Source,
    Trade,
    ViolationEvent,
)
from sigcup.core.ratelimit import AccountBudget, Kind
from sigcup.data.mapping import MappingTable
from sigcup.data.priority_books import AppTuning, PriorityBookRefresher
from sigcup.data.storage import MemoryStorage, Storage
from sigcup.data.trade_poller import RestTradePoller, TradePollConfig
from sigcup.data.universe import Universe
from sigcup.execution.executor import Executor
from sigcup.execution.factory import build_write_clients
from sigcup.fairvalue.engine import FairValueEngine
from sigcup.ops.alerts import AlertDispatcher, AlertRouter, Heartbeat, build_halt_nagger
from sigcup.ops.control_api import control_token_from_env, create_app, serve
from sigcup.ops.health import ApiHealth, ClockDriftMonitor, HealthMonitor, chain_api_hooks
from sigcup.ops.kill_switch import ConsecutiveUnknownMonitor, KillSwitch, build_kill_clients
from sigcup.ops.leaderboard import LeaderboardSnapshotter
from sigcup.ops.position_poll import PositionPollConfig, PositionPoller, SilentFeedFillPoller
from sigcup.ops.reconcile import Reconciler
from sigcup.ops.runtime_tuning import OVERRIDES_FILE, RuntimeTuner, TuneTarget
from sigcup.ops.telegram import TelegramClient
from sigcup.risk.autoscale import AutoscaleConfig, AutoScaler, load_autoscale_config
from sigcup.risk.exposure import ExposureBook
from sigcup.risk.gateway import RiskGatedExecutor
from sigcup.risk.limits import DEFAULT_STRATEGIES, risk_config_from_settings
from sigcup.risk.loss import LossGuard, LossMonitor
from sigcup.risk.manager import RiskManager
from sigcup.risk.state import Ledger, RiskState, resolve_state_path

# Recycler "premium" mode only (Nate 15:20: >= fair + 4 pts). The default mode is now
# take-profit (Nate ~evening 10-01, bots/recycler.py); --recycler-mode premium restores.
LIVE_RECYCLER_PREMIUM = 0.04
log = structlog.get_logger(__name__)

Target = Literal["live", "mock"]
MOCK_BASE_URL = "http://127.0.0.1:8099/api/v1"
MOCK_KEYS = {k: f"mock-{k.value}" for k in KeyName}
LIVE_STATE_FILE = str(Settings.model_fields["kill_switch_state_file"].default)
DEFAULT_MAPPING = PROJECT_ROOT / "data" / "mappings" / "race_map.csv"
DEFAULT_SNIPER_REPORT = PROJECT_ROOT / "reports" / "sniper-report-2026-10-01.md"

# Events persisted by the generic recorder. Everything else is written by its owner
# (logger: books/trades/fills; FV engine: fair values; risk/executor: intents,
# decisions, orders; kill switch: kills) so nothing is stored twice.
RECORDED_EVENTS: tuple[type[Event], ...] = (
    ExternalQuoteEvent,
    AlertEvent,
    PauseEvent,
    ResyncRequired,
    SettlementEvent,
    ViolationEvent,
    OrderUpdateEvent,
    CollateralChangeEvent,
)


# --------------------------------------------------------------------------------------
# Options
# --------------------------------------------------------------------------------------


# Share of the in-app account READ budget the book-seeding pool may offer (the rest is
# headroom for reconciliation, balance, quotes and the leaderboard).
SEED_BUDGET_SHARE = 0.9


@dataclass(frozen=True)
class KeyAssignment:
    """Which SIG key(s) each role uses, in preference order. Keys that are not set in
    .env or failed the startup check are skipped, so every role degrades to the old
    (pre-extra-key) assignment.

    catcher    every usable key is a write lane; the first is ``CatcherConfig.key``.
    recycler   the first usable key.
    book_seed  EVERY usable key: the REST orderbook seeding pool (startup seed, full and
               single-market resyncs), each key paced at ``seed_reads_per_min``; with the
               account budget on, the pool as a whole is paced under it instead.
    sniper     every usable key (the sniper alternates batches across them).
    newmkt     the first usable key: the new-market sniper's reads AND writes.
    mm         every usable key is a market-maker write lane.
    bucket     every usable key is a sweep-bucket write lane (EXTRA4; with ``--bots
               bucket`` the sniper stops using it).
    newmkt/mm never fall back to another bot's key (one key per bot): no usable key ->
    the bot is not started (CRITICAL alert).
    """

    catcher: tuple[KeyName, ...] = (KeyName.PROBES, KeyName.EXTRA1)
    recycler: tuple[KeyName, ...] = (KeyName.EXTRA2, KeyName.SNIPER)
    book_seed: tuple[KeyName, ...] = (KeyName.EXTRA3, KeyName.EXTRA6, KeyName.EXTRA7,
                                      KeyName.LOGGER)
    sniper: tuple[KeyName, ...] = (KeyName.SNIPER, KeyName.OPS, KeyName.EXTRA4)
    newmkt: tuple[KeyName, ...] = (KeyName.EXTRA5,)
    mm: tuple[KeyName, ...] = (KeyName.EXTRA8,)
    bucket: tuple[KeyName, ...] = (KeyName.EXTRA4,)


@dataclass
class AppOptions:
    """Everything that differs between live, mock, tests and the smoke run.

    ``None`` for a feature flag means "default for the target" (live: on, mock: off for
    realtime/external feeds/NTP, since the mock has no websocket and tests inject quotes).
    """

    target: Target = "live"
    mode: ExecMode = ExecMode.PAPER  # global master switch
    live_strategies: frozenset[str] = frozenset()  # families allowed LIVE (needs mode LIVE)
    bots: frozenset[str] = frozenset({"sniper", "probes"})
    run_p0: bool = False
    realtime: bool | None = None
    external_feeds: bool | None = None
    clock_monitor: bool | None = None
    rest_fill_poll_s: float | None = None  # None: 2 s when realtime is off, else disabled
    control_api: bool = True
    telegram: bool = True
    heartbeat: bool = True
    leaderboard: bool = True
    reconcile: bool = True
    storage: Literal["postgres", "memory"] = "postgres"
    mapping: MappingTable | None = None
    mapping_path: Path = DEFAULT_MAPPING
    contracts: Sequence[ExternalContract] | None = None
    open_at: datetime = OPEN_AT
    sniper_config: SniperConfig | None = None
    probe_config: ProbeConfig | None = None
    catcher_config: CatcherConfig | None = None
    recycler_config: RecyclerConfig | None = None
    # New-market sniper (``--bots newmkt``). None = defaults (see ``_start_new_markets``).
    newmkt_config: NewMarketConfig | None = None
    newmkt_auto_verify: bool = True  # still OFF whenever "newmkt" is not LIVE
    newmkt_contract_source: Any = None  # tests inject; None = cached files + rediscovery
    newmkt_quote_source: Any = None  # tests inject; None = live Kalshi/Polymarket reads
    # Market maker (``--bots mm``). None = the approved small start (``MM_START``).
    mm_config: MMConfig | None = None
    # Sweep buckets (``--bots bucket``). None = defaults (bots/sweep_buckets.py).
    bucket_config: BucketConfig | None = None
    sniper_report_path: Path | None = DEFAULT_SNIPER_REPORT
    force_bots: bool = False  # run bots even if their window has passed
    reads_per_min: float = 80.0
    # Account-wide SIG budget shared by every key (core.ratelimit.AccountBudget; targets
    # in Settings.sig_account_* / sig_external_*). None = on for live, off for the mock
    # (tests would crawl at 62 reads/min); tests pass True to exercise it.
    account_budget: bool | None = None
    seed_reads_per_min: float = 70.0  # per key in the seeding pool (account budget caps the sum)
    seed_workers_per_key: int = 5  # reads in flight per key (SIG p50 ~5 s)
    seed_books: bool = True
    loss_tick_s: float = 10.0
    reconcile_interval_s: float = 300.0
    # Fast position poll (ops/position_poll.py, 2026-10-03): positions every ~25 s at
    # HIGH read priority; a mismatch with the ExposureBook triggers reconciliation at
    # once; the recycler re-confirms with it. Plus the REST fill read while the feed is
    # connected but silent. None = on for live (needs reconciliation), off otherwise.
    position_poll: bool | None = None
    position_poll_config: PositionPollConfig | None = None
    transport: httpx.AsyncBaseTransport | None = None
    clock: Clock | None = None
    install_signal_handlers: bool = True
    # read_only: NO write clients at all (executor and kill switch get none). For the live
    # smoke run: even an automatic kill (clock drift, recon drift) cannot send a cancel.
    read_only: bool = False
    startup_cancel_timeout_s: float = 60.0
    # Graceful drain on SIGTERM/SIGINT: max wait for in-flight order requests (compose
    # stop_grace_period must exceed this plus the rest of shutdown).
    drain_timeout_s: float = 60.0
    # Fast restart (2026-10-03). After the drain, bot tasks get ``bot_stop_grace_s`` for
    # their own paced wind-down (one cancel write per order: ~700 resting orders took
    # far longer than compose's 150 s grace, so Docker SIGKILLed every stop), then they
    # are cancelled hard. LIVE (``shutdown_cancel_all``): ONE cancel-all per key then
    # takes every resting order off in seconds (risk-reducing; the startup cancel-all
    # did the same on the next start anyway). False = leave orders resting on stop.
    bot_stop_grace_s: float = 5.0
    shutdown_cancel_all: bool = True
    shutdown_cancel_timeout_s: float = 20.0
    # Startup inheritance of the previous process's in-flight orders (LIVE): rows created
    # within ``inherit_window_s`` before start; they explain drift / re-adopt open orders
    # for ``inherit_ttl_s`` after start, then normal kill rules apply.
    inherit_window_s: float = 300.0
    inherit_ttl_s: float = 600.0
    # Realtime token mint at startup: attempts before falling back to REST fill polling
    # (``fallback_fill_poll_s``) with a background retry every ``realtime_retry_s``.
    realtime_start_attempts: int = 3
    realtime_retry_s: float = 60.0
    fallback_fill_poll_s: float = 10.0
    # With realtime on, the initial-subscribe resync seeds every book (after the channels
    # are joined, as the docs require); the app seeds itself only if that has not been
    # requested within this many seconds (or realtime failed to start).
    initial_seed_wait_s: float = 60.0
    # 10 s, was 60 (Nate 10-02 ~10:20 ET): 3 bulk reads cover all exchanges; a price jump
    # is what tells the trade poller and book refresh where to look while the feed is silent.
    quote_refresh_s: float = 10.0
    # REST trade-tape fallback while SIG's Realtime is connected but silent or lagging
    # (data/trade_poller.py; 2026-10-02 outage). None = defaults: on, 12 LOW-priority
    # reads a minute, books not refreshed. Only runs with realtime enabled.
    trade_poll: TradePollConfig | None = None
    # Deterministic size auto-scaler (risk/autoscale.py). None = off (tests, default).
    autoscale: AutoscaleConfig | None = None
    # Command line that started this process; written to ``sigcup-app.cmd`` beside the
    # lock so ``sigcup watchdog`` can restart the app identically. None = not written.
    launch_cmd: Sequence[str] | None = None
    # SIG key per role (see KeyAssignment) + the startup GET /account check of EXTRA keys.
    keys: KeyAssignment = field(default_factory=KeyAssignment)
    verify_extra_keys: bool = True
    # An extra key whose check fails TRANSIENTLY (timeout / network / 429 / 5xx) is
    # re-checked after each of these waits before it is dropped; no new round starts
    # once the whole check has taken ``extra_key_retry_budget_s`` (bounds startup).
    extra_key_retry_delays_s: tuple[float, ...] = (5.0, 10.0, 20.0)
    extra_key_retry_budget_s: float = 120.0
    # Opt-in modules: arb, news guard, flow/leader intel, hot-hours sizing (app_wiring).
    wiring: WiringOptions = field(default_factory=WiringOptions)

    def flag(self, value: bool | None) -> bool:
        return (self.target == "live") if value is None else value


def mock_settings(
    base_url: str = MOCK_BASE_URL, *, state_file: str = "data/mock/kill_switch.json",
    database_url: str | None = None,
) -> Settings:
    """Settings for the mock server: mock keys, mock URL, a SEPARATE kill-state file (so a
    mock kill never blocks the live process) and no Telegram."""
    data: dict[str, Any] = {
        "sig_base_url": base_url,
        "sig_fallback_base_url": base_url,
        "sig_tournament_id": None,
        "kill_switch_state_file": state_file,
        "telegram_bot_token": None,
        "telegram_chat_id": None,
        "kalshi_api_key_id": None,
        **{f"sig_api_key_{k.value}": SecretStr(v) for k, v in MOCK_KEYS.items()},
    }
    if database_url is not None:
        data["database_url"] = database_url
    return Settings(_env_file=None, **data)


def effective_state_file(settings: Settings, options: AppOptions) -> str:
    """Kill/pause state + risk ledger location for this process.

    A PAPER process against live SIG that is configured with the LIVE state file gets
    ``<live dir>/paper/<name>`` instead: otherwise a paper dry run next to the live
    process shares its kill flag, pause flag and ledger (strategy budgets, realized P&L,
    daily baseline). E.g. the paper process's reconciliation sees the live process's
    orders as "unknown", kills, writes the shared file, and the live process's state
    watcher then cancels everything and halts. Explicit non-default paths (smoke run,
    preview, tests) are kept as given."""
    configured = settings.kill_switch_state_file
    if (options.target == "live" and options.mode is ExecMode.PAPER
            and resolve_state_path(configured) == resolve_state_path(LIVE_STATE_FILE)):
        p = resolve_state_path(configured)
        return str(p.parent / "paper" / p.name)
    return configured


class InstanceLock:
    """Exclusive ``flock`` beside the state file: two processes on one state dir (e.g.
    the compose container plus a manual ``python -m sigcup.app`` run) would double-fire
    the sniper, overwrite each other's ledger and cancel each other's orders at
    startup. Released automatically if the process dies."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd: int | None = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise RuntimeError(
                f"another sigcup app process holds {self.path}; refusing to start a second "
                "one on the same state dir (stop the other process first)") from None
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        self._fd = fd

    def release(self) -> None:
        if self._fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(self._fd, fcntl.LOCK_UN)
                os.close(self._fd)
            self._fd = None


class LocalOnlyKill:
    """``KillTrigger`` for AUTOMATIC kill triggers in a PAPER process (reconciliation,
    loss stops, clock drift): blocks THIS process (its own state file), stops its bots
    and alerts, but never sends cancel-all. A paper process owns no real orders, and
    SIG's cancel-all is account-wide: any open orders belong to the live process or
    Nate, and a paper process's view of the account (e.g. "unknown orders") is expected
    to differ. Explicit engages (control API, ``sigcup kill``) still cancel for real."""

    def __init__(self, ks: KillSwitch, bus: EventBus) -> None:
        self._ks = ks
        self._bus = bus
        self.triggers: list[str] = []

    def trigger(self, reason: str, actor: str) -> None:
        self.triggers.append(reason)
        if self._ks.active:
            return
        try:
            self._ks.state.set_killed(f"[paper, no cancel sent] {reason}", actor)
        except OSError:
            log.critical("app.paper_kill_persist_failed")
        log.critical("app.paper_kill_local_only", reason=reason, actor=actor)
        self._bus.publish_nowait(KillEvent(active=True, reason=reason, actor=actor))
        self._bus.publish_nowait(AlertEvent(
            level=AlertLevel.CRITICAL, title="PAPER process kill trigger (no cancel sent)",
            body=f"{reason} (by {actor}). This paper process is blocked; real orders were "
                 "NOT cancelled. If this is real, run: sigcup kill --reason '...'"))


class TaggedTelegram(TelegramClient):
    """Prefixes every message (``[PAPER]``) so a paper process's alerts can never be
    mistaken for the live process's (e.g. "KILL SWITCH ENGAGED")."""

    def __init__(self, tag: str, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._tag = tag

    async def send_message(self, text: str) -> None:
        await super().send_message(f"{self._tag} {text}")


# --------------------------------------------------------------------------------------
# Supervisor
# --------------------------------------------------------------------------------------


@dataclass
class TaskInfo:
    name: str
    restart: bool
    risk: bool
    starts: int = 0
    crashes: int = 0
    finished: bool = False
    last_error: str | None = None
    task: asyncio.Task[None] | None = None
    result: Any = None


class Supervisor:
    """Runs component coroutines; never lets one die silently.

    ``restart=True`` (loops): a crash OR an unexpected return is logged, alerted
    (CRITICAL) and restarted with exponential backoff (1 s -> ``max_backoff_s``).
    ``restart=False`` (one-shot bots): a crash is alerted, not restarted.
    ``risk=True``: a crash also calls ``on_risk_crash(name, error)`` (the app pauses).
    """

    def __init__(
        self,
        alert: Callable[[AlertLevel, str, str], None],
        *,
        on_risk_crash: Callable[[str, str], None] | None = None,
        max_backoff_s: float = 60.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._alert = alert
        self._on_risk_crash = on_risk_crash
        self._max_backoff = max_backoff_s
        self._sleep = sleep
        self.tasks: dict[str, TaskInfo] = {}
        self._stopping = False

    def spawn(
        self, name: str, fn: Callable[[], Awaitable[Any]], *, restart: bool = True,
        risk: bool = False,
    ) -> TaskInfo:
        if name in self.tasks and not self.tasks[name].finished:
            raise RuntimeError(f"task {name} already running")
        info = TaskInfo(name=name, restart=restart, risk=risk)
        info.task = asyncio.get_running_loop().create_task(self._run(info, fn), name=name)
        self.tasks[name] = info
        return info

    async def _run(self, info: TaskInfo, fn: Callable[[], Awaitable[Any]]) -> None:
        backoff = 1.0
        while not self._stopping:
            info.starts += 1
            try:
                info.result = await fn()
                if not info.restart:
                    info.finished = True
                    log.info("app.task_done", task=info.name)
                    return
                error = "returned unexpectedly"
            except asyncio.CancelledError:
                info.finished = True
                raise
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                log.exception("app.task_crashed", task=info.name)
            info.crashes += 1
            info.last_error = error
            log.critical("app.task_failed", task=info.name, error=error, restart=info.restart)
            self._alert(
                AlertLevel.CRITICAL,
                f"Component crashed: {info.name}",
                f"{error}. " + ("Restarting it automatically." if info.restart else
                                "It will NOT be restarted (one-shot task).")
                + (" Trading PAUSED (risk component)." if info.risk else ""),
            )
            if info.risk and self._on_risk_crash is not None:
                try:
                    self._on_risk_crash(info.name, error)
                except Exception:
                    log.exception("app.risk_crash_handler_failed")
            if not info.restart:
                info.finished = True
                return
            await self._sleep(backoff)
            backoff = min(backoff * 2.0, self._max_backoff)

    async def wait(self, name: str) -> Any:
        info = self.tasks[name]
        if info.task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await info.task
        return info.result

    async def stop(self, grace_s: float | None = None) -> None:
        """Cancel every task and wait for them. ``grace_s``: a task still running that
        long after the cancel (e.g. a bot's paced wind-down in its ``finally``) is
        cancelled again, which interrupts it; None = wait however long it takes."""
        self._stopping = True
        tasks = [i.task for i in self.tasks.values() if i.task is not None and not i.task.done()]
        for t in tasks:
            t.cancel()
        if grace_s is not None and tasks:
            _, pending = await asyncio.wait(tasks, timeout=max(0.0, grace_s))
            for t in pending:
                log.warning("app.task_stop_forced", task=t.get_name(), grace_s=grace_s)
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def summary(self) -> dict[str, Any]:
        return {
            n: {"starts": i.starts, "crashes": i.crashes, "finished": i.finished,
                "last_error": i.last_error}
            for n, i in self.tasks.items()
        }


class _ProbeKillControl:
    """``bots.probes.KillSwitchControl`` over the real ``KillSwitch``."""

    def __init__(self, ks: KillSwitch) -> None:
        self._ks = ks

    async def engage(self, reason: str, actor: str) -> None:
        await self._ks.engage(reason, actor)

    def is_active(self) -> bool:
        return self._ks.active


# --------------------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------------------


@dataclass
class App:
    settings: Settings
    options: AppOptions
    bus: EventBus = field(default_factory=EventBus)
    clock: Clock = field(default_factory=SystemClock)

    # filled in by start()
    storage: Any = None
    ctx: SigContext | None = None
    limiters: dict[KeyName, Any] = field(default_factory=dict)
    account_budget: AccountBudget | None = None  # shared by every key (SIG: per account)
    https: dict[KeyName, SigHttp] = field(default_factory=dict)
    clients: dict[KeyName, SigClient] = field(default_factory=dict)
    universe: Universe | None = None
    mapping: MappingTable | None = None
    books: BookCache = field(default_factory=BookCache)
    quotes: QuoteCache = field(default_factory=QuoteCache)
    seeder: BookSeederPool | None = None  # REST book seeding over the read-key pool
    realtime: SigRealtime | None = None
    feeds: ExternalFeeds | None = None
    fv: FairValueEngine | None = None
    api_health: ApiHealth | None = None
    health: HealthMonitor | None = None
    clock_monitor: ClockDriftMonitor | None = None
    dispatcher: AlertDispatcher | None = None
    leaderboard: LeaderboardSnapshotter | None = None
    quote_logger: QuoteLogger | None = None
    state: RiskState | None = None
    exposure: ExposureBook | None = None
    manager: RiskManager | None = None
    executor: Executor | None = None
    gateways: dict[KeyName, RiskGatedExecutor] = field(default_factory=dict)
    kill_switch: KillSwitch | None = None
    reconciler: Reconciler | None = None
    loss_guard: LossGuard | None = None
    feeder: ExposureFeeder | None = None
    fill_poller: RestFillPoller | None = None
    trade_poller: RestTradePoller | None = None
    position_poller: PositionPoller | None = None
    silent_fill_poller: SilentFeedFillPoller | None = None
    # Priority book refresh (data/priority_books.py) + its live settings (/tune "app").
    priority_books: PriorityBookRefresher | None = None
    app_tuning: AppTuning = field(default_factory=AppTuning)
    _trade_poll_rpm_startup: float | None = None
    _feed_state: str = "ok"  # ok | silent | lagging (last state alerted)
    sniper: OpeningSniper | None = None
    probes: ProbesBot | None = None
    catcher: Catcher | None = None
    recycler: Recycler | None = None
    new_markets: NewMarketSniper | None = None
    market_maker: MarketMaker | None = None
    sweep_buckets: SweepBuckets | None = None
    supervisor: Supervisor | None = None
    started_at: datetime | None = None
    errors: list[str] = field(default_factory=list)
    _kill_https: list[SigHttp] = field(default_factory=list)
    _closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list)
    _stop: asyncio.Event = field(default_factory=asyncio.Event)
    _recorder_sub: Subscription | None = None
    _telegram: TelegramClient | None = None
    _lock: InstanceLock | None = None
    # Automatic kill triggers (reconciliation, loss stops, clock drift): the real kill
    # switch in LIVE, ``LocalOnlyKill`` in PAPER (see there).
    auto_kill: Any = None
    _fallback_poll: TaskInfo | None = None
    _ops_client: SigClient | None = None
    autoscaler: AutoScaler | None = None
    tuner: RuntimeTuner | None = None  # POST /tune (ops/runtime_tuning.py)
    _pidfile: Path | None = None
    resync_seeder: BookSeederPool | None = None  # single-market resyncs (same pool)
    key_roles: dict[str, list[str]] = field(default_factory=dict)  # role -> key names
    dropped_keys: dict[str, str] = field(default_factory=dict)  # extra key -> why
    wired: WiredModules = field(default_factory=WiredModules)  # app_wiring modules
    # Startup phase timings (seconds since ``start``; ``app.startup_phase`` /
    # ``app.startup_timing`` log lines, ``/status`` "startup").
    startup_timings: dict[str, float] = field(default_factory=dict)
    _t0_mono: float | None = None

    # ------------------------------------------------------------------ helpers

    @property
    def market_ids(self) -> list[str]:
        assert self.universe is not None
        return [m.market.market_id for m in self.universe.markets]

    @property
    def exchange_ids(self) -> list[str]:
        assert self.universe is not None
        return [e.exchange_id for m in self.universe.markets for e in m.market.exchanges]

    def market_of(self, exchange_id: str) -> str | None:
        assert self.universe is not None
        um = self.universe.by_exchange().get(exchange_id)
        return um.market.market_id if um is not None else None

    def alert(self, level: AlertLevel, title: str, body: str = "") -> None:
        self.bus.publish_nowait(AlertEvent(level=level, title=title, body=body))

    # ------------------------------------------------------------------ runtime tuning

    def state_dir(self) -> Path:
        """Where runtime state files live: beside the kill-switch state file (data/ in
        LIVE, data/paper/ in PAPER, data/mock/ on the mock target)."""
        return resolve_state_path(self.settings.kill_switch_state_file).parent

    def _apply_limits(self, new: BaseModel) -> None:
        """Swap the risk limits on the running app (POST /tune target ``limits``). No
        await: a risk decision sees either the old or the new limits, never a mix.
        Every holder is updated: settings, the risk manager's config (through the
        auto-scaler's baseline when it runs, so its next swap keeps the change), the
        exposure book, the loss guard, and the recycler's per-order split size."""
        assert isinstance(new, RiskLimits)
        self.settings.limits = new
        mgr = self.manager
        if mgr is not None:
            if self.autoscaler is not None:
                base = self.autoscaler.base
                base.risk = base.risk.model_copy(update={"limits": new})
                if base.sniper_limits is not None:
                    base.sniper_limits = new
                self.autoscaler._apply(self.autoscaler.multiplier)
            else:
                mgr.config = mgr.config.model_copy(update={"limits": new})
                if self.sniper is not None:
                    self.sniper.set_limits(new)
            if self.exposure is not None:
                self.exposure.configure(mgr.config.limits)
        if self.loss_guard is not None:
            self.loss_guard.set_limits(new)
        rec = self.recycler
        if rec is not None and rec.config.max_order_cost != new.max_order_cost:
            rec.set_config(rec.config.model_copy(
                update={"max_order_cost": float(new.max_order_cost)}))

    def _build_tuner(self) -> RuntimeTuner:
        tuner = RuntimeTuner(
            self.state_dir() / Path(OVERRIDES_FILE).name, now=self.clock.now,
            alert=lambda title, body: self.alert(AlertLevel.INFO, title, body))

        def set_bucket(cfg: BaseModel) -> None:
            assert isinstance(cfg, BucketConfig) and self.sweep_buckets is not None
            self.sweep_buckets.set_config(cfg)

        def set_recycler(cfg: BaseModel) -> None:
            assert isinstance(cfg, RecyclerConfig) and self.recycler is not None
            self.recycler.set_config(cfg)

        tuner.register(TuneTarget(
            "bucket", BucketConfig,
            lambda: self.sweep_buckets.config if self.sweep_buckets is not None else None,
            set_bucket, BUCKET_RESTART_ONLY))
        tuner.register(TuneTarget(
            "recycler", RecyclerConfig,
            lambda: self.recycler.config if self.recycler is not None else None,
            set_recycler, RECYCLER_RESTART_ONLY))
        tuner.register(TuneTarget(
            "limits", RiskLimits, lambda: self.settings.limits, self._apply_limits,
            LIMITS_RESTART_ONLY,
            "it is copied into another component when the app starts"))
        tuner.register(TuneTarget("app", AppTuning, lambda: self.app_tuning,
                                  self._apply_app_tuning))
        return tuner

    def _apply_app_tuning(self, new: BaseModel) -> None:
        """POST /tune target ``app``: priority book refresh + REST trade tape rate."""
        assert isinstance(new, AppTuning)
        self.app_tuning = new
        pb = self.priority_books
        if pb is not None:
            pb.tuning = new
        tp = self.trade_poller
        if tp is not None:
            if self._trade_poll_rpm_startup is None:
                self._trade_poll_rpm_startup = tp.cfg.reads_per_min
            rpm = new.trade_poll_reads_per_min
            tp.cfg.reads_per_min = self._trade_poll_rpm_startup if rpm is None else rpm

    def manual_buckets(self) -> SweepBuckets | None:
        return self.sweep_buckets

    def _risk_crash(self, name: str, error: str) -> None:
        if self.state is None:
            return
        reason = f"risk component {name} crashed: {error}"
        try:
            self.state.set_paused(reason, "auto:supervisor")
        except OSError:
            log.critical("app.pause_persist_failed")
        self.bus.publish_nowait(PauseEvent(active=True, scope="all", reason=reason))

    def effective_modes(self) -> dict[str, str]:
        assert self.manager is not None
        return {s: self.manager.config.mode_for(s).value
                for s in ("sniper", "probe", "catcher", "recycler", "newmkt", "mm",
                          "bucket")}

    def mode_label(self) -> str:
        modes = self.effective_modes() if self.manager is not None else {}
        live = sorted(k for k, v in modes.items() if v == ExecMode.LIVE.value)
        return "live:" + ",".join(live) if live else "paper"

    def request_stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------------ startup

    async def start(self) -> None:
        o = self.options
        state_file = effective_state_file(self.settings, o)
        if state_file != self.settings.kill_switch_state_file:
            log.warning("app.paper_state_file", path=state_file,
                        note="PAPER run: own kill/pause state + ledger, never the live one")
            self.settings = self.settings.model_copy(
                update={"kill_switch_state_file": state_file})
        s = self.settings
        self.clock = o.clock or self.clock
        self.started_at = self.clock.now()
        self._t0_mono = time.monotonic()
        self.supervisor = Supervisor(self.alert, on_risk_crash=self._risk_crash)
        sup = self.supervisor

        # Bus consumers that must exist before anything publishes.
        self._step("alerts")
        if not o.telegram:
            self._telegram = None
        elif o.mode is ExecMode.PAPER:
            self._telegram = TaggedTelegram(f"[{o.target.upper()} PAPER]",
                                            s.telegram_bot_token, s.telegram_chat_id)
        else:
            self._telegram = TelegramClient(s.telegram_bot_token, s.telegram_chat_id)
        self.dispatcher = AlertDispatcher(self._telegram)
        router = AlertRouter(self.bus, self.dispatcher)
        sup.spawn("alert_dispatcher", self.dispatcher.run)
        sup.spawn("alert_router", router.run)
        self._lock = InstanceLock(resolve_state_path(state_file).parent / "sigcup-app.lock")
        self._lock.acquire()  # raises (alerted by run()) if another process holds it
        self._write_run_files(self._lock.path.parent)

        self._step("storage")
        self.storage = MemoryStorage() if o.storage == "memory" else Storage(s.database_url)
        await self.storage.start()
        if isinstance(self.storage, Storage) and not self.storage.stats()["connected"]:
            self.alert(AlertLevel.CRITICAL, "Postgres is DOWN at startup",
                       "Every order is saved before it is sent, so ALL orders (paper and "
                       "live) will be REFUSED until the database is reachable. Data is "
                       "buffered meanwhile. Check: docker compose ps postgres.")
        self._recorder_sub = self.bus.subscribe(*RECORDED_EVENTS, name="recorder")
        sup.spawn("event_recorder", self._record_events)
        self.quote_logger = QuoteLogger(self.bus, self.storage)
        sup.spawn("quote_logger", self._quote_logger_run)

        self._step("bootstrap")
        keys = s.available_keys()
        missing = [k.value for k in KeyName if k not in keys]
        if missing:
            log.warning("app.keys_missing", keys=missing)
        self.limiters = {k: make_limiter(k.value, reads_per_min=o.reads_per_min) for k in keys}
        if o.flag(o.account_budget):
            # SIG 10-01: ONE budget per account. Every key's SigHttp (and the kill
            # switch's) draws from this, by priority (clients.sig_client.default_priority).
            self.account_budget = AccountBudget(
                reads_per_min=s.sig_account_reads_per_min,
                writes_per_min=s.sig_account_writes_per_min,
                external_reads_per_min=s.sig_external_reads_per_min,
                external_writes_per_min=s.sig_external_writes_per_min)
            log.info("app.account_budget",
                     reads_per_min=self.account_budget.per_min[Kind.READ],
                     writes_per_min=self.account_budget.per_min[Kind.WRITE])
        self.api_health = ApiHealth(limiters=lambda: list(self.limiters.values()))
        hook = chain_api_hooks(self.storage.record_api_call, self.api_health.on_api_call)
        boot_key = KeyName.OPS if KeyName.OPS in keys else keys[0]
        # wait_for_sig: a SIG outage at startup means "wait and retry with backoff", not
        # a crash + Docker restart loop (10-02 night: 18 restarts). Bad keys still raise.
        self.ctx = await bootstrap(s, boot_key, on_api_call=hook, transport=o.transport,
                                   limiter=self.limiters[boot_key], wait_for_sig=True,
                                   account_budget=self.account_budget)
        ctx = self.ctx
        for k in keys:
            http = SigHttp(key_name=k, api_key=s.sig_key(k), base_url=ctx.base_url,
                           limiter=self.limiters[k], on_api_call=hook, transport=o.transport,
                           account=self.account_budget)
            self.https[k] = http
            self.clients[k] = SigClient(http, tournament_id=ctx.tournament_id,
                                        tournament_slug=ctx.tournament_slug)
        if o.verify_extra_keys:
            await self._verify_extra_keys()
        ops = self.clients[boot_key]
        self._ops_client = ops
        logger_c = self.clients.get(KeyName.LOGGER, ops)
        seed_cs = [self.clients[k] for k in o.keys.book_seed if k in self.clients] or [logger_c]
        self.key_roles["book_seed"] = [c.http.key_name.value for c in seed_cs]
        self.key_roles["realtime"] = [logger_c.http.key_name.value]

        self._step("universe")
        self.universe = await fetch_universe(ops)
        rep = self.universe.verify_report()
        log.info("app.universe", markets=rep["total_markets"], parsed=rep["parsed"],
                 parse_failures=len(rep["parse_failures"]),
                 relationships=rep["relationships_total"])
        if rep["parse_failures"]:
            self.alert(AlertLevel.WARN, "Some SIG market titles did not parse",
                       f"{len(rep['parse_failures'])} markets will not be traded.")
        self.mapping = o.mapping or MappingTable.load(o.mapping_path)
        known = set(self.exchange_ids)
        orphan = [r.sig_exchange_id for r in self.mapping.rows()
                  if r.sig_exchange_id not in known]
        counts = self.mapping.counts()
        log.info("app.mapping", **counts, not_in_universe=len(orphan))
        if counts["verified"] == 0:
            self.alert(AlertLevel.CRITICAL if o.mode is ExecMode.LIVE else AlertLevel.WARN,
                       "No VERIFIED mapping rows",
                       f"{o.mapping_path}: nothing is tradable (sniper and probes will skip "
                       "every exchange) until Nate approves the mapping review.")
        if orphan:
            self.alert(AlertLevel.WARN, "Mapping rows not in the SIG universe",
                       f"{len(orphan)} rows (e.g. {orphan[:5]}) refer to unknown exchanges.")

        self._step("seed_books")
        # One paced BookSeeder per read key (each key keeps its own limits); the pool
        # spreads the startup seed and every resync (full or single-market) over them,
        # positions / open orders / sniper candidates first (``seed_order``).
        seed_rpm, seed_burst = o.seed_reads_per_min, 5.0
        if self.account_budget is not None:
            # The account budget is the real limit now: pace the WHOLE pool at 90% of the
            # in-app read rate (not 70/min per key), so seed reads trickle in instead of
            # piling up in the account queue. 237 markets at ~56/min = ~4.2 min. Recon
            # and balance reads outrank book reads there, so they are never starved.
            seed_rpm = min(seed_rpm, SEED_BUDGET_SHARE
                           * self.account_budget.per_min[Kind.READ] / len(seed_cs))
            seed_burst = 2.0
        self.seeder = BookSeederPool([
            BookSeeder(c, self._apply_rest_books, reads_per_min=seed_rpm, burst=seed_burst,
                       clock=self.clock, on_books=self._publish_books)
            for c in seed_cs], workers_per_key=o.seed_workers_per_key)
        self.resync_seeder = self.seeder
        try:
            n = await self.quotes.refresh(logger_c, self.exchange_ids)
            log.info("app.prices_seeded", quotes=n)
        except Exception as exc:
            log.warning("app.prices_seed_failed", error=repr(exc))
        if o.quote_refresh_s > 0:
            quotes = self.quotes
            sup.spawn("quote_refresh", lambda: quotes.refresh_loop(
                logger_c, lambda: self.exchange_ids, o.quote_refresh_s))
        if o.seed_books:
            sup.spawn("book_seed", self._startup_book_seed, restart=False)

        self._step("fair_values")
        self.fv = FairValueEngine(self.bus, self.mapping, clock=self.clock,
                                  storage=self.storage.record_fair_value)
        sup.spawn("fair_value", self.fv.run)

        self._step("risk")
        await self._build_risk(boot_key)

        if o.flag(o.realtime):
            self._step("realtime")
            if await self._start_realtime_with_retries():
                sup.spawn("realtime_guard", self._realtime_guard)
            else:
                self._start_fill_poller(o.fallback_fill_poll_s)
                sup.spawn("realtime_retry", self._realtime_retry_loop, restart=False)
            self._start_trade_poller(logger_c)
            self._start_silent_fill_poll()
            self._start_priority_books()
        else:
            poll = o.rest_fill_poll_s if o.rest_fill_poll_s is not None else 2.0
            if poll > 0:
                self._start_fill_poller(poll)

        if o.flag(o.external_feeds):
            self._step("external_feeds")
            try:
                contracts = await self._contracts()
            except Exception as exc:  # keep the risk stack + kill switch up regardless
                log.exception("app.contracts_failed")
                self.alert(AlertLevel.CRITICAL, "External contracts could not be loaded",
                           f"{type(exc).__name__}: {exc}. No Kalshi/Polymarket quotes means "
                           "no fair values: nothing will trade until this is fixed.")
                contracts = []
            self.feeds = ExternalFeeds(self.bus, s, contracts)
            sup.spawn("external_feeds", self.feeds.run)
            self._closers.append(self.feeds.aclose)

        self._step("ops")
        if o.leaderboard:
            # 60 s (was 5 s): SIG's budget is per ACCOUNT since 10-01, so an "idle key"
            # is no longer free. 2 GETs/snapshot = 2 reads/min, lowest read priority.
            lb_key = (KeyName.EXTRA5 if KeyName.EXTRA5 in self.clients
                      and "newmkt" not in o.bots else None)
            self.leaderboard = LeaderboardSnapshotter(
                self.clients[lb_key] if lb_key else ops, self.storage,
                slug=ctx.tournament_slug, bus=self.bus, clock=self.clock,
                interval_s=60.0 if lb_key else 120.0, min_gap_s=60.0 if lb_key else 120.0)
            sup.spawn("leaderboard", self.leaderboard.run)
        if o.flag(o.clock_monitor):
            self.clock_monitor = ClockDriftMonitor(on_kill=self._on_clock_kill,
                                                   publish=self.bus.publish)
            sup.spawn("clock_drift", self.clock_monitor.run, risk=True)
        self.health = HealthMonitor(
            bus=self.bus, clock_monitor=self.clock_monitor, api=self.api_health,
            ws_stats=(lambda: self.realtime.stats() if self.realtime else {}),
            publish=self.bus.publish, clock=self.clock,
        )
        sup.spawn("health", self.health.run)
        if o.heartbeat:
            hb = Heartbeat(self.dispatcher, heartbeat_snapshot_fn(
                mode=self.mode_label, state=self.state, book=self.exposure,
                ops_client=ops,
                my_rank=lambda: self.leaderboard.my_rank if self.leaderboard else None,
                sniper_status=self._sniper_status,
                health=self.health.summary,
            ))
            sup.spawn("heartbeat", hb.run)

        self._announce_mode()
        await start_intel(self)  # before the bots: the catcher takes the hot-hours sizer
        start_thinness(self)  # read-only thinness table (every mode; no SIG calls)
        self._step("bots")
        sup.spawn("first_order_watch", self._watch_first_orders(), restart=False)
        self._start_bots()
        start_wired_bots(self)
        self._start_autoscaler()
        if self.tuner is not None:
            # Saved bot overrides: after the bots are built (defaults + flags), before
            # their first tick (the tasks start at the next await).
            self.tuner.apply_overrides(only={"bucket", "recycler", "app"})
        log.info("app.started", seconds=round(
            (self.clock.now() - self.started_at).total_seconds(), 2))
        self._mark("started")

    def _step(self, name: str) -> None:
        log.info("app.step", step=name)
        self._mark(name)

    def _mark(self, phase: str) -> None:
        """Record the first time ``phase`` is reached (seconds since ``start``)."""
        if self._t0_mono is None or phase in self.startup_timings:
            return
        secs = round(time.monotonic() - self._t0_mono, 2)
        self.startup_timings[phase] = secs
        log.info("app.startup_phase", phase=phase, seconds=secs)
        if phase in ("started", "books_seeded") or phase.startswith("first_order"):
            log.info("app.startup_timing", **self.startup_timings)

    def _watch_first_orders(self, watch_s: float = 1800.0) -> Callable[[], Awaitable[None]]:
        """Startup measurement: the first order SIG accepted (``first_order``) and the
        first per key (``first_order:<key>``: EXTRA4 = buckets, EXTRA2 = recycler), over
        ``watch_s`` after the bots start. Read-only bus consumer."""
        sub = self.bus.subscribe(OrderRecordEvent, name="first_order_watch")
        placed = {OrderStatus.RESTING, OrderStatus.FILLED, OrderStatus.PARTIAL,
                  OrderStatus.PAPER}

        async def run() -> None:
            loop = asyncio.get_running_loop()
            end = loop.time() + watch_s
            try:
                while (left := end - loop.time()) > 0:
                    try:
                        ev = await asyncio.wait_for(sub.get(), left)
                    except TimeoutError:
                        return
                    rec = ev.record if isinstance(ev, OrderRecordEvent) else None
                    if rec is None or rec.status not in placed:
                        continue
                    self._mark("first_order")
                    self._mark(f"first_order:{rec.key_name.value}")
            finally:
                sub.close()

        return run

    def _first_usable(self, prefs: Sequence[KeyName]) -> KeyName | None:
        return next((k for k in prefs if k in self.clients), None)

    async def _drop_key(self, k: KeyName, why: str) -> None:
        """Remove a key from every role (and from the kill switch's client set: SIG
        cancel-all is account-wide, so the remaining keys cover it)."""
        self.dropped_keys[k.value] = why
        self.clients.pop(k, None)
        self.limiters.pop(k, None)
        http = self.https.pop(k, None)
        if http is not None:
            with contextlib.suppress(Exception):
                await http.aclose()

    async def _verify_extra_keys(self) -> None:
        """One ``GET /account`` per EXTRA key (concurrently). A key that errors (invalid,
        revoked, network) or belongs to a DIFFERENT account (one-account rule) is dropped
        and its role falls back to the old assignment. Never aborts startup.

        Keys whose check failed TRANSIENTLY (timeout / network / 429 / 5xx: SIG is slow,
        the key is probably fine) are re-checked after ``extra_key_retry_delays_s`` before
        being dropped, because a dropped key stays out for the life of the process (roles
        are assigned right after this). Auth failures are never retried."""
        assert self.ctx is not None
        o = self.options
        extras = [k for k in EXTRA_KEYS if k in self.clients]
        if not extras:
            return
        t0 = time.monotonic()
        results: dict[KeyName, Any] = {}
        pending = list(extras)
        for delay in (None, *o.extra_key_retry_delays_s):
            if delay is not None:
                if time.monotonic() - t0 >= o.extra_key_retry_budget_s:
                    break
                log.warning("app.extra_key_retry", keys=[k.value for k in pending],
                            retry_in_s=delay)
                await asyncio.sleep(delay)
            got = await asyncio.gather(*[self.clients[k].get_account() for k in pending],
                                       return_exceptions=True)
            results.update(zip(pending, got, strict=True))
            pending = [k for k in pending
                       if isinstance(results[k], BaseException) and is_transient(results[k])]
            if not pending:
                break
        for k in extras:
            res = results[k]
            if isinstance(res, BaseException):
                why = f"GET /account failed: {type(res).__name__}"
                status = getattr(res, "status", None)
                if status is not None:
                    why += f" (HTTP {status})"
                level = AlertLevel.WARN
            elif res.id != self.ctx.profile_id:
                why = "belongs to a DIFFERENT account (not used: one-account rule)"
                level = AlertLevel.CRITICAL
            else:
                continue
            log.error("app.extra_key_failed", key=k.value, why=why)
            await self._drop_key(k, why)
            self.alert(level, f"Extra SIG key '{k.value}' not used",
                       f"{why}. Its role falls back to the old key assignment; trading "
                       "continues with less rate-limit headroom.")
        ok = [k.value for k in extras if k.value not in self.dropped_keys]
        log.info("app.extra_keys", verified=ok, dropped=sorted(self.dropped_keys))

    def _write_run_files(self, run_dir: Path) -> None:
        """pidfile (+ launch command) for ``sigcup watchdog``. Written only after the
        InstanceLock is held, so a refused second instance never touches them."""
        pid = os.getpid()
        self._pidfile = run_dir / PIDFILE_NAME
        try:
            self._pidfile.write_text(f"{pid}\n")
            if self.options.launch_cmd:
                (run_dir / CMDFILE_NAME).write_text(json.dumps(
                    {"argv": list(self.options.launch_cmd), "cwd": os.getcwd(), "pid": pid},
                    indent=2) + "\n")
        except OSError:
            log.exception("app.pidfile_write_failed", path=str(self._pidfile))

    def _remove_pidfile(self) -> None:
        """Only on a REQUESTED stop (Ctrl-C / SIGTERM): a crash leaves the pidfile, which
        is how the watchdog tells a crash from a deliberate stop."""
        p = self._pidfile
        if p is None or not self._stop.is_set():
            return
        with contextlib.suppress(OSError, ValueError):
            if int(p.read_text().strip() or 0) == os.getpid():
                p.unlink()

    def _start_autoscaler(self) -> None:
        cfg = self.options.autoscale
        if cfg is None or not cfg.enabled:
            return
        if self.manager is None or self.state is None or self.loss_guard is None:
            return
        assert self.fv is not None and self.supervisor is not None
        lg = self.loss_guard

        def pnl_total() -> float | None:
            pt = lg.last_point
            return pt.total() if pt is not None else None

        self.autoscaler = AutoScaler(
            cfg=cfg, manager=self.manager, state=self.state, clock=self.clock,
            fair_values=self.fv, pnl_total=pnl_total, catcher=self.catcher,
            sniper=self.sniper, bus=self.bus,
        )
        log.warning("app.autoscale", ceiling=cfg.ceiling_multiplier,
                    note=("ceiling 1.0: sizes never go above baseline" if
                          cfg.ceiling_multiplier <= 1.0 else "scaling up allowed to ceiling"))
        self.supervisor.spawn("autoscale", self.autoscaler.run)

    async def _build_risk(self, boot_key: KeyName) -> None:
        o, s, sup = self.options, self.settings, self.supervisor
        assert self.ctx is not None and self.mapping is not None and self.fv is not None
        assert sup is not None
        tid = self.ctx.tournament_id
        live_dir = resolve_state_path(LIVE_STATE_FILE).parent
        if o.target == "mock" and resolve_state_path(s.kill_switch_state_file).parent == live_dir:
            # The ledger lives beside the kill-state file: a mock run must never write the
            # live ledger (strategy budgets, realized P&L, daily baseline).
            raise RuntimeError("mock runs need a kill_switch_state_file outside "
                               f"{live_dir} (e.g. data/mock/kill_switch.json)")
        self.state = RiskState(s.kill_switch_state_file, clock=self.clock)
        ledger = Ledger.beside(s.kill_switch_state_file)
        # Fair values feed D-delta v1 (swing sensitivity); the RiskManager configures the
        # book with its limits (D-delta / capital-at-risk mode) on construction.
        self.exposure = ExposureBook(self.mapping, self.clock, ledger, fair_values=self.fv,
                                     limits=s.limits)
        cfg = risk_config_from_settings(s, global_mode=o.mode,
                                        live_strategies=frozenset(o.live_strategies))
        cfg = with_wired_strategies(cfg)  # arb/news families unless the config has them
        self.manager = RiskManager(
            config=cfg, state=self.state, book=self.exposure, fair_values=self.fv,
            mapping=self.mapping, clock=self.clock,
            limiters={k.value: lim for k, lim in self.limiters.items()},
            storage=self.storage, bus=self.bus,
        )
        # Runtime tuning (Nate 10-02 ~10:45 ET): saved limit overrides are re-applied
        # here, AFTER the defaults and BEFORE anything copies a limit or a bot starts.
        self.tuner = self._build_tuner()
        self.tuner.apply_overrides(only={"limits"})
        if o.read_only and o.mode is not ExecMode.PAPER:
            raise ValueError("read_only requires PAPER mode")
        # PAPER: the executor never sends, so it gets no write clients at all (defense in
        # depth: even a mode bug cannot reach an order endpoint).
        live_exec = o.mode is ExecMode.LIVE and not o.read_only
        self.executor = Executor(
            clients=build_write_clients(self.https, tid) if live_exec else {},
            storage=self.storage,
            book=self.exposure, clock=self.clock, tournament_id=tid, bus=self.bus,
        )
        kill_clients: dict[str, Any] = {}
        if not o.read_only:
            kill_clients, self._kill_https = build_kill_clients(
                s, tournament_id=tid, base_url=self.ctx.base_url, transport=o.transport,
                keys=list(self.https), account=self.account_budget)
        else:
            log.warning("app.read_only", note="no write clients: orders and cancels impossible")
        executor, exposure = self.executor, self.exposure

        def on_cancelled() -> None:
            exposure.cancel_scope()

        self.kill_switch = KillSwitch(
            state=self.state, clients=kill_clients, tournament_id=tid, clock=self.clock,
            bus=self.bus, storage=self.storage,
            snapshot=lambda: {"exposure": exposure.snapshot().model_dump(mode="json")},
            in_flight=lambda: executor.in_flight,
            on_cancelled=on_cancelled,
        )
        ks = self.kill_switch
        self.auto_kill = ks if o.mode is ExecMode.LIVE else LocalOnlyKill(ks, self.bus)
        self.executor.set_unknown_sink(ConsecutiveUnknownMonitor(
            ks, threshold=s.limits.max_consecutive_unknown,
            kill_enabled=s.limits.unknown_status_kill,
            alert=lambda body: self.alert(AlertLevel.CRITICAL,
                                          "Orders with unknown status (no kill)", body)))
        self.executor.set_blocker(ks.is_blocked)
        self.gateways = {k: RiskGatedExecutor(self.manager, self.executor, k)
                         for k in self.https}
        if self.state.killed:
            log.critical("app.started_killed", reason=self.state.kill_reason)
            self.alert(AlertLevel.CRITICAL, "Started with the kill switch ENGAGED",
                       f"Reason: {self.state.kill_reason}. No orders until Nate runs "
                       "sigcup enable --reason ...")
        sup.spawn("kill_state_watch", ks.watch_state_file, risk=True)

        self.loss_guard = LossGuard(
            monitor=LossMonitor(s.limits, open_at=o.open_at, ledger=ledger),
            book=self.exposure, marks=BookMarkSource(self.books, self.quotes),
            state=self.state, kill=self.auto_kill, clock=self.clock, bus=self.bus,
            fair_values=self.fv,
            initial_balance=self.ctx.initial_balance or 100_000.0,
            # The fast position poll starts later: read it lazily (cash cross-check
            # values the newer of it and the adopted REST snapshot; 10-03 review).
            position_poll=lambda: (self.position_poller.snapshot
                                   if self.position_poller is not None else None),
        )
        self.feeder = ExposureFeeder(self.bus, self.exposure, after_fill=self.loss_guard.tick)
        sup.spawn("exposure_feeder", self.feeder.run, risk=True)
        sup.spawn("loss_guard", self._loss_loop, risk=True)

        await self._startup_cancel_all()

        if o.reconcile:
            self.reconciler = Reconciler(
                reader=self.clients[boot_key], book=self.exposure, kill=self.auto_kill,
                clock=self.clock,
                storage=self.storage, bus=self.bus, drift_frac=s.limits.recon_drift_frac,
                # LIVE only: close stale rows in the orders table (startup: all of them).
                owns_orders=o.mode is ExecMode.LIVE and not o.read_only,
                # Realtime fills parked with an unknown order id: late-fill evidence
                # (21:09 incident). Read lazily: realtime may start/restart later.
                parked_fills=lambda: (self.realtime.parked_fill_items()
                                      if self.realtime is not None else []),
                # Per-exchange quarantine instead of the global kill for confined drift
                # + own-order cost check (10-02; ROLLBACK: recon_drift_action="kill").
                drift_action=s.limits.recon_drift_action,
                quarantine_s=s.limits.recon_quarantine_s,
                quarantine_max_exchanges=s.limits.recon_quarantine_max_exchanges,
                cost_check_tol=s.limits.recon_cost_check_tol,
                # Overall quarantine bounds + triggered-run spacing (10-03 review).
                requarantine_kill=s.limits.recon_requarantine_kill,
                quarantine_max_per_hour=s.limits.recon_quarantine_max_per_hour,
                quarantine_window_s=s.limits.recon_quarantine_window_s,
                quarantine_max_bankroll_frac=s.limits.recon_quarantine_max_bankroll_frac,
                triggered_min_interval_s=s.limits.recon_triggered_min_interval_s,
            )
            if self.reconciler.owns_orders:
                # BEFORE the startup run closes stale rows (it would wipe the evidence).
                await self.reconciler.load_inherited(window_s=o.inherit_window_s,
                                                     ttl_s=o.inherit_ttl_s)
            res = await self.reconciler.run("startup", bootstrap=True)
            log.info("app.reconciled", result=_brief(res))
            rec = self.reconciler
            sup.spawn("reconcile_loop", lambda: rec.loop(o.reconcile_interval_s), risk=True)
            sub = self.bus.subscribe(ResyncRequired, name="reconcile")
            sup.spawn("reconcile_resyncs", lambda: rec.follow_resyncs(sub), risk=True)
            self._start_position_poll(self.clients[boot_key])
        await self._refresh_external_pnl()
        sup.spawn("pnl_cross_check", self._pnl_cross_check_loop, risk=True)

        if o.control_api:
            api = create_app(kill_switch=ks, token=control_token_from_env(),
                             status=self.status, newmkt_command=self.newmkt_command,
                             sweep_forecast=self.sweep_forecast,
                             thinness=lambda: thinness_table(self),
                             tuner=self.tuner, manual_buckets=self.manual_buckets,
                             alerts=self.dispatcher.delivery_status if self.dispatcher else None)
            port = s.control_api_port
            sup.spawn("control_api", lambda: serve(api, port))
        if self.dispatcher is not None:  # CRITICAL reminder every 5 min while halted
            sup.spawn("halt_nagger", build_halt_nagger(self.dispatcher, self.state).run)

    async def _startup_cancel_all(self) -> None:
        """LIVE only: cancel every open order once (all keys, the kill switch's dedicated
        clients) before reconciliation and bots, so orders orphaned by a crash/restart
        cannot escape the budgets. Risk-reducing. PAPER: skipped (paper runs, even with
        real keys, never cancel real orders). On failure: PAUSE + CRITICAL alert."""
        if self.options.mode is not ExecMode.LIVE or self.options.read_only:
            log.info("app.startup_cancel_all_skipped", mode=self.options.mode.value)
            return
        assert self.kill_switch is not None
        try:
            counts = await asyncio.wait_for(self.kill_switch.cancel_all_keys(),
                                            self.options.startup_cancel_timeout_s)
        except Exception as exc:
            reason = f"startup cancel-all failed: {type(exc).__name__}: {exc}"
            log.critical("app.startup_cancel_all_failed", error=reason)
            self._risk_crash("startup_cancel_all", reason)
            self.alert(AlertLevel.CRITICAL, "Startup cancel-all FAILED: trading paused",
                       f"{reason}. Orders from a previous run may still be open on SIG.")
            return
        total = sum(counts.values())
        log.warning("app.startup_cancel_all", cancelled=counts, total=total)
        self.alert(AlertLevel.WARN if total else AlertLevel.INFO,
                   "Startup cancel-all done",
                   f"Cancelled {total} open order(s) left from before this start ({counts}).")

    async def _refresh_external_pnl(self) -> None:
        """SIG's own total P&L -> LossGuard (``sig`` basis: stops use the worse of ours and
        SIG's; ``fv`` basis: alert-only) and SIG's cash balance -> ExposureBook (cash
        floor, cash/position cross-check of the loss stops)."""
        if self.loss_guard is None or KeyName.OPS not in self.clients or self.ctx is None:
            return
        if self.exposure is not None:
            as_of = self.clock.now()  # before the read: fills after it count as flows
            try:
                t = await self.clients[KeyName.OPS].get_tournament()
                if t.my_balance is not None:
                    self.exposure.set_cash_balance(float(t.my_balance), as_of)
                    log.info("app.cash_balance", balance=round(float(t.my_balance), 2))
            except Exception as exc:  # keep the previous value (it ages out)
                log.warning("app.cash_balance_failed", error=repr(exc))
        initial = self.ctx.initial_balance or 100_000.0
        try:
            pnl = await self.clients[KeyName.OPS].get_pnl("all")
        except Exception as exc:  # keep the previous value
            log.warning("app.pnl_cross_check_failed", error=repr(exc))
            return
        self.loss_guard.set_external_total(pnl.total_account_value - initial)
        log.info("app.pnl_cross_check", account_value=pnl.total_account_value,
                 total_pnl=round(pnl.total_account_value - initial, 2))

    async def _pnl_cross_check_loop(self, poll_s: float = 2.0) -> None:
        """After every TIMER-driven reconciliation run refresh SIG's P&L and cash.
        Triggered runs (position poll, NOT_FOUND cancels, feed gaps) do not: they can
        come every 30 s and the two extra reads each starved book reads (10-03
        review)."""
        rec = self.reconciler
        seen = rec.last_timer_run if rec is not None else None
        while True:
            await asyncio.sleep(poll_s)
            if rec is not None and rec.last_timer_run != seen:
                seen = rec.last_timer_run
                await self._refresh_external_pnl()

    async def _loss_loop(self) -> None:
        assert self.loss_guard is not None
        while True:
            await self.loss_guard.tick()
            await asyncio.sleep(self.options.loss_tick_s)

    async def _on_clock_kill(self, drift_s: float, detail: str) -> None:
        if not self.settings.limits.clock_drift_kill:
            # Nate 10-03: alert only (the app's own measurement lags under load).
            self.alert(AlertLevel.CRITICAL, "Clock drift measured (no kill)",
                       f"clock drift {drift_s:+.3f}s ({detail}). Kill disabled "
                       "(RiskLimits.clock_drift_kill); check `chronyc tracking` on the "
                       "server.")
            return
        if self.auto_kill is not None:
            self.auto_kill.trigger(f"clock drift {drift_s:+.3f}s ({detail})",
                                   "auto:clock_drift")

    # ------------------------------------------------------------------ books

    def _apply_rest_books(self, books: Sequence[OrderBook],
                          requested_at: datetime) -> Sequence[OrderBook]:
        return self.books.seed_from_rest(books, requested_at=requested_at)

    def _publish_books(self, books: Sequence[OrderBook]) -> None:
        tid = self.ctx.tournament_id if self.ctx else None
        for b in books:
            self.bus.publish_nowait(BookUpdate(tournament_id=tid, book=b))

    def _priority_markets(self) -> tuple[set[str], set[str]]:
        """(tier 0, tier 1) market ids for book seeding.

        tier 0: markets where we HOLD a position or have an OPEN order (loss stops,
                recycler and catcher refills need these books first) and markets with
                a manual sweep bucket in play (placed from the bot's first step);
        tier 1: sniper candidates with an edge, catcher deep-ladder targets and the
                new-market bot's live markets."""
        assert self.universe is not None
        by_ex = {e.exchange_id: m.market.market_id
                 for m in self.universe.markets for e in m.market.exchanges}
        t0: set[str] = set()
        t1: set[str] = set()
        try:
            ex = self.exposure
            if ex is not None:
                held = [*ex.expected_positions(), *(e.exchange_id for e in ex.open_entries())]
                t0 |= {by_ex[e] for e in held if e in by_ex}
            t0 |= {by_ex[e] for e in self._manual_bucket_exchanges() if e in by_ex}
            sn = self.sniper
            if sn is not None:
                t1 |= {c.market_id for c in (getattr(sn, "last_candidates", None) or [])
                       if getattr(c, "edge", None) is not None}
            cat = self.catcher
            deep = tuple(getattr(cat.cfg, "deep_exchanges", ())) if cat is not None else ()
            nm = self.new_markets
            new_live = tuple(nm.live) if nm is not None else ()
            t1 |= {by_ex[e] for e in (*deep, *new_live) if e in by_ex}
        except Exception:  # priority is an optimisation: never block a seed on it
            log.exception("app.seed_priority_failed")
        return t0, t1 - t0

    def _manual_bucket_exchanges(self) -> list[str]:
        """Exchanges with a manual sweep bucket in play: the bot's own list once it is
        built, else the saved file (the startup seed is ordered before the bots start)."""
        if "bucket" not in self.options.bots:
            return []
        bot = self.sweep_buckets
        if bot is not None:
            return bot.manual_exchanges()
        try:
            raw = json.loads((self.state_dir() / MANUAL_FILE).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as exc:
            log.warning("app.manual_buckets_unreadable", error=repr(exc))
            return []
        rows = raw if isinstance(raw, list) else []
        return list(dict.fromkeys(
            str(r["exchange_id"]) for r in rows
            if isinstance(r, dict) and r.get("exchange_id") is not None and not r.get("done")))

    def seed_order(self) -> list[str]:
        """All market ids in seeding priority: positions / open orders / manual
        buckets, then sniper
        candidates + catcher deep targets + new markets, then other markets with a
        VERIFIED mapping row (the only ones bots trade), then the rest."""
        assert self.mapping is not None
        verified = {r.sig_market_id for r in self.mapping.rows()
                    if r.status is MappingStatus.VERIFIED}
        t0, t1 = self._priority_markets()

        def tier(m: str) -> int:
            return 0 if m in t0 else 1 if m in t1 else 2 if m in verified else 3

        return sorted(self.market_ids, key=tier)  # stable: universe order within a tier

    async def _resync(self, market_id: str | None) -> None:
        assert self.seeder is not None
        if market_id is None:
            await self.seeder.seed_markets(self.seed_order())
            self._mark("books_seeded")  # the first full seed (realtime's initial resync)
        else:
            await (self.resync_seeder or self.seeder).seed_market(market_id)

    async def _startup_book_seed(self) -> int:
        """REST-seed every book once. With realtime up, its initial-subscribe resync does
        exactly this (after the channels are joined, through the same paced seeder), so
        seeding here as well would read every book twice (the read-key pool takes ~1 min)."""
        assert self.seeder is not None
        o = self.options
        if o.flag(o.realtime):
            loop = asyncio.get_running_loop()
            deadline = loop.time() + o.initial_seed_wait_s
            while loop.time() < deadline:
                rt = self.realtime
                if self._fallback_poll is not None:
                    break  # realtime failed to start: seed now
                if rt is not None and rt.resync_counts.get(ResyncReason.INITIAL_SUBSCRIBE):
                    log.info("app.book_seed_by_realtime")
                    return 0
                await asyncio.sleep(0.5)
            log.warning("app.book_seed_fallback", note="no initial-subscribe resync yet")
        n = await self.seeder.seed_markets(self.seed_order())
        self._mark("books_seeded")
        return n

    def _position_poll_cfg(self) -> PositionPollConfig | None:
        o = self.options
        if not o.flag(o.position_poll) or not o.reconcile:
            return None
        cfg = o.position_poll_config or PositionPollConfig()
        return cfg if cfg.enabled else None

    def _start_position_poll(self, client: SigClient) -> None:
        """Fast position poll (whatever the feed state): fills known within ~30 s."""
        assert self.supervisor is not None and self.exposure is not None
        cfg = self._position_poll_cfg()
        if cfg is None or cfg.interval_s <= 0:
            return
        exposure = self.exposure
        self.position_poller = PositionPoller(
            read_positions=client.get_positions,
            expected_positions=exposure.expected_positions,
            clock=self.clock, bus=self.bus, config=cfg)
        self.supervisor.spawn("position_poll", self.position_poller.run)
        log.info("app.position_poll", interval_s=cfg.interval_s,
                 min_spacing_s=cfg.min_spacing_s, priority=cfg.priority.name)

    def _silent_fill_poll_active(self) -> bool:
        """The feed runs (connected) but is silent / lagging, and the realtime-failed
        fallback poller is not already reading fills."""
        fb = self._fallback_poll
        if fb is not None and fb.task is not None and not fb.task.done():
            return False
        return self.realtime is not None and self.feed_unhealthy()

    def _start_silent_fill_poll(self) -> None:
        """REST fill read while SIG's Realtime is connected but silent (its fills would
        otherwise only arrive through reconciliation)."""
        assert self.supervisor is not None
        cfg = self._position_poll_cfg()
        ops = self._ops_client
        if cfg is None or not cfg.silent_fill_poll or cfg.silent_fill_interval_s <= 0 \
                or ops is None:
            return
        page = cfg.silent_fill_page_size

        async def read_fills() -> list[Fill]:
            return await ops.get_fills(max_pages=1, limit=page)

        self.silent_fill_poller = SilentFeedFillPoller(
            read_fills=read_fills, bus=self.bus, active=self._silent_fill_poll_active,
            clock=self.clock, interval_s=cfg.silent_fill_interval_s,
            priority=cfg.priority)
        self.supervisor.spawn("silent_fill_poll", self.silent_fill_poller.run)
        log.info("app.silent_fill_poll", interval_s=cfg.silent_fill_interval_s)

    def _start_fill_poller(self, interval_s: float) -> None:
        assert self.supervisor is not None and self._ops_client is not None
        self.fill_poller = RestFillPoller(self._ops_client, self.bus, interval_s=interval_s)
        self._fallback_poll = self.supervisor.spawn("rest_fill_poller", self.fill_poller.run)

    async def _start_realtime_with_retries(self) -> bool:
        """Token mint can fail transiently (5xx, network). Never let that abort startup
        (in LIVE the startup cancel-all has already run): retry, then degrade to REST
        fill polling and keep retrying realtime in the background."""
        o = self.options
        last = ""
        for attempt in range(1, max(1, o.realtime_start_attempts) + 1):
            try:
                await self._start_realtime()
                return True
            except Exception as exc:
                last = f"{type(exc).__name__}: {exc}"
                log.warning("app.realtime_start_failed", attempt=attempt, error=last)
                if attempt < o.realtime_start_attempts:
                    await asyncio.sleep(2.0 * attempt)
        self.alert(AlertLevel.CRITICAL, "Realtime feed could not start",
                   f"{last}. Falling back to REST fill polling every "
                   f"{o.fallback_fill_poll_s:.0f} s (ops key) and REST book seeding; "
                   f"retrying realtime every {o.realtime_retry_s:.0f} s. Book updates are "
                   "slower until it reconnects.")
        return False

    async def _realtime_retry_loop(self) -> None:
        assert self.supervisor is not None
        while True:
            await asyncio.sleep(self.options.realtime_retry_s)
            try:
                await self._start_realtime()
            except Exception as exc:
                log.warning("app.realtime_retry_failed", error=repr(exc))
                continue
            self.alert(AlertLevel.WARN, "Realtime feed started after retry",
                       "REST fill polling stopped; books resync after the channels join.")
            poll = self._fallback_poll
            if poll is not None and poll.task is not None:
                poll.task.cancel()
            self.supervisor.spawn("realtime_guard", self._realtime_guard)
            return

    async def _start_realtime(self) -> None:
        assert self.ctx is not None
        http = self.https.get(KeyName.LOGGER) or next(iter(self.https.values()))
        executor = self.executor
        self.realtime = SigRealtime(
            bus=self.bus,
            mint_token=realtime_token_minter(http, self.settings.sig_key(http.key_name),
                                             self.clock),
            resync=self._resync, tournament_id=self.ctx.tournament_id,
            market_ids=self.market_ids, clock=self.clock, book_cache=self.books,
            order_side_lookup=(lambda oid: executor.order_side_lookup(oid)
                               if executor is not None else None),
        )
        await self.realtime.start()

    # ------------------------------------------------------------------ feed health

    def feed_unhealthy(self) -> bool:
        """True while SIG's Realtime is not usable as a market-data source: not running,
        connected but silent, or delivering late (``SigRealtime.feed_health``)."""
        rt = self.realtime
        return rt is None or not rt.feed_health()["healthy"]

    def realtime_status(self) -> dict[str, Any] | None:
        """``/status`` block: what the feed delivers (not just "the socket is up")."""
        rt = self.realtime
        if rt is None:
            out: dict[str, Any] | None = None
        else:
            try:
                out = rt.feed_health()
            except Exception as exc:  # status must never fail on this
                out = {"healthy": False, "error": type(exc).__name__}
        tp = self.trade_poller
        if tp is not None:
            out = dict(out or {"healthy": False, "sockets_connected": False})
            out["trade_poll"] = tp.status()
        pb = self.priority_books
        if pb is not None:
            out = dict(out or {"healthy": False, "sockets_connected": False})
            try:
                out["priority_books"] = pb.status()
            except Exception as exc:  # status must never fail on this
                out["priority_books"] = {"enabled": False, "error": type(exc).__name__}
        return out

    def _start_priority_books(self) -> None:
        """REST re-read of the books of the markets with manual deep buckets (plus the
        live extra list) while the feed is unhealthy or quiet for them. Reads go through
        the normal single-market seeder (version-checked apply); the refresher tags them
        HIGH priority in the account budget, ahead of generic book reads."""
        assert self.supervisor is not None

        def bucket_exchanges() -> Sequence[str]:
            bot = self.sweep_buckets  # started after this loop: looked up per call
            return bot.manual_exchanges() if bot is not None else ()

        async def read_market(market_id: str) -> None:
            seeder = self.resync_seeder or self.seeder
            if seeder is None:
                raise RuntimeError("book seeder not ready")
            await seeder.seed_market(market_id)

        self.priority_books = PriorityBookRefresher(
            bucket_exchanges=bucket_exchanges, market_of=self.market_of, books=self.books,
            read_market=read_market, feed_unhealthy=self.feed_unhealthy, clock=self.clock,
            tuning=self.app_tuning)
        self.supervisor.spawn("priority_books", self.priority_books.run)
        log.info("app.priority_books",
                 reads_per_min=self.app_tuning.priority_book_reads_per_min,
                 max_age_s=self.app_tuning.priority_book_max_age_s)

    def _start_trade_poller(self, client: SigClient) -> None:
        """REST trade-tape fallback (storage only, never the bus); idle while the feed
        is healthy. New trades also go to the bucket bot's sweep model (2026-10-02; by
        execution time, see ``SweepBuckets.on_polled_trades``; switch
        ``BucketConfig.polled_trades_enabled``)."""
        assert self.supervisor is not None
        cfg = self.options.trade_poll or TradePollConfig()
        if not cfg.enabled or cfg.reads_per_min <= 0:
            return
        storage = self.storage
        fetch: Any = getattr(storage, "fetch", None)

        async def prime(since: datetime) -> list[tuple[str, str]]:
            rows = await fetch(
                "SELECT exchange_id, trade_id FROM trades WHERE ts >= $1 "
                "AND trade_id IS NOT NULL", since)
            return [(str(r["exchange_id"]), str(r["trade_id"])) for r in rows]

        def book_resync(market_id: str) -> None:
            rt = self.realtime
            if rt is not None:
                rt.request_resync(market_id, ResyncReason.FEED_SILENT)

        def to_bots(trades: Sequence[Trade]) -> None:
            bot = self.sweep_buckets  # started after the poller: looked up per call
            if bot is not None:
                bot.on_polled_trades(trades)

        self.trade_poller = RestTradePoller(
            client, storage, exchange_ids=lambda: self.exchange_ids,
            active=self.feed_unhealthy, quotes=self.quotes, books=self.books,
            request_book_resync=book_resync, prime=prime if callable(fetch) else None,
            clock=self.clock, config=cfg, on_new_trades=to_bots,
            skip_book_markets=lambda: (self.priority_books.covered_markets()
                                       if self.priority_books is not None else set()))
        self.supervisor.spawn("trade_poller", self.trade_poller.run)
        log.info("app.trade_poller", reads_per_min=cfg.reads_per_min,
                 book_refresh_per_min=cfg.book_refresh_per_min)

    def _check_feed_health(self, rt: SigRealtime) -> None:
        """Alert once when the feed turns silent / lagging, and once when it recovers."""
        h = rt.feed_health()
        state = ("ok" if h["healthy"] else
                 "lagging" if h["delivering"] and h["sockets_connected"] else "silent")
        prev, self._feed_state = self._feed_state, state
        if state == prev:
            return
        fallback = ("Trades are being read over REST instead (low priority, a few reads a "
                    "minute, minutes late)." if self.trade_poller is not None else
                    "Nothing replaces the trade tape.")
        if state == "silent":
            log.warning("app.feed_silent", **{k: h[k] for k in (
                "sockets_connected", "silent_for_s", "topics_joined", "topics")})
            self.alert(AlertLevel.CRITICAL, "SIG live feed is silent",
                       f"Connected ({h['topics_joined']}/{h['topics']} channels joined) but "
                       f"nothing has arrived for {h['silent_for_s']:.0f} s. Books only "
                       f"change through REST re-reads; fills and order updates are found "
                       f"by reconciliation (up to 5 min late). {fallback}")
        elif state == "lagging":
            log.warning("app.feed_lagging", last_trade_lag_s=h["last_trade_lag_s"])
            self.alert(AlertLevel.WARN, "SIG live feed is delivering late",
                       f"The last trade batch arrived {h['last_trade_lag_s']:.0f} s after "
                       f"it happened. {fallback}")
        else:
            log.info("app.feed_recovered", was=prev)
            self.alert(AlertLevel.INFO, "SIG live feed recovered",
                       f"Broadcasts are arriving again (was {prev}).")

    async def _realtime_guard(self, every_s: float = 5.0) -> None:
        """Realtime records crashed internal loops in ``dead_tasks``; restart the whole
        client (same book cache) and resync everything if that happens. Also watches
        what the feed delivers (``_check_feed_health``): a silent feed is NOT restarted
        (a fresh connection was just as silent on 2026-10-02, and each restart costs a
        token write plus ~237 book reads)."""
        while True:
            await asyncio.sleep(every_s)
            rt = self.realtime
            if rt is None:
                continue
            if not rt.dead_tasks:
                try:
                    self._check_feed_health(rt)
                except Exception:
                    log.exception("app.feed_health_check_failed")
                continue
            dead = list(rt.dead_tasks)
            self.alert(AlertLevel.CRITICAL, "Realtime feed restarted",
                       f"Internal task(s) died: {dead}. Reconnecting and resyncing books.")
            with contextlib.suppress(Exception):
                await rt.stop()
            await self._start_realtime()
            assert self.realtime is not None
            self.realtime.request_resync(None, "app_restart")

    async def _contracts(self) -> list[ExternalContract]:
        assert self.mapping is not None
        if self.options.contracts is not None:
            contracts = list(self.options.contracts)
        elif KALSHI_JSON.exists() and POLY_JSON.exists():
            contracts = [*load_contracts(KALSHI_JSON), *load_contracts(POLY_JSON)]
        else:
            log.warning("app.contracts_missing_rediscovering")
            kc, pc = await discover_all()
            contracts = [*kc, *pc]
        kalshi = {r.kalshi_ticker for r in self.mapping.rows() if r.kalshi_ticker}
        poly = {r.poly_token_id for r in self.mapping.rows() if r.poly_token_id}
        used = [c for c in contracts
                if (c.source is Source.KALSHI and c.external_id in kalshi)
                or (c.source is Source.POLYMARKET and c.external_id in poly)]
        log.info("app.contracts", loaded=len(contracts), used=len(used),
                 kalshi=sum(c.source is Source.KALSHI for c in used),
                 polymarket=sum(c.source is Source.POLYMARKET for c in used))
        return used

    async def _quote_logger_run(self) -> None:
        """QuoteLogger closes its subscription when ``run`` exits; after a crash the
        supervisor's restart gets a FRESH logger (new subscription) instead of a dead
        queue. Built right away so only events of the crash itself are lost."""
        ql = self.quote_logger
        assert ql is not None
        try:
            await ql.run()
        finally:
            self.quote_logger = QuoteLogger(self.bus, self.storage)

    async def _record_events(self) -> None:
        assert self._recorder_sub is not None and self.storage is not None
        storage: StorageProtocol = self.storage
        async for ev in self._recorder_sub:
            try:
                await storage.record_event(ev)
            except Exception as exc:
                log.warning("app.record_event_failed", kind=ev.kind, error=repr(exc))

    # ------------------------------------------------------------------ bots

    def _announce_mode(self) -> None:
        modes = self.effective_modes()
        banner = ", ".join(f"{k}={v.upper()}" for k, v in modes.items())
        log.warning("app.EXEC_MODE", target=self.options.target,
                    global_mode=self.options.mode.value, strategies=modes,
                    bots=sorted(self.options.bots))
        print(f"\n*** sigcup {self.options.target.upper()} | execution: {banner} | "
              f"bots: {','.join(sorted(self.options.bots)) or 'none'} ***\n", flush=True)
        if any(v == ExecMode.LIVE.value for v in modes.values()):
            self.alert(AlertLevel.WARN, "LIVE trading enabled",
                       f"Strategies live: {banner}. Everything else is paper.")

    def _sniper_status(self) -> str | None:
        sn = self.sniper
        if sn is None:
            return None
        if sn.stopped:
            return f"stopped ({sn.stop_reason})"
        return f"running, {len(sn.orders)} orders"

    def _d_limit(self) -> float:
        """Live D-delta limit (follows the risk config, incl. auto-scaler swaps)."""
        mgr = self.manager
        return mgr.config.limits.max_abs_d_delta if mgr is not None else \
            self.settings.limits.max_abs_d_delta

    def _account_exchange_cap(self, family: str) -> float:
        """Account per-exchange worst-case cost limit the risk manager applies to
        ``family`` (live: follows risk-config swaps; a manager-level provider wins)."""
        mgr = self.manager
        provider = getattr(mgr, "exchange_cap_for", None) if mgr is not None else None
        if callable(provider):
            return float(provider(family))
        lim = mgr.config.limits if mgr is not None else self.settings.limits
        fn = getattr(lim, "exchange_cap_for", None)
        return float(fn(family)) if callable(fn) else float(lim.max_exchange_position_cost)

    def _live_capital_limit(self) -> float | None:
        """Capital-at-risk limit in force now (bankroll-scaled, as the manager applies)."""
        mgr, ex = self.manager, self.exposure
        if mgr is None or ex is None:
            return None
        return float(mgr.config.limits.scaled(ex.bankroll()).max_capital_at_risk)

    def _maker_capital_room(self) -> float | None:
        """Capital-at-risk room for resting-order bots (mm): the live limit minus the
        share kept free for the sniper (same ``capital_reserve_frac`` as the catcher)
        minus what is at risk now."""
        limit = self._live_capital_limit()
        if limit is None or self.exposure is None:
            return None
        frac = (self.catcher.cfg.capital_reserve_frac if self.catcher is not None
                else CatcherConfig().capital_reserve_frac)
        room = limit * (1.0 - frac) - float(self.exposure.view().capital_at_risk)
        # Room is in risk units; mm quotes rest, so they count at car_resting_weight.
        w = min(max(float(self.settings.limits.car_resting_weight), 0.05), 1.0)
        return room / w

    def _strategy_exchange_cap(self, strategy: str) -> float | None:
        mgr = self.manager
        strat = mgr.config.strategy(strategy) if mgr is not None else None
        return strat.exchange_cap if strat is not None else None

    def _catcher_risk_caps(self) -> CatcherRiskCaps:
        """Deep catcher caps, read live from the risk config on every plan."""
        mgr = self.manager
        lim = mgr.config.limits if mgr is not None else self.settings.limits
        deep = getattr(lim, "deep_order_cost_cap", None)
        fams = getattr(lim, "deep_order_families", frozenset({"catcher"}))
        if deep is None or "catcher" not in fams or float(deep) <= lim.max_order_cost:
            deep = None  # rollback (<= max_order_cost) -> the normal per-order cap
        min_edge = getattr(lim, "deep_order_min_edge", None)
        return CatcherRiskCaps(
            catcher_exchange_cap=self._strategy_exchange_cap("catcher:deep"),
            account_exchange_cap=self._account_exchange_cap("catcher"),
            max_order_cost=float(lim.max_order_cost),
            deep_order_cost=float(deep) if deep is not None else None,
            deep_order_min_edge=float(min_edge) if min_edge is not None else None,
        )

    def _fade_exchange_cap(self) -> float | None:
        """Per-exchange cap the risk config applies to "sniper:fade" intents: the
        sniper bucket cap and the account per-exchange limit, whichever is lower."""
        caps = [c for c in (self._strategy_exchange_cap("sniper:fade"),
                            self._account_exchange_cap("sniper")) if c is not None]
        return min(caps) if caps else None

    def _start_bots(self) -> None:
        o, sup = self.options, self.supervisor
        assert sup is not None and self.fv is not None and self.mapping is not None
        assert self.exposure is not None and self.kill_switch is not None
        now = self.clock.now()
        exposure = self.exposure
        if "sniper" in o.bots:
            cfg = o.sniper_config or SniperConfig(open_at=o.open_at)
            if cfg.keys == SniperConfig.model_fields["keys"].default:
                # Default keys -> the configured assignment (adds EXTRA4 when usable).
                skeys = tuple(k for k in o.keys.sniper if k in self.gateways
                              and not ("bucket" in o.bots and k in o.keys.bucket))
                if skeys:
                    cfg = cfg.model_copy(update={"keys": skeys})
            gws = {k: self.gateways[k] for k in cfg.keys if k in self.gateways}
            self.key_roles["sniper"] = [k.value for k in gws]
            if now >= cfg.rescan_until and not o.force_bots:
                log.warning("app.sniper_window_passed", rescan_until=cfg.rescan_until)
            elif not gws:
                log.error("app.sniper_no_gateways")
            else:
                sniper_c = self.clients.get(KeyName.SNIPER) or self.clients[KeyName.OPS]
                sseeder = BookSeeder(sniper_c, self._apply_rest_books, reads_per_min=60,
                                     clock=self.clock)
                self.sniper = OpeningSniper(
                    gateways=gws, fair_values=self.fv, mappings=self.mapping, books=self.books,
                    quote_reader=sniper_c, book_seeder=sseeder.fetch_exchanges,
                    clock=self.clock, limits=self.settings.limits, config=cfg,
                    existing_d_delta=lambda: exposure.snapshot().d_delta,
                    record_sniper_candidate=candidate_sink(self.storage, f"sniper-{uuid.uuid4()}"),
                    bus=self.bus, report_path=o.sniper_report_path,
                    mode_note=f"mode: {self.mode_label()}",
                    fade_cap=self._fade_exchange_cap,
                    # D pre-filter = the risk layer's own room (every active measure).
                    account_view=exposure.view,
                )
                sup.spawn("sniper", self.sniper.run, restart=False)
        if "probes" in o.bots:
            # Only a live run writes reports/probe-results-*.md (mock runs must not
            # overwrite it).
            pcfg = o.probe_config or ProbeConfig(write_report=o.target == "live")
            deadline = (pcfg.start_at + timedelta(minutes=30)) if pcfg.start_at else None
            gw = self.gateways.get(KeyName.PROBES)
            if deadline is not None and now >= deadline and not o.force_bots:
                log.warning("app.probes_window_passed", start_at=pcfg.start_at)
            elif gw is None or KeyName.PROBES not in self.clients:
                log.error("app.probes_no_key")
            else:
                self.probes = ProbesBot(
                    gateway=gw,
                    reader=SigProbeReader(self.clients[KeyName.PROBES], self.market_of),
                    fair_values=self.fv, mappings=self.mapping, books=self.books,
                    clock=self.clock, save_result=probe_result_saver(self.storage),
                    config=pcfg, bus=self.bus, kill_switch=_ProbeKillControl(self.kill_switch),
                    console=lambda line: log.info("probes.console", line=line),
                )
                probes, run_p0 = self.probes, o.run_p0
                sup.spawn("probes", lambda: probes.run_all(run_p0=run_p0), restart=False)
        if "catcher" in o.bots:
            ccfg = o.catcher_config or CatcherConfig()
            strat = self.manager.config.strategy("catcher") if self.manager else None
            ccfg = ccfg.model_copy(update={
                "capital_limit": self.settings.limits.max_capital_at_risk,
                "capital_resting_weight": self.settings.limits.car_resting_weight,
                "strategy_budget": strat.budget if strat is not None else ccfg.strategy_budget,
                # Shallow ladder: its own cap (5,000) even though the risk catcher cap is
                # higher now (that headroom is for the deep ladder, via risk_caps).
                "exchange_cap": (min(ccfg.exchange_cap, strat.exchange_cap)
                                 if strat is not None and strat.exchange_cap is not None
                                 and ccfg.exchange_cap is not None else ccfg.exchange_cap),
                "edge_floor": strat.min_edge if strat is not None else ccfg.edge_floor,
            })
            ckeys = [k for k in o.keys.catcher if k in self.gateways]
            if o.catcher_config is not None and ccfg.key not in ckeys:
                ckeys = [ccfg.key] if ccfg.key in self.gateways else []  # explicit key wins
            if ckeys:
                ccfg = ccfg.model_copy(update={"key": ckeys[0]})
            cgw = self.gateways.get(ccfg.key)
            if cgw is None:
                log.error("app.catcher_no_gateway", key=ccfg.key.value)
            else:
                extra = {k: self.gateways[k] for k in ckeys if k is not ccfg.key}
                self.key_roles["catcher"] = [ccfg.key.value, *(k.value for k in extra)]
                self.catcher = Catcher(
                    gateway=cgw, fair_values=self.fv, mappings=self.mapping, books=self.books,
                    clock=self.clock, config=ccfg, exposure_view=exposure.view, bus=self.bus,
                    d_limit=self._d_limit, positions=exposure.expected_positions,
                    extra_gateways=extra, risk_caps=self._catcher_risk_caps,
                    size_multiplier=self.wired.hot_hours,
                    capital_limit=self._live_capital_limit,
                )
                sup.spawn("catcher", self.catcher.run, restart=False)
        if "recycler" in o.bots:
            # Closing sells at/above fair on held positions (Nate ~14:00 ET). Own EXTRA2
            # key (Nate ~14:40); falls back to sharing SNIPER: <= 6 writes/min of its own,
            # never taking the key's real token bucket below ``min_key_tokens_left``.
            # Live default (Nate 15:20): only sell to overpayers, >= fair + 4 pts.
            base_rcfg = o.recycler_config or RecyclerConfig(premium=LIVE_RECYCLER_PREMIUM)
            rcfg = base_rcfg.model_copy(update={
                "max_order_cost": self.settings.limits.max_order_cost})
            if (rcfg.reconfirm_max_wait_s
                    == RecyclerConfig.model_fields["reconfirm_max_wait_s"].default):
                rcfg = rcfg.model_copy(update={
                    "reconfirm_max_wait_s": 2.0 * o.reconcile_interval_s})
            rkey = self._first_usable(o.keys.recycler)
            if (rkey is not None and rkey in self.gateways
                    and rcfg.key == RecyclerConfig.model_fields["key"].default):
                rcfg = rcfg.model_copy(update={"key": rkey})
            self.key_roles["recycler"] = [rcfg.key.value]
            rgw = self.gateways.get(rcfg.key)
            limiter = self.limiters.get(rcfg.key)
            if rgw is None:
                log.error("app.recycler_no_gateway", key=rcfg.key.value)
            else:
                key_tokens = (
                    (lambda lim=limiter: float(lim.buckets[Kind.WRITE].available))
                    if limiter is not None and hasattr(limiter, "buckets") else None)
                self.recycler = Recycler(
                    gateway=rgw, fair_values=self.fv, mappings=self.mapping,
                    holdings=exposure, clock=self.clock, config=rcfg, bus=self.bus,
                    key_tokens=key_tokens, books=self.books,  # take-profit: bids/asks
                    position_poll=self.position_poller,
                )
                # Pause/resume on the kill switch without a restart: poll its state as
                # a backup to the KillEvents (bus).
                ks = self.kill_switch
                if ks is not None:
                    self.recycler.kill_active = lambda: bool(ks.active)
                    # ks.active (polled first) refreshes the shared state file.
                    self.recycler.pause_active = lambda: bool(ks.state.paused)
                sup.spawn("recycler", self.recycler.run, restart=False)
        if "newmkt" in o.bots:
            self._start_new_markets()
        if "mm" in o.bots:
            self._start_market_maker()
        if "bucket" in o.bots:
            self.sweep_buckets = start_sweep_buckets(self)

    # ------------------------------------------------------------------ new markets

    def _mode(self, strategy: str) -> ExecMode:
        assert self.manager is not None
        return self.manager.config.mode_for(strategy)

    def register_market(self, um: Any) -> None:
        """New-market sniper hook: add a newly listed market to the app universe (so
        quote refreshes, seeding and a realtime restart include it)."""
        if self.universe is None:
            return
        mid = um.market.market_id
        if any(m.market.market_id == mid for m in self.universe.markets):
            return
        self.universe.markets.append(um)
        log.info("app.market_registered", market_id=mid, title=um.market.title)

    def _start_new_markets(self) -> None:
        """Wire the new-market sniper (bots/new_markets.py) on its own key (EXTRA5).

        Gating: orders are family ``newmkt`` (LIVE only with ``newmkt`` in
        --live-strategies). While ``newmkt`` is NOT live (paper trial), auto-verify is
        OFF (every new listing waits for Nate's /approve, so a paper run never makes a
        live bot trade an unreviewed market) and the catcher is never asked to rest the
        new exchange if the catcher's mode differs from newmkt's (its orders would be
        live/paper under the wrong flag): the module's own ladder is used instead."""
        o, sup = self.options, self.supervisor
        assert sup is not None and self.mapping is not None and self.ctx is not None
        key = self._first_usable(o.keys.newmkt)
        if key is None or key not in self.gateways or key not in self.https:
            log.error("app.newmkt_no_key", wanted=[k.value for k in o.keys.newmkt])
            self.alert(AlertLevel.CRITICAL, "New-market sniper NOT started",
                       f"Its key ({','.join(k.value for k in o.keys.newmkt)}) is missing or "
                       "failed the startup check; it never borrows another bot's key.")
            return
        live = self._mode("newmkt:ladder") is ExecMode.LIVE
        same_mode = self._mode("catcher") is self._mode("newmkt:ladder")
        base = o.newmkt_config or NewMarketConfig(
            mapping_path=o.mapping_path if o.mapping is None else None,
            inbox_path=DEFAULT_INBOX if o.target == "live" else None)
        cfg = base.model_copy(update={
            "tournament_id": self.ctx.tournament_id,
            "read_key": key.value, "write_key": key.value, "fallback_write_keys": (),
            "auto_verify": bool(base.auto_verify and o.newmkt_auto_verify and live),
            "use_catcher": bool(base.use_catcher and same_mode),
        })
        self.key_roles["newmkt"] = [key.value]
        self.new_markets = build_new_market_sniper(
            http_reader=self.https[key], settings=self.settings, mapping_table=self.mapping,
            fv_engine=self.fv, realtime=_RealtimeProxy(self), catcher=self.catcher,
            gateways={key: self.gateways[key]}, bus=self.bus, clock=self.clock, config=cfg,
            contract_source=o.newmkt_contract_source, quote_source=o.newmkt_quote_source,
            books=self.books, register_market=self.register_market,
        )
        log.warning("app.newmkt", key=key.value, mode=self._mode("newmkt").value,
                    auto_verify=cfg.auto_verify, use_catcher=cfg.use_catcher,
                    inbox=str(cfg.inbox_path) if cfg.inbox_path else None)
        sup.spawn("new_markets", self.new_markets.run, restart=False)

    async def newmkt_command(self, cmd: str, ids: Sequence[str],
                             actor: str = "nate:telegram") -> dict[str, Any]:
        """/approve and /reject from Telegram (via the control API). Only GATES: a
        listing the new-market bot marked pending gets verified/rejected; nothing here
        places an order (any order later goes through the risk manager as usual). Written
        to the bot's inbox so it is applied inside the bot's own loop."""
        nm = self.new_markets
        if nm is None:
            return {"ok": False, "message": "The new-market bot is not running "
                                            "(start the app with --bots ...,newmkt)."}
        path = nm.cfg.inbox_path
        if path is None:  # no inbox (mock/tests): apply in-process
            return {"ok": True, "message": await nm.handle_command(cmd, list(ids), actor)}
        msg = telegram_command(cmd, list(ids), inbox_path=path, actor=actor)
        unknown = [i for i in ids if i.strip() and i.strip() not in nm.pending]
        if unknown and msg.startswith("Queued"):
            msg += (f" Note: {', '.join(unknown)} is not awaiting approval right now "
                    f"(pending: {', '.join(sorted(nm.pending)) or 'none'}).")
        return {"ok": msg.startswith("Queued"), "message": msg,
                "pending": sorted(nm.pending)}

    async def sweep_forecast(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """``POST /sweep_forecast``: a forecast is DATA for the bucket bot (validated
        there); it never places an order itself."""
        if self.sweep_buckets is None:
            return {"ok": False, "error": "The sweep-bucket bot is not running (start the "
                                          "app with --bots ...,bucket)."}
        return self.sweep_buckets.submit_forecast(body, origin="api")

    # ------------------------------------------------------------------ market maker

    def _start_market_maker(self) -> None:
        """Market maker (bots/market_maker.py; Nate ~17:20 ET: small start) on its own
        key(s) (EXTRA8). Strategy ``mm``: LIVE only with ``mm`` in --live-strategies."""
        o, sup = self.options, self.supervisor
        assert sup is not None and self.fv is not None and self.mapping is not None
        assert self.exposure is not None
        keys = tuple(k for k in o.keys.mm if k in self.gateways)
        if not keys:
            log.error("app.mm_no_key", wanted=[k.value for k in o.keys.mm])
            self.alert(AlertLevel.CRITICAL, "Market maker NOT started",
                       f"Its key ({','.join(k.value for k in o.keys.mm)}) is missing or "
                       "failed the startup check; it never borrows another bot's key.")
            return
        cfg = (o.mm_config or MM_START).model_copy(update={
            "keys": keys, "max_order_cost": float(self.settings.limits.max_order_cost)})
        manager, exposure = self.manager, self.exposure
        assert manager is not None
        self.key_roles["mm"] = [k.value for k in keys]
        self.market_maker = build_market_maker(
            gateways={k: self.gateways[k] for k in keys}, fair_values=self.fv,
            mappings=self.mapping, books=self.books, exposure_view=exposure.view,
            positions=exposure.expected_positions, clock=self.clock, bus=self.bus,
            limits_provider=lambda: manager.config, config=cfg,
            resting_orders=resting_from_exposure(exposure.open_entries, self.clock),
            capital_room=self._maker_capital_room,
        )
        log.warning("app.mm", keys=[k.value for k in keys], mode=self._mode("mm").value,
                    inventory_budget=cfg.inventory_budget)
        sup.spawn("market_maker", self.market_maker.run, restart=False)

    # ------------------------------------------------------------------ status

    def _race_status(self, n: int = 8) -> list[dict[str, Any]] | None:
        if not self.exposure:
            return None
        try:
            return list(self.exposure.view().top_races(n))
        except Exception:  # status must never fail on this
            log.exception("app.race_status_failed")
            return None

    def status(self) -> dict[str, Any]:
        fv = self.fv.snapshot() if self.fv else {}
        return {
            "target": self.options.target,
            "mode": self.mode_label(),
            "tournament_id": self.ctx.tournament_id if self.ctx else None,
            "markets": len(self.universe.markets) if self.universe else 0,
            "books": len(self.books),
            "quotes": len(self.quotes.quotes),
            "fair_values": len(fv),
            # Healthy = sockets up AND broadcasts arriving on time (a connected socket
            # that delivers nothing reported "true" for hours on 2026-10-02).
            "realtime_connected": (bool(self.realtime.feed_health()["healthy"])
                                   if self.realtime else None),
            "realtime": self.realtime_status(),
            "position_poll": (self.position_poller.status()
                              if self.position_poller is not None else None),
            "silent_fill_poll": (self.silent_fill_poller.status()
                                 if self.silent_fill_poller is not None else None),
            "exposure": (self.exposure.snapshot().model_dump(mode="json")
                         if self.exposure else None),
            # Exchanges reconciliation quarantined instead of killing (no new opening
            # orders there until ``until``; closing orders still allowed).
            "quarantine": ([{"exchange_id": e.exchange_id, "since": e.since.isoformat(),
                             "until": e.until.isoformat(), "reason": e.reason,
                             "ours": e.ours, "sig": e.sig}
                            for e in self.exposure.quarantine.entries(self.clock.now())]
                           if self.exposure else []),
            # Per-race cap (Nate ~21:00 ET 10-01): top races by worst case vs the cap.
            "race_exposure": self._race_status(),
            "sniper": self._sniper_status(),
            "catcher": self.catcher.status() if self.catcher is not None else None,
            "recycler": self.recycler.status() if self.recycler is not None else None,
            "new_markets": (dict(self.new_markets.summary(), status=self.new_markets.status())
                            if self.new_markets is not None else None),
            "market_maker": (dict(self.market_maker.summary(),
                                  status=self.market_maker.status())
                             if self.market_maker is not None else None),
            "sweep_buckets": (dict(self.sweep_buckets.summary(),
                                   status=self.sweep_buckets.status())
                              if self.sweep_buckets is not None else None),
            "book_seed": self.seeder.stats() if self.seeder is not None else None,
            "startup": dict(self.startup_timings),
            # Account-wide SIG budget: used in the last minute, 429s, queue by priority.
            "account_budget": (self.account_budget.snapshot()
                               if self.account_budget is not None else None),
            "tasks": self.supervisor.summary() if self.supervisor else {},
            "autoscale": self.autoscaler.status() if self.autoscaler is not None else None,
            **wired_status(self),
            "keys": {"roles": self.key_roles, "dropped": self.dropped_keys,
                     "active": [k.value for k in self.https]},
        }

    # ------------------------------------------------------------------ run / stop

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        if self.options.install_signal_handlers:
            for sig in (signal.SIGINT, signal.SIGTERM):
                with contextlib.suppress(NotImplementedError):
                    loop.add_signal_handler(sig, self.request_stop)
        try:
            try:
                await self.start()
            except Exception as exc:
                # e.g. SIG bootstrap / universe fetch failed, or a second instance: tell
                # Nate's phone (the dispatcher is drained in shutdown) before exiting.
                log.exception("app.start_failed")
                self.alert(AlertLevel.CRITICAL, "sigcup FAILED TO START",
                           f"{type(exc).__name__}: {exc}. The process exits; nothing is "
                           "trading. Orders already on SIG (if any) are left as they are.")
                raise
            await self._stop.wait()
            log.warning("app.stopping")
        finally:
            await self.shutdown()

    async def _drain(self) -> None:
        """Stop NEW orders and wait for in-flight order requests (acks recorded) before
        anything else shuts down. Never cancels orders (see module doc)."""
        ex = self.executor
        if ex is None:
            return
        log.warning("app.draining", active=ex.active, in_flight=ex.in_flight,
                    timeout_s=self.options.drain_timeout_s)
        try:
            drained = await ex.drain(self.options.drain_timeout_s)
        except Exception:
            log.exception("app.drain_failed")
            return
        if not drained:
            self.alert(AlertLevel.WARN, "Shutdown drain timed out",
                       f"{ex.active} order call(s) still in flight after "
                       f"{self.options.drain_timeout_s:g} s; the next start inherits them "
                       "(pending rows) for reconciliation.")

    async def _shutdown_cancel_all(self) -> None:
        """LIVE stop: ONE cancel-all per key (the kill switch's dedicated clients) once
        every task is stopped, instead of the bots' paced one-write-per-order wind-down.
        Risk-reducing; never blocks the stop for more than ``shutdown_cancel_timeout_s``."""
        o = self.options
        ks = self.kill_switch
        if (not o.shutdown_cancel_all or o.mode is not ExecMode.LIVE or o.read_only
                or ks is None):
            return
        try:
            counts = await asyncio.wait_for(ks.cancel_all_keys(), o.shutdown_cancel_timeout_s)
        except Exception as exc:
            log.critical("app.shutdown_cancel_all_failed", error=f"{type(exc).__name__}: {exc}",
                         note="orders may still rest; the next start cancels them")
            return
        log.warning("app.shutdown_cancel_all", cancelled=counts, total=sum(counts.values()))

    async def shutdown(self) -> None:
        t0 = time.monotonic()
        await self._drain()
        if self.realtime is not None:
            with contextlib.suppress(Exception):
                await self.realtime.stop()
        if self.dispatcher is not None:
            with contextlib.suppress(Exception):
                await self.dispatcher.drain(timeout_s=3.0)
        if self.supervisor is not None:
            await self.supervisor.stop(grace_s=self.options.bot_stop_grace_s)
        await self._shutdown_cancel_all()
        for close in self._closers:
            with contextlib.suppress(Exception):
                await close()
        for http in [*self.https.values(), *self._kill_https]:
            with contextlib.suppress(Exception):
                await http.aclose()
        if self._telegram is not None:
            with contextlib.suppress(Exception):
                await self._telegram.aclose()
        if self.storage is not None:
            with contextlib.suppress(Exception):
                await self.storage.close()
        self._remove_pidfile()
        if self._lock is not None:
            self._lock.release()
        log.info("app.stopped", seconds=round(time.monotonic() - t0, 2))


# Market maker small start (Nate ~17:20 ET): "mm" StrategyConfig budget 20,000 /
# exchange cap 5,000 in risk/limits.py; the bot's own inventory budget matches.
MM_START = MMConfig(keys=(KeyName.EXTRA8,), inventory_budget=20_000.0)


class _RealtimeProxy:
    """What the new-market sniper sees as ``realtime``: always the app's CURRENT
    SigRealtime (``_realtime_guard`` may replace it). Raises while realtime is down, so
    the bot falls back to REST book polling for that market."""

    def __init__(self, app: App) -> None:
        self._app = app

    @property
    def books(self) -> BookCache:
        return self._app.books

    def add_markets(self, market_ids: Sequence[str]) -> list[str]:
        rt = self._app.realtime
        if rt is None or rt.token is None or not rt.shards or rt.dead_tasks:
            raise RuntimeError("realtime feed is not running")
        # Also remembered by SigRealtime for its own reconnects; a restart by the guard
        # re-reads the app universe (register_market) so the market stays subscribed.
        return rt.add_markets(market_ids)


def _brief(res: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("ok", "error", "drift", "discrepancies", "unknown_orders",
                 "positions_checked", "orders_checked", "killed"):
        if hasattr(res, name):
            v = getattr(res, name)
            out[name] = len(v) if isinstance(v, list | dict | set) else v
    return out


def build_app(settings: Settings, *, mode: ExecMode = ExecMode.PAPER,
              target: Target = "live", **options: Any) -> App:
    """Construct (not start) the app. ``options`` are ``AppOptions`` fields."""
    return App(settings=settings, options=AppOptions(target=target, mode=mode, **options))


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


KNOWN_BOTS = frozenset({"sniper", "probes", "catcher", "recycler", "newmkt", "mm",
                        "bucket"})
PIDFILE_NAME = "sigcup-app.pid"
CMDFILE_NAME = "sigcup-app.cmd"


def _csv(v: str) -> frozenset[str]:
    return frozenset(x.strip() for x in v.split(",") if x.strip())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m sigcup.app", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    tgt = p.add_mutually_exclusive_group(required=True)
    tgt.add_argument("--mock", action="store_true", help="talk to the local mock server")
    tgt.add_argument("--live", action="store_true", help="talk to real SIG")
    md = p.add_mutually_exclusive_group()
    md.add_argument("--paper", action="store_true", help="paper mode (default)")
    md.add_argument("--live-trading", action="store_true",
                    help="allow LIVE orders for --live-strategies (go-live only)")
    p.add_argument("--live-strategies", default="",
                   help="comma list of strategy families sent LIVE, e.g. sniper,probe")
    p.add_argument("--bots", default="sniper,probes",
                   help="bots to run: sniper,probes,catcher,recycler,newmkt,mm,bucket ('' "
                        "for none). newmkt = new-market sniper (key EXTRA5), mm = market "
                        "maker (key EXTRA8), bucket = sweep buckets (key EXTRA4); all OFF "
                        "unless listed, paper unless also in --live-strategies")
    p.add_argument("--run-p0", action="store_true", help="run the live kill-switch probe")
    p.add_argument("--probes-only", default=None,
                   help="run only these probes now, e.g. P3 (adds the probes bot; no report "
                        "file; results go to the database and the log)")
    p.add_argument("--sniper-until", default=None,
                   help="keep the sniper re-scanning until this ET time today, e.g. 23:59 "
                        "(default: open + 15 min)")
    p.add_argument("--sniper-interval", type=float, default=None,
                   help="sniper re-scan interval in seconds (default 30)")
    p.add_argument("--catcher-deep", action="store_true",
                   help="catcher also rests the DEEP ladder (40/60/80/95 pts + bucket-front "
                        "+ after-sweep refill) on the deep target set (Nate ~15:35 ET)")
    p.add_argument("--newmkt-no-auto-verify", action="store_true",
                   help="new-market sniper: never auto-verify a new listing, every one waits "
                        "for Telegram /approve (auto-verify is always off while newmkt is "
                        "not LIVE)")
    p.add_argument("--no-sniper-fade", action="store_true",
                   help="disable the sniper's fade-the-pump path on decided markets")
    p.add_argument("--recycler-mode", choices=("take_profit", "premium"), default=None,
                   help="recycler rule: take_profit (default: sell at >= cost + "
                        "take_frac x (fair - cost), never below cost, takes bids) or "
                        "premium (old: offer at fair + 4 pts)")
    p.add_argument("--recycler-take-frac", type=float, default=None,
                   help="take-profit share of the expected profit (default 0.75; below "
                        "0.75 the risk manager rejects unless risk/limits.py changes too)")
    p.add_argument("--recycler-min-profit", type=float, default=None,
                   help="take-profit minimum profit per share (default 0.02)")
    p.add_argument("--no-recycler-cover", action="store_true",
                   help="disable the recycler's cover mode (2026-10-02: bucket catches "
                        "offered at / 2 pts past the reference price); every position "
                        "then uses the normal recycler rule")
    p.add_argument("--no-bucket-near-ladder", action="store_true",
                   help="sweep buckets: switch the near ladder OFF (2026-10-02 overnight "
                        "test: small orders 6-18 pts from the reference on longshot "
                        "markets); the deep buckets run as before")
    p.add_argument("--no-bucket-forecast-ladder", action="store_true",
                   help="sweep buckets: a forecast gets ONE bucket in front of its "
                        "max_price (the behaviour before 2026-10-02), not a ladder")
    p.add_argument("--mock-url", default=MOCK_BASE_URL)
    p.add_argument("--memory-storage", action="store_true", help="no Postgres")
    p.add_argument("--read-only", action="store_true",
                   help="no write clients at all: even the kill switch cannot cancel (paper "
                        "dry runs next to the live process)")
    p.add_argument("--no-realtime", action="store_true")
    p.add_argument("--trade-poll-reads-per-min", type=float, default=None,
                   help="REST trade-tape fallback while SIG's live feed is silent or late: "
                        "LOW-priority reads a minute (default 12; 0 = off)")
    p.add_argument("--silent-book-refresh-per-min", type=float, default=None,
                   help="while the live feed is silent, REST re-read up to this many "
                        "books a minute whose top differs from the bulk quote (default 0)")
    p.add_argument("--no-external", action="store_true")
    p.add_argument("--no-telegram", action="store_true")
    p.add_argument("--no-control-api", action="store_true")
    p.add_argument("--open-at", help="override the open time (ISO-8601, mock testing)")
    p.add_argument("--force-bots", action="store_true",
                   help="run bots even if their time window has passed")
    p.add_argument("--autoscale-ceiling", type=float, default=None,
                   help="auto-scaler ceiling multiplier, 1.0-2.0 (default: "
                        "SIGCUP_AUTOSCALE_CEILING from .env, else 1.0 = no increase)")
    p.add_argument("--no-autoscale", action="store_true", help="disable the auto-scaler")
    p.add_argument("--drain-timeout-s", type=float, default=60.0,
                   help="on SIGTERM/SIGINT: max seconds to wait for in-flight orders")
    p.add_argument("--bot-stop-grace-s", type=float, default=5.0,
                   help="on stop: seconds the bots get for their own paced wind-down "
                        "before they are stopped hard (default 5)")
    p.add_argument("--no-shutdown-cancel-all", action="store_true",
                   help="LIVE stop: do NOT send one cancel-all per key after the bots stop "
                        "(resting orders then stay on SIG until the next start cancels "
                        "them)")
    add_wiring_args(p)
    p.add_argument("--log-level", default="INFO")
    p.add_argument("--console-logs", action="store_true", help="human-readable logs")
    return p.parse_args(argv)


def sniper_config_from_args(open_at: datetime, until: str | None,
                            interval_s: float | None) -> SniperConfig:
    """All-day sniper (Nate, 2026-10-01): re-scan until ``until`` (ET, HH:MM, today)."""
    kw: dict[str, Any] = {"open_at": open_at}
    if until:
        hh, mm = (int(x) for x in until.split(":"))
        end = open_at.astimezone(ET).replace(hour=hh, minute=mm, second=0, microsecond=0)
        if end <= open_at:
            raise SystemExit(f"--sniper-until {until} must be after the open")
        kw["rescan_window_s"] = (end - open_at).total_seconds()
    if interval_s is not None:
        if interval_s < 5:
            raise SystemExit("--sniper-interval must be >= 5 s (read budget)")
        kw["rescan_interval_s"] = interval_s
    return SniperConfig(**kw)


def options_from_args(a: argparse.Namespace) -> tuple[Settings, AppOptions]:
    target: Target = "mock" if a.mock else "live"
    settings = mock_settings(a.mock_url) if a.mock else load_settings()
    live = bool(a.live_trading)
    strategies = _csv(a.live_strategies)
    families = set(DEFAULT_STRATEGIES) | set(WIRED_STRATEGIES)
    unknown = sorted(strategies - families)
    if unknown:  # e.g. "probes" (the BOT name) would silently leave the probes in paper
        raise SystemExit(f"unknown --live-strategies {unknown}; strategy families are "
                         f"{sorted(families)} (note: 'probe', not 'probes')")
    if live and not strategies:
        raise SystemExit("--live-trading needs --live-strategies (e.g. sniper,probe)")
    if strategies and not live:
        raise SystemExit("--live-strategies only takes effect with --live-trading")
    if live and a.read_only:
        raise SystemExit("--read-only cannot be combined with --live-trading")
    bots = _csv(a.bots)
    probes_only = tuple(sorted(_csv(a.probes_only))) if getattr(a, "probes_only", None) else ()
    if probes_only:
        bots = bots | {"probes"}
    if bots - KNOWN_BOTS:
        raise SystemExit(f"unknown --bots {sorted(bots - KNOWN_BOTS)}; bots are "
                         f"{sorted(KNOWN_BOTS)}")
    opts = AppOptions(
        target=target,
        mode=ExecMode.LIVE if live else ExecMode.PAPER,
        live_strategies=strategies,
        bots=bots,
        run_p0=a.run_p0,
        storage="memory" if a.memory_storage else "postgres",
        realtime=False if a.no_realtime else None,
        external_feeds=False if a.no_external else None,
        telegram=not a.no_telegram and target == "live",
        control_api=not a.no_control_api,
        force_bots=a.force_bots,
        read_only=a.read_only,
        sniper_report_path=DEFAULT_SNIPER_REPORT if target == "live" else None,
        newmkt_auto_verify=not getattr(a, "newmkt_no_auto_verify", False),
        wiring=wiring_from_args(a),
        drain_timeout_s=getattr(a, "drain_timeout_s", 60.0),
        bot_stop_grace_s=getattr(a, "bot_stop_grace_s", 5.0),
        shutdown_cancel_all=not getattr(a, "no_shutdown_cancel_all", False),
    )
    try:
        opts.autoscale = load_autoscale_config(
            cli_ceiling=a.autoscale_ceiling, cli_disabled=a.no_autoscale,
            # Audit file only for the real LIVE process (mock / paper runs never write it).
            **({} if target == "live" and live else {"audit_dir": None}))
    except ValueError as exc:
        raise SystemExit(f"autoscale: {exc}") from None
    if a.open_at:
        opts.open_at = datetime.fromisoformat(a.open_at)
    if a.sniper_until or a.sniper_interval:
        opts.sniper_config = sniper_config_from_args(opts.open_at, a.sniper_until,
                                                     a.sniper_interval)
        opts.probe_config = ProbeConfig(start_at=opts.open_at + timedelta(minutes=1),
                                        p0_earliest=opts.open_at + timedelta(minutes=16),
                                        write_report=target == "live")
    if probes_only:
        opts.probe_config = ProbeConfig(start_at=None, write_report=False, only=probes_only)
    if getattr(a, "no_sniper_fade", False):
        base = opts.sniper_config or SniperConfig(open_at=opts.open_at)
        opts.sniper_config = base.model_copy(update={"fade_enabled": False})
    rupd = {k: v for k, v in (("mode", getattr(a, "recycler_mode", None)),
                              ("take_frac", getattr(a, "recycler_take_frac", None)),
                              ("min_profit", getattr(a, "recycler_min_profit", None)))
            if v is not None}
    if getattr(a, "no_recycler_cover", False):
        rupd["cover_mode_enabled"] = False
    if rupd:
        opts.recycler_config = (opts.recycler_config or RecyclerConfig(
            premium=LIVE_RECYCLER_PREMIUM)).model_copy(update=rupd)
    bupd = {field: False for field, flag in (
        ("near_ladder_enabled", "no_bucket_near_ladder"),
        ("forecast_ladder_enabled", "no_bucket_forecast_ladder")) if getattr(a, flag, False)}
    if bupd:
        # Same default as start_sweep_buckets (forecast file only on the live target).
        opts.bucket_config = (opts.bucket_config or BucketConfig(
            forecast_path=DEFAULT_FORECAST_PATH if target == "live" else None)).model_copy(
            update=bupd)
    if getattr(a, "catcher_deep", False):
        opts.catcher_config = (opts.catcher_config or CatcherConfig()).model_copy(
            # AGGRESSIVE (Nate ~17:45 ET 10-01): bot sizing unlimited; the account's 100%
            # capital-at-risk cap and the 15k per-order cap are what bind. Was (Nate 16:40):
            # 75k deep inside 110k resting, 2k/order, 1.5k/deep level, 5k/15k per exchange.
            update={"deep_enabled": True, "deep_resting_budget": 250_000.0,
                    "resting_budget": 400_000.0, "per_order_notional": 5_000.0,
                    "max_shares": 500_000, "exchange_cap": None,
                    "deep_level_cost": 3_000.0, "deep_exchange_cap_default": 10_000_000.0})
    tp = {k: v for k, v in (
        ("reads_per_min", getattr(a, "trade_poll_reads_per_min", None)),
        ("book_refresh_per_min", getattr(a, "silent_book_refresh_per_min", None)))
          if v is not None}
    if tp:
        opts.trade_poll = replace(opts.trade_poll or TradePollConfig(), **tp)
    return settings, opts


def main(argv: Sequence[str] | None = None) -> None:
    a = parse_args(argv)
    configure_logging(a.log_level, json=not a.console_logs)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per request
    settings, opts = options_from_args(a)
    opts.launch_cmd = [sys.executable, "-m", "sigcup.app",
                       *(sys.argv[1:] if argv is None else argv)]
    app = App(settings=settings, options=opts)
    asyncio.run(app.run())


if __name__ == "__main__":
    main()
