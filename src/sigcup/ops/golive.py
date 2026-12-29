"""Go-live tooling for Nate: ``sigcup check`` and ``sigcup preview``.

``run_checks`` is the automated go-live checklist (day-1 spec sections 4 and 5). It only
READS from SIG (about 7 GET requests on the ops key plus one GET /account per other key)
and never places or cancels anything. Every check returns PASS / WARN / FAIL / INFO with
a plain-English explanation; the CLI exits non-zero if anything FAILs.

``run_preview`` starts a short read-only data plane (the real ``App`` with no bots, no
write clients, memory storage, a throwaway kill-state file and ONLY the ops key, so it
cannot eat the read budget of the bot keys of a process that is already running), lets
the external feeds warm up, then asks the sniper what it would buy right now.

Secrets: no key is ever printed. ``SigHttp`` scrubs keys from errors; ``_redact`` is a
second line of defence on every detail string.
"""

from __future__ import annotations

import asyncio
import dataclasses
import re
import shutil
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx
from pydantic import SecretStr

from sigcup.clients.sig_client import SigClient, SigContext, SigHttp, bootstrap
from sigcup.clients.sig_parse import AccountInfo
from sigcup.core.clock import ET, OPEN_AT
from sigcup.core.config import PROJECT_ROOT, Settings
from sigcup.core.models import CORE_KEYS, KeyName, MappingRow, MappingStatus, Party
from sigcup.data.mapping import MappingTable
from sigcup.ops.health import ClockDriftMonitor
from sigcup.risk.state import RiskState

DEFAULT_MAPPING = PROJECT_ROOT / "data" / "mappings" / "race_map.csv"
TELEGRAM_TOKEN_RE = re.compile(r"^\d{6,12}:[A-Za-z0-9_-]{30,}$")
UNVERIFIED_LABEL = "NOT TRADABLE (unverified)"
EXPECTED_BALANCE = 100_000.0


class Status(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    INFO = "INFO"


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str


async def _pg_ping(dsn: str) -> None:
    import asyncpg

    conn = await asyncio.wait_for(asyncpg.connect(dsn), timeout=4.0)
    try:
        await conn.fetchval("SELECT 1")
    finally:
        await conn.close()


async def _measure_drift() -> float | None:
    reading = await ClockDriftMonitor(timeout_s=2.0).measure()
    return reading.drift_s


@dataclass
class CheckDeps:
    """Everything external, injectable for tests."""

    transport: httpx.AsyncBaseTransport | None = None
    measure_drift: Callable[[], Awaitable[float | None]] = _measure_drift
    pg_ping: Callable[[str], Awaitable[None]] = _pg_ping
    disk_usage: Callable[[Path], Any] = shutil.disk_usage
    now: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))
    mapping_path: Path = DEFAULT_MAPPING
    open_at: datetime = OPEN_AT
    price_ids: Sequence[str] | None = None  # default: exchange ids from the mapping
    disk_path: Path = PROJECT_ROOT


def _secrets(settings: Settings) -> list[str]:
    out: list[str] = []
    for name in ("kalshi_api_key_id", "anthropic_api_key", "telegram_bot_token",
                 *(f"sig_api_key_{k.value}" for k in KeyName)):
        v = getattr(settings, name, None)
        if isinstance(v, SecretStr) and v.get_secret_value():
            out.append(v.get_secret_value())
    return out


def _redact(text: str, secrets: Sequence[str]) -> str:
    for s in secrets:
        if len(s) >= 6:
            text = text.replace(s, "***")
    return text


def _err(exc: BaseException) -> str:
    msg = str(exc).strip()
    return f"{type(exc).__name__}: {msg}"[:160] if msg else type(exc).__name__


def _human_delta(seconds: float) -> str:
    s = int(abs(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


# --------------------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------------------


async def _sig_checks(settings: Settings, deps: CheckDeps,
                      mapping: MappingTable | None) -> list[CheckResult]:
    """Keys, balance, tournament, prices, open orders (all SIG reads)."""
    results: list[CheckResult] = []
    present = settings.available_keys()
    missing = [k.value for k in CORE_KEYS if k not in present]  # EXTRA keys are optional
    if KeyName.OPS not in present:
        results.append(CheckResult("SIG API keys", Status.FAIL,
                                   "SIG_API_KEY_OPS is not set in .env; cannot check SIG."))
        return results
    try:
        ctx = await bootstrap(settings, KeyName.OPS, transport=deps.transport)
    except Exception as exc:
        results.append(CheckResult(
            "SIG API keys", Status.FAIL,
            f"ops key could not reach SIG (GET /account + tournament): {_err(exc)}"))
        return results

    # Every other key: GET /account, same profile as ops.
    bad: list[str] = []
    others = [k for k in present if k is not KeyName.OPS]
    for k in others:
        http = SigHttp(key_name=k, api_key=settings.sig_key(k), base_url=ctx.base_url,
                       transport=deps.transport)
        try:
            acct = AccountInfo.model_validate(await http.get("/account"))
            if acct.id != ctx.profile_id:
                bad.append(f"{k.value}: belongs to a DIFFERENT account")
        except Exception as exc:
            bad.append(f"{k.value}: {_err(exc)}")
        finally:
            await http.aclose()
    who = f"account '{ctx.username or ctx.profile_id}'"
    if bad or missing:
        parts = [*bad, *(f"{m}: not set in .env" for m in missing)]
        results.append(CheckResult("SIG API keys", Status.FAIL,
                                   f"{len(present) - len(bad)} of {len(present)} keys OK; "
                                   "problems: "
                                   + "; ".join(parts)))
    else:
        results.append(CheckResult("SIG API keys", Status.PASS,
                                   f"all {len(present)} keys work and all belong to {who}."))

    ops_http = SigHttp(key_name=KeyName.OPS, api_key=settings.sig_key(KeyName.OPS),
                       base_url=ctx.base_url, transport=deps.transport)
    client = SigClient(ops_http, tournament_id=ctx.tournament_id,
                       tournament_slug=ctx.tournament_slug)
    try:
        results.append(_balance_check(ctx))
        results.append(await _tournament_check(client, ctx))
        results.append(await _prices_check(client, deps, mapping))
        results.append(await _open_orders_check(client))
    finally:
        await client.aclose()
    return results


def _balance_check(ctx: SigContext) -> CheckResult:
    bal, init = ctx.my_balance, ctx.initial_balance or EXPECTED_BALANCE
    if bal is None:
        return CheckResult("Balance", Status.WARN,
                           "SIG did not return a tournament balance (not enrolled yet?).")
    if abs(bal - init) < 0.01:
        return CheckResult("Balance", Status.PASS, f"{bal:,.2f} SUSQies (the full starting "
                                                   "balance, nothing spent yet).")
    return CheckResult("Balance", Status.WARN,
                       f"{bal:,.2f} SUSQies; starting balance is {init:,.0f}. Expected "
                       "before go-live; normal after trading starts.")


async def _tournament_check(client: SigClient, ctx: SigContext) -> CheckResult:
    try:
        t = await client.get_tournament()
    except Exception as exc:
        return CheckResult("Tournament", Status.FAIL, f"could not read tournament: {_err(exc)}")
    base = f"'{t.name}' id {t.id}, status {t.status}"
    if t.is_pending_enrolment:
        return CheckResult("Tournament", Status.FAIL, base + "; enrolment is still PENDING.")
    if t.status in ("active", "live", "open"):
        return CheckResult("Tournament", Status.PASS, base + ".")
    if t.status == "ended":
        return CheckResult("Tournament", Status.FAIL, base + ": the tournament has ended.")
    start = t.start_date.astimezone(ET).strftime("%b %d %H:%M ET") if t.start_date else "?"
    return CheckResult("Tournament", Status.WARN,
                       base + f" (starts {start}). Normal before the open.")


async def _prices_check(client: SigClient, deps: CheckDeps,
                        mapping: MappingTable | None) -> CheckResult:
    ids = list(deps.price_ids) if deps.price_ids is not None else (
        [r.sig_exchange_id for r in mapping.rows()] if mapping is not None else [])
    ids = ids[:100]  # exactly one bulk call
    if not ids:
        return CheckResult("Books / prices", Status.FAIL,
                           "no exchange ids to test (mapping file missing?).")
    try:
        res = await client.get_prices(ids)
    except Exception as exc:
        return CheckResult("Books / prices", Status.FAIL,
                           f"bulk prices call failed: {_err(exc)}")
    two_sided = sum(q.best_bid is not None and q.best_ask is not None for q in res.quotes)
    if not res.quotes:
        return CheckResult("Books / prices", Status.FAIL,
                           f"asked for {len(ids)} exchanges, got no prices back.")
    detail = (f"{len(res.quotes)} of {len(ids)} exchanges priced, {two_sided} with both a "
              f"bid and an ask (one bulk call).")
    if two_sided == 0:
        return CheckResult("Books / prices", Status.WARN, detail + " Books look empty.")
    return CheckResult("Books / prices", Status.PASS, detail)


async def _open_orders_check(client: SigClient) -> CheckResult:
    try:
        orders = await client.list_orders("open")
    except Exception as exc:
        return CheckResult("Open orders on SIG", Status.WARN,
                           f"could not list open orders: {_err(exc)}")
    if not orders:
        return CheckResult("Open orders on SIG", Status.PASS, "none (as expected before "
                                                              "go-live).")
    return CheckResult("Open orders on SIG", Status.WARN,
                       f"{len(orders)} open order(s). Before go-live we expect 0; the "
                       "app cancels all at live startup. Manual website orders confuse "
                       "reconciliation.")


def _load_mapping(path: Path) -> tuple[MappingTable | None, CheckResult]:
    try:
        table = MappingTable.load(path)
    except FileNotFoundError:
        return None, CheckResult("Mapping (race_map.csv)", Status.FAIL, f"{path} not found.")
    except Exception as exc:
        return None, CheckResult("Mapping (race_map.csv)", Status.FAIL,
                                 f"file is invalid: {_err(exc)}")
    rows = table.rows()
    verified = sum(r.status is MappingStatus.VERIFIED for r in rows)
    auto = sum(r.status is MappingStatus.AUTO for r in rows)
    rejected = sum(r.status is MappingStatus.REJECTED for r in rows)
    detail = (f"{verified} verified (tradable), {auto} auto (machine-matched, not "
              f"tradable), {rejected} rejected.")
    if verified == 0:
        return table, CheckResult("Mapping (race_map.csv)", Status.FAIL,
                                  detail + " Nothing can trade until Nate approves rows.")
    return table, CheckResult("Mapping (race_map.csv)", Status.PASS, detail)


def _kill_check(settings: Settings) -> CheckResult:
    try:
        st = RiskState(settings.kill_switch_state_file)
    except Exception as exc:
        return CheckResult("Kill switch", Status.FAIL, f"cannot read state: {_err(exc)}")
    if st.load_error:
        return CheckResult("Kill switch", Status.FAIL, st.load_error)
    if st.killed:
        return CheckResult("Kill switch", Status.FAIL,
                           f"KILLED ({st.kill_reason}). Re-enable with "
                           "`sigcup enable --reason '...'` when safe.")
    if st.paused:
        return CheckResult("Kill switch", Status.FAIL,
                           f"PAUSED ({st.pause_reason}). Re-enable with "
                           "`sigcup enable --reason '...'`.")
    d = st.as_dict()
    off = [*d.get("disabled_bots", []), *d.get("disabled_strategies", [])]
    if off:
        return CheckResult("Kill switch", Status.WARN, f"armed, but disabled: {off}.")
    return CheckResult("Kill switch", Status.PASS, "armed and not engaged (trading allowed).")


async def _clock_check(deps: CheckDeps) -> CheckResult:
    try:
        drift = await deps.measure_drift()
    except Exception as exc:
        return CheckResult("Clock drift", Status.WARN, f"could not measure: {_err(exc)}")
    if drift is None:
        return CheckResult("Clock drift", Status.WARN,
                           "no time server answered (UDP port 123 blocked?).")
    ms = drift * 1000
    if drift > 2.0:
        return CheckResult("Clock drift", Status.FAIL,
                           f"{ms:,.0f} ms off. Above 2 s the risk manager kills trading. "
                           "Fix the system clock (chrony / macOS 'Set time automatically').")
    if drift > 0.1:
        return CheckResult("Clock drift", Status.WARN, f"{ms:,.0f} ms off (target < 100 ms).")
    return CheckResult("Clock drift", Status.PASS, f"{ms:.0f} ms off (target < 100 ms).")


async def _postgres_check(settings: Settings, deps: CheckDeps) -> CheckResult:
    try:
        await deps.pg_ping(settings.database_url)
    except Exception as exc:
        return CheckResult("Postgres", Status.WARN,
                           f"not reachable ({type(exc).__name__}). The app still runs and "
                           "buffers logs in memory, but start it: "
                           "`docker compose -f infra/docker-compose.yml up -d postgres`.")
    return CheckResult("Postgres", Status.PASS, "reachable (all logging will be stored).")


def _telegram_check(settings: Settings) -> CheckResult:
    tok = settings.telegram_bot_token.get_secret_value() if settings.telegram_bot_token else ""
    if not tok:
        return CheckResult("Telegram alerts", Status.WARN,
                           "TELEGRAM_BOT_TOKEN not set: no phone alerts.")
    if not TELEGRAM_TOKEN_RE.match(tok):
        return CheckResult("Telegram alerts", Status.WARN,
                           f"token looks wrong ({len(tok)} chars; a real one looks like "
                           "123456789:AA... and is ~46 chars). Re-copy it from @BotFather.")
    if not settings.telegram_chat_id:
        return CheckResult("Telegram alerts", Status.WARN,
                           "token OK but TELEGRAM_CHAT_ID not set "
                           "(run scripts/telegram_chat_id.py).")
    return CheckResult("Telegram alerts", Status.PASS,
                       "token and chat id configured (send a test: "
                       "scripts/telegram_test.py).")


def _kalshi_check(settings: Settings) -> CheckResult:
    p = Path(settings.kalshi_private_key_path)
    p = p if p.is_absolute() else PROJECT_ROOT / p
    has_id = settings.kalshi_api_key_id is not None
    if not p.is_file():
        return CheckResult("Kalshi key", Status.WARN,
                           f"private key file not found at {settings.kalshi_private_key_path}: "
                           "Kalshi uses 15 s REST polling instead of the live stream.")
    try:
        head = p.read_text(encoding="utf-8", errors="replace")[:40]
    except OSError as exc:
        return CheckResult("Kalshi key", Status.WARN, f"key file unreadable: {_err(exc)}")
    if "BEGIN" not in head:
        return CheckResult("Kalshi key", Status.WARN, "key file is not a PEM private key.")
    if not has_id:
        return CheckResult("Kalshi key", Status.WARN,
                           "key file present but KALSHI_API_KEY_ID not set.")
    return CheckResult("Kalshi key", Status.PASS, "key id and private key file present.")


def _disk_check(deps: CheckDeps) -> CheckResult:
    try:
        du = deps.disk_usage(deps.disk_path)
    except OSError as exc:
        return CheckResult("Disk space", Status.WARN, f"could not check: {_err(exc)}")
    free_gb = du.free / 1e9
    detail = f"{free_gb:,.1f} GB free of {du.total / 1e9:,.0f} GB."
    if free_gb < 1:
        return CheckResult("Disk space", Status.FAIL, detail + " Postgres may stop writing.")
    if free_gb < 5:
        return CheckResult("Disk space", Status.WARN, detail + " Getting low.")
    return CheckResult("Disk space", Status.PASS, detail)


def _time_check(deps: CheckDeps) -> CheckResult:
    now = deps.now()
    delta = (deps.open_at - now).total_seconds()
    at = deps.open_at.astimezone(ET).strftime("%H:%M:%S ET %b %d")
    if delta > 0:
        return CheckResult("Time to open", Status.INFO,
                           f"trading opens in {_human_delta(delta)} ({at}).")
    return CheckResult("Time to open", Status.INFO,
                       f"trading has been open for {_human_delta(delta)} (since {at}).")


# --------------------------------------------------------------------------------------
# Orchestration and rendering
# --------------------------------------------------------------------------------------


async def run_checks(settings: Settings, deps: CheckDeps | None = None) -> list[CheckResult]:
    deps = deps or CheckDeps()
    mapping, mapping_res = _load_mapping(deps.mapping_path)
    sig, clock_res, pg_res = await asyncio.gather(
        _sig_checks(settings, deps, mapping), _clock_check(deps),
        _postgres_check(settings, deps))
    results = [
        *sig,
        mapping_res,
        _kill_check(settings),
        clock_res,
        pg_res,
        _telegram_check(settings),
        _kalshi_check(settings),
        _disk_check(deps),
        _time_check(deps),
    ]
    secrets = _secrets(settings)
    return [dataclasses.replace(r, detail=_redact(r.detail, secrets)) for r in results]


def overall_ok(results: Sequence[CheckResult]) -> bool:
    return not any(r.status is Status.FAIL for r in results)


def format_results(results: Sequence[CheckResult]) -> str:
    width = max(len(r.name) for r in results) if results else 10
    lines = [f"{'Status':<6}  {'Check':<{width}}  What it means", "-" * (width + 60)]
    for r in results:
        lines.append(f"{r.status.value:<6}  {r.name:<{width}}  {r.detail}")
    n_fail = sum(r.status is Status.FAIL for r in results)
    n_warn = sum(r.status is Status.WARN for r in results)
    lines.append("")
    if n_fail:
        lines.append(f"NOT READY: {n_fail} FAIL, {n_warn} WARN. Fix every FAIL before go-live.")
    else:
        lines.append(f"READY: no FAILs ({n_warn} WARN to review).")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Preview
# --------------------------------------------------------------------------------------


class PreviewMapping:
    """MappingProvider for the preview only: optionally treats ``auto`` rows as if they
    were verified so Nate can see what the sniper WOULD do, with the title clearly
    labelled. Never handed to anything that can trade."""

    def __init__(self, table: MappingTable, include_unverified: bool) -> None:
        self._table = table
        self._include = include_unverified

    def _promoted(self, row: MappingRow) -> bool:
        return self._include and row.status is MappingStatus.AUTO

    def get(self, exchange_id: str) -> MappingRow | None:
        row = self._table.get(exchange_id)
        if row is not None and self._promoted(row):
            return row.model_copy(update={"title": f"[{UNVERIFIED_LABEL}] {row.title}"})
        return row

    def is_verified(self, exchange_id: str) -> bool:
        row = self._table.get(exchange_id)
        if row is None:
            return False
        return row.tradable or self._promoted(row)

    def party(self, exchange_id: str) -> Party | None:
        return self._table.party(exchange_id)

    def rows(self) -> Sequence[MappingRow]:
        return self._table.rows()


def preview_settings(settings: Settings, state_dir: Path) -> Settings:
    """Ops key only (bot keys untouched), throwaway kill state, no Telegram."""
    return settings.model_copy(update={
        "sig_api_key_sniper": None,
        "sig_api_key_probes": None,
        "sig_api_key_logger": None,
        "kill_switch_state_file": str(state_dir / "kill_switch.json"),
        "telegram_bot_token": None,
        "telegram_chat_id": None,
    })


async def run_preview(
    settings: Settings,
    *,
    seconds: float = 60.0,
    include_unverified: bool = False,
    top: int = 20,
    mapping_path: Path = DEFAULT_MAPPING,
    target: str = "live",
    transport: httpx.AsyncBaseTransport | None = None,
    progress: Callable[[str], None] = print,
    app_overrides: dict[str, Any] | None = None,
) -> str:
    """Start the read-only data plane, warm up ``seconds``, return the sniper table."""
    from sigcup.app import App, AppOptions
    from sigcup.bots.sniper import main_preview
    from sigcup.core.models import ExecMode

    if KeyName.OPS not in settings.available_keys():
        raise RuntimeError("SIG_API_KEY_OPS is not set in .env")
    tmp = Path(tempfile.mkdtemp(prefix="sigcup-preview-"))
    psettings = preview_settings(settings, tmp)
    table = MappingTable.load(mapping_path)
    opts = AppOptions(
        target="mock" if target == "mock" else "live", mode=ExecMode.PAPER,
        live_strategies=frozenset(), bots=frozenset(), storage="memory",
        mapping=table, mapping_path=mapping_path, read_only=True,
        telegram=False, heartbeat=False, control_api=False, leaderboard=False,
        reconcile=False, clock_monitor=False, install_signal_handlers=False,
        reads_per_min=40.0, seed_reads_per_min=30.0, sniper_report_path=None,
        transport=transport, **(app_overrides or {}),
    )
    app = App(settings=psettings, options=opts)
    try:
        progress("Starting read-only data plane (ops key only, no orders possible) ...")
        await app.start()
        progress(f"Warming up external feeds and fair values for {seconds:.0f} s ...")
        await asyncio.sleep(seconds)
        assert app.fv is not None and app.seeder is not None
        ops = app.clients[KeyName.OPS]
        n_fv = len(app.fv.snapshot())
        progress(f"Fair values: {n_fv}; books: {len(app.books)}. Asking the sniper ...")
        text = await main_preview(
            fair_values=app.fv, mappings=PreviewMapping(table, include_unverified),
            books=app.books, quote_reader=ops, book_seeder=app.seeder.fetch_exchanges,
            limits=psettings.limits, top=top,
        )
    finally:
        await app.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)
    verified = table.counts().get("verified", 0)
    notes: list[str] = []
    if include_unverified:
        notes.append(f"Rows marked [{UNVERIFIED_LABEL}] use machine-matched mappings that "
                     "Nate has not approved. The real sniper will NOT trade them.")
    elif verified == 0:
        notes.append("0 verified mappings, so the sniper has nothing it may trade. Re-run "
                     "with --include-unverified to see what it WOULD do.")
    return "\n\n".join([text, *notes])
