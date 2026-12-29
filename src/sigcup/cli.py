"""``sigcup`` command line: kill switch control that works even if the main process is
down.

    sigcup kill [--reason TEXT]       block new orders, cancel-all on every key (retried
                                      until 200), persist the killed state
    sigcup enable --reason TEXT       Nate only: re-enable trading (asks for confirmation)
    sigcup status                     show kill/pause state (and the live process status)
    sigcup check                      go-live checklist: PASS/WARN/FAIL table (read-only)
    sigcup preview [--seconds 60] [--include-unverified]
                                      what the sniper would buy right now (read-only)
    sigcup watchdog [--start-if-down]  supervise the app: restart on crash/freeze;
                                      keep infra/ladder_sync.py running
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import httpx
import typer

from sigcup.core.config import Settings, load_settings
from sigcup.core.logging import configure_logging
from sigcup.ops.kill_switch import build_cli_kill
from sigcup.risk.state import RiskState

app = typer.Typer(help="SIG Cup trading system control.", no_args_is_help=True,
                  add_completion=False)


def _settings() -> Settings:
    return load_settings()


async def _kill(settings: Settings, reason: str) -> int:
    state = RiskState(settings.kill_switch_state_file)
    # Step 1 first: block new intents before any network work.
    try:
        state.set_killed(reason, "manual:cli")
        typer.echo(f"Blocked: kill state written to {state.path}")
    except OSError as exc:
        typer.echo(f"WARNING: could not write kill state file: {exc}", err=True)
    try:
        cli = await build_cli_kill(settings, state=state)
    except RuntimeError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        return 1
    try:
        report = await cli.kill_switch.engage(reason, "manual:cli")
        if not report.confirmed:
            typer.echo("cancel-all not yet confirmed on every key; still retrying ...")
        counts = await cli.kill_switch.wait_cancels()
        for key, n in counts.items():
            typer.echo(f"  {key}: cancel-all OK ({n} cancelled)")
        typer.echo("KILLED. All open orders cancelled. Re-enable with: "
                   "sigcup enable --reason '...'")
        return 0
    finally:
        await cli.aclose()


@app.command()
def kill(
    reason: Annotated[str, typer.Option(help="Why (recorded).")] = "manual kill from CLI",
) -> None:
    """Engage the kill switch: block, cancel all orders on every key, stop bots."""
    raise typer.Exit(asyncio.run(_kill(_settings(), reason)))


@app.command()
def enable(
    reason: Annotated[str, typer.Option(help="Why trading is safe again (recorded).")],
    yes: Annotated[bool, typer.Option("--yes", help="Skip the confirmation prompt.")] = False,
) -> None:
    """Re-enable trading after a kill or loss-stop pause (Nate only)."""
    if len(reason.strip()) < 3:
        typer.echo("ERROR: a meaningful --reason is required", err=True)
        raise typer.Exit(2)
    if not yes and not typer.confirm("Re-enable trading? This clears kill, pause and "
                                     "every bot/strategy disable"):
        typer.echo("Aborted; still killed.")
        raise typer.Exit(1)
    state = RiskState(_settings().kill_switch_state_file)
    state.enable_all(reason, "manual:cli")
    typer.echo(f"Enabled ({reason}). The running process picks this up within ~1 s.")


@app.command()
def status() -> None:
    """Show kill/pause state from the state file and, if running, the live process."""
    settings = _settings()
    state = RiskState(settings.kill_switch_state_file)
    data = state.as_dict()
    data["history"] = data.get("history", [])[-5:]
    typer.echo(json.dumps(data, indent=2, default=str))
    try:
        r = httpx.get(f"http://127.0.0.1:{settings.control_api_port}/status", timeout=1.0)
        typer.echo("live process: " + json.dumps(r.json(), indent=2, default=str))
    except (httpx.HTTPError, ValueError):
        typer.echo("live process: not reachable")


def _quiet_logs() -> None:
    import logging

    configure_logging("ERROR", json=False)
    logging.getLogger("httpx").setLevel(logging.WARNING)


@app.command()
def check() -> None:
    """Go-live checklist (read-only). Exit code 1 if anything FAILs.

    Checks keys, balance, tournament, books, mapping, kill switch, clock, Postgres,
    Telegram, Kalshi key, disk, open orders and time to open.
    """
    from sigcup.ops.golive import format_results, overall_ok, run_checks

    _quiet_logs()
    typer.echo("Running go-live checks (read-only, no orders) ...\n")
    results = asyncio.run(run_checks(_settings()))
    typer.echo(format_results(results))
    raise typer.Exit(0 if overall_ok(results) else 1)


@app.command()
def preview(
    seconds: Annotated[float, typer.Option(help="Warm-up time for feeds/fair values.")] = 60.0,
    include_unverified: Annotated[bool, typer.Option(
        "--include-unverified",
        help="Also show unapproved (auto) mappings, labelled NOT TRADABLE.")] = False,
    top: Annotated[int, typer.Option(help="How many candidates to list.")] = 20,
) -> None:
    """Show what the opening sniper would buy right now (read-only, ops key only)."""
    from sigcup.ops.golive import run_preview

    _quiet_logs()
    try:
        text = asyncio.run(run_preview(_settings(), seconds=seconds,
                                       include_unverified=include_unverified, top=top,
                                       progress=typer.echo))
    except RuntimeError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo("")
    typer.echo(text)


async def _run_dashboard(settings: Settings, port: int, telegram: bool,
                         db_url: str | None) -> None:
    from sigcup.ops.control_api import control_token_from_env
    from sigcup.ops.dashboard import create_app, serve
    from sigcup.ops.dashboard_queries import (
        DashboardData,
        LocalFiles,
        PgDataSource,
        control_status_fn,
    )
    from sigcup.ops.remote_kill import KillResult, engage_kill
    from sigcup.ops.telegram_bot import TelegramCommandBot, control_api_newmkt

    control_url = f"http://127.0.0.1:{settings.control_api_port}"
    source = PgDataSource(db_url or settings.database_url)
    data = DashboardData(source, status=control_status_fn(control_url),
                         files=LocalFiles(kill_state_file=settings.kill_switch_state_file))

    async def kill(reason: str) -> KillResult:
        return await engage_kill(control_url, reason)

    tasks = [asyncio.create_task(serve(create_app(data, kill), port), name="dashboard")]
    bot: TelegramCommandBot | None = None
    if telegram:
        token, chat = settings.telegram_bot_token, settings.telegram_chat_id
        if token is None or not token.get_secret_value() or not chat:
            typer.echo("Telegram not configured (token or chat id missing): web only.")
        else:
            bot = TelegramCommandBot(
                token=token, chat_id=chat, data=data, kill=kill,
                newmkt=control_api_newmkt(control_url, control_token_from_env()))
            tasks.append(asyncio.create_task(bot.run(), name="telegram_bot"))
    typer.echo(f"Dashboard: http://127.0.0.1:{port}/  (Ctrl-C to stop)"
               + ("  + Telegram commands" if bot else ""))
    try:
        # uvicorn returns on Ctrl-C; then stop the Telegram poller too.
        await asyncio.wait(tasks[:1])  # the web server; the bot never ends on its own
        exc = tasks[0].exception() if not tasks[0].cancelled() else None
        if exc is not None:
            typer.echo(f"dashboard stopped: {type(exc).__name__}", err=True)
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if bot is not None:
            await bot.aclose()
        await source.aclose()


@app.command()
def dashboard(
    port: Annotated[int, typer.Option(help="Web port (binds 127.0.0.1 only).")] = 8080,
    telegram: Annotated[bool, typer.Option(
        "--telegram/--no-telegram", help="Also answer Telegram commands.")] = True,
    db_url: Annotated[str | None, typer.Option(
        help="Postgres URL (read-only use). Default: DATABASE_URL from .env.")] = None,
) -> None:
    """Plain-English web dashboard + Telegram commands (read-only; separate process from
    the trading app, safe to restart any time)."""
    configure_logging("INFO", json=True)
    asyncio.run(_run_dashboard(_settings(), port, telegram, db_url))


@app.command("account-snapshot")
def account_snapshot(
    interval: Annotated[float, typer.Option(help="Seconds between snapshots.")] = 60.0,
    key: Annotated[str, typer.Option(help="SIG key to read with (e.g. extra8).")] = "ops",
) -> None:
    """Copy SIG's real balance, P&L and positions into Postgres for the dashboard
    (read-only against SIG: 3 GETs per cycle on the ops key; never trades)."""
    from sigcup.core.models import KeyName
    from sigcup.ops.account_snapshot import run as run_snapshot

    configure_logging("INFO", json=True)
    asyncio.run(run_snapshot(_settings(), interval_s=max(5.0, interval), key=KeyName(key)))


# --------------------------------------------------------------------------------------
# AI intelligence agents (analysis + proposals only; never in the order path)
# --------------------------------------------------------------------------------------

agents_app = typer.Typer(help="LLM intelligence agents: analyse and propose (never trade).",
                         no_args_is_help=True)
app.add_typer(agents_app, name="agents")


@agents_app.command("run")
def agents_run(
    only: Annotated[str, typer.Option(help="Comma list of agents (default: all).")] = "",
) -> None:
    """Run all agents on their schedules until Ctrl-C (separate from the trading app)."""
    import signal

    from sigcup.agents.config import load_agents_config
    from sigcup.agents.runner import AgentRunner, build_wiring

    configure_logging("INFO", json=True)
    cfg = load_agents_config()
    names = [n.strip() for n in only.split(",") if n.strip()] or None

    async def main() -> None:
        wiring = build_wiring(cfg)
        if wiring.deps.llm is None:
            typer.echo("ERROR: ANTHROPIC_API_KEY is not set", err=True)
            raise typer.Exit(1)
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
        try:
            await AgentRunner(wiring.deps, names).run_forever(stop)
        finally:
            await wiring.aclose()

    asyncio.run(main())


@agents_app.command("once")
def agents_once(
    name: Annotated[str, typer.Argument(help="position_reviewer | opportunity_scout | "
                                             "strategy_analyst | competitor_intel")],
    dry_run: Annotated[bool, typer.Option("--dry-run", help=(
        "No Telegram, no gateway actions. Still makes the Claude call (costs money) "
        "and appends to the report file marked DRY RUN."))] = False,
    deep: Annotated[bool, typer.Option("--deep", help="Use the deep model.")] = False,
    no_llm: Annotated[bool, typer.Option("--no-llm", help=(
        "Build and print the data snapshot only; no Claude call."))] = False,
) -> None:
    """Run one agent once and print the result."""
    from sigcup.agents.base import run_agent
    from sigcup.agents.config import load_agents_config
    from sigcup.agents.runner import AGENTS, build_wiring

    _quiet_logs()
    if name not in AGENTS:
        typer.echo(f"unknown agent {name!r}; choose from {', '.join(AGENTS)}", err=True)
        raise typer.Exit(2)
    cfg = load_agents_config()

    async def main() -> int:
        wiring = build_wiring(cfg, with_telegram=not dry_run)
        try:
            agent = AGENTS[name]()
            deps = wiring.deps
            if no_llm:
                snap = await agent.build_snapshot(deps, deps.now())
                text = snap.render(cfg.spec(name).max_context_chars)
                typer.echo(f"skip_reason: {snap.skip_reason}\ncontext: {len(text):,} chars\n")
                typer.echo(text)
                return 0
            res = await run_agent(agent, deps, dry_run=dry_run, tier="deep" if deep else None)
        finally:
            await wiring.aclose()
        rec = res.record
        typer.echo(f"agent: {name}  model: {rec.model}  dry_run: {dry_run}")
        typer.echo(f"prompt size: {res.prompt_chars:,} chars total "
                   f"(data snapshot {rec.context_chars:,} chars)")
        typer.echo(f"tokens: in {rec.input_tokens:,} (cache read {rec.cache_read_tokens:,}, "
                   f"cache write {rec.cache_write_tokens:,}) out {rec.output_tokens:,}  "
                   f"cost ${rec.cost_usd:.4f}  budget left ${rec.budget_left_usd or 0:.2f}")
        if rec.skipped:
            typer.echo(f"skipped: {rec.skipped}")
        if rec.error:
            typer.echo(f"ERROR: {rec.error}")
        if rec.output is not None:
            typer.echo(json.dumps(rec.output.model_dump(mode="json"), indent=2))
        for a in rec.actions:
            typer.echo(f"gateway: {a.action.value}:{a.target} executed={a.executed} "
                       f"({a.detail})")
        if res.telegram_text:
            typer.echo("\n--- Telegram " + ("(NOT sent, dry run) " if dry_run else "")
                       + "---\n" + res.telegram_text)
        typer.echo(f"\nreport: {res.report_path}")
        return 1 if rec.error else 0

    raise typer.Exit(asyncio.run(main()))


@agents_app.command("budget")
def agents_budget() -> None:
    """Show today's Claude spend by agent against the daily cap."""
    from sigcup.agents.budget import BudgetLedger
    from sigcup.agents.config import load_agents_config

    cfg = load_agents_config()
    typer.echo(json.dumps(BudgetLedger(cfg.reports_dir, cfg.daily_budget_usd).summary(),
                          indent=2))


@app.command()
def watchdog(
    start_if_down: Annotated[bool, typer.Option(
        "--start-if-down", help="Start the app if it is not running (else only wait).")] = False,
    cmd: Annotated[str | None, typer.Option(
        help="App command line (default: data/sigcup-app.cmd written by the app).")] = None,
    poll: Annotated[float, typer.Option(help="Seconds between checks.")] = 10.0,
    frozen_after: Annotated[float, typer.Option(
        help="Control API silent this long (s) = frozen.")] = 60.0,
    startup_grace: Annotated[float, typer.Option(
        help="Seconds a freshly started app gets before freeze detection.")] = 240.0,
    max_restarts: Annotated[int, typer.Option(help="Max restarts per rolling hour.")] = 5,
    log_file: Annotated[str, typer.Option(
        help="Restarted app's stdout/stderr (appended).")] = "data/logs/sigcup-app.log",
    no_api_check: Annotated[bool, typer.Option(
        "--no-api-check", help="Only check the process (app runs --no-control-api).")] = False,
    no_telegram: Annotated[bool, typer.Option("--no-telegram")] = False,
    docker_service: Annotated[str | None, typer.Option(
        help="Docker mode: compose service of the app (server: 'app').")] = None,
    compose_file: Annotated[str, typer.Option(
        help="Docker mode: compose file.")] = "infra/docker-compose.yml",
    ladder: Annotated[bool, typer.Option(
        "--ladder/--no-ladder",
        help="Supervise infra/ladder_sync.py: restart it when it is not running (app "
             "live with the bucket bot, not halted) and alert on no rungs / stale log."),
    ] = True,
    ladder_args: Annotated[str, typer.Option(
        help="ladder_sync.py arguments for a restart.")] = "--skip 963",
    ladder_python: Annotated[str, typer.Option(
        help="Interpreter for ladder_sync.py (stdlib only).")] = "python3",
    ladder_log: Annotated[str, typer.Option(
        help="ladder_sync log (appended; also read for the stale-pass alert).")
    ] = "logs/ladder_sync.log",
    ladder_stale_after: Annotated[float, typer.Option(
        help="Seconds of no rungs / no successful ladder_sync pass before an alert.")
    ] = 600.0,
) -> None:
    """Supervise the trading app: restart on crash or freeze (never re-enables trading),
    and keep infra/ladder_sync.py running (see sigcup.ops.watchdog)."""
    import shlex

    from sigcup.core.config import PROJECT_ROOT
    from sigcup.ops.watchdog import LadderConfig, WatchdogConfig, run_watchdog
    from sigcup.risk.state import resolve_state_path

    configure_logging("INFO", json=True)
    s = _settings()
    lf = Path(log_file)
    cfg = WatchdogConfig(
        run_dir=resolve_state_path(s.kill_switch_state_file).parent,
        poll_s=poll, frozen_after_s=frozen_after, startup_grace_s=startup_grace,
        max_restarts_per_hour=max_restarts, start_if_down=start_if_down,
        check_api=not no_api_check, cmd=shlex.split(cmd) if cmd else None,
        cwd=str(PROJECT_ROOT) if cmd else None,
        log_file=lf if lf.is_absolute() else PROJECT_ROOT / lf,
        docker_service=docker_service,
        compose_file=(Path(compose_file) if Path(compose_file).is_absolute()
                      else PROJECT_ROOT / compose_file) if docker_service else None,
    )
    ladder_cfg = LadderConfig(
        cwd=PROJECT_ROOT, args=tuple(shlex.split(ladder_args)), python=ladder_python,
        log_file=Path(ladder_log), stale_after_s=ladder_stale_after) if ladder else None
    asyncio.run(run_watchdog(cfg, port=s.control_api_port,
                             telegram_token=s.telegram_bot_token,
                             telegram_chat_id=s.telegram_chat_id, telegram=not no_telegram,
                             ladder=ladder_cfg))


if __name__ == "__main__":  # pragma: no cover
    app()
