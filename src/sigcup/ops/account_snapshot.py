"""Account snapshotter: copies SIG's authoritative balance, P&L and positions into
Postgres every ``interval_s`` so the dashboard shows SIG's numbers, not estimates.

Separate from the trading app on purpose (restart freely, no effect on trading).
READ-ONLY against SIG: 3 GETs per cycle on the ``ops`` key (pnl, tournament, positions).
Writes: one ``events`` row (kind ``account``) and one ``positions_snapshots`` batch per
cycle, all rows of a batch sharing the same ``ts`` (so the dashboard can take the latest
batch and drop positions that closed).

The ``account`` event also carries the same portfolio valued at OUR fair value (latest
row per exchange in ``fair_values``, ignored if older than 30 min), because SIG marks
positions at a slow ~5 h average price while the final score is cash after settlement:

- ``fv_holdings_value``: sum of shares x our FV (SIG's price where we have no fresh FV)
- ``unrealized_pnl_fv``: that minus what the shares cost
- ``expected_settlement_value``: SIG portfolio value + sum(shares x (our FV - SIG price)),
  i.e. cash + sum(shares x our FV)
- ``pnl_total_fv``: expected settlement value - 100,000 (dashboard's P&L history)
- ``fv_positions`` / ``fv_missing``: positions valued at our FV / at SIG's price
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import asyncpg
import structlog

from sigcup.clients.sig_client import SigClient, SleepFn, bootstrap, bootstrap_backoff_s
from sigcup.clients.sig_errors import RateLimited
from sigcup.core.config import Settings
from sigcup.core.models import KeyName, Position
from sigcup.ops.dashboard_queries import FV_MAX_AGE_S, SQL

log = structlog.get_logger(__name__)

STARTING_BALANCE = 100_000.0
RATE_LIMIT_BACKOFF_S = 60.0  # CLAUDE.md: on 429 back off 60 s on that key


def account_payload(*, cash: float | None, account_value: float | None,
                    holdings_value: float | None, cost_basis: float | None,
                    unrealized: float | None, positions: int) -> dict[str, Any]:
    pnl_total = None if account_value is None else account_value - STARTING_BALANCE
    return {
        "balance": cash,
        "portfolio_value": account_value,
        "holdings_value": holdings_value,
        "cost_basis": cost_basis,
        "unrealized_pnl": unrealized,
        "pnl_total": pnl_total,
        "positions": positions,
        "source": "sig_rest",
    }


def position_rows(positions: list[Position], ts: datetime) -> list[tuple[Any, ...]]:
    return [
        (ts, "rest", p.exchange_id, p.market_id, float(p.quantity), float(p.avg_cost),
         abs(float(p.cost_basis)), p.current_price, p.unrealized_pnl)
        for p in positions
    ]


def _mark_value(p: Position) -> float | None:
    """What SIG values this position at (side-relative)."""
    q = abs(float(p.quantity))
    if p.current_price is not None:
        yes = float(p.current_price)
        return q * (yes if p.quantity > 0 else 1.0 - yes)
    if p.unrealized_pnl is not None:
        return abs(float(p.cost_basis)) + float(p.unrealized_pnl)
    return None


def fv_summary(positions: list[Position], fvs: dict[str, tuple[float, datetime | None]],
               *, account_value: float | None, now: datetime) -> dict[str, Any]:
    """The portfolio at our fair value. ``fvs``: exchange_id -> (YES FV, as-of)."""
    holdings = cost = gap = 0.0
    n_fv = n_missing = 0
    for p in positions:
        q = abs(float(p.quantity))
        if q <= 1e-9:
            continue
        cost += abs(float(p.cost_basis))
        mark = _mark_value(p)
        got = fvs.get(p.exchange_id)
        fv_ts = got[1] if got is not None else None
        if got is not None and fv_ts is not None and (
                now - fv_ts).total_seconds() <= FV_MAX_AGE_S:
            yes = got[0]
            v = q * (yes if p.quantity > 0 else 1.0 - yes)
            holdings += v
            n_fv += 1
            if mark is not None:
                gap += v - mark
        else:
            n_missing += 1
            holdings += mark if mark is not None else abs(float(p.cost_basis))
    expected = None if account_value is None else account_value + gap
    return {
        "fv_holdings_value": holdings,
        "unrealized_pnl_fv": holdings - cost,
        "expected_settlement_value": expected,
        "pnl_total_fv": None if expected is None else expected - STARTING_BALANCE,
        "fv_positions": n_fv,
        "fv_missing": n_missing,
    }


async def latest_fair_values(pool: asyncpg.Pool, exchange_ids: list[str]
                             ) -> dict[str, tuple[float, datetime | None]]:
    if not exchange_ids:
        return {}
    async with pool.acquire() as conn:
        rows = await conn.fetch(SQL["fair_values"], exchange_ids)
    return {str(r["exchange_id"]): (float(r["p"]), r["ts"]) for r in rows
            if r["p"] is not None}


async def snapshot_once(client: SigClient, pool: asyncpg.Pool) -> dict[str, Any]:
    pnl = await client.get_pnl("all")
    tour = await client.get_tournament()
    positions = await client.get_positions()
    ts = datetime.now(UTC)
    payload = account_payload(
        cash=getattr(tour, "my_balance", None),
        account_value=pnl.total_account_value,
        holdings_value=pnl.total_holdings_value,
        cost_basis=pnl.total_cost_basis,
        unrealized=pnl.unrealized_pnl,
        positions=len(positions),
    )
    try:
        fvs = await latest_fair_values(
            pool, sorted({p.exchange_id for p in positions if abs(p.quantity) > 1e-9}))
        payload.update(fv_summary(positions, fvs, account_value=pnl.total_account_value,
                                  now=ts))
    except Exception as exc:  # FV numbers are extra: SIG's numbers are still written
        log.warning("account_snapshot.fv_failed", error=f"{type(exc).__name__}: {exc}")
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("INSERT INTO events (ts, kind, payload) VALUES ($1, $2, $3)",
                           ts, "account", json.dumps(payload))
        rows = position_rows(positions, ts)
        if rows:
            await conn.executemany(
                "INSERT INTO positions_snapshots (ts, source, exchange_id, market_id, "
                "quantity, avg_cost, cost_basis, current_price, unrealized_pnl) "
                "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)", rows)
    return payload


async def snapshot_loop(client: SigClient, pool: asyncpg.Pool, *, interval_s: float,
                        sleep: SleepFn = asyncio.sleep) -> None:
    """One snapshot, then wait, forever. Strictly sequential: the wait starts only when
    the snapshot has finished (or failed), so a slow SIG can never stack up overlapping
    requests. A failed tick (timeout, 429, 5xx, database) is logged and skipped: nothing
    is written, so the dashboard keeps showing the last good snapshot. After a 429 the
    next tick waits at least 60 s (the key is also in the limiter's penalty box)."""
    while True:
        wait = interval_s
        try:
            p = await snapshot_once(client, pool)
            log.info("account_snapshot.ok", value=p["portfolio_value"], cash=p["balance"],
                     pnl=p["pnl_total"], pnl_fv=p.get("pnl_total_fv"),
                     positions=p["positions"])
        except Exception as exc:  # never die: the dashboard just shows older data
            if isinstance(exc, RateLimited):
                wait = max(interval_s, RATE_LIMIT_BACKOFF_S)
            log.warning("account_snapshot.failed", error=f"{type(exc).__name__}: {exc}",
                        next_in_s=wait)
        await sleep(wait)


async def create_pool_patiently(database_url: str, *, sleep: SleepFn = asyncio.sleep,
                                create: Callable[..., Awaitable[Any]] = asyncpg.create_pool
                                ) -> Any:
    """Postgres pool; if the database is not reachable yet, retry (5, 10, 20, 40, 60 s
    cap) instead of exiting and being restarted by Docker."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return await create(database_url, min_size=1, max_size=2)
        except (OSError, asyncpg.PostgresError, TimeoutError) as exc:
            delay = bootstrap_backoff_s(attempt)
            log.warning("account_snapshot.db_unreachable", attempt=attempt,
                        retry_in_s=delay, error=type(exc).__name__)
            await sleep(delay)


async def run(settings: Settings, *, interval_s: float = 60.0,
              key: KeyName = KeyName.OPS) -> None:
    # 3 GETs/cycle. SIG's budget is per ACCOUNT (10-01), so this process's reads come out
    # of the trading app's budget: compose runs it every 10 s = 18 reads/min, matching
    # Settings.sig_external_reads_per_min.
    # wait_for_sig: SIG being down at start means "wait", not exit (10-02 night: this
    # container restarted 6 times because bootstrap raised on a timeout).
    ctx = await bootstrap(settings, key, wait_for_sig=True)
    client = SigClient.from_context(settings, key, ctx)
    pool = await create_pool_patiently(settings.database_url)
    log.info("account_snapshot.start", interval_s=interval_s)
    try:
        await snapshot_loop(client, pool, interval_s=interval_s)
    finally:
        await pool.close()
        await client.aclose()
