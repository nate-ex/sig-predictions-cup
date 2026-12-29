"""Account snapshot job: SIG's numbers plus the same portfolio at OUR fair value."""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import asyncpg
import pytest

from sigcup.clients.sig_errors import RateLimited, SigNetworkError
from sigcup.core.models import Position
from sigcup.ops.account_snapshot import (
    create_pool_patiently,
    fv_summary,
    latest_fair_values,
    snapshot_loop,
    snapshot_once,
)
from sigcup.ops.dashboard_queries import SQL

NOW = datetime(2026, 10, 1, 21, 5, tzinfo=UTC)  # 17:05 ET


def pos(ex: str, qty: float, avg: float, yes_mark: float | None,
        unreal: float | None = None) -> Position:
    return Position(exchange_id=ex, market_id="m" + ex, quantity=qty, avg_cost=avg,
                    cost_basis=abs(qty) * avg, current_price=yes_mark, unrealized_pnl=unreal)


def test_fv_summary_1077_example() -> None:
    # 1,000 NO at 0.924; SIG mark NO 0.759 (YES 0.241); our FV NO 0.991 (YES 0.009)
    out = fv_summary([pos("1077", -1000, 0.924, 0.241)],
                     {"1077": (0.009, NOW - timedelta(seconds=20))},
                     account_value=50_759, now=NOW)
    assert out["fv_holdings_value"] == pytest.approx(991)
    assert out["unrealized_pnl_fv"] == pytest.approx(67)
    assert out["expected_settlement_value"] == pytest.approx(50_991)
    assert out["pnl_total_fv"] == pytest.approx(-49_009)
    assert out["fv_positions"] == 1 and out["fv_missing"] == 0


def test_fv_summary_missing_stale_and_yes_side() -> None:
    ps = [pos("1", 100, 0.40, 0.50),  # YES, FV 0.60 -> +10 vs mark
          pos("2", 200, 0.30, 0.35),  # no FV -> SIG mark
          pos("3", -50, 0.50, None, unreal=-5.0),  # stale FV, no price -> cost + unreal
          pos("4", 0, 0.0, None)]  # flat: ignored
    fvs = {"1": (0.60, NOW), "3": (0.10, NOW - timedelta(hours=2))}
    out = fv_summary(ps, fvs, account_value=None, now=NOW)
    assert out["fv_holdings_value"] == pytest.approx(60 + 70 + 20)
    assert out["unrealized_pnl_fv"] == pytest.approx(150 - (40 + 60 + 25))
    assert out["expected_settlement_value"] is None and out["pnl_total_fv"] is None
    assert out["fv_positions"] == 1 and out["fv_missing"] == 2


class FakeConn:
    def __init__(self, fv_rows: list[dict[str, Any]], fail_fv: bool = False) -> None:
        self.fv_rows = fv_rows
        self.fail_fv = fail_fv
        self.executed: list[tuple[str, tuple[Any, ...]]] = []
        self.many: list[tuple[str, list[Any]]] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        assert sql == SQL["fair_values"]
        if self.fail_fv:
            raise RuntimeError("no table")
        return self.fv_rows

    async def execute(self, sql: str, *args: Any) -> None:
        self.executed.append((sql, args))

    async def executemany(self, sql: str, rows: list[Any]) -> None:
        self.many.append((sql, rows))


class _Ctx:
    def __init__(self, conn: FakeConn) -> None:
        self.conn = conn

    async def __aenter__(self) -> FakeConn:
        return self.conn

    async def __aexit__(self, *a: Any) -> None:
        return None


class FakePool:
    def __init__(self, conn: FakeConn) -> None:
        self.conn = conn

    def acquire(self) -> _Ctx:
        # ``async with pool.acquire() as conn, conn.transaction():``
        conn = self.conn
        conn.transaction = lambda: _Ctx(conn)  # type: ignore[attr-defined]
        return _Ctx(conn)


class FakeClient:
    async def get_pnl(self, period: str) -> Any:
        return SimpleNamespace(total_account_value=50_759.0, total_holdings_value=759.0,
                               total_cost_basis=924.0, unrealized_pnl=-165.0)

    async def get_tournament(self) -> Any:
        return SimpleNamespace(my_balance=50_000.0)

    async def get_positions(self) -> list[Position]:
        return [pos("1077", -1000, 0.924, 0.241, unreal=-165.0)]


async def test_snapshot_once_writes_fv_numbers() -> None:
    conn = FakeConn([{"exchange_id": "1077", "p": 0.009,
                      "ts": datetime.now(UTC) - timedelta(seconds=10)}])
    payload = await snapshot_once(FakeClient(), FakePool(conn))  # type: ignore[arg-type]
    assert payload["unrealized_pnl"] == -165.0 and payload["pnl_total"] == pytest.approx(-49_241)
    assert payload["pnl_total_fv"] == pytest.approx(-49_009)
    assert payload["expected_settlement_value"] == pytest.approx(50_991)
    [(sql, args)] = conn.executed
    assert "INSERT INTO events" in sql and args[1] == "account"
    assert json.loads(args[2])["pnl_total_fv"] == pytest.approx(-49_009)
    assert len(conn.many) == 1


async def test_snapshot_once_survives_fv_failure() -> None:
    conn = FakeConn([], fail_fv=True)
    payload = await snapshot_once(FakeClient(), FakePool(conn))  # type: ignore[arg-type]
    assert payload["pnl_total"] == pytest.approx(-49_241) and "pnl_total_fv" not in payload
    assert len(conn.executed) == 1  # SIG's numbers still written


@pytest.mark.skipif(os.environ.get("SIGCUP_DB_TESTS") != "1",
                    reason="set SIGCUP_DB_TESTS=1 to run against local Postgres")
async def test_latest_fair_values_real_db() -> None:
    dsn = os.environ.get("SIGCUP_TEST_DATABASE_URL",
                         "postgresql://sigcup:sigcup@127.0.0.1:5433/sigcup")
    schema = f"test_{uuid.uuid4().hex[:10]}"
    try:
        admin = await asyncpg.connect(dsn, timeout=2)
    except Exception:
        pytest.skip("local Postgres unreachable")
    await admin.execute(f"CREATE SCHEMA {schema}")
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=1,
                                     server_settings={"search_path": schema})
    try:
        async with pool.acquire() as conn:
            await conn.execute(f"CREATE TABLE {schema}.fair_values (ts timestamptz, "
                               "exchange_id text, p double precision, confidence double "
                               "precision)")
            now = datetime.now(UTC)
            await conn.executemany(
                f"INSERT INTO {schema}.fair_values VALUES ($1, $2, $3, 0.9)",
                [(now - timedelta(minutes=5), "1", 0.4), (now, "1", 0.45),
                 (now - timedelta(days=3), "2", 0.7)])
        got = await latest_fair_values(pool, ["1", "2", "3"])
        assert set(got) == {"1"} and got["1"][0] == 0.45
        assert await latest_fair_values(pool, []) == {}
    finally:
        await pool.close()
        await admin.execute(f"DROP SCHEMA {schema} CASCADE")
        await admin.close()


class _Stop(Exception):
    pass


class FlakyClient(FakeClient):
    """get_pnl raises the next queued error (if any); tracks overlapping calls."""

    def __init__(self, errors: list[Exception | None]) -> None:
        self.errors = errors
        self.calls = 0
        self.active = self.peak = 0

    async def get_pnl(self, period: str) -> Any:
        self.calls += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            exc = self.errors.pop(0) if self.errors else None
            if exc is not None:
                raise exc
            return await super().get_pnl(period)
        finally:
            self.active -= 1


async def test_snapshot_loop_skips_failed_ticks_and_never_exits() -> None:
    """Timeout -> skipped (nothing written, last good row stays), 429 -> wait 60 s,
    then normal again. The loop only ends when it is cancelled."""
    conn = FakeConn([])
    client = FlakyClient([None, SigNetworkError("GET /pnl: ReadTimeout"),
                          RateLimited(429, "RATE_LIMITED", "x"), None])
    sleeps: list[float] = []

    async def sleep(s: float) -> None:
        assert client.active == 0  # the wait starts only after the tick finished
        sleeps.append(s)
        if len(sleeps) == 4:
            raise _Stop

    with pytest.raises(_Stop):
        await snapshot_loop(client, FakePool(conn), interval_s=5.0, sleep=sleep)  # type: ignore[arg-type]
    assert client.calls == 4 and client.peak == 1
    assert sleeps == [5.0, 5.0, 60.0, 5.0]
    assert len(conn.executed) == 2  # only the two good ticks wrote an account row


async def test_create_pool_retries_until_postgres_answers() -> None:
    sleeps: list[float] = []
    attempts: list[str] = []

    async def sleep(s: float) -> None:
        sleeps.append(s)

    async def create(url: str, **kw: Any) -> str:
        attempts.append(url)
        if len(attempts) < 4:
            raise ConnectionRefusedError("postgres not up")
        return "pool"

    assert await create_pool_patiently("postgresql://x", sleep=sleep, create=create) == "pool"
    assert len(attempts) == 4 and sleeps == [5.0, 10.0, 20.0]
