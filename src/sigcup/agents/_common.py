"""Snapshot helpers shared by several agents."""

from __future__ import annotations

from datetime import datetime, timedelta

from sigcup.agents.analytics import Row, ext_mid, market_rows
from sigcup.agents.base import AgentDeps


async def market_table(deps: AgentDeps, now: datetime) -> tuple[list[Row], list[Row]]:
    """(market rows, latest fair values). Books from the last 6 h, FVs from the last hour."""
    books = await deps.ds.latest_books(now - timedelta(hours=6))
    fvs = await deps.ds.latest_fair_values(now - timedelta(hours=1))
    return market_rows(books, fvs, deps.meta, now), fvs


def ext_mids(rows: list[Row]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for q in rows:
        m = ext_mid(q)
        if m is not None:
            out[(str(q["source"]), str(q["external_id"]))] = m
    return out


def system_health(counts: dict[str, int], window: str) -> dict[str, object]:
    return {"window": window, "rows_recorded": counts}
