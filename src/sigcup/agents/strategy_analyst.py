"""strategy_analyst (hourly on the fast model; daily deep review on the deep model).

Markouts by strategy at 1/5/60 min, fill rates, edge captured vs expected, risk-manager
rejection reasons, and SIG market-maker behaviour (update cadence, spread, depth, refill),
all computed here; Claude turns them into findings and concrete parameter proposals.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from sigcup.agents._common import system_health
from sigcup.agents.analytics import markouts, mm_behavior, order_stats, rejection_stats
from sigcup.agents.base import Agent, AgentDeps, Snapshot
from sigcup.agents.models import AnalystOutput
from sigcup.core.clock import ET

MM_WINDOW = timedelta(minutes=60)


def start_of_day_et(now: datetime) -> datetime:
    local = now.astimezone(ET)
    return local.replace(hour=0, minute=0, second=0, microsecond=0)


class StrategyAnalyst(Agent):
    name = "strategy_analyst"
    output_type = AnalystOutput
    instructions = """\
ROLE: strategy_analyst. Judge how each live strategy is actually doing and how SIG's
market maker behaves, then propose concrete parameter changes.

You get (since 00:00 ET today): per-strategy fills with weighted markouts in cents per
share at 60 s / 300 s / 3600 s (positive = price moved our way after we traded) and the
edge we expected at entry, order outcomes and fill rates, risk-manager approvals/rejections
with top reasons, recent alerts/events, row counts per table, and SIG market-maker
statistics for the last 60 minutes (book-change cadence, spread, depth, refill after a
level is hit).

Do:
- strategy_findings: one or more per strategy with data (severity info/watch/problem).
  Negative markouts at 60 s+ mean someone better informed took the other side
  (adverse selection). Say when n is too small to conclude.
- market_maker_notes: what the data says about SIG's market maker (cadence, depth, refill,
  whether stale prices persist long enough to take).
- Parameter proposals (min edge, size, expiry, re-scan cadence): tightening = risk_reducing;
  loosening/enlarging = risk_increasing. Each with expected impact and how to undo.
- Use action disable_strategy only for a strategy losing money right now with clear
  evidence (e.g. strongly negative 60 s markouts over a meaningful sample).
- data_gaps: what the trading app should log to make this analysis better.
"""

    async def build_snapshot(self, deps: AgentDeps, now: datetime) -> Snapshot:
        since = start_of_day_et(now)
        fills = await deps.ds.fills(since)
        orders = await deps.ds.orders(since)
        decisions = await deps.ds.risk_decisions(since)
        exchanges = sorted({str(f["exchange_id"]) for f in fills})
        fill_books = (await deps.ds.book_series(since, now, exchanges)) if exchanges else []
        mm_books = await deps.ds.book_series(now - MM_WINDOW, now)
        events = await deps.ds.events(now - timedelta(hours=6))
        counts = await deps.ds.table_counts(now - timedelta(hours=1))
        alerts = [{"ts": e["ts"].astimezone(ET).strftime("%H:%M:%S"),
                   "kind": e["kind"],
                   "title": (e.get("payload") or {}).get("title"),
                   "body": str((e.get("payload") or {}).get("body", ""))[:240]}
                  for e in events if e["kind"] not in ("leaderboard_meta",)][:40]
        return Snapshot(sections={
            "window": {"since": since.isoformat(timespec="minutes"),
                       "until": now.isoformat(timespec="minutes")},
            "markouts_by_strategy": markouts(fills, fill_books, now),
            "orders_by_strategy": order_stats(orders),
            "risk_decisions_by_strategy": rejection_stats(decisions),
            "sig_market_maker_last_60_min": mm_behavior(mm_books),
            "recent_alerts_and_events (newest first, max 40)": alerts,
            "system_health": system_health(counts, "last 60 min"),
        })
