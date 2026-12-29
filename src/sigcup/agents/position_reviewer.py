"""position_reviewer (every 30 min): cut / hold / add for each open position.

Proposals only by default. Its auto-actions are gated by ``AgentsConfig.auto_reduce``
(default OFF), and even then the only executable actions are pausing a strategy or bot.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from sigcup.agents._common import ext_mids, market_table
from sigcup.agents.analytics import position_rows, positions_from_fills
from sigcup.agents.base import Agent, AgentDeps, Snapshot
from sigcup.agents.models import PositionReviewOutput


class PositionReviewer(Agent):
    name = "position_reviewer"
    output_type = PositionReviewOutput
    instructions = """\
ROLE: position_reviewer. Review every open position and say cut, hold or add.

For each position you get: side, shares, average cost (price paid for the side held),
SIG bid/ask, the held side's value at SIG mid and at our fair value, unrealized P&L at mid,
fair-value confidence and 1h change, Kalshi/Polymarket now and 1h change (in SIG YES terms),
minutes held, and its D-delta (+ = gains if Democrats do better nationally). Account totals:
D-delta (policy limit |25,000|), capital at cost (limit 60,000).

Do:
- One verdict per position (exchange_id, title, verdict, reason, confidence).
  "add" means there is still edge to fair value AND room under the limits; "cut" means the
  edge is gone/negative, the data looks broken, or the position adds unwanted factor
  concentration. Remember closing costs the spread (~8 cents on SIG's market maker).
- Flag factor concentration: is the book a hidden one-way bet on the national environment?
- Proposals: cutting/shrinking is risk_reducing (action "none": an LLM cannot trade; Nate or
  a bot executes). Adding is risk_increasing. Use action disable_strategy/disable_bot only if
  a strategy is actively accumulating bad positions right now.
"""

    async def build_snapshot(self, deps: AgentDeps, now: datetime) -> Snapshot:
        positions = await deps.ds.latest_positions(now - timedelta(days=2))
        open_pos = [p for p in positions if (p.get("quantity") or 0) != 0]
        fills = await deps.ds.fills(now - timedelta(days=31))
        source = "positions_snapshots"
        if not positions:
            # The app is not writing positions_snapshots yet: rebuild from our fills.
            open_pos = positions_from_fills(fills)
            source = "rebuilt from fills (positions_snapshots empty)"
        if not open_pos:
            return Snapshot(skip_reason="no open positions (snapshots or fills)")
        rows, _fvs = await market_table(deps, now)
        markets = {r["exchange_id"]: r for r in rows}
        ext_now = ext_mids(await deps.ds.external_at(now))
        ext_then = ext_mids(await deps.ds.external_at(now - timedelta(hours=1)))
        fv_then = {str(f["exchange_id"]): float(f["p"])
                   for f in await deps.ds.fair_values_at(now - timedelta(hours=1))}
        table = position_rows(open_pos, markets, deps.meta, fills, ext_now, ext_then,
                              fv_then, now)
        return Snapshot(sections={
            "limits": {"max_abs_d_delta": 25_000, "max_capital_at_risk": 60_000,
                       "max_exchange_position_cost": 5_000},
            "account": {"positions_source": source,
                        **{k: v for k, v in table.items() if k != "positions"}},
            f"positions ({len(table['positions'])}, largest first; top 60 shown)":
                table["positions"][:60],
        })
