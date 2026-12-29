"""competitor_intel (hourly): who is leading, who is moving, who is new.

From leaderboard_snapshots only (public leaderboard data the app already records). Simple
movers/new-entrant analysis now; regression-based position inference (L9) comes later.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from sigcup.agents.analytics import leaderboard_movers
from sigcup.agents.base import Agent, AgentDeps, Snapshot
from sigcup.agents.models import IntelOutput


class CompetitorIntel(Agent):
    name = "competitor_intel"
    output_type = IntelOutput
    instructions = """\
ROLE: competitor_intel. Summarise the competitive field from public leaderboard data.

You get the latest top of the tournament leaderboard, the biggest P&L movers and new names
in the top 50 over the last ~2 hours, our own rank if known, and the field size.

Do:
- field_summary: how concentrated the top is, how fast P&L is moving, what the leaders'
  activity (trades, volume, ROI) suggests about their style (market maker, directional
  gambler, arbitrageur, inactive).
- notable_competitors: up to 10 with one concrete observation each.
- Relate leader P&L moves to what you can infer about markets only cautiously; position
  inference by regression is not built yet, so mark guesses as guesses.
- Proposals only if the field data should change OUR risk posture (spec L11 adaptive rule:
  behind -> concentrate in scenarios leaders don't own; leading -> mirror to cut variance).
  Those are risk_increasing or risk_reducing proposals for Nate with action "none".
"""

    async def build_snapshot(self, deps: AgentDeps, now: datetime) -> Snapshot:
        rows = await deps.ds.leaderboard(now - timedelta(hours=2, minutes=5))
        if not rows:
            return Snapshot(skip_reason="no leaderboard snapshots in the last 2 hours")
        meta = await deps.ds.events(now - timedelta(hours=1), ["leaderboard_meta"])
        latest = (meta[0].get("payload") or {}) if meta else {}
        return Snapshot(sections={
            "us": {"my_rank": latest.get("my_rank"), "field_total": latest.get("total")},
            "leaderboard": leaderboard_movers(rows, top_n=50),
        })
