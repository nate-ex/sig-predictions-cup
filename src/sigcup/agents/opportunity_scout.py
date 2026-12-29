"""opportunity_scout (every 15 min): where is the edge right now?

Deterministic scans (fair value vs SIG book, D+R consistency, Kalshi-vs-Polymarket
disagreement, SIG requote lag after external moves) are computed here; Claude ranks them,
filters out data artefacts, and says which strategy would capture each.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from sigcup.agents._common import market_table
from sigcup.agents.analytics import (
    dr_violations,
    external_ids,
    fv_edges,
    lead_lag,
    venue_disagreements,
)
from sigcup.agents.base import Agent, AgentDeps, Snapshot
from sigcup.agents.models import ScoutOutput

LAG_WINDOW = timedelta(minutes=60)


class OpportunityScout(Agent):
    name = "opportunity_scout"
    output_type = ScoutOutput
    instructions = """\
ROLE: opportunity_scout. Find and rank tradable edges on SIG right now.

You get: fair-value edges vs SIG's best bid/ask (already filtered by minimum edge, fresh
fair value, confidence >= 0.5), D+R consistency violations inside a race, markets where
Kalshi and Polymarket disagree, and a lead-lag study of how fast SIG's mid follows external
moves over the last hour.

Do:
- Rank the best opportunities (max 10) by expected SUSQies = edge x realistic size, after
  discounting likely artefacts: unverified mappings (not tradable at all; say so), one
  venue on last-trade-only prices, very low depth, races with viable third parties/RCV.
- est_edge_cents in cents per share; est_size_shares bounded by the shown depth and by the
  policy (max order cost 1,500, max 5,000 per exchange).
- capturing_strategy: one of sniper (live), leadlag (L4, not built), arb (L5, not built),
  mm (L6, not built), tail (L7), or "manual review".
- From the lead-lag study, state plainly whether a lead-lag bot looks viable (e.g. median
  follow lag vs our ~0.2 s Mac latency, share of moves not followed) and what extra data is
  needed.
- Proposals: enabling or building a strategy is risk_increasing (for Nate). A suspect
  mapping or broken source is a risk_reducing "info"-style proposal with action "none".
Return actionable=true only if something is worth Nate's attention now.
"""

    async def build_snapshot(self, deps: AgentDeps, now: datetime) -> Snapshot:
        cfg = deps.config
        rows, fvs = await market_table(deps, now)
        if not rows:
            return Snapshot(skip_reason="no SIG book snapshots in the last 6 hours")
        edges = fv_edges(rows, cfg.min_edge)
        dr = dr_violations(rows, deps.meta, cfg.dr_buffer)
        venues = venue_disagreements(fvs, deps.meta, cfg.venue_disagreement)
        books = await deps.ds.book_series(now - LAG_WINDOW, now)
        ext = await deps.ds.external_series(now - LAG_WINDOW, now)
        ll = lead_lag(books, ext, external_ids(fvs, deps.meta), cfg.lead_lag_min_move)
        fresh = [r for r in rows if r["fv"] is not None and r["fv_age_s"] is not None
                 and r["fv_age_s"] <= 600]
        spreads = sorted((r["sig_ask"] - r["sig_bid"]) for r in rows
                         if r["sig_ask"] is not None and r["sig_bid"] is not None)
        return Snapshot(sections={
            "coverage": {
                "markets_with_books": len(rows),
                "markets_with_fresh_fv": len(fresh),
                "verified_markets": sum(1 for r in rows if r["verified"]),
                "one_sided_or_empty_books": sum(1 for r in rows
                                                if r["sig_bid"] is None or r["sig_ask"] is None),
                "median_sig_spread": round(spreads[len(spreads) // 2], 4) if spreads else None,
                "thresholds": {"min_edge": cfg.min_edge, "dr_buffer": cfg.dr_buffer,
                               "venue_disagreement": cfg.venue_disagreement},
            },
            f"fv_edges (top 25 of {len(edges)})": edges[:25],
            f"dr_violations (top 20 of {len(dr)})": dr[:20],
            f"venue_disagreements (top 20 of {len(venues)})": venues[:20],
            "lead_lag_last_60_min": ll,
            "external_quote_rows_last_60_min": len(ext),
            "sig_book_rows_last_60_min": len(books),
        })
