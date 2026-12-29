"""Deterministic analytics the agents feed to Claude.

The numbers (edges, D+R sums, lags, markouts, exposures) are computed HERE, in plain
tested Python; the model's job is to interpret and prioritise them, not to do arithmetic
on raw tables. All prices are YES-normalized (0-1). Pure functions, no I/O.
"""

from __future__ import annotations

import bisect
import itertools
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sigcup.core.models import MappingRow

Row = dict[str, Any]


# --------------------------------------------------------------------------------------
# Market metadata
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MarketMeta:
    exchange_id: str
    market_id: str
    title: str
    party: str | None  # "D" | "R" | None
    office: str | None
    state: str | None
    district: int | None
    verified: bool
    third_party: bool
    rcv: bool
    kalshi_id: str | None
    kalshi_sign: int
    poly_id: str | None
    poly_sign: int

    @property
    def race(self) -> str:
        d = f"-{self.district:02d}" if self.district is not None else ""
        return f"{self.state or '?'}-{self.office or '?'}{d}"

    def short(self) -> str:
        return f"{self.race} {self.party or '?'}"


def meta_from_mapping(rows: Iterable[MappingRow]) -> dict[str, MarketMeta]:
    out: dict[str, MarketMeta] = {}
    for r in rows:
        out[r.sig_exchange_id] = MarketMeta(
            exchange_id=r.sig_exchange_id, market_id=r.sig_market_id, title=r.title,
            party=r.party.value if r.party is not None else None,
            office=r.office.value if r.office is not None else None,
            state=r.state, district=r.district, verified=r.tradable,
            third_party=r.third_party_flag, rcv=r.rcv_flag,
            kalshi_id=r.kalshi_ticker, kalshi_sign=int(r.kalshi_sign),
            poly_id=r.poly_token_id, poly_sign=int(r.poly_sign))
    return out


def _f(v: Any) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def r4(v: float | None) -> float | None:
    return None if v is None else round(v, 4)


def ext_mid(row: Mapping[str, Any]) -> float | None:
    """Mid of an external quote, else last trade."""
    bid, ask = _f(row.get("bid")), _f(row.get("ask"))
    if bid is not None and ask is not None and 0 < bid <= ask:
        return (bid + ask) / 2
    return _f(row.get("last"))


def signed(p: float | None, sign: int) -> float | None:
    if p is None:
        return None
    return p if sign == 1 else 1.0 - p


# --------------------------------------------------------------------------------------
# Current market table (SIG book + our fair value)
# --------------------------------------------------------------------------------------


def market_rows(books: Sequence[Row], fvs: Sequence[Row], meta: Mapping[str, MarketMeta],
                now: datetime) -> list[Row]:
    fv_by = {str(f["exchange_id"]): f for f in fvs}
    out: list[Row] = []
    for b in books:
        ex = str(b["exchange_id"])
        m = meta.get(ex)
        fv = fv_by.get(ex)
        bid, ask = _f(b.get("best_bid")), _f(b.get("best_ask"))
        p = _f(fv.get("p")) if fv else None
        row: Row = {
            "exchange_id": ex,
            "label": m.short() if m else ex,
            "title": m.title if m else "",
            "verified": bool(m and m.verified),
            "sig_bid": bid, "sig_ask": ask,
            "sig_mid": _f(b.get("mid")),
            "bid_depth5": _f(b.get("bid_depth5")), "ask_depth5": _f(b.get("ask_depth5")),
            "book_age_s": round((now - b["ts"]).total_seconds(), 1) if b.get("ts") else None,
            "fv": r4(p),
            "fv_conf": r4(_f(fv.get("confidence"))) if fv else None,
            "fv_age_s": round((now - fv["ts"]).total_seconds(), 1) if fv else None,
            # Buying YES at the ask: edge = fv - ask. Buying NO (= selling YES at the bid):
            # edge = bid - fv.
            "edge_buy_yes": r4(p - ask) if p is not None and ask is not None else None,
            "edge_buy_no": r4(bid - p) if p is not None and bid is not None else None,
        }
        out.append(row)
    return out


def fv_edges(rows: Sequence[Row], min_edge: float, max_fv_age_s: float = 600,
             min_conf: float = 0.5) -> list[Row]:
    found: list[Row] = []
    for r in rows:
        if r["fv"] is None or r["fv_age_s"] is None or r["fv_age_s"] > max_fv_age_s:
            continue
        if r["fv_conf"] is None or r["fv_conf"] < min_conf:
            continue
        for side, key, depth in (("yes", "edge_buy_yes", "ask_depth5"),
                                 ("no", "edge_buy_no", "bid_depth5")):
            e = r[key]
            if e is not None and e >= min_edge:
                found.append({"exchange_id": r["exchange_id"], "label": r["label"],
                              "verified": r["verified"], "buy": side, "edge": e,
                              "fv": r["fv"], "fv_conf": r["fv_conf"],
                              "sig_bid": r["sig_bid"], "sig_ask": r["sig_ask"],
                              "depth": r[depth]})
    found.sort(key=lambda x: -float(x["edge"]))
    return found


def dr_violations(rows: Sequence[Row], meta: Mapping[str, MarketMeta],
                  buffer: float) -> list[Row]:
    """D+R consistency inside one race.

    - Buy both YES when ask(D)+ask(R) < 1 - buffer: guaranteed only if no third party can
      win (flagged races are reported but marked not riskless).
    - Buy both NO when bid(D)+bid(R) > 1 + buffer: cost (1-bidD)+(1-bidR) < 1 and the
      payout is >= 1 whenever at most one of D/R wins, so this holds even with a third
      party.
    """
    by_race: dict[str, dict[str, Row]] = defaultdict(dict)
    third: dict[str, bool] = {}
    for r in rows:
        m = meta.get(r["exchange_id"])
        if m is None or m.party not in ("D", "R"):
            continue
        by_race[m.race][m.party] = r
        third[m.race] = third.get(m.race, False) or m.third_party or m.rcv
    out: list[Row] = []
    for race, legs in sorted(by_race.items()):
        d, rr = legs.get("D"), legs.get("R")
        if d is None or rr is None:
            continue
        if d["sig_ask"] is not None and rr["sig_ask"] is not None:
            s = d["sig_ask"] + rr["sig_ask"]
            if s < 1 - buffer:
                out.append({"race": race, "type": "buy_both_yes", "sum_asks": r4(s),
                            "gross_edge": r4(1 - s), "riskless": not third[race],
                            "third_party_or_rcv": third[race],
                            "legs": [d["exchange_id"], rr["exchange_id"]],
                            "depth": min(d["ask_depth5"] or 0, rr["ask_depth5"] or 0)})
        if d["sig_bid"] is not None and rr["sig_bid"] is not None:
            s = d["sig_bid"] + rr["sig_bid"]
            if s > 1 + buffer:
                out.append({"race": race, "type": "buy_both_no", "sum_bids": r4(s),
                            "gross_edge": r4(s - 1), "riskless": True,
                            "third_party_or_rcv": third[race],
                            "legs": [d["exchange_id"], rr["exchange_id"]],
                            "depth": min(d["bid_depth5"] or 0, rr["bid_depth5"] or 0)})
    out.sort(key=lambda x: -float(x["gross_edge"]))
    return out


def venue_disagreements(fvs: Sequence[Row], meta: Mapping[str, MarketMeta],
                        threshold: float) -> list[Row]:
    out: list[Row] = []
    for f in fvs:
        srcs = f.get("sources") or []
        by = {s.get("source"): s for s in srcs if isinstance(s, dict)}
        k, p = by.get("kalshi"), by.get("polymarket")
        if not k or not p:
            continue
        kp, pp = _f(k.get("p")), _f(p.get("p"))
        if kp is None or pp is None:
            continue
        gap = abs(kp - pp)
        if gap >= threshold:
            ex = str(f["exchange_id"])
            m = meta.get(ex)
            out.append({"exchange_id": ex, "label": m.short() if m else ex,
                        "kalshi": r4(kp), "polymarket": r4(pp), "gap": r4(gap),
                        "kalshi_spread": r4(_f(k.get("spread"))),
                        "poly_spread": r4(_f(p.get("spread"))),
                        "kalshi_last_trade_only": bool(k.get("used_last_trade")),
                        "poly_last_trade_only": bool(p.get("used_last_trade")),
                        "fv": r4(_f(f.get("p")))})
    out.sort(key=lambda x: -float(x["gap"]))
    return out


# --------------------------------------------------------------------------------------
# Lead-lag: how fast does SIG's market maker follow Kalshi/Polymarket?
# --------------------------------------------------------------------------------------


def external_ids(fvs: Sequence[Row], meta: Mapping[str, MarketMeta]
                 ) -> dict[tuple[str, str], tuple[str, int]]:
    """(source, external_id) -> (exchange_id, sign). From fair-value sources (what the
    app actually uses), falling back to the mapping table."""
    out: dict[tuple[str, str], tuple[str, int]] = {}
    for m in meta.values():
        if m.kalshi_id:
            out[("kalshi", m.kalshi_id)] = (m.exchange_id, m.kalshi_sign)
        if m.poly_id:
            out[("polymarket", m.poly_id)] = (m.exchange_id, m.poly_sign)
    for f in fvs:
        ex = str(f["exchange_id"])
        fm = meta.get(ex)
        for s in f.get("sources") or []:
            if not isinstance(s, dict) or not s.get("external_id"):
                continue
            src = str(s.get("source"))
            sign = (fm.kalshi_sign if src == "kalshi" else fm.poly_sign) if fm else 1
            out[(src, str(s["external_id"]))] = (ex, sign)
    return out


def lead_lag(book_series: Sequence[Row], ext_series: Sequence[Row],
             ids: Mapping[tuple[str, str], tuple[str, int]], min_move: float,
             follow_window_s: float = 120.0, sig_min_move: float = 0.005,
             max_examples: int = 15) -> Row:
    """For every external mid move >= ``min_move`` (in SIG YES terms), find the first SIG
    mid change in the same direction within ``follow_window_s``. Reports lag stats per
    source, and the moves SIG did not follow."""
    sig_by: dict[str, tuple[list[datetime], list[float]]] = {}
    for b in book_series:
        mid = _f(b.get("mid"))
        if mid is None:
            continue
        ts_list, mids = sig_by.setdefault(str(b["exchange_id"]), ([], []))
        ts_list.append(b["ts"])
        mids.append(mid)

    last_ext: dict[tuple[str, str], float] = {}
    lags: dict[str, list[float]] = defaultdict(list)
    unfollowed: dict[str, int] = defaultdict(int)
    moves: dict[str, int] = defaultdict(int)
    examples: list[Row] = []
    for q in ext_series:
        key = (str(q["source"]), str(q["external_id"]))
        if key not in ids:
            continue
        ex, sign = ids[key]
        p = signed(ext_mid(q), sign)
        if p is None:
            continue
        prev = last_ext.get(key)
        last_ext[key] = p
        if prev is None or abs(p - prev) < min_move:
            continue
        direction = 1 if p > prev else -1
        src = key[0]
        series = sig_by.get(ex)
        if series is None:
            continue
        moves[src] += 1
        ts_list, mids = series
        i = bisect.bisect_right(ts_list, q["ts"])
        base = mids[i - 1] if i > 0 else None
        lag: float | None = None
        if base is not None:
            j = i
            while j < len(ts_list) and (ts_list[j] - q["ts"]).total_seconds() <= follow_window_s:
                if (mids[j] - base) * direction >= sig_min_move:
                    lag = (ts_list[j] - q["ts"]).total_seconds()
                    break
                j += 1
        if lag is None:
            unfollowed[src] += 1
        else:
            lags[src].append(lag)
        if len(examples) < max_examples:
            examples.append({"ts": q["ts"].isoformat(timespec="seconds"), "source": src,
                             "exchange_id": ex, "ext_from": r4(prev), "ext_to": r4(p),
                             "sig_mid_before": r4(base), "lag_s": r4(lag)})

    def stats(v: list[float]) -> Row:
        if not v:
            return {"n": 0}
        v = sorted(v)
        return {"n": len(v), "median_s": round(statistics.median(v), 2),
                "p90_s": round(v[min(len(v) - 1, int(0.9 * len(v)))], 2),
                "min_s": round(v[0], 2), "max_s": round(v[-1], 2)}

    return {
        "per_source": {src: {"moves": moves[src], "followed": stats(lags[src]),
                             "not_followed_within_s": follow_window_s,
                             "not_followed": unfollowed[src]}
                       for src in sorted(moves)},
        "examples": examples,
        "note": ("lag resolution is limited by how often external_quotes are recorded; "
                 "an external move is timestamped when we recorded it, not when it "
                 "happened on the venue"),
    }


# --------------------------------------------------------------------------------------
# SIG market-maker behaviour from book snapshots
# --------------------------------------------------------------------------------------


def mm_behavior(book_series: Sequence[Row], top: int = 10) -> Row:
    by: dict[str, list[Row]] = defaultdict(list)
    for b in book_series:
        if b.get("origin") == "rest":
            continue  # periodic REST snapshots are not book changes
        by[str(b["exchange_id"])].append(b)
    gaps: list[float] = []
    spreads: list[float] = []
    depths: list[float] = []
    refills: list[float] = []
    per_ex: list[Row] = []
    for ex, rows in by.items():
        rows.sort(key=lambda r: r["ts"])
        g = [(b["ts"] - a["ts"]).total_seconds() for a, b in itertools.pairwise(rows)]
        gaps += g
        for r in rows:
            bb, ba = _f(r.get("best_bid")), _f(r.get("best_ask"))
            if bb is not None and ba is not None:
                spreads.append(ba - bb)
            for d in (_f(r.get("bid_depth5")), _f(r.get("ask_depth5"))):
                if d is not None:
                    depths.append(d)
        # Refill: depth at a side drops by >= 20% then returns to >= 90% of before.
        for side in ("bid_depth5", "ask_depth5"):
            before: float | None = None
            level = 0.0
            dropped_at: datetime | None = None
            for r in rows:
                d = _f(r.get(side))
                if d is None:
                    continue
                if dropped_at is None and before is not None and before > 0 and d < 0.8 * before:
                    dropped_at = r["ts"]
                    level = before
                elif dropped_at is not None and d >= 0.9 * level:
                    refills.append((r["ts"] - dropped_at).total_seconds())
                    dropped_at = None
                if dropped_at is None:
                    before = d
        per_ex.append({"exchange_id": ex, "changes": len(rows),
                       "median_gap_s": round(statistics.median(g), 2) if g else None})
    per_ex.sort(key=lambda x: -int(x["changes"]))

    def med(v: list[float]) -> float | None:
        return round(statistics.median(v), 4) if v else None

    return {"exchanges_with_changes": len(by), "book_changes": sum(len(v) for v in by.values()),
            "median_gap_between_changes_s": med(gaps), "median_spread": med(spreads),
            "median_depth5": med(depths), "refill_events": len(refills),
            "median_refill_s": med(refills), "most_active": per_ex[:top]}


# --------------------------------------------------------------------------------------
# Fills: markouts by strategy
# --------------------------------------------------------------------------------------


def _mid_at(series: tuple[list[datetime], list[float]] | None, at: datetime) -> float | None:
    if series is None:
        return None
    ts_list, mids = series
    i = bisect.bisect_right(ts_list, at)
    return mids[i - 1] if i > 0 else None


def fill_direction(side: str, action: str | None) -> int:
    """+1 if the fill made us longer YES (buy YES / sell NO), else -1. Unknown action is
    treated as a buy (day-1 bots only buy)."""
    buy = (action or "buy").lower() == "buy"
    yes = side.lower() == "yes"
    return 1 if yes == buy else -1


def markouts(fills: Sequence[Row], book_series: Sequence[Row], now: datetime,
             horizons_s: Sequence[int] = (60, 300, 3600)) -> Row:
    """Markout per share in YES cents, positive = price moved in our favour. Uses the last
    SIG mid at or before fill_time + horizon; a horizon in the future is skipped."""
    sig_by: dict[str, tuple[list[datetime], list[float]]] = {}
    for b in sorted(book_series, key=lambda r: r["ts"]):
        mid = _f(b.get("mid"))
        if mid is None:
            continue
        t, m = sig_by.setdefault(str(b["exchange_id"]), ([], []))
        t.append(b["ts"])
        m.append(mid)
    acc: dict[str, dict[int, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    counts: dict[str, Row] = defaultdict(lambda: {"fills": 0, "shares": 0.0, "cost": 0.0,
                                                  "edge_expected_cents": []})
    for f in fills:
        strat = str(f.get("strategy") or "unknown").split(":", 1)[0]
        qty = _f(f.get("quantity")) or 0.0
        price = _f(f.get("price"))
        if price is None or qty <= 0:
            continue
        direction = fill_direction(str(f.get("side") or "yes"), f.get("action"))
        c = counts[strat]
        c["fills"] += 1
        c["shares"] += qty
        c["cost"] += qty * (price if str(f.get("side")) == "yes" else 1 - price)
        fv = _f(f.get("intent_fair_value"))
        if fv is not None:
            c["edge_expected_cents"].append((direction * (fv - price) * 100, qty))
        series = sig_by.get(str(f["exchange_id"]))
        for h in horizons_s:
            at = f["executed_at"] + timedelta(seconds=h)
            if at > now:
                continue
            mid = _mid_at(series, at)
            if mid is not None:
                acc[strat][h].append((direction * (mid - price) * 100, qty))

    def wavg(v: list[tuple[float, float]]) -> float | None:
        w = sum(q for _, q in v)
        return round(sum(x * q for x, q in v) / w, 3) if w > 0 else None

    out: Row = {}
    for strat, c in counts.items():
        out[strat] = {
            "fills": c["fills"], "shares": round(c["shares"], 1), "cost": round(c["cost"], 2),
            "expected_edge_cents_wavg": wavg(c["edge_expected_cents"]),
            "markout_cents_wavg": {f"{h}s": wavg(acc[strat][h]) for h in horizons_s},
            "markout_n": {f"{h}s": len(acc[strat][h]) for h in horizons_s},
        }
    return out


def order_stats(orders: Sequence[Row]) -> Row:
    by: dict[str, Row] = defaultdict(lambda: {
        "orders": 0, "status": defaultdict(int), "qty": 0.0, "traded": 0.0,
        "errors": defaultdict(int)})
    for o in orders:
        s = str(o.get("strategy") or "unknown").split(":", 1)[0]
        d = by[s]
        d["orders"] += 1
        d["status"][str(o.get("status"))] += 1
        d["qty"] += _f(o.get("quantity")) or 0.0
        d["traded"] += _f(o.get("quantity_traded")) or 0.0
        if o.get("error_code"):
            d["errors"][str(o["error_code"])] += 1
    return {s: {"orders": d["orders"], "status": dict(d["status"]),
                "fill_rate_shares": round(d["traded"] / d["qty"], 3) if d["qty"] else None,
                "errors": dict(d["errors"])} for s, d in by.items()}


def rejection_stats(decisions: Sequence[Row]) -> Row:
    by: dict[str, Row] = defaultdict(lambda: {"approved": 0, "rejected": 0,
                                              "reasons": defaultdict(int)})
    for d in decisions:
        s = str(d.get("strategy") or "unknown").split(":", 1)[0]
        if d.get("approved"):
            by[s]["approved"] += 1
        else:
            by[s]["rejected"] += 1
            for r in d.get("reasons") or ["unspecified"]:
                by[s]["reasons"][str(r)] += 1
    return {s: {"approved": v["approved"], "rejected": v["rejected"],
                "top_reasons": dict(sorted(v["reasons"].items(), key=lambda kv: -kv[1])[:6])}
            for s, v in by.items()}


# --------------------------------------------------------------------------------------
# Positions and factor exposure (policy section 3)
# --------------------------------------------------------------------------------------


def d_sign(party: str | None, quantity: float) -> int:
    """+1 for YES on a D market or NO on an R market; -1 the reverse; 0 if unknown party."""
    if party not in ("D", "R") or quantity == 0:
        return 0
    yes = quantity > 0
    return 1 if (party == "D") == yes else -1


def position_cost(quantity: float, avg_cost: float | None) -> float:
    """avg_cost is side-relative per share (the price paid for the side held)."""
    return abs(quantity) * (avg_cost or 0.0)


def positions_from_fills(fills: Sequence[Row]) -> list[Row]:
    """Net positions rebuilt from our fills (fallback when positions_snapshots is empty).
    quantity > 0 = YES shares, < 0 = NO shares; avg_cost is side-relative (price paid
    for the side held). Reductions keep the average cost of the remaining shares."""
    pos: dict[str, list[float]] = {}  # ex -> [signed qty, cost of held side]
    for f in sorted(fills, key=lambda r: r["executed_at"]):
        qty = _f(f.get("quantity")) or 0.0
        price = _f(f.get("price"))
        if price is None or qty <= 0:
            continue
        direction = fill_direction(str(f.get("side") or "yes"), f.get("action"))
        ex = str(f["exchange_id"])
        q, cost = pos.get(ex, [0.0, 0.0])
        delta = direction * qty
        unit = price if delta > 0 else 1 - price  # cost per share of the side bought
        if q == 0 or (q > 0) == (delta > 0):
            q, cost = q + delta, cost + abs(delta) * unit
        else:
            closed = min(abs(delta), abs(q))
            avg = cost / abs(q)
            q_new = q + delta
            if abs(delta) <= abs(q):
                cost -= closed * avg
            else:
                cost = abs(q_new) * unit
            q = q_new
        pos[ex] = [q, cost]
    return [{"exchange_id": ex, "quantity": round(q, 6),
             "avg_cost": round(c / abs(q), 6) if q else None, "cost_basis": round(c, 4),
             "source": "fills"}
            for ex, (q, c) in sorted(pos.items()) if abs(q) > 1e-9]


def position_rows(positions: Sequence[Row], markets: Mapping[str, Row],
                  meta: Mapping[str, MarketMeta], fills: Sequence[Row],
                  ext_now: Mapping[tuple[str, str], float],
                  ext_then: Mapping[tuple[str, str], float],
                  fv_then: Mapping[str, float], now: datetime) -> Row:
    first_fill: dict[str, datetime] = {}
    for f in fills:
        ex = str(f["exchange_id"])
        if ex not in first_fill or f["executed_at"] < first_fill[ex]:
            first_fill[ex] = f["executed_at"]
    rows: list[Row] = []
    d_total = 0.0
    unknown = 0.0
    for p in positions:
        q = _f(p.get("quantity")) or 0.0
        if q == 0:
            continue
        ex = str(p["exchange_id"])
        m = meta.get(ex)
        mk = markets.get(ex, {})
        avg = _f(p.get("avg_cost"))
        cost = _f(p.get("cost_basis")) or position_cost(q, avg)
        sign = d_sign(m.party if m else None, q)
        if sign == 0:
            unknown += cost
        d_total += sign * cost
        side = "YES" if q > 0 else "NO"
        mid = mk.get("sig_mid")
        fv = mk.get("fv")
        # Value of the held side at SIG mid / at our fair value.
        side_mid = (mid if q > 0 else 1 - mid) if mid is not None else None
        side_fv = (fv if q > 0 else 1 - fv) if fv is not None else None
        ext: Row = {}
        if m:
            for src, ident, sg in (("kalshi", m.kalshi_id, m.kalshi_sign),
                                   ("polymarket", m.poly_id, m.poly_sign)):
                if ident and (src, ident) in ext_now:
                    now_p = signed(ext_now[(src, ident)], sg)
                    then_p = signed(ext_then.get((src, ident)), sg)
                    ext[src] = {"now": r4(now_p),
                                "chg_1h": r4(now_p - then_p) if now_p is not None
                                and then_p is not None else None}
        held = first_fill.get(ex)
        rows.append({
            "exchange_id": ex, "label": m.short() if m else ex, "title": m.title if m else "",
            "side": side, "shares": abs(q), "avg_cost": r4(avg), "cost": round(cost, 2),
            "sig_bid": mk.get("sig_bid"), "sig_ask": mk.get("sig_ask"),
            "side_value_at_mid": r4(side_mid), "side_fair_value": r4(side_fv),
            "upnl_at_mid": round((side_mid - (avg or 0)) * abs(q), 2)
            if side_mid is not None else None,
            "edge_to_fv_per_share": r4(side_fv - side_mid)
            if side_fv is not None and side_mid is not None else None,
            "fv_conf": mk.get("fv_conf"),
            "fv_chg_1h": r4(fv - fv_then[ex]) if fv is not None and ex in fv_then else None,
            "external": ext,
            "held_minutes": round((now - held).total_seconds() / 60, 1) if held else None,
            "d_sign": sign, "d_delta": round(sign * cost, 2),
            "position_source": p.get("source"),
        })
    rows.sort(key=lambda r: -float(r["cost"]))
    return {"positions": rows, "d_delta_total": round(d_total, 2),
            "unknown_party_cost": round(unknown, 2),
            "capital_at_cost": round(sum(float(r["cost"]) for r in rows), 2)}


# --------------------------------------------------------------------------------------
# Leaderboard
# --------------------------------------------------------------------------------------


def leaderboard_movers(rows: Sequence[Row], top_n: int = 50, window: timedelta | None = None
                       ) -> Row:
    """Compare the latest snapshot with the earliest one inside ``window`` (default: the
    earliest available)."""
    by_ts: dict[datetime, list[Row]] = defaultdict(list)
    for r in rows:
        if (r.get("period") or "all") == "all":
            by_ts[r["ts"]].append(r)
    if not by_ts:
        return {"snapshots": 0}
    times = sorted(by_ts)
    last_t = times[-1]
    first_t = times[0]
    if window is not None:
        cands = [t for t in times if t >= last_t - window]
        first_t = cands[0]
    last = {str(r["profile_id"]): r for r in by_ts[last_t]}
    first = {str(r["profile_id"]): r for r in by_ts[first_t]}
    movers: list[Row] = []
    new_entrants: list[Row] = []
    for pid, r in last.items():
        if int(r["rank"]) > top_n:
            continue
        before = first.get(pid)
        pnl = _f(r.get("pnl"))
        item = {"username": r.get("username") or pid[:8], "rank": int(r["rank"]),
                "pnl": r4(pnl), "volume": _f(r.get("volume")),
                "trades": r.get("trades_count"), "roi": r4(_f(r.get("roi")))}
        if before is None:
            new_entrants.append(item)
            continue
        bp = _f(before.get("pnl"))
        item["rank_change"] = int(before["rank"]) - int(r["rank"])
        item["pnl_change"] = r4(pnl - bp) if pnl is not None and bp is not None else None
        bt = before.get("trades_count")
        item["trades_change"] = (int(r["trades_count"]) - int(bt)
                                 if r.get("trades_count") is not None and bt is not None
                                 else None)
        movers.append(item)
    movers.sort(key=lambda x: -abs(float(x.get("pnl_change") or 0)))
    top = sorted(last.values(), key=lambda r: int(r["rank"]))[:top_n]
    return {
        "snapshots": len(times),
        "from": first_t.isoformat(timespec="minutes"),
        "to": last_t.isoformat(timespec="minutes"),
        "participants_in_latest": len(last),
        "top": [{"rank": int(r["rank"]), "username": r.get("username") or str(r["profile_id"])[:8],
                 "pnl": r4(_f(r.get("pnl"))), "trades": r.get("trades_count"),
                 "volume": _f(r.get("volume"))} for r in top[:20]],
        "biggest_movers": movers[:15],
        "new_in_top": new_entrants[:15],
    }
