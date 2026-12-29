"""Gift capture analysis (10-20): sweep inventory, catch attribution, ladder backtest.

Read-only, offline. Inputs are compact extracts pulled from the server into
data/research/gift/ (trades.csv.gz, thinness.csv.gz, orders.csv.gz, fills.csv,
ladder_sync.log). Outputs go to the same folder.

    .venv/bin/python research/gift_capture.py inventory   # sweeps + attribution
    .venv/bin/python research/gift_capture.py backtest    # parameter grid

Conventions: all prices YES-normalized. A "buy" burst = a taker bought YES (we catch it
by buying NO = catch_side "no"); a "sell" burst = a taker sold YES (catch_side "yes").
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "research" / "gift"
TICK = 0.005
BURST_GAP_S = 3.0
SNAP_TOL_S = 15 * 60

THIN_COLS = ["ts", "ex", "fair", "conf", "fresh", "verified", "mid", "bb", "ba",
             "b1k", "b10k", "b25k", "b50k", "b100k", "b50x", "b100x",
             "s1k", "s10k", "s25k", "s50k", "s100k", "s50x", "s100x", "own_excl"]


def load_trades() -> pd.DataFrame:
    t = pd.read_csv(D / "trades.csv.gz", header=None, names=["ts", "tid", "ex", "p", "q"])
    return t.sort_values(["ex", "ts", "tid"]).reset_index(drop=True)


def load_thin() -> pd.DataFrame:
    th = pd.read_csv(D / "thinness.csv.gz", header=None, names=THIN_COLS)
    for c in ("b50x", "b100x", "s50x", "s100x"):
        th[c] = th[c].astype(str).str.lower().eq("true")
    return th.sort_values(["ts", "ex"]).reset_index(drop=True)


def load_orders() -> pd.DataFrame:
    o = pd.read_csv(D / "orders.csv.gz")
    o.columns = ["created", "sent", "updated", "ex", "side", "action", "price", "qty",
                 "traded", "status", "term", "err", "order_id", "bot", "strategy", "reason",
                 "fair"]
    return o


def load_fills() -> pd.DataFrame:
    f = pd.read_csv(D / "fills.csv")
    f.columns = ["ts", "fill_id", "order_id", "ex", "side", "price", "qty", "origin"]
    return f


def titles() -> dict[int, str]:
    rm = pd.read_csv(ROOT / "data" / "mappings" / "race_map.csv")
    return dict(zip(rm.sig_exchange_id.astype(int), rm.title, strict=False))


# ----------------------------------------------------------------------------- periods

def ladder_periods() -> list[tuple[float, float, int]]:
    """(start, end, top_n) windows when ladder_sync completed passes (from its log).
    A gap of > 10 min without a successful pass ends a window."""
    rows = []
    for line in (D / "ladder_sync.log").read_text().splitlines():
        m = re.match(r"(\S+Z) cash=(\d+) sides=(\d+)", line)
        if m:
            ts = pd.Timestamp(m.group(1)).timestamp()
            rows.append((ts, int(m.group(3))))
    out: list[tuple[float, float, int]] = []
    s = prev = rows[0][0]
    sides = [rows[0][1]]
    for ts, n in rows[1:]:
        if ts - prev > 600:
            out.append((s, prev + 120, int(np.median(sides))))
            s, sides = ts, []
        sides.append(n)
        prev = ts
    out.append((s, prev + 120, int(np.median(sides))))
    return out


# ----------------------------------------------------------------------------- bursts

def bursts(t: pd.DataFrame) -> pd.DataFrame:
    new = (t.ex != t.ex.shift()) | (t.ts - t.ts.shift() > BURST_GAP_S)
    t = t.assign(bid=new.cumsum())
    g = t.groupby("bid")
    b = pd.DataFrame({
        "ex": g.ex.first(), "start": g.ts.first(), "end": g.ts.last(), "n": g.size(),
        "shares": g.q.sum(), "p_first": g.p.first(), "p_last": g.p.last(),
        "p_min": g.p.min(), "p_max": g.p.max(),
        "notional_yes": (t.p * t.q).groupby(t.bid).sum(),
    })
    b.index.name = "bid"
    return b, t


def attach_snapshot(b: pd.DataFrame, th: pd.DataFrame, at: str = "start",
                    offset: float = -0.001, direction: str = "backward",
                    cols: list[str] | None = None, suffix: str = "") -> pd.DataFrame:
    cols = cols or THIN_COLS[2:]
    left = b.assign(_k=b[at] + offset, _idx=b.index).sort_values("_k")
    right = th[["ts", "ex", *cols]].rename(columns={c: c + suffix for c in cols})
    right = right.rename(columns={"ts": "snap_ts" + suffix}).sort_values("snap_ts" + suffix)
    m = pd.merge_asof(left, right, left_on="_k", right_on="snap_ts" + suffix, by="ex",
                      direction=direction, tolerance=SNAP_TOL_S if direction == "backward"
                      else 3 * 3600)
    m = m.set_index("_idx").drop(columns="_k").sort_index()
    m.index.name = b.index.name
    return m


def sweep_table(min_past_mid: float = 0.02, min_shares: float = 500) -> tuple[pd.DataFrame,
                                                                              pd.DataFrame]:
    """Bursts that walked the book (taker side and its prints)."""
    t = load_trades()
    th = load_thin()
    b, t = bursts(t)
    b = b[(b.p_max - b.p_min >= 0.0) & (b.shares >= min_shares)]
    b = attach_snapshot(b, th)
    b = b[b.mid.notna() & b.fair.notna()]
    up = b.p_max - b.mid
    dn = b.mid - b.p_min
    b["dir"] = np.where(up >= dn, "buy", "sell")
    b["catch_side"] = np.where(b.dir == "buy", "no", "yes")
    b["sgn"] = np.where(b.dir == "buy", 1.0, -1.0)
    b["reach_p"] = np.where(b.dir == "buy", b.p_max, b.p_min)
    b["past_mid"] = b.sgn * (b.reach_p - b.mid)
    b["through_fair"] = b.sgn * (b.reach_p - b.fair)
    b = b[b.past_mid >= min_past_mid].copy()
    keep = set(b.index)
    tt = t[t.bid.isin(keep)][["bid", "ts", "p", "q"]]
    return b, tt


def beyond_curve(tt: pd.DataFrame, b: pd.DataFrame) -> dict[int, tuple[np.ndarray,
                                                                       np.ndarray]]:
    """Per burst: sorted taker-side prints as (signed price, cumulative shares beyond)."""
    out = {}
    sg = b.sgn.to_dict()
    for bid, g in tt.groupby("bid"):
        s = sg[bid]
        sp = np.sort(s * g.p.to_numpy())  # larger = deeper for the taker
        order = np.argsort(s * g.p.to_numpy())
        q = g.q.to_numpy()[order]
        out[bid] = (sp, q)
    return out


def shares_beyond(curve: tuple[np.ndarray, np.ndarray], sgn: float, price: float,
                  inclusive: bool = False) -> float:
    sp, q = curve
    x = sgn * price
    mask = sp >= x - 1e-9 if inclusive else sp > x + 1e-9
    return float(q[mask].sum())


# ----------------------------------------------------------------------------- markouts

def add_markouts(b: pd.DataFrame, th: pd.DataFrame) -> pd.DataFrame:
    for lag, name in ((600, "10m"), (3600, "1h"), (6 * 3600, "6h"), (24 * 3600, "24h")):
        m = attach_snapshot(b.assign(_t=b.end + lag), th, at="_t", offset=0.0,
                            direction="forward", cols=["mid", "fair"], suffix="_" + name)
        b["mid_" + name] = m["mid_" + name]
        b["fair_" + name] = m["fair_" + name]
        # did the snapshot land near the target time? (forward tolerance 3 h)
        late = m["snap_ts_" + name] - (b.end + lag)
        b.loc[late > max(900, lag * 0.5), ["mid_" + name, "fair_" + name]] = np.nan
    return b


# ----------------------------------------------------------------------------- our orders

def our_coverage(b: pd.DataFrame, o: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """For each sweep: our bucket orders resting on the catch side at its start, the
    deepest/ shallowest YES price, total resting shares, and what we actually got."""
    bo = o[(o.strategy == "bucket") & o.sent.notna() & (o.status != "rejected")].copy()
    bo["yes"] = np.where(bo.side == "no", 1 - bo.price, bo.price)
    now = 1.0e12
    bo["end"] = np.where(bo.status.isin(["resting"]), now, bo.updated)
    bo["ex"] = bo.ex.astype(int)
    by = {k: g for k, g in bo.groupby(["ex", "side"])}
    fb = f.merge(bo[["order_id", "yes"]].rename(columns={"yes": "o_yes"}), on="order_id")
    fb["ex"] = fb.ex.astype(int)
    fby = {k: g for k, g in fb.groupby(["ex", "side"])}
    rows = []
    for i, r in b.iterrows():
        g = by.get((r.ex, r.catch_side))
        n = sh = 0
        best = deep = np.nan
        if g is not None:
            live = g[(g.sent <= r.start) & (g.end >= r.start)]
            if len(live):
                n = len(live)
                rem = (live.qty - live.traded).clip(lower=0)
                sh = float(rem.sum())
                sgn = r.sgn
                best = float((sgn * live.yes).min() * sgn)
                deep = float((sgn * live.yes).max() * sgn)
        fg = fby.get((r.ex, r.catch_side))
        got = cost_gift = 0.0
        if fg is not None:
            w = fg[(fg.ts >= r.start - 2) & (fg.ts <= r.end + 30)]
            got = float(w.qty.sum())
            cost_gift = float((r.sgn * (w.price - r.fair) * w.qty).sum())
        rows.append((i, n, sh, best, deep, got, cost_gift))
    c = pd.DataFrame(rows, columns=["i", "our_n", "our_shares", "our_best", "our_deep",
                                    "got_shares", "got_gift"]).set_index("i")
    return b.join(c)


# ----------------------------------------------------------------------------- ladder plan

@dataclass(frozen=True)
class Params:
    top_n: int = 15
    min_conf: float = 0.90
    min_through: float = 0.06
    min_past_mid: float = 0.04
    sizes: tuple[str, ...] = ("b50k", "b100k")  # reach columns (buy side names)
    extend: bool = True  # rung 3 = 100k slope extended
    weights: tuple[float, ...] = (0.35, 0.35, 0.30)
    cash_frac: float = 0.85
    rank_by: str = "reach100"  # or "flow" (past sweep gift)
    skip: tuple[int, ...] = (963,)
    min_score: float | None = None  # default: min_through
    extra_rungs: tuple[float, ...] = ()  # extra fixed depths past fair (e.g. 0.15, 0.25)
    label: str = "live"


def tick(p: float) -> float:
    return round(round(p / TICK) * TICK, 3)


def plan_snapshot(snap: pd.DataFrame, P: Params) -> dict[tuple[int, str],
                                                          list[tuple[float, float]]]:
    """Mirror of infra/ladder_sync.plan on one thinness snapshot (vectorized-ish).
    Returns (ex, catch_side) -> [(yes_price, weight)] for the chosen sides."""
    s = snap[(snap.conf >= P.min_conf) & (snap.fresh == 1) & (snap.verified == 1)
             & ~snap.ex.isin(P.skip)]
    scored: dict[str, list] = {"no": [], "yes": []}
    for r in s.itertuples(index=False):
        f = r.fair
        for side in ("no", "yes"):
            pre = "b" if side == "no" else "s"
            sgn = 1.0 if side == "no" else -1.0
            l50 = getattr(r, pre + "50k")
            l100 = getattr(r, pre + "100k")
            if pd.isna(l50) or pd.isna(l100) or getattr(r, pre + "50x"):
                continue
            reach = [l50, l100]
            if P.extend:
                reach.append(min(max(l100 + (l100 - l50), 0.0), 1.0))
            score = sgn * (l100 - f)
            if score < (P.min_score if P.min_score is not None else P.min_through):
                continue
            ys: dict[float, float] = {}
            ws = P.weights[:len(reach)]
            levels = list(zip(reach, ws, strict=True))
            for d, w in zip(P.extra_rungs, P.weights[len(reach):], strict=False):
                levels.append((f + sgn * d, w))
            for lv, w in levels:
                yp = tick(lv - sgn * TICK)
                if not pd.isna(r.mid) and sgn * (yp - r.mid) < P.min_past_mid - 1e-9:
                    continue
                if sgn * (yp - f) >= P.min_through - 1e-9 and 0.005 <= yp <= 0.995:
                    ys[yp] = ys.get(yp, 0.0) + w
            if ys:
                scored[side].append((score, r.ex, side, sorted(ys.items())))
    out = {}
    for side in ("no", "yes"):
        ranked = sorted(scored[side], key=lambda x: -x[0])[:P.top_n]
        for _, ex, sd, ys in ranked:
            tot = sum(w for _, w in ys)
            out[(int(ex), sd)] = [(y, w / tot) for y, w in ys]
    return out


# ----------------------------------------------------------------------------- main: inventory

def inventory() -> None:
    th = load_thin()
    b, tt = sweep_table()
    b = add_markouts(b, th)
    o, f = load_orders(), load_fills()
    b = our_coverage(b, o, f)
    curves = beyond_curve(tt, b)
    # gift pool at depths past fair, rung at max(fair+d, mid+m) (one price, unlimited size)
    for d in (0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30):
        col_s, col_g = f"sh_{int(d*100)}", f"gift_{int(d*100)}"
        sh, gg = [], []
        for i, r in b.iterrows():
            p = r.fair + r.sgn * d
            s = shares_beyond(curves[i], r.sgn, p)
            sh.append(s)
            gg.append(s * d)
        b[col_s], b[col_g] = sh, gg
    # tape gift: what catchers beyond fair+6 actually got (sum over prints)
    tg = []
    for i, r in b.iterrows():
        sp, q = curves[i]
        x = r.sgn * r.fair
        m = sp > x + 0.06
        tg.append(float(((sp[m] - x) * q[m]).sum()))
    b["tape_gift6"] = tg
    # ideal single rung price (max (p - fair) * shares beyond p), past mid by >= 0.04
    best = []
    for i, r in b.iterrows():
        sp, q = curves[i]
        cand = np.unique(sp)
        bestv, bestp = 0.0, np.nan
        for x in cand:
            p = r.sgn * x - r.sgn * TICK  # one tick in front of a printed level
            if r.sgn * (p - r.fair) < 0.06 or r.sgn * (p - r.mid) < 0.04:
                continue
            v = shares_beyond(curves[i], r.sgn, p) * r.sgn * (p - r.fair)
            if v > bestv:
                bestv, bestp = v, p
        best.append((bestv, bestp))
    b["ideal_gift"], b["ideal_p"] = zip(*best, strict=True)
    # ladder period + planned coverage from snapshot
    per = ladder_periods()
    b["ladder_on"] = False
    b["ladder_top"] = 0
    for s, e, n in per:
        m = (b.start >= s) & (b.start <= e)
        b.loc[m, "ladder_on"] = True
        b.loc[m, "ladder_top"] = 15 if n < 40 else 100
    tl = titles()
    b["title"] = b.ex.map(tl)
    b["t"] = pd.to_datetime(b.start, unit="s", utc=True)
    b.to_pickle(D / "sweeps.pkl")
    pd.to_pickle(curves, D / "curves.pkl")
    print(f"bursts kept {len(b)}; with >=6pt-through shares: {(b.sh_6 > 0).sum()}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "inventory"
    if cmd == "inventory":
        inventory()
