"""Backtest ladder_sync parameters against the whole tape (10-02..10-20).

Counterfactual: "if the ladder had run all the time with settings X". Uses the sweep
inventory from gift_capture.py (sweeps.pkl, curves.pkl) and the 5-min thinness snapshots.

Model (honest about its limits):
- Plan: ladder_sync.plan re-implemented (vectorized) on the snapshot strictly before each
  sweep; rungs live until the next snapshot. Our own orders are not in the snapshot book.
- Fill: rungs sorted shallow -> deep; rung k fills min(Q_k, S(P_k) - filled so far), where
  S(P) = tape shares printed strictly beyond P (ties at P go to the queue ahead of us).
  Our rung displaces the deepest liquidity the sweeper took (sweeper size fixed in shares).
- Cash: start CASH0. A fill locks its cost until the exit time (t + exit horizon), when it
  is sold at the SIG mid then (gift realized = shares x (rung - exit mid)). A rung is live
  only if its cost <= free cash (SIG cancels unfunded orders); rungs are sized from the
  free cash at the last re-size, which happens REPLACE_S after a fill.
- Values reported: gift vs our fair (settlement value if fair is right), flip value at the
  SIG mid 10 m / 1 h / 6 h / 24 h later.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

sys.path.insert(0, "research")
from gift_capture import D, TICK, load_thin  # noqa: E402

LADDER_START = pd.Timestamp("2026-10-06 03:33Z").timestamp()


@dataclass(frozen=True)
class P:
    top_n: int = 15
    min_conf: float = 0.90
    min_through: float = 0.06
    min_past_mid: float = 0.04
    reach: tuple[str, ...] = ("50k", "100k")
    extend: bool = True
    weights: tuple[float, ...] = (0.35, 0.35, 0.30)
    cash_frac: float = 0.85
    skip963: bool = True
    replace_s: float = 240.0  # after a fill, other rungs re-sized to the new cash after this
    exit_h: str = "6h"  # sell back at the SIG mid this long after the fill
    cash0: float = 170_000.0
    inclusive: bool = False  # ties at our price fill us (optimistic)
    min_score: float | None = None
    rank: str = "reach"  # "reach" (live) | "flowgift" (past 24h sweep gift on that side)
    front_ticks: int = 1  # rung this many ticks in front of where the taker runs out
    label: str = ""


def _tick(a: np.ndarray) -> np.ndarray:
    return np.round(np.round(a / TICK) * TICK, 3)


class Planner:
    def __init__(self) -> None:
        th = load_thin()
        self.snaps = {ts: g.reset_index(drop=True) for ts, g in th.groupby("ts")}
        self.cache: dict = {}

    def plan(self, ts: float, p: P, flow: dict | None = None) -> dict:
        key = (ts, p.top_n, p.min_conf, p.min_through, p.min_past_mid, p.reach, p.extend,
               p.weights, p.skip963, p.min_score, p.rank, p.front_ticks)
        if p.rank == "reach" and key in self.cache:
            return self.cache[key]
        s = self.snaps[ts]
        ok = (s.conf >= p.min_conf) & (s.fresh == 1) & (s.verified == 1)
        if p.skip963:
            ok &= s.ex != 963
        s = s[ok]
        out = {}
        for side, pre, sgn in (("no", "b", 1.0), ("yes", "s", -1.0)):
            cols = [pre + r for r in p.reach]
            L = s[cols].to_numpy(dtype=float)
            good = ~np.isnan(L).any(axis=1) & ~s[pre + "50x"].to_numpy()
            if p.extend:
                ext = np.clip(L[:, -1] + (L[:, -1] - L[:, -2]), 0, 1)
                L = np.column_stack([L, ext])
            f = s.fair.to_numpy()
            mid = s.mid.to_numpy()
            score = sgn * (s[pre + "100k"].to_numpy(dtype=float) - f)
            good &= score >= (p.min_score if p.min_score is not None else p.min_through)
            yp = _tick(L - sgn * TICK * p.front_ticks)
            w = np.array(p.weights[:L.shape[1]])
            okp = ((sgn * (yp - mid[:, None]) >= p.min_past_mid - 1e-9) | np.isnan(mid)[:, None])
            okp &= (sgn * (yp - f[:, None]) >= p.min_through - 1e-9)
            okp &= (yp >= 0.005) & (yp <= 0.995)
            good &= okp.any(axis=1)
            idx = np.nonzero(good)[0]
            if p.rank == "flowgift" and flow is not None:
                sc = np.array([flow.get((int(s.ex.iat[i]), side), 0.0) for i in idx])
                order = idx[np.lexsort((-score[idx], -sc))]
            else:
                order = idx[np.argsort(-score[idx], kind="stable")]
            for i in order[:p.top_n]:
                ys: dict[float, float] = {}
                for j in range(L.shape[1]):
                    if okp[i, j]:
                        ys[float(yp[i, j])] = ys.get(float(yp[i, j]), 0.0) + float(w[j])
                tot = sum(ys.values())
                out[(int(s.ex.iat[i]), side)] = sorted(((y, v / tot) for y, v in ys.items()),
                                                      key=lambda x: sgn * x[0])
        if p.rank == "reach":
            self.cache[key] = out
        return out


def run(p: P, planner: Planner, b: pd.DataFrame, curves: dict,
        t0: float | None = None, t1: float | None = None) -> tuple[dict, pd.DataFrame]:
    bb = b
    if t0 is not None:
        bb = bb[bb.start >= t0]
    if t1 is not None:
        bb = bb[bb.start < t1]
    bb = bb[bb.snap_ts.notna()].sort_values("start")
    free = p.cash0
    sized = p.cash0
    resize_at = None
    pending: list[tuple[float, float, float]] = []  # (release time, cost, proceeds)
    fills = []
    hist: list[tuple[float, int, str, float]] = []  # for flowgift ranking
    for i, r in bb.iterrows():
        # release exits
        if pending:
            keep = []
            for rel, cost, proceeds in pending:
                if rel <= r.start:
                    free += proceeds
                else:
                    keep.append((rel, cost, proceeds))
            pending = keep
        if resize_at is not None and r.start >= resize_at:
            sized, resize_at = free, None
        if resize_at is None and abs(free - sized) > 0.3 * max(sized, 1):
            sized = free
        flow = None
        if p.rank == "flowgift":
            flow = {}
            for (ts, ex, side, g) in hist:
                if r.start - ts < 86400:
                    flow[(ex, side)] = flow.get((ex, side), 0.0) + g
        plan = planner.plan(r.snap_ts, p, flow)
        if p.rank == "flowgift":
            hist.append((r.start, int(r.ex), r.catch_side, float(r.tape_gift6)))
        rungs = plan.get((int(r.ex), r.catch_side))
        if not rungs:
            continue
        sp, q = curves[i]
        sg = r.sgn
        done = 0.0
        tot_sh = tot_cost = 0.0
        g_fair = 0.0
        flip = {h: 0.0 for h in ("10m", "1h", "6h", "24h")}
        for y, w in rungs:
            cps = 1 - y if r.catch_side == "no" else y
            cost = p.cash_frac * sized * w
            if cost > free + 1e-6:  # SIG cancels what it cannot fund
                continue
            Q = cost / cps
            x = sg * y
            S = float(q[(sp >= x - 1e-9) if p.inclusive else (sp > x + 1e-9)].sum())
            got = min(Q, max(0.0, S - done))
            if got <= 0:
                continue
            done += got
            c = got * cps
            free -= c
            tot_sh += got
            tot_cost += c
            g_fair += got * sg * (y - r.fair)
            for h in flip:
                m = r["mid_" + h]
                flip[h] += got * sg * (y - m) if not pd.isna(m) else np.nan
        if tot_sh <= 0:
            continue
        exit_mid = r["mid_" + p.exit_h] if p.exit_h != "settle" else r.fair
        if pd.isna(exit_mid):
            exit_mid = r.mid_1h if not pd.isna(r.mid_1h) else r.mid
        # proceeds of selling back the side we bought at the exit mid
        proceeds = tot_sh * ((1 - exit_mid) if r.catch_side == "no" else exit_mid)
        hours = {"10m": 1 / 6, "1h": 1, "6h": 6, "24h": 24, "settle": 1e6}[p.exit_h]
        pending.append((r.start + hours * 3600, tot_cost, proceeds))
        resize_at = r.start + p.replace_s
        fills.append(dict(bid=i, t=r.t, ex=int(r.ex), title=r.title, side=r.catch_side,
                          shares=tot_sh, cost=tot_cost, gift_fair=g_fair,
                          **{"flip_" + h: v for h, v in flip.items()},
                          fair=r.fair, mid=r.mid, reach=r.reach_p))
    f = pd.DataFrame(fills)
    res = dict(label=p.label, fills=len(f))
    if len(f):
        res.update(shares=f.shares.sum(), cost=f.cost.sum(), gift_fair=f.gift_fair.sum(),
                   **{"flip_" + h: f["flip_" + h].sum() for h in ("10m", "1h", "6h", "24h")},
                   adverse_24h=float((f.flip_24h < 0).mean()),
                   top1_share=float(f.gift_fair.max() / max(f.gift_fair.sum(), 1)))
    return res, f


def load() -> tuple[pd.DataFrame, dict]:
    b = pd.read_pickle(D / "sweeps.pkl")
    curves = pd.read_pickle(D / "curves.pkl")
    return b, curves


GRID: list[P] = []


def grid() -> list[P]:
    base = P(label="live (top15, 6/4, 50k/100k/ext, 0.85)")
    g = [base,
         replace(base, top_n=100, label="top100 (as ran 10-06..10-11)"),
         replace(base, top_n=30, label="top30"),
         replace(base, top_n=50, label="top50"),
         replace(base, top_n=237, label="all sides"),
         replace(base, min_past_mid=0.0, label="past_mid 0"),
         replace(base, min_past_mid=0.02, label="past_mid 0.02"),
         replace(base, min_past_mid=0.03, label="past_mid 0.03"),
         replace(base, min_past_mid=0.06, label="past_mid 0.06"),
         replace(base, min_through=0.04, label="through 0.04"),
         replace(base, min_through=0.05, label="through 0.05"),
         replace(base, min_through=0.08, label="through 0.08"),
         replace(base, min_through=0.10, label="through 0.10"),
         replace(base, reach=("25k", "50k"), label="reach 25k/50k/ext"),
         replace(base, reach=("10k", "25k", "50k", "100k"), extend=True,
                 weights=(0.15, 0.2, 0.25, 0.2, 0.2), label="reach 10k/25k/50k/100k/ext"),
         replace(base, reach=("25k", "50k", "100k"), extend=True,
                 weights=(0.2, 0.3, 0.3, 0.2), label="reach 25k/50k/100k/ext"),
         replace(base, weights=(0.2, 0.3, 0.5), label="weights deep 0.2/0.3/0.5"),
         replace(base, weights=(0.5, 0.3, 0.2), label="weights shallow 0.5/0.3/0.2"),
         replace(base, cash_frac=0.5, label="cash_frac 0.5"),
         replace(base, cash_frac=1.0, label="cash_frac 1.0"),
         replace(base, cash_frac=1.5, label="cash_frac 1.5"),
         replace(base, min_conf=0.8, label="min_conf 0.8"),
         replace(base, min_conf=0.0, label="min_conf 0"),
         replace(base, skip963=False, label="no skip 963"),
         replace(base, replace_s=0, label="replace 0 s"),
         replace(base, replace_s=1200, label="replace 20 min"),
         replace(base, replace_s=3600, label="replace 60 min"),
         replace(base, exit_h="1h", label="exit 1h"),
         replace(base, exit_h="24h", label="exit 24h"),
         replace(base, inclusive=True, label="ties fill us (optimistic)"),
         replace(base, rank="flowgift", label="rank by last-24h sweep gift"),
         ]
    return g


def main() -> None:
    b, curves = load()
    planner = Planner()
    regimes = {"early 10-02..10-05": (None, LADDER_START),
               "recent 10-06..10-20": (LADDER_START, None)}
    rows = []
    which = sys.argv[1:] or None
    for p in grid():
        if which and p.label not in which:
            continue
        for rn, (t0, t1) in regimes.items():
            res, f = run(p, planner, b, curves, t0, t1)
            res["regime"] = rn
            rows.append(res)
            if p.label.startswith("live") or p.label.startswith("all sides"):
                f.to_csv(D / f"bt_fills_{p.label.split()[0]}_{rn.split()[0]}.csv", index=False)
        print(p.label, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(D / "backtest_grid.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for rn in regimes:
        print("\n==", rn)
        print(out[out.regime == rn].drop(columns="regime").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
