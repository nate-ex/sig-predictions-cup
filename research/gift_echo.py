"""Echo rungs with a cash lock: after a sweep, rest one rung in front of where it reached."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "research")
from gift_backtest import LADDER_START, load
from gift_backtest2 import SPLITS
from gift_capture import D, TICK
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 45)

def echo(b, curves, window_min=15, frac=0.85, cash0=170_000, hold_h=6, min_trigger_usd=10_000,
         min_move=0.03, min_through=0.06, min_past_mid=0.02, t0=None, t1=None, back_ticks=1):
    bb = b.sort_values("start")
    if t0 is not None: bb = bb[bb.start >= t0]
    if t1 is not None: bb = bb[bb.start < t1]
    free = cash0; pend = []; armed = {}; fills = []
    for i, r in bb.iterrows():
        keep = []
        for rel, proceeds in pend:
            if rel <= r.start: free += proceeds
            else: keep.append((rel, proceeds))
        pend = keep
        key = (int(r.ex), r.catch_side); sg = r.sgn
        a = armed.get(key)
        if a and r.start <= a[0]:
            y = a[1]
            if sg * (y - r.fair) >= min_through - 1e-9 and sg * (y - r.mid) >= min_past_mid - 1e-9:
                sp, q = curves[i]
                S = float(q[sp > sg * y + 1e-9].sum())
                cps = 1 - y if r.catch_side == "no" else y
                got = min(frac * free / cps, S)
                if got > 1:
                    c = got * cps; free -= c
                    ex_mid = r["mid_%dh" % hold_h] if not pd.isna(r["mid_%dh" % hold_h]) else r.mid_1h
                    if pd.isna(ex_mid): ex_mid = r.mid
                    pend.append((r.start + hold_h * 3600, got * ((1 - ex_mid) if r.catch_side == "no" else ex_mid)))
                    fills.append(dict(t=r.t, ex=key[0], title=r.title, side=key[1], y=y, shares=got, cost=c,
                                      gift_fair=got * sg * (y - r.fair), flip_1h=got * sg * (y - r.mid_1h),
                                      flip_6h=got * sg * (y - r.mid_6h), flip_24h=got * sg * (y - r.mid_24h)))
        usd = r.shares * (r.reach_p if r.catch_side == "no" else 1 - r.reach_p)
        if usd >= min_trigger_usd and r.past_mid >= min_move:
            y = round(r.reach_p - sg * back_ticks * TICK, 3)
            armed[key] = (r.end + window_min * 60, y)
    return pd.DataFrame(fills)

b, curves = load()
rows = []
for w in (5, 15, 60):
    for bt in (1, 2, 4):
        for sn, (t0, t1) in SPLITS.items():
            f = echo(b, curves, window_min=w, back_ticks=bt, t0=t0, t1=t1)
            rows.append(dict(window=w, back_ticks=bt, split=sn, fills=len(f),
                             **({k: f[k].sum() for k in ("shares", "gift_fair", "flip_1h", "flip_6h", "flip_24h")} if len(f) else {}),
                             adverse24=float((f.flip_24h < 0).mean()) if len(f) else np.nan,
                             markets=f.ex.nunique() if len(f) else 0))
print(pd.DataFrame(rows).round(2).to_string(index=False))
f = pd.concat([echo(b, curves, 15, t0=t0, t1=t1).assign(split=sn) for sn, (t0, t1) in SPLITS.items()])
f.to_csv(D / "echo_fills.csv", index=False)
print(f[f.split != "early 10-02..10-05"].groupby(["split", "ex", "title", "side"]).agg(n=("y", "size"), sh=("shares", "sum"), fair=("gift_fair", "sum"), f1=("flip_1h", "sum"), f24=("flip_24h", "sum")).round(0).to_string())
