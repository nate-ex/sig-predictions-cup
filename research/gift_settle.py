"""Flip (sell back at the mid 6 h later) vs hold to settlement, per split."""
import sys
from dataclasses import replace
import pandas as pd
sys.path.insert(0, "research")
from gift_backtest import P, Planner, load, run
from gift_backtest2 import SPLITS
pd.set_option("display.width", 250)
b, curves = load(); pl = Planner()
A = P(label="A live")
F = replace(A, top_n=100, min_past_mid=0.03, weights=(0.5, 0.3, 0.2), cash_frac=1.0, label="F")
D2 = replace(F, min_past_mid=0.02, label="F with past_mid .02")
rows = []
for p in (A, F, D2):
    for ex in ("6h", "settle"):
        for sn, (t0, t1) in SPLITS.items():
            res, f = run(replace(p, exit_h=ex), pl, b, curves, t0, t1)
            rows.append(dict(cfg=p.label, exit=ex, split=sn, fills=res["fills"], gift_fair=res.get("gift_fair", 0), flip_24h=res.get("flip_24h", 0), cost=res.get("cost", 0)))
print(pd.DataFrame(rows).round(0).to_string(index=False))
