import sys
from dataclasses import replace
import pandas as pd
sys.path.insert(0, "research")
from gift_backtest import P, Planner, load, run
from gift_backtest2 import SPLITS
pd.set_option("display.width", 250)
b, curves = load(); pl = Planner()
F = P(top_n=100, min_past_mid=0.03, weights=(0.5, 0.3, 0.2), cash_frac=1.0, label="F")
rows = []
for p in (F, replace(F, front_ticks=2, label="F front 2"), replace(F, front_ticks=3, label="F front 3"),
          replace(F, front_ticks=2, min_past_mid=0.025, label="F front 2 pm .025")):
    for sn, (t0, t1) in SPLITS.items():
        res, f = run(p, pl, b, curves, t0, t1)
        rows.append(dict(cfg=p.label, split=sn, **{k: res.get(k, 0) for k in ("fills", "gift_fair", "flip_1h", "flip_6h", "flip_24h", "adverse_24h")}))
print(pd.DataFrame(rows).round(2).to_string(index=False))
