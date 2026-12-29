"""Daily gift pool (what ALL catchers got) and structural miss reasons in $."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "research")
from gift_capture import D
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 50)
b = pd.read_pickle(D / "sweeps_reason.pkl")
curves = pd.read_pickle(D / "curves.pkl")
rows = []
for i, r in b.iterrows():
    sp, q = curves[i]
    x = sp  # signed prices
    sg = r.sgn
    m = (x > sg * r.fair + 0.06 + 1e-9) & (x > sg * r.mid + 0.02 + 1e-9)
    pf = float(((x[m] - sg * r.fair) * q[m]).sum())
    out = {"bid": i, "pool_fair": pf, "pool_sh": float(q[m].sum())}
    for h in ("1h", "24h"):
        mm = r["mid_" + h]
        out["pool_flip" + h] = float(((x[m] - sg * mm) * q[m]).sum()) if not pd.isna(mm) else np.nan
    rows.append(out)
p = pd.DataFrame(rows).set_index("bid")
b = b.join(p)
b["day"] = b.t.dt.strftime("%m-%d")
d = b.groupby("day").agg(sweeps=("pool_sh", lambda s: (s > 0).sum()), shares=("pool_sh", "sum"),
                         pool_fair=("pool_fair", "sum"), pool_flip1h=("pool_flip1h", "sum"),
                         pool_flip24h=("pool_flip24h", "sum"), we_got_fair=("got_gift", "sum"))
print(d.round(0).to_string())
# structural reasons (as if the ladder were running): plan_why, $ of pool
b["regime"] = np.where(b.start < pd.Timestamp("2026-10-06 03:33Z").timestamp(), "early", "recent")
v = b[b.pool_sh > 0]
print(v.groupby(["regime", "plan_why"]).agg(n=("ex", "size"), fair=("pool_fair", "sum"), flip1h=("pool_flip1h", "sum"), flip24h=("pool_flip24h", "sum")).round(0).to_string())
print(v.groupby(["regime", "catch_side"]).agg(n=("ex", "size"), fair=("pool_fair", "sum"), flip1h=("pool_flip1h", "sum"), flip24h=("pool_flip24h", "sum")).round(0).to_string())
# top markets recent
r = v[v.regime == "recent"].groupby(["ex", "title", "catch_side"]).agg(n=("ex", "size"), fair=("pool_fair", "sum"), flip1h=("pool_flip1h", "sum"), flip24h=("pool_flip24h", "sum"), conf=("conf", "median"), why=("plan_why", lambda s: s.value_counts().index[0])).sort_values("fair", ascending=False)
print(r.head(25).round(0).to_string())
# hour of day ET
v2 = v.assign(h=v.t.dt.tz_convert("America/New_York").dt.hour)
print(v2.groupby(["regime", "h"]).agg(n=("ex", "size"), fair=("pool_fair", "sum")).round(0).unstack(0).to_string())
b.to_pickle(D / "sweeps_pool.pkl")
