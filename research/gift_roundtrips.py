"""Realized round trips: bucket buys (catches) matched FIFO to recycler sells."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "research")
from gift_capture import D, load_orders, load_fills
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
o, f = load_orders(), load_fills()
m = f.merge(o[["order_id", "bot", "strategy", "action", "reason"]], on="order_id", how="left")
m["cost_ps"] = np.where(m.side == "no", 1 - m.price, m.price)  # price of the side
m = m.sort_values("ts")
lots = {}
trips = []
for r in m.itertuples():
    k = (r.ex, r.side)
    if r.action == "buy":
        lots.setdefault(k, []).append([r.ts, r.qty, r.cost_ps, r.strategy])
    elif r.action == "sell":
        q = r.qty
        L = lots.get(k, [])
        while q > 1e-9 and L:
            lot = L[0]
            take = min(q, lot[1])
            trips.append((k[0], k[1], lot[3], lot[0], r.ts, take, lot[2], r.cost_ps))
            lot[1] -= take; q -= take
            if lot[1] <= 1e-9: L.pop(0)
t = pd.DataFrame(trips, columns=["ex", "side", "strategy", "t_buy", "t_sell", "qty", "buy", "sell"])
t["hold_h"] = (t.t_sell - t.t_buy) / 3600
t["pnl"] = t.qty * (t.sell - t.buy)
t["day"] = pd.to_datetime(t.t_buy, unit="s").dt.strftime("%m-%d")
bk = t[t.strategy == "bucket"]
print(bk.groupby("day").agg(qty=("qty", "sum"), pnl=("pnl", "sum"), med_hold_h=("hold_h", "median"), p90_hold=("hold_h", lambda s: s.quantile(.9))).round(1))
print("bucket trips pnl", bk.pnl.sum().round(0), "qty", bk.qty.sum(), "wtd hold h", (bk.hold_h * bk.qty).sum() / bk.qty.sum())
open_ = [(k, sum(l[1] for l in L)) for k, L in lots.items() if sum(l[1] for l in L) > 1]
print("still open lots:", open_)
t.to_csv(D / "roundtrips.csv", index=False)
