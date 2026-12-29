"""Final tables for the report."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "research")
from gift_capture import D
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 45)
b = pd.read_pickle(D / "sweeps_pool.pkl")
LS = pd.Timestamp("2026-10-06 03:33Z").timestamp()
def per(r):
    if r.start < LS: return "1 10-02..10-05 pre-ladder"
    return "2 ladder running" if r.ladder_on else "3 ladder down"
b["per"] = b.apply(per, axis=1)
v = b[b.pool_sh > 0]
def reason(r):
    if r.got_shares > 0: return "caught (at least partly)"
    if r.per.startswith("1"): return "pre-ladder era: no rung there"
    if r.per.startswith("3"): return "ladder not running (outage)"
    return {"outside_topN": "outside top-N", "no_rung_qualifies": "no rung qualifies (reach / past-mid rule)",
            "low_confidence": "confidence < 0.9", "not_verified": "not verified", "fair_stale": "fair stale",
            "skipped_963": "skipped 963", "planned": "planned rung: price not reached / not resting"}.get(r.plan_why, r.plan_why)
v = v.assign(reason=v.apply(reason, axis=1))
print(v.groupby("per").agg(sweeps=("ex","size"), pool_fair=("pool_fair","sum"), pool_flip1h=("pool_flip1h","sum"), pool_flip24h=("pool_flip24h","sum"), caught_fair=("got_gift","sum")).round(0).to_string())
print(v.groupby(["per","reason"]).agg(sweeps=("ex","size"), pool_fair=("pool_fair","sum"), pool_flip24h=("pool_flip24h","sum")).round(0).sort_values(["per","pool_fair"], ascending=[True, False]).to_string())
# Achievable yardstick: sim A (live) and F (recommended), tagged by period and whether we actually caught it
for lab in ("A", "F"):
    fs = pd.concat([pd.read_csv(D / f"bt2_fills_{lab}_{s}.csv") for s in ("early", "recent-a", "recent-b")])
    fs = fs.merge(b[["per", "got_shares"]], left_on="bid", right_index=True)
    fs["we"] = np.where(fs.got_shares > 0, "we caught", "we missed")
    print(f"\n-- sim {lab} fills by period")
    print(fs.groupby(["per", "we"]).agg(n=("ex","size"), gift_fair=("gift_fair","sum"), flip_1h=("flip_1h","sum"), flip_24h=("flip_24h","sum")).round(0).to_string())
    print(fs[fs.per != "1 10-02..10-05 pre-ladder"].groupby("side").agg(n=("ex","size"), gift_fair=("gift_fair","sum"), flip_1h=("flip_1h","sum"), flip_24h=("flip_24h","sum")).round(0).to_string())
# hours of tape per period
tr = pd.read_csv(D / "trades.csv.gz", header=None, usecols=[0])
hrs = pd.to_datetime(tr[0], unit="s").dt.floor("h").drop_duplicates()
print("tape hours", len(hrs), "first", hrs.min(), "last", hrs.max())
