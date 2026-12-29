import sys
import numpy as np, pandas as pd
sys.path.insert(0, "research")
from gift_capture import D, shares_beyond
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 40)
b = pd.read_pickle(D / "sweeps_attr.pkl")
curves = pd.read_pickle(D / "curves.pkl")
LADDER_START = pd.Timestamp("2026-10-06 03:33Z").timestamp()
b["period"] = np.where(b.start < LADDER_START, "A pre-ladder 10-01..10-05",
               np.where(b.ladder_on, "B ladder running", "C ladder down"))
# flip value of the ideal rung: sell back at the mid 1 h later (fallback 10 m)
ref = b.mid_1h.fillna(b.mid_10m)
fl = []
for i, r in b.iterrows():
    if not r.ideal_gift > 0 or pd.isna(ref[i]):
        fl.append(np.nan); continue
    sh = shares_beyond(curves[i], r.sgn, r.ideal_p)
    fl.append(sh * r.sgn * (r.ideal_p - ref[i]))
b["ideal_flip1h"] = fl
def reason(r):
    if r.got_shares > 0: return "0 caught"
    if r.period.startswith("A"): return "1 pre-ladder era (other bots)"
    if r.period.startswith("C"): return "2 no ladder running (outage)"
    w = r.plan_why
    if w == "planned":
        if r.plan_reached == 0: return "6 rung price not reached"
        if r.our_n == 0: return "7 planned+reached but nothing resting (cash/re-place)"
        return "8 resting+reached but no fill"
    return {"outside_topN": "5 outside top-N", "no_rung_qualifies": "4 no rung qualifies (reach<6pt or <4pt past mid)",
            "low_confidence": "3 confidence < 0.9", "not_verified": "3 not verified", "fair_stale": "3 fair stale",
            "skipped_963": "3 skipped 963", "no_snapshot": "9 no snapshot"}[w]
b["reason"] = b.apply(reason, axis=1)
b.to_pickle(D / "sweeps_reason.pkl")
v = b[b.ideal_gift > 0]
print("sweeps with catchable gift:", len(v))
print(v.groupby("period").agg(n=("ex","size"), ideal=("ideal_gift","sum"), flip=("ideal_flip1h","sum"), tape6=("tape_gift6","sum"), got=("got_gift","sum"), hours=("start", lambda s: 0)).round(0))
print(v.groupby(["period","reason"]).agg(n=("ex","size"), ideal=("ideal_gift","sum"), flip=("ideal_flip1h","sum"), got=("got_gift","sum")).round(0))
