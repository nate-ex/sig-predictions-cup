"""Attribution of each sweep: caught / why missed (uses gift_capture outputs)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "research")
from gift_capture import D, Params, load_thin, plan_snapshot, shares_beyond, ladder_periods

b = pd.read_pickle(D / "sweeps.pkl")
curves = pd.read_pickle(D / "curves.pkl")
th = load_thin()
snaps = {ts: g for ts, g in th.groupby("ts")}

def plan_info(r, P):
    s = snaps.get(r.snap_ts)
    if s is None:
        return "no_snapshot", None, None
    row = s[s.ex == r.ex]
    if row.empty:
        return "no_snapshot", None, None
    x = row.iloc[0]
    if r.ex in P.skip:
        return "skipped_963", None, None
    if not (x.verified == 1): return "not_verified", None, None
    if not (x.fresh == 1): return "fair_stale", None, None
    if x.conf < P.min_conf: return "low_confidence", None, None
    # rank among all on this side, unlimited top_n
    full = plan_snapshot(s, Params(**{**P.__dict__, "top_n": 10**6}))
    key = (int(r.ex), r.catch_side)
    if key not in full:
        return "no_rung_qualifies", None, None
    # rank
    side_keys = [k for k in full if k[1] == r.catch_side]
    # plan_snapshot ranked by score; recompute rank order via a top_n search
    top = plan_snapshot(s, P)
    if key not in top:
        return "outside_topN", full[key], None
    return "planned", top[key], None

rows = []
P15 = Params(top_n=15)
P100 = Params(top_n=100)
for i, r in b.iterrows():
    P = P100 if r.ladder_top == 100 else P15
    why, rungs, _ = plan_info(r, P)
    # what would the planned rungs have reached
    reached = np.nan; best_rung = np.nan
    if rungs:
        ps = [y for y, w in rungs]
        sg = r.sgn
        reached_ps = [y for y in ps if shares_beyond(curves[i], sg, y) > 0]
        reached = len(reached_ps)
        best_rung = min(ps, key=lambda y: sg * y)
    rows.append((i, why, reached, best_rung))
a = pd.DataFrame(rows, columns=["bid", "plan_why", "plan_reached", "plan_best"]).set_index("bid")
b = b.join(a)
b.to_pickle(D / "sweeps_attr.pkl")
print(b.plan_why.value_counts())
