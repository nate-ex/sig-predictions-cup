"""Edge (cents/contract) of taking SIG's market maker (Kalshi mid +/- 4c) or quoting inside it,
if true probability = logit-extremized Kalshi mid with slope b (b>1 corrects under-confidence).
Slopes from data/research/derived/calibration_slopes.csv: 538 ~1.3-1.6, markets ~1.7-2+ (noisy).
"""
import numpy as np
import pandas as pd


def ext(p, b):
    lp = np.log(p / (1 - p))
    return 1 / (1 + np.exp(-b * lp))


rows = []
for mid in [0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.70, 0.80, 0.85, 0.90, 0.92, 0.95, 0.97]:
    for b in [1.0, 1.15, 1.3, 1.5]:
        fv = ext(mid, b)
        if mid > 0.5:
            take = 100 * (fv - min(mid + 0.04, 0.995))      # buy favorite YES at MM ask
            maker = 100 * (fv - (mid + 0.01))                # our resting bid 1c above mid gets hit
        else:
            take = 100 * (max(mid - 0.04, 0.005) - fv)      # sell longshot YES at MM bid (= buy NO at ask)
            maker = 100 * ((mid + 0.01) - fv)                # our resting ask 1c above mid gets lifted
        rows.append(dict(kalshi_mid=mid, slope=b, fair=round(fv, 4), take_MM_edge_c=round(take, 2),
                         rest_at_mid_plus_1c_edge_c=round(maker, 2)))
t = pd.DataFrame(rows)
print(t.pivot(index="kalshi_mid", columns="slope", values=["take_MM_edge_c", "rest_at_mid_plus_1c_edge_c"]).to_string())
t.to_csv("data/research/derived/edge_vs_sig_spread.csv", index=False)
