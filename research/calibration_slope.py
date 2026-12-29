"""Logit calibration slope per source: fit P(win) = sigmoid(a + b*logit(p)).
b > 1 => source is UNDER-confident (favorites underpriced / longshots overpriced); b < 1 => over-confident.
Uses D-side (or R-side for Polymarket primary sample) one row per race x horizon. Bootstrap by cycle-race.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "data/research"
rng = np.random.default_rng(0)


def fit(p, y):
    x = np.log(np.clip(p, .01, .99) / (1 - np.clip(p, .01, .99)))
    def nll(w):
        q = np.clip(1 / (1 + np.exp(-(w[0] + w[1] * x))), 1e-9, 1 - 1e-9)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q)).sum()
    return minimize(nll, [0, 1], method="Nelder-Mead").x


def boot(p, y, n=300):
    idx = np.arange(len(p))
    bs = [fit(p[i], y[i])[1] for i in (rng.choice(idx, len(idx)) for _ in range(n))]
    return np.percentile(bs, [5, 95])


rows = []
f = pd.read_csv(R / "derived/538/race_daily_favorite.csv.gz")
f = f[f.probwin_D.notna() & f.probwin_outcome_D.notna() & (f.n_cand >= 2)]
for k in [35, 14, 7, 1]:
    for off in ["All", "House", "Senate", "Governor"]:
        g = f[(f.days_out == k) & ((f.office == off) | (off == "All"))]
        g = g[g.probwin_D.between(0.01, 0.99)]
        a, b = fit(g.probwin_D.values, g.probwin_outcome_D.values)
        lo, hi = boot(g.probwin_D.values, g.probwin_outcome_D.values)
        rows.append(dict(source="538 model 2016-22", office=off, horizon=f"T-{k}", n=len(g), intercept=a, slope=b, slope_p5=lo, slope_p95=hi))
pi = pd.read_csv(R / "predictit/snapshots.csv")
pi = pi[pi.ticker.str.contains("Democ") & pi.office.isin(["Senate", "House", "Governor"])]
for h in ["T-35", "T-14", "T-7", "T-1"]:
    g = pi[(pi.horizon == h) & pi["last"].between(0.01, 0.99)]
    a, b = fit(g["last"].values, g.result.values)
    lo, hi = boot(g["last"].values, g.result.values)
    rows.append(dict(source="PredictIt 2018-24", office="All", horizon=h, n=len(g), intercept=a, slope=b, slope_p5=lo, slope_p95=hi))
k = pd.read_csv(R / "kalshi/snapshots.csv")
k = k[k.ticker.str.endswith("-D") & k.office.isin(["Senate", "House", "Governor", "President"])].drop_duplicates(["ticker", "horizon"])
k["p"] = k["mid"].fillna(k["last"])
for h in ["T-14", "T-7", "T-1"]:
    g = k[(k.horizon == h) & k.p.between(0.01, 0.99)]
    a, b = fit(g.p.values, g.result.values)
    lo, hi = boot(g.p.values, g.result.values)
    rows.append(dict(source="Kalshi 2024 (incl. Pres states)", office="All", horizon=h, n=len(g), intercept=a, slope=b, slope_p5=lo, slope_p95=hi))
pm = pd.read_csv(R / "polymarket/snapshots.csv")
pm = pm[pm.party == "R"].drop_duplicates("race_id")
for h in ["T-35", "T-14", "T-7", "T-1"]:
    g = pm[pm[h].between(0.01, 0.99)]
    a, b = fit(g[h].values, g.resolved_outcome.values)
    lo, hi = boot(g[h].values, g.resolved_outcome.values)
    rows.append(dict(source="Polymarket 2024 (R side)", office="All", horizon=h, n=len(g), intercept=a, slope=b, slope_p5=lo, slope_p95=hi))
t = pd.DataFrame(rows).round(2)
print(t.to_string(index=False))
t.to_csv(R / "derived/calibration_slopes.csv", index=False)
