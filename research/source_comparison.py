"""Head-to-head: prediction markets vs the 538 model on the SAME races, plus blend weights.

Inputs (built by the other research scripts):
  data/research/predictit/{snapshots,markets}.csv   (research/predictit_history.py)
  data/research/kalshi/snapshots.csv                (research/kalshi_history.py)
  data/research/polymarket/snapshots.csv            (research/polymarket_history.py)
  data/research/derived/538/race_daily_favorite.csv.gz (research/forecast_538.py)
Output: data/research/derived/source_comparison.csv and printed summary.

Method: D-side probability per race (Senate/Governor/House where keys match), at each horizon.
Brier on matched races; then a logistic "stacking" regression of outcome on logit(p_market),
logit(p_538) gives relative weights (with few correlated cycles: treat as indicative only).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "data/research"
H_DAYS = {"Oct1": None, "T-35": 35, "T-14": 14, "T-7": 7, "T-1": 1}
ED = {2018: "2018-11-06", 2020: "2020-11-03", 2022: "2022-11-08", 2024: "2024-11-05"}


def logit(p: pd.Series) -> pd.Series:
    p = p.clip(0.01, 0.99)
    return np.log(p / (1 - p))


def fit_weights(x1: np.ndarray, x2: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """y ~ sigmoid(a*x1 + b*x2). Returns a, b, share a/(a+b)."""
    def nll(w: np.ndarray) -> float:
        z = w[0] * x1 + w[1] * x2
        p = 1 / (1 + np.exp(-z))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
    res = minimize(nll, np.array([0.5, 0.5]), method="Nelder-Mead")
    a, b = res.x
    return float(a), float(b), float(a / (a + b)) if (a + b) != 0 else np.nan


def f538() -> pd.DataFrame:
    r = pd.read_csv(R / "derived/538/race_daily_favorite.csv.gz")
    r = r[r.probwin_D.notna() & r.probwin_outcome_D.notna()]
    r["forecast_date"] = pd.to_datetime(r.forecast_date)
    rows = []
    for h, k in H_DAYS.items():
        if k is None:
            s = r[r.forecast_date.dt.strftime("%m-%d") == "10-01"]
        else:
            s = r[r.days_out == k]
        s = s.assign(horizon=h)
        rows.append(s)
    out = pd.concat(rows)
    out["district"] = pd.to_numeric(out["district"], errors="coerce").fillna(0).astype(int)
    out["office"] = out.office.str.capitalize()
    # drop special-election duplicates (ambiguous keys)
    out = out[~out.race.str.endswith("|true")]
    return out[["year", "office", "state", "district", "horizon", "probwin_D", "probwin_outcome_D"]]


def predictit() -> pd.DataFrame:
    s = pd.read_csv(R / "predictit/snapshots.csv")
    m = pd.read_csv(R / "predictit/markets.csv")[["ticker", "district", "candidate"]]
    s = s.merge(m, on="ticker", how="left")
    s = s[s.candidate.astype(str).str.startswith("Democ")]
    s["p"] = s["last"]
    s["district"] = pd.to_numeric(s["district"], errors="coerce").fillna(0).astype(int)
    return s[["year", "office", "state", "district", "horizon", "p", "result"]]


def main() -> None:
    a = f538()
    pi = predictit()
    lines = []
    m = pi.merge(a, on=["year", "office", "state", "district", "horizon"], how="inner")
    m = m[m.p.notna()]
    m = m[(m.result == m.probwin_outcome_D)]  # sanity: same race resolution
    comp = m[(m.p.between(0.03, 0.97)) | (m.probwin_D.between(0.03, 0.97))]
    rows = []
    for h, g in comp.groupby("horizon"):
        y = g.result.values
        b_pi = ((g.p - y) ** 2).mean()
        b_538 = ((g.probwin_D - y) ** 2).mean()
        avg = (g.p + g.probwin_D) / 2
        b_avg = ((avg - y) ** 2).mean()
        wa, wb, share = fit_weights(logit(g.p).values, logit(g.probwin_D).values, y)
        rows.append(dict(pair="PredictIt vs 538", horizon=h, n=len(g), years=sorted(g.year.unique()),
                         brier_market=round(b_pi, 4), brier_538=round(b_538, 4), brier_5050=round(b_avg, 4),
                         coef_market=round(wa, 2), coef_538=round(wb, 2), market_weight=round(share, 2),
                         mean_abs_gap_c=round(100 * (g.p - g.probwin_D).abs().mean(), 1)))
    # by year at T-14 to see stability
    for (h, yr), g in comp.groupby(["horizon", "year"]):
        if h not in ("T-14", "T-1"):
            continue
        y = g.result.values
        rows.append(dict(pair=f"PredictIt vs 538 [{yr}]", horizon=h, n=len(g), years=[yr],
                         brier_market=round(((g.p - y) ** 2).mean(), 4),
                         brier_538=round(((g.probwin_D - y) ** 2).mean(), 4),
                         brier_5050=round(((((g.p + g.probwin_D) / 2) - y) ** 2).mean(), 4),
                         mean_signed_gap_c=round(100 * (g.p - g.probwin_D).mean(), 1)))

    # Kalshi vs Polymarket 2024 matched
    k = pd.read_csv(R / "kalshi/snapshots.csv")
    k = k[k.ticker.str.endswith("-D") & k.office.isin(["Senate", "House", "Governor"])]
    k = k.drop_duplicates(["ticker", "horizon"])
    km = pd.read_csv(R / "kalshi/markets.csv")
    if "district" in km.columns:
        k = k.merge(km[["ticker", "district"]].drop_duplicates("ticker"), on="ticker", how="left")
    else:
        k["district"] = 0
    k["district"] = pd.to_numeric(k["district"], errors="coerce").fillna(0).astype(int)
    k["pk"] = k["mid"].fillna(k["last"])
    pm = pd.read_csv(R / "polymarket/snapshots.csv")
    pm = pm[pm.party == "D"]
    pm["office"] = pm.office.str.capitalize()
    pm["district"] = pd.to_numeric(pm["district"], errors="coerce").fillna(0).astype(int)
    pml = pm.melt(id_vars=["year", "office", "state", "district", "resolved_outcome"],
                  value_vars=["T-14", "T-7", "T-1"], var_name="horizon", value_name="pp")
    pml = pml.drop_duplicates(["year", "office", "state", "district", "horizon"])
    kp = k.merge(pml, on=["year", "office", "state", "district", "horizon"], how="inner")
    kp = kp[kp.pk.notna() & kp.pp.notna()]
    for h, g in kp.groupby("horizon"):
        y = g.result.values
        rows.append(dict(pair="Kalshi vs Polymarket (2024)", horizon=h, n=len(g), years=[2024],
                         brier_market=round(((g.pk - y) ** 2).mean(), 4),
                         brier_538=np.nan, brier_poly=round(((g.pp - y) ** 2).mean(), 4),
                         mean_abs_gap_c=round(100 * (g.pk - g.pp).abs().mean(), 1),
                         mean_signed_gap_c=round(100 * (g.pk - g.pp).mean(), 1)))
    t = pd.DataFrame(rows)
    t.to_csv(R / "derived/source_comparison.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(t.to_string(index=False))
    lines.append(t.to_string(index=False))


if __name__ == "__main__":
    main()
