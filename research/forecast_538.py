"""Calibration, error structure and dynamics of FiveThirtyEight race forecasts (2016-2022).

Source: https://github.com/fivethirtyeight/checking-our-work-data
  (us_senate_elections.csv, us_house_elections.csv, governors_elections.csv)
Run:  uv run python research/forecast_538.py
Outputs go to data/research/derived/538/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/research/raw/538"
OUT = ROOT / "data/research/derived/538"
OUT.mkdir(parents=True, exist_ok=True)

BASE = "https://raw.githubusercontent.com/fivethirtyeight/checking-our-work-data/master/"
FILES = {
    "Senate": "us_senate_elections.csv",
    "House": "us_house_elections.csv",
    "Governor": "governors_elections.csv",
}
BUCKETS = [0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 0.75, 0.85, 0.90, 0.95, 0.98, 1.0001]
FAV_BUCKETS = [0.5, 0.60, 0.75, 0.85, 0.90, 0.95, 0.98, 0.995, 1.0001]
HORIZONS = {"T-35": 35, "T-14": 14, "T-7": 7, "T-1": 1, "T-0": 0}
MODEL_DEFAULT = {2016: "polls-plus", 2018: "deluxe", 2020: "deluxe", 2022: "deluxe"}


def load() -> pd.DataFrame:
    frames = []
    for office, fn in FILES.items():
        p = RAW / fn
        if not p.exists():
            df = pd.read_csv(BASE + fn, low_memory=False)
            df.to_csv(p, index=False)
        df = pd.read_csv(p, low_memory=False)
        df["office"] = office
        if "district" not in df.columns:
            df["district"] = np.nan
        if "special" not in df.columns:
            df["special"] = False
        frames.append(df)
    d = pd.concat(frames, ignore_index=True)
    d = fill_2018_actuals(d)
    d["forecast_date"] = pd.to_datetime(d["forecast_date"].astype(str).str[:10])
    d["election_date"] = pd.to_datetime(d["election_date"])
    d["days_out"] = (d["election_date"] - d["forecast_date"]).dt.days
    d["race"] = (
        d["year"].astype(str) + "|" + d["office"] + "|" + d["state"].astype(str).fillna("") + "|"
        + d["district"].astype(object).astype(str).fillna("") + "|"
        + d["special"].astype(object).astype(str).fillna("")
    )
    return d


def fill_2018_actuals(d: pd.DataFrame) -> pd.DataFrame:
    """538's archive lacks 2018 actual vote shares; fill D/R from MEDSL (research/medsl_2018.py)."""
    p = ROOT / "data/research/derived/results_2018_house_senate.csv"
    if not p.exists():
        return d
    res = pd.read_csv(p)
    res["district"] = pd.to_numeric(res["district"], errors="coerce").replace(0.0, 1.0)
    res.loc[res.office == "Senate", "district"] = np.nan
    res["special"] = res["special"].astype(str).str.lower()
    long = res.melt(id_vars=["office", "state_po", "district", "special"], value_vars=["D_pct", "R_pct"],
                    var_name="party", value_name="medsl_share")
    long["party"] = long["party"].str[0]
    long = long.rename(columns={"state_po": "state"})
    d = d.copy()
    d["_spec"] = d["special"].astype(object).astype(str).str.lower().replace("nan", "false")
    d["_dist"] = d["district"].astype(float)
    m = d.merge(long.rename(columns={"district": "_dist", "special": "_spec"}),
                on=["office", "state", "_dist", "_spec", "party"], how="left")
    fill = (m["year"] == 2018) & m["actual_voteshare"].isna() & m["medsl_share"].notna() \
        & (m["medsl_share"] > 0)
    m.loc[fill, "actual_voteshare"] = m.loc[fill, "medsl_share"]
    return m.drop(columns=["_spec", "_dist", "medsl_share"])


def race_level(d: pd.DataFrame) -> pd.DataFrame:
    """One row per race x forecast date: favorite prob, outcome, D/R projected & actual margins."""
    g = d.groupby(["race", "forecast_date"], sort=False)
    idx = g["probwin"].idxmax()
    fav = d.loc[idx, ["race", "year", "office", "state", "district", "forecast_date", "days_out",
                      "forecast_type", "party", "probwin", "probwin_outcome"]].copy()
    fav = fav.rename(columns={"party": "fav_party", "probwin": "p_fav", "probwin_outcome": "fav_won"})
    n_cand = g["probwin"].size().rename("n_cand").reset_index()
    fav = fav.merge(n_cand, on=["race", "forecast_date"])
    # D and R rows for margin analysis
    dr = d[d["party"].isin(["D", "R"])]
    piv = (dr.groupby(["race", "forecast_date", "party"])
           [["projected_voteshare", "actual_voteshare", "probwin", "probwin_outcome"]]
           .max().unstack("party"))
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    fav = fav.merge(piv, on=["race", "forecast_date"], how="left")
    fav["proj_margin"] = fav["projected_voteshare_D"] - fav["projected_voteshare_R"]
    fav["act_margin"] = fav["actual_voteshare_D"] - fav["actual_voteshare_R"]
    fav["err"] = fav["act_margin"] - fav["proj_margin"]  # + means D beat forecast
    return fav


def reliability(df: pd.DataFrame, pcol: str, ycol: str, bins: list[float]) -> pd.DataFrame:
    x = df[[pcol, ycol]].dropna()
    x = x.assign(bucket=pd.cut(x[pcol], bins, right=False))
    t = x.groupby("bucket", observed=True).agg(n=(ycol, "size"), mean_p=(pcol, "mean"),
                                               win_rate=(ycol, "mean"))
    t["diff_cents"] = 100 * (t["win_rate"] - t["mean_p"])
    t["se_cents"] = 100 * np.sqrt(t["mean_p"] * (1 - t["mean_p"]) / t["n"])
    return t.reset_index()


def main() -> None:
    d = load()
    d = d[(d["forecast_type"].astype(object) == d["year"].map(MODEL_DEFAULT).astype(object))
          | (d["forecast_type"].isna() & (d["year"] < 2016))]
    r = race_level(d)
    # drop uncontested (single candidate) and certain races for calibration
    r["contested"] = (r["n_cand"] >= 2) & (r["p_fav"] < 0.9999)
    r.to_csv(OUT / "race_daily_favorite.csv.gz", index=False, compression="gzip")

    lines: list[str] = []

    def emit(s: str) -> None:
        print(s)
        lines.append(s)

    # ---------- 1. Calibration by horizon (favorite side) ----------
    rows = []
    for hname, k in HORIZONS.items():
        sub = r[(r["days_out"] == k) & r["contested"]]
        if hname == "T-35":  # 2020 House starts T-27; use earliest available <= 35 days if missing
            pass
        for office in ["All", "Senate", "Governor", "House"]:
            s2 = sub if office == "All" else sub[sub["office"] == office]
            if s2.empty:
                continue
            t = reliability(s2, "p_fav", "fav_won", FAV_BUCKETS)
            t.insert(0, "office", office)
            t.insert(0, "horizon", hname)
            rows.append(t)
            brier = ((s2["p_fav"] - s2["fav_won"]) ** 2).mean()
            emit(f"{hname} {office:8s} n={len(s2):4d} brier={brier:.4f} "
                 f"exp_fav_wins={s2.p_fav.sum():.1f} actual={s2.fav_won.sum()}")
    rel = pd.concat(rows)
    rel.to_csv(OUT / "reliability_538_favorite.csv", index=False)
    emit("\nReliability (All offices, favorite side):")
    emit(rel[rel.office == "All"].round(3).to_string(index=False))

    # by year at T-1 and T-35 (to see cycle dependence)
    emit("\nFavorite win rate vs expected by year/horizon (contested races, p_fav in [0.6,0.99)):")
    for k in [35, 14, 1]:
        sub = r[(r.days_out == k) & r.contested & (r.p_fav >= 0.6) & (r.p_fav < 0.99)]
        gy = sub.groupby(["year", "office"]).agg(n=("fav_won", "size"), mean_p=("p_fav", "mean"),
                                                 win=("fav_won", "mean"))
        gy["diff_c"] = 100 * (gy.win - gy.mean_p)
        emit(f"-- T-{k}\n" + gy.round(3).to_string())

    # ---------- 2. Error structure in vote-share margin ----------
    emit("\nMargin error (actual - projected, D-R two-candidate pts), contested D-vs-R races:")
    e = r[r[["proj_margin", "act_margin"]].notna().all(axis=1) & (r.n_cand >= 2)].copy()
    e = e[e.proj_margin.abs() < 40]  # drop blowouts where error is noisy/uncontested-like
    err_rows = []
    for k in [35, 14, 1]:
        sub = e[e.days_out == k]
        for (yr, off), g in sub.groupby(["year", "office"]):
            comp = g[g.proj_margin.abs() < 15]
            cyc = g.err.mean()
            resid = g.err - cyc
            # state component for House: mean residual by state
            st_sd = np.nan
            dist_sd = np.nan
            if off == "House":
                stm = resid.groupby(g.state).transform("mean")
                cnt = resid.groupby(g.state).transform("size")
                st_sd = resid.groupby(g.state).mean()[resid.groupby(g.state).size() >= 4].std()
                dist_sd = (resid - stm)[cnt >= 4].std()
            same = (np.sign(comp.err) == np.sign(cyc)).mean() if len(comp) else np.nan
            err_rows.append(dict(horizon=f"T-{k}", year=yr, office=off, n=len(g), n_close=len(comp),
                                 cycle_mean_err=cyc, resid_sd=resid.std(), close_resid_sd=(comp.err - cyc).std(),
                                 house_state_sd=st_sd, house_within_state_sd=dist_sd,
                                 close_same_dir_share=same,
                                 rmse=np.sqrt((g.err ** 2).mean())))
    er = pd.DataFrame(err_rows)
    er.to_csv(OUT / "margin_error_structure_538.csv", index=False)
    emit(er.round(2).to_string(index=False))

    # cross-office correlation of state-level errors within a year (Senate vs Gov vs House state avg)
    emit("\nWithin-year correlation of state-level errors across offices (T-14):")
    sub = e[e.days_out == 14]
    for yr, g in sub.groupby("year"):
        st = g.groupby(["state", "office"]).err.mean().unstack()
        st = st.sub(st.mean())
        emit(f"{yr}: n_states={len(st)}\n{st.corr().round(2).to_string()}")

    # error correlation across years by state (persistent state bias?)
    sen = e[(e.days_out == 14) & (e.office.isin(["Senate", "Governor"]))]
    st_year = sen.groupby(["state", "year"]).err.mean().unstack()
    st_year = st_year.sub(st_year.mean())
    emit("\nState-level (Sen+Gov) demeaned error, correlation across years:\n"
         + st_year.corr().round(2).to_string())
    st_year.round(2).to_csv(OUT / "state_error_by_year_538.csv")

    # ---------- 3. Implied vs realized uncertainty ----------
    emit("\nModel-implied margin SD vs realized error SD (close races |proj|<10, T-14 and T-35):")
    for k in [35, 14, 1]:
        sub = e[(e.days_out == k) & (e.proj_margin.abs().between(1, 10))].copy()
        pD = sub["probwin_D"].clip(0.001, 0.999)
        sub["implied_sd"] = sub.proj_margin / norm.ppf(pD)
        sub = sub[sub.implied_sd.between(0, 40)]
        for off, g in sub.groupby("office"):
            emit(f"T-{k} {off:8s} n={len(g):4d} implied_sd_median={g.implied_sd.median():.1f} "
                 f"realized_err_sd={g.err.std():.1f} realized_rmse={np.sqrt((g.err**2).mean()):.1f}")

    # ---------- 4. Dynamics: Oct 1 -> T-1 ----------
    emit("\nForecast dynamics Oct 1 -> T-1 (contested races, favorite at Oct 1 defined on D side):")
    dd = r[r.contested & r.probwin_D.notna()].copy()
    dd = dd[(dd.forecast_date.dt.month * 100 + dd.forecast_date.dt.day >= 1001) & (dd.days_out >= 1)]
    dd = dd.sort_values(["race", "forecast_date"])
    dd["dp"] = dd.groupby("race").probwin_D.diff()
    lp = np.log(dd.probwin_D.clip(0.005, 0.995) / (1 - dd.probwin_D.clip(0.005, 0.995)))
    dd["dlogit"] = lp.groupby(dd.race).diff()
    dd["lvl"] = pd.cut(dd.groupby("race").probwin_D.shift(1), [0, .05, .15, .3, .5, .7, .85, .95, 1])
    vol = dd.groupby(["office", "lvl"], observed=True).agg(n=("dp", "count"), sd_dp=("dp", "std"),
                                                         sd_dlogit=("dlogit", "std"))
    vol["sd_dp_cents"] = vol.sd_dp * 100
    emit(vol.round(4).to_string())
    vol.to_csv(OUT / "daily_vol_538.csv")
    # total move Oct1 -> T-1
    first = dd.groupby("race").first()
    last = dd.groupby("race").last()
    mv = pd.DataFrame({"office": first.office, "year": first.year, "p0": first.probwin_D,
                       "p1": last.probwin_D, "y": last.probwin_outcome_D if "probwin_outcome_D" in last else np.nan})
    outc = d[(d.party == "D")].groupby("race").probwin_outcome.first()
    mv["y"] = outc.reindex(mv.index)
    mv["move"] = mv.p1 - mv.p0
    mv["toward_outcome"] = np.where(mv.y == 1, mv.move, -mv.move)
    mv["lvl0"] = pd.cut(mv.p0, [0, .05, .15, .3, .5, .7, .85, .95, 1])
    t = mv.groupby("lvl0", observed=True).agg(n=("move", "size"), mean_abs_move=("move", lambda x: x.abs().mean()),
                                              sd_move=("move", "std"), mean_toward=("toward_outcome", "mean"),
                                              win_rate=("y", "mean"), mean_p0=("p0", "mean"),
                                              mean_p1=("p1", "mean"))
    emit("\nOct1 -> T-1 move by Oct-1 D-probability level:\n" + t.round(3).to_string())
    t.to_csv(OUT / "oct1_to_eve_moves_538.csv")
    # direction of drift: toward president's out-party? D in 2018 (out), R in 2022 (out), D 2020 (out)
    out_party = {2016: "R", 2018: "D", 2020: "D", 2022: "R"}
    mv["out_party_move"] = np.where(mv.year.map(out_party) == "D", mv.move, -mv.move)
    emit("\nMean Oct1->T-1 move toward out-party (prob pts), races with p0 in [0.05,0.95]:\n"
         + mv[mv.p0.between(.05, .95)].groupby(["year", "office"]).out_party_move.agg(["mean", "count"])
         .round(3).to_string())

    (OUT / "summary_538.txt").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
