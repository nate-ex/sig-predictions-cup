"""Election-night dynamics analysis of 538 live forecast data (public).

Data: fivethirtyeight/checking-our-work-data us_house_election_night.csv (2018 only)
and us_senate_election_night.csv (2014, 2016, 2018). Downloaded into
data/research/election_night/.

Outputs (in data/research/election_night/):
  live_race_summary.csv     one row per race: winner, loser max prob after T0,
                            time winner first reached and *stayed* >= 0.95/0.99
  live_calibration.csv      calibration of live probabilities by time bucket
  live_summary.json         headline numbers

Part 2 (vote-count shifts): NYT public results JSON (static01.nyt.com elections-assets)
for 2020 (state-page JSON, all races with timeseries) and 2024 (per-race JSON).
Computes two-party D margin at 06:00 ET the morning after, at 06:00 ET +1 day, and
final, for President / Senate / Governor / House.
  nyt_timeseries.csv        compact vote-count timeseries (D/R votes, total)
  nyt_shift_by_race.csv     margin at checkpoints, shift = final - 06ET
  nyt_shift_by_state.csv    state x year x office summary

Run:  .venv/bin/python research/election_night.py          (538 part)
      .venv/bin/python research/election_night.py nyt      (fetch + NYT part)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "research" / "election_night"

# Poll-close reference: first major poll closings are 19:00 ET; most at 20:00 ET.
T0_HOURS = {"19:00": 19, "20:00": 20, "21:00": 21}
THRESH = [0.80, 0.90, 0.95, 0.99]


def load(fname: str) -> pd.DataFrame:
    d = pd.read_csv(DATA / fname, low_memory=False)
    d["ts"] = pd.to_datetime(d["forecast_date"], utc=True).dt.tz_convert("America/New_York")
    d["district"] = d["district"].fillna(0).astype(int)
    d["special"] = d["special"].astype(str).str.lower().eq("true")
    d["race"] = (
        d["year"].astype(str) + "-" + d["office"] + "-" + d["state"] + "-"
        + d["district"].astype(str) + np.where(d["special"], "-S", "")
    )
    d = d[d["party"].isin(["D", "R"])]  # D2/L negligible; keep the two majors
    return d


def race_rows(d: pd.DataFrame) -> pd.DataFrame:
    out = []
    for race, g in d.groupby("race"):
        piv = g.pivot_table(index="ts", columns="party", values="probwin", aggfunc="last").sort_index()
        outc = g.groupby("party")["probwin_outcome"].max()
        winners = outc[outc == 1].index.tolist()
        if len(winners) != 1 or len(piv.columns) < 2:
            continue
        w = winners[0]
        l = "R" if w == "D" else "D"
        ed = pd.Timestamp(g["election_date"].iloc[0]).tz_localize("America/New_York")
        row = {"race": race, "year": int(g["year"].iloc[0]), "office": g["office"].iloc[0],
               "state": g["state"].iloc[0], "district": int(g["district"].iloc[0]),
               "winner": w, "n_obs": len(piv)}
        pw = piv[w].ffill()
        pl = piv[l].ffill()
        row["winner_p_first"] = float(pw.iloc[0])
        for lab, h in T0_HOURS.items():
            t0 = ed + pd.Timedelta(hours=h)
            sub = pl[pl.index >= t0]
            row[f"loser_max_after_{lab}"] = float(sub.max()) if len(sub) else np.nan
        # time to "settled": first time after which winner stays >= thr for rest of series
        for thr in (0.95, 0.99):
            below = pw < thr
            if below.iloc[-1]:
                row[f"settle_{thr}_hrs"] = np.nan  # never settled in-sample
            else:
                last_below = below[below].index.max() if below.any() else None
                if last_below is None:
                    t_settle = pw.index[0]
                else:
                    t_settle = pw.index[pw.index > last_below][0]
                row[f"settle_{thr}_hrs"] = (t_settle - (ed + pd.Timedelta(hours=19))).total_seconds() / 3600
        row["winner_p_final"] = float(pw.iloc[-1])
        row["last_update"] = str(pw.index[-1])
        # value at 06:00 ET next morning (last observation at or before)
        t6 = ed + pd.Timedelta(hours=30)
        pre6 = pw[pw.index <= t6]
        row["winner_p_0600"] = float(pre6.iloc[-1]) if len(pre6) else np.nan
        t20 = ed + pd.Timedelta(hours=20)
        pre20 = pw[pw.index <= t20]
        row["winner_p_2000"] = float(pre20.iloc[-1]) if len(pre20) else float(pw.iloc[0])
        out.append(row)
    return pd.DataFrame(out)


def calibration(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    ed = pd.to_datetime(d["election_date"]).dt.tz_localize("America/New_York")
    d["hrs"] = (d["ts"] - ed).dt.total_seconds() / 3600
    buckets = [(19, 21, "19-21 ET"), (21, 24, "21-24 ET"), (24, 30, "00-06 ET"), (30, 24 * 40, ">=06 ET next day")]
    bins = [0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0001]
    rows = []
    for lo, hi, lab in buckets:
        s = d[(d["hrs"] >= lo) & (d["hrs"] < hi)]
        # one observation per race-party per bucket: take the last
        s = s.sort_values("ts").groupby(["race", "party"]).tail(1)
        s = s.assign(bin=pd.cut(s["probwin"], bins, right=False))
        for b, g in s.groupby("bin", observed=True):
            rows.append({"bucket": lab, "prob_bin": str(b), "n": len(g),
                         "mean_p": round(g["probwin"].mean(), 4),
                         "win_rate": round(g["probwin_outcome"].mean(), 4)})
    return pd.DataFrame(rows)


def main() -> None:
    house = load("us_house_election_night.csv")
    senate = load("us_senate_election_night.csv")
    allv = pd.concat([house, senate])
    summ: dict[str, object] = {}
    races = race_rows(allv)
    races.to_csv(DATA / "live_race_summary.csv", index=False)
    cal = calibration(allv)
    cal.to_csv(DATA / "live_calibration.csv", index=False)

        # chamber-control series (state == "US") reported separately
    for off in ("House", "Senate"):
        u = allv[(allv["state"] == "US") & (allv["office"] == off) & (allv["party"] == "D") & (allv["year"] == 2018)]
        u = u[u["ts"] < pd.Timestamp("2018-11-07 06:00", tz="America/New_York")].sort_values("ts")
        night = u[u["ts"] >= pd.Timestamp("2018-11-06 19:00", tz="America/New_York")]
        summ[f"2018-{off}-control-D-live"] = {
            "p_open": float(u["probwin"].iloc[0]), "min_after_19": float(night["probwin"].min()),
            "t_min": str(night.loc[night["probwin"].idxmin(), "ts"]),
            "max_after_19": float(night["probwin"].max()), "p_0600": float(u["probwin"].iloc[-1]),
        }
    races = races[races["state"] != "US"]
    for (yr, off), g in races.groupby(["year", "office"]):
        key = f"{yr}-{off}"
        competitive = g[g["winner_p_first"].between(0.05, 0.95)]
        s: dict[str, object] = {"n_races": len(g), "n_competitive_at_open(5-95%)": len(competitive)}
        for lab in T0_HOURS:
            col = f"loser_max_after_{lab}"
            for thr in THRESH:
                hit = g[g[col] > thr]
                s[f"loser_exceeded_{int(thr*100)}pct_after_{lab}"] = len(hit)
                if thr >= 0.8 and lab == "20:00":
                    s[f"races_loser_gt{int(thr*100)}_after_20"] = hit[["race", col]].round(3).values.tolist()
        s["final_overnight_live_wrong(winner_p_final<0.5)"] = g.loc[g["winner_p_final"] < 0.5, "race"].tolist()
        c6 = competitive["winner_p_0600"]
        s["competitive_winner_p_at_0600"] = {
            ">=0.95": int((c6 >= 0.95).sum()), "0.8-0.95": int(c6.between(0.8, 0.95, inclusive="left").sum()),
            "0.5-0.8": int(c6.between(0.5, 0.8, inclusive="left").sum()), "<0.5 (wrong side)": int((c6 < 0.5).sum())}
        brier = lambda col: round(float(((1 - competitive[col]) ** 2).mean()), 4)
        s["brier_competitive"] = {"pre(open)": brier("winner_p_first"), "20ET": brier("winner_p_2000"), "06ET": brier("winner_p_0600")}
        for thr in (0.95, 0.99):
            col = f"settle_{thr}_hrs"
            c = competitive[col].dropna()
            s[f"settle_{thr}_hrs_after_19ET_competitive"] = {
                "n": int(len(c)), "never_in_sample": int(competitive[col].isna().sum()),
                "p25": round(float(c.quantile(.25)), 2) if len(c) else None,
                "median": round(float(c.median()), 2) if len(c) else None,
                "p75": round(float(c.quantile(.75)), 2) if len(c) else None,
                "p90": round(float(c.quantile(.90)), 2) if len(c) else None,
                "share_by_6amET(<=11h)": round(float((c <= 11).mean()), 3) if len(c) else None,
                "share_by_1week(<=163h)": round(float((c <= 163).mean()), 3) if len(c) else None,
            }
        summ[key] = s
    (DATA / "live_summary.json").write_text(json.dumps(summ, indent=2, default=str))
    print(json.dumps(summ, indent=1, default=str))
    print(cal.to_string())


# ---------------------------------------------------------------- NYT part
STATES = {
    "AL": "alabama", "AK": "alaska", "AZ": "arizona", "AR": "arkansas", "CA": "california",
    "CO": "colorado", "CT": "connecticut", "DE": "delaware", "FL": "florida", "GA": "georgia",
    "HI": "hawaii", "ID": "idaho", "IL": "illinois", "IN": "indiana", "IA": "iowa", "KS": "kansas",
    "KY": "kentucky", "LA": "louisiana", "ME": "maine", "MD": "maryland", "MA": "massachusetts",
    "MI": "michigan", "MN": "minnesota", "MS": "mississippi", "MO": "missouri", "MT": "montana",
    "NE": "nebraska", "NV": "nevada", "NH": "new-hampshire", "NJ": "new-jersey", "NM": "new-mexico",
    "NY": "new-york", "NC": "north-carolina", "ND": "north-dakota", "OH": "ohio", "OK": "oklahoma",
    "OR": "oregon", "PA": "pennsylvania", "RI": "rhode-island", "SC": "south-carolina",
    "SD": "south-dakota", "TN": "tennessee", "TX": "texas", "UT": "utah", "VT": "vermont",
    "VA": "virginia", "WA": "washington", "WV": "west-virginia", "WI": "wisconsin", "WY": "wyoming",
}
CACHE = Path("/tmp/nyt_cache")
NYT20 = "https://static01.nyt.com/elections-assets/2020/data/api/2020-11-03/state-page/{slug}.json"
NYT24_STATE = "https://static01.nyt.com/elections-assets/pages/data/2024-11-05/results-{slug}.json"
NYT24_RACE = "https://static01.nyt.com/elections-assets/pages/data/2024-11-05/{page}.json"
OFFICE_MAP20 = {"president": "President", "senate": "Senate", "house": "House", "governor": "Governor"}


def _get(url: str) -> dict | None:
    import hashlib
    import time

    import httpx

    CACHE.mkdir(exist_ok=True)
    fp = CACHE / (hashlib.md5(url.encode()).hexdigest() + ".json")
    if fp.exists():
        return json.loads(fp.read_text()) if fp.stat().st_size > 2 else None
    for attempt in range(3):
        try:
            r = httpx.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
            if r.status_code == 404:
                fp.write_text("{}")
                return None
            r.raise_for_status()
            fp.write_text(r.text)
            time.sleep(0.2)
            return r.json()
        except Exception:  # noqa: BLE001
            time.sleep(2 * (attempt + 1))
    return None


def fetch_2020() -> list[dict]:
    rows: list[dict] = []
    for st, slug in STATES.items():
        d = _get(NYT20.format(slug=slug))
        if not d:
            continue
        for r in d["data"]["races"]:
            off = OFFICE_MAP20.get(r["race_type"])
            if not off or not r.get("timeseries"):
                continue
            party = {c["candidate_key"]: c["party_id"] for c in r["candidates"]}
            dk = [k for k, v in party.items() if v == "democrat"]
            rk = [k for k, v in party.items() if v == "republican"]
            dist = r.get("seat_name") or ""
            dist = int(dist.split()[-1]) if dist.startswith("District") else 0
            special = "special" in (r.get("race_slug") or "")
            for t in r["timeseries"]:
                vs = t["vote_shares"]
                rows.append({"year": 2020, "state": st, "office": off, "district": dist,
                             "special": special, "ts": t["timestamp"], "votes": t["votes"],
                             "d": sum(vs.get(k, 0) or 0 for k in dk) * t["votes"],
                             "r": sum(vs.get(k, 0) or 0 for k in rk) * t["votes"]})
    return rows


def fetch_2024() -> list[dict]:
    rows: list[dict] = []
    for st, slug in STATES.items():
        d = _get(NYT24_STATE.format(slug=slug))
        if not d:
            continue
        for race in d["races"]:
            url = race.get("url") or ""
            page = url.rsplit("/", 1)[-1].replace(".html", "")
            if not any(x in page for x in ("-president", "-us-senate", "-governor", "-us-house-")):
                continue
            if "primary" in page or "runoff" in page:
                continue
            rd = _get(NYT24_RACE.format(page=page))
            if not rd or not rd.get("timeseries"):
                continue
            for rid, ts in rd["timeseries"].items():
                meta = next((x for x in rd["races"] if x["nyt_id"] == rid), None)
                if meta is None:
                    continue
                cm = meta.get("candidate_metadata") or {}
                party = {k: (v.get("party") or {}).get("nyt_id") for k, v in cm.items()}
                off = ("President" if "-G-P-" in rid else "Senate" if "-G-S-" in rid
                       else "Governor" if "-G-G-" in rid else "House" if "-G-H-" in rid else None)
                if off is None:
                    continue
                dist = 0
                if off == "House":
                    try:
                        dist = int(rid.split("-")[3])
                    except ValueError:
                        dist = 1
                for t in ts:
                    dv = sum(c["votes"]["total"] for c in t["candidates"] if party.get(c["nyt_id"]) == "DEM")
                    rv = sum(c["votes"]["total"] for c in t["candidates"] if party.get(c["nyt_id"]) == "GOP")
                    rows.append({"year": 2024, "state": st, "office": off, "district": dist,
                                 "special": "special" in page, "ts": t["greatest_updated_at"],
                                 "votes": t["total_votes"], "d": dv, "r": rv})
    return rows


def nyt_analysis(refetch: bool = True) -> None:
    out = DATA / "nyt_timeseries.csv"
    if refetch or not out.exists():
        ts = pd.DataFrame(fetch_2020() + fetch_2024())
        ts.to_csv(out, index=False)
    ts = pd.read_csv(out)
    ts["ts"] = pd.to_datetime(ts["ts"], utc=True, format="ISO8601")
    ts = ts[(ts["votes"] > 0)]
    # NYT's 2024 presidential timeseries stops at ~10:38 UTC Nov 6 (no post-night data): unusable.
    ts = ts[~((ts["year"] == 2024) & (ts["office"] == "President"))]
    checkpoints = {2020: pd.Timestamp("2020-11-04 11:00", tz="UTC"),
                   2024: pd.Timestamp("2024-11-06 11:00", tz="UTC")}  # 06:00 ET
    res = []
    for key, g in ts.groupby(["year", "state", "office", "district", "special"]):
        g = g.sort_values("ts")
        fin = g.iloc[-1]
        if fin["d"] <= 0 or fin["r"] <= 0:
            continue  # uncontested by a major party
        c6 = checkpoints[key[0]]

        def marg(row: pd.Series) -> float:
            return 100 * (row["d"] - row["r"]) / (row["d"] + row["r"])

        row = dict(zip(["year", "state", "office", "district", "special"], key))
        row["final_votes"] = int(fin["votes"])
        row["final_margin_D"] = round(marg(fin), 2)
        for lab, t in (("0000", c6 - pd.Timedelta(hours=6)), ("0600", c6), ("0600_plus1d", c6 + pd.Timedelta(days=1)),
                       ("0600_plus3d", c6 + pd.Timedelta(days=3)), ("0600_plus7d", c6 + pd.Timedelta(days=7))):
            pre = g[g["ts"] <= t]
            if len(pre) == 0:
                row[f"margin_{lab}"] = np.nan
                row[f"pct_counted_{lab}"] = 0.0
                continue
            p = pre.iloc[-1]
            row[f"margin_{lab}"] = round(marg(p), 2) if p["d"] + p["r"] > 0 else np.nan
            row[f"pct_counted_{lab}"] = round(100 * p["votes"] / fin["votes"], 1)
        row["shift_D_after_0600"] = round(row["final_margin_D"] - row["margin_0600"], 2) if pd.notna(row["margin_0600"]) else np.nan
        row["shift_D_after_0000"] = round(row["final_margin_D"] - row["margin_0000"], 2) if pd.notna(row["margin_0000"]) else np.nan
        row["leader_flipped_after_0600"] = bool(pd.notna(row["margin_0600"]) and np.sign(row["margin_0600"]) != np.sign(row["final_margin_D"]))
        res.append(row)
    r = pd.DataFrame(res)
    r.to_csv(DATA / "nyt_shift_by_race.csv", index=False)
    ok = r.dropna(subset=["shift_D_after_0600"])
    st = (ok.groupby(["state", "year", "office"])
          .agg(n=("shift_D_after_0600", "size"),
               median_shift_D=("shift_D_after_0600", "median"),
               mean_shift_D=("shift_D_after_0600", "mean"),
               median_shift_D_after_midnight=("shift_D_after_0000", "median"),
               vote_wtd_shift_D=("shift_D_after_0600", lambda s: np.average(s, weights=ok.loc[s.index, "final_votes"])),
               pct_counted_0600=("pct_counted_0600", "median"),
               pct_counted_plus1d=("pct_counted_0600_plus1d", "median"),
               pct_counted_plus7d=("pct_counted_0600_plus7d", "median"))
          .round(2).reset_index())
    st.to_csv(DATA / "nyt_shift_by_state.csv", index=False)
    # base rate: P(leader at 06:00 ET loses) by |margin| at 06:00 and share counted (non-presidential)
    r2 = r[r["office"] != "President"].dropna(subset=["margin_0600"]).copy()
    r2["abs_margin_0600_bin"] = pd.cut(r2["margin_0600"].abs(), [0, 1, 2, 3, 5, 8, 12, 100])
    r2["counted_0600_lt80pct"] = r2["pct_counted_0600"] < 80
    fl = (r2.groupby(["counted_0600_lt80pct", "abs_margin_0600_bin"], observed=True)["leader_flipped_after_0600"]
          .agg(flips="sum", n="size", rate="mean").round(3).reset_index())
    fl.to_csv(DATA / "nyt_flip_base_rates.csv", index=False)
    print(fl.to_string())
    print(ok[ok["leader_flipped_after_0600"]].to_string())


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "nyt":
        nyt_analysis(refetch=not (len(sys.argv) > 2 and sys.argv[2] == "cached"))
    else:
        main()
