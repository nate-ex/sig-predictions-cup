"""Empirical polling-error analysis for a correlated election Monte Carlo.

Reproducible: run with the project venv python. Downloads (if missing) public data:
  * 538 pollster-ratings raw polls (1998-2022 general-election polls vs. results)
    https://raw.githubusercontent.com/fivethirtyeight/data/master/pollster-ratings/raw_polls.csv
  * 538 2024-cycle poll files (site shut down March 2025; retrieved from the Internet Archive)
    https://web.archive.org/web/20241115000000id_/https://projects.fivethirtyeight.com/polls/data/<file>.csv
  * MIT Election Data + Science Lab (MEDSL) state returns, Harvard Dataverse
    President 1976-2024 (doi:10.7910/DVN/42MVDX), Senate 1976-2024 (doi:10.7910/DVN/PEJ5QU)

Sign convention everywhere: margin = D minus R (points). error = poll_avg - actual.
Positive error => polls overstated Democrats (i.e. underestimated Republicans).

Outputs go to data/research/polls/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "research" / "polls"
ARCH = OUT / "538_2024_archive"
MEDSL = OUT / "medsl"

URLS = {
    OUT / "raw_polls.csv": "https://raw.githubusercontent.com/fivethirtyeight/data/master/pollster-ratings/raw_polls.csv",
    ARCH / "president_polls_2024.csv": "https://web.archive.org/web/20241115000000id_/https://projects.fivethirtyeight.com/polls/data/president_polls.csv",
    ARCH / "senate_polls_2024.csv": "https://web.archive.org/web/20241115000000id_/https://projects.fivethirtyeight.com/polls/data/senate_polls.csv",
    ARCH / "governor_polls_2024.csv": "https://web.archive.org/web/20241115000000id_/https://projects.fivethirtyeight.com/polls/data/governor_polls.csv",
    ARCH / "generic_ballot_polls_2024.csv": "https://web.archive.org/web/20241115000000id_/https://projects.fivethirtyeight.com/polls/data/generic_ballot_polls.csv",
    MEDSL / "1976-2024-president.csv": "https://dataverse.harvard.edu/api/access/datafile/13887042?format=original",
    MEDSL / "1976-2024-senate-state.tab": "https://dataverse.harvard.edu/api/access/datafile/13887039?format=original",
}

WINDOW_DAYS = 21
MIN_POLLS = 1  # races used; residual SD also reported for >=3 polls

MIDTERM_PRES_PARTY = {1998: "D", 2002: "R", 2006: "R", 2010: "D", 2014: "D", 2018: "R", 2022: "D", 2026: "R"}

# --- Hardcoded reference data (sources in comments) --------------------------------

# 2024 governor results (D%, R%) -- Wikipedia "2024 United States gubernatorial elections"
# https://en.wikipedia.org/wiki/2024_United_States_gubernatorial_elections
GOV_2024 = {
    "DE": (56.07, 43.93), "IN": (41.11, 54.38), "MO": (38.72, 59.14), "MT": (38.62, 58.86),
    "NH": (44.27, 53.61), "NC": (54.90, 40.08), "ND": (25.98, 68.26), "UT": (28.63, 52.89),
    "VT": (21.83, 73.44), "WA": (55.7, 44.3), "WV": (31.6, 62.0),
}
# National House popular vote margin D-R (points). Sources: Wikipedia House election pages /
# Ballotpedia "Proportion of each party's national U.S. House vote"; 2024 R 49.8 D 47.2; 2022 R 50.0 D 47.3.
HOUSE_VOTE = {2002: -4.6, 2004: -2.6, 2006: 8.0, 2008: 10.6, 2010: -6.8, 2012: 1.2, 2014: -5.7,
              2016: -1.1, 2018: 8.6, 2020: 3.1, 2022: -2.7, 2024: -2.6}
# Democratic House seats won (out of 435) -- Clerk of the House / Wikipedia
HOUSE_D_SEATS = {2006: 233, 2008: 257, 2010: 193, 2012: 201, 2014: 188, 2016: 194, 2018: 235,
                 2020: 222, 2022: 213, 2024: 215}
# National presidential popular vote 2024 D-R: Harris 48.3, Trump 49.8 (FEC / Wikipedia)
PRES_NAT_2024 = -1.5
# RealClearPolitics final generic-ballot averages (D-R), as reported by Sabato's Crystal Ball
# (rounded) https://centerforpolitics.org/crystalball/the-key-to-forecasting-midterms-the-generic-ballot/
RCP_GENERIC_FINAL_MIDTERM = {2002: -2, 2006: 12, 2010: -9, 2014: -2, 2018: 7}

# Seats gained/lost by president's party in midterms -- American Presidency Project
# https://www.presidency.ucsb.edu/statistics/data/seats-congress-gainedlost-the-presidents-party-mid-term-elections
MIDTERM_SEATS = [
    (1946, "Truman", "D", -56, -12), (1950, "Truman", "D", -28, -6), (1954, "Eisenhower", "R", -18, -1),
    (1958, "Eisenhower", "R", -48, -13), (1962, "Kennedy", "D", -4, 3), (1966, "Johnson", "D", -47, -4),
    (1970, "Nixon", "R", -12, 2), (1974, "Ford", "R", -48, -5), (1978, "Carter", "D", -15, -3),
    (1982, "Reagan", "R", -26, 1), (1986, "Reagan", "R", -5, -8), (1990, "Bush", "R", -8, -1),
    (1994, "Clinton", "D", -54, -8), (1998, "Clinton", "D", 4, 0), (2002, "Bush", "R", 8, 2),
    (2006, "Bush", "R", -30, -6), (2010, "Obama", "D", -63, -6), (2014, "Obama", "D", -13, -9),
    (2018, "Trump", "R", -41, 2), (2022, "Biden", "D", -9, 1),
]

# % adults 25+ with bachelor's or higher, ACS 2021 (via Wikipedia "List of U.S. states and
# territories by educational attainment")
# https://en.wikipedia.org/wiki/List_of_U.S._states_and_territories_by_educational_attainment
BACHELORS = {
    "AL": 27.43, "AK": 32.79, "AZ": 32.43, "AR": 25.27, "CA": 36.19, "CO": 44.42, "CT": 42.13, "DE": 35.62,
    "DC": 63.05, "FL": 33.16, "GA": 34.63, "HI": 35.30, "ID": 30.72, "IL": 37.14, "IN": 28.88, "IA": 30.54,
    "KS": 35.40, "KY": 26.98, "LA": 26.45, "ME": 35.99, "MD": 48.55, "MA": 50.62, "MI": 31.67, "MN": 38.90,
    "MS": 24.78, "MO": 31.72, "MT": 34.80, "NE": 34.45, "NV": 27.57, "NH": 40.98, "NJ": 43.10, "NM": 30.05,
    "NY": 40.90, "NC": 34.91, "ND": 31.74, "OH": 30.72, "OK": 27.92, "OR": 36.33, "PA": 34.54, "RI": 36.50,
    "SC": 31.53, "SD": 31.67, "TN": 30.48, "TX": 33.12, "UT": 36.81, "VT": 44.44, "VA": 41.81, "WA": 40.97,
    "WV": 24.12, "WI": 32.54, "WY": 29.24,
}

STATE_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
    "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA",
    "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA",
    "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
    "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM",
    "New York": "NY", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
    "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}

# Analyst-defined regions (Rust Belt / Sun Belt per common usage; rest Census regions)
REGION = {}
for s in ["PA", "MI", "WI", "OH", "IA", "MN", "IN", "IL"]:
    REGION[s] = "RustBelt_Midwest"
for s in ["AZ", "NV", "GA", "NC", "FL", "TX", "NM"]:
    REGION[s] = "SunBelt"
for s in ["ME", "NH", "VT", "MA", "RI", "CT", "NY", "NJ", "DE", "MD", "DC", "VA"]:
    REGION[s] = "Northeast_MidAtl"
for s in ["AL", "AR", "KY", "LA", "MS", "OK", "SC", "TN", "WV"]:
    REGION[s] = "South_other"
for s in ["CA", "OR", "WA", "HI", "AK", "CO", "UT", "ID", "MT", "WY"]:
    REGION[s] = "West"
for s in ["KS", "NE", "ND", "SD", "MO"]:
    REGION[s] = "Plains"


def ensure_downloads() -> None:
    import httpx

    for path, url in URLS.items():
        if path.exists() and path.stat().st_size > 1000:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        r = httpx.get(url, follow_redirects=True, timeout=180)
        r.raise_for_status()
        path.write_bytes(r.content)


# --- Race-level datasets ------------------------------------------------------------

def races_538_raw() -> pd.DataFrame:
    d = pd.read_csv(OUT / "raw_polls.csv", low_memory=False)
    d = d[d.type_simple.isin(["Sen-G", "Gov-G", "House-G", "Pres-G", "House-G-US"])]
    d = d[(d.cycle % 2 == 0) & (d.time_to_election <= WINDOW_DAYS)]
    d = d[(d.cand1_party == "DEM") & (d.cand2_party == "REP")]
    # one value per poll (average multiple questions), then per race
    per_poll = d.groupby(["race_id", "poll_id"]).agg(
        cycle=("cycle", "first"), type_simple=("type_simple", "first"), location=("location", "first"),
        margin_poll=("margin_poll", "mean"), margin_actual=("margin_actual", "first")).reset_index()
    races = per_poll.groupby("race_id").agg(
        cycle=("cycle", "first"), type_simple=("type_simple", "first"), location=("location", "first"),
        poll_margin=("margin_poll", "mean"), poll_sd=("margin_poll", "std"), n_polls=("poll_id", "nunique"),
        actual_margin=("margin_actual", "first")).reset_index()
    races["source"] = "538_raw_polls"
    return races


def _pick_poll_values(df: pd.DataFrame, election: str, keys: list[str]) -> pd.DataFrame:
    """Turn 538 long-format poll file into one D-R margin per poll."""
    df = df.copy()
    df["sd"] = pd.to_datetime(df.start_date, format="%m/%d/%y")
    df["ed"] = pd.to_datetime(df.end_date, format="%m/%d/%y")
    mid = df.sd + (df.ed - df.sd) / 2
    df["tte"] = (pd.Timestamp(election) - mid).dt.days
    df = df[(df.tte <= WINDOW_DAYS) & (df.tte >= 0) & (df.stage == "general")]
    # Top DEM and top REP answer per question
    dem = df[df.party == "DEM"].groupby("question_id").pct.max()
    rep = df[df.party == "REP"].groupby("question_id").pct.max()
    q = df.drop_duplicates("question_id").set_index("question_id")
    q = q.assign(dem=dem, rep=rep).dropna(subset=["dem", "rep"])
    q["margin"] = q.dem - q.rep
    pop_rank = {"lv": 0, "rv": 1, "v": 2, "a": 3}
    q["pr"] = q.population.map(pop_rank).fillna(4)
    best = q.groupby("poll_id").pr.transform("min")
    q = q[q.pr == best]
    return q.groupby(["poll_id"] + keys).margin.mean().reset_index()


def races_2024() -> pd.DataFrame:
    rows = []
    el = "2024-11-05"
    # results
    pres = pd.read_csv(MEDSL / "1976-2024-president.csv")
    pres = pres[pres.year == 2024]
    pres_m = {}
    for st, g in pres.groupby("state_po"):
        tot = g.totalvotes.iloc[0]
        dv = g[g.party_simplified == "DEMOCRAT"].candidatevotes.sum()
        rv = g[g.party_simplified == "REPUBLICAN"].candidatevotes.sum()
        pres_m[st] = 100 * (dv - rv) / tot
    sen = pd.read_csv(MEDSL / "1976-2024-senate-state.tab", sep=None, engine="python")
    sen = sen[(sen.year == 2024) & (sen.stage.str.lower() == "gen")].copy()
    sen["special"] = sen.special.astype(str).str.upper().eq("TRUE")
    sen_m = {}
    for (st, sp), g in sen.groupby(["state_po", "special"]):
        g = g.groupby(["candidate", "party_simplified"]).candidatevotes.sum().reset_index()
        tot = g.candidatevotes.sum()
        top2 = g.sort_values("candidatevotes", ascending=False).head(2)
        if set(top2.party_simplified) != {"DEMOCRAT", "REPUBLICAN"}:
            continue  # e.g. NE (Osborn), ME (King), VT (Sanders)
        dv = top2[top2.party_simplified == "DEMOCRAT"].candidatevotes.iloc[0]
        rv = top2[top2.party_simplified == "REPUBLICAN"].candidatevotes.iloc[0]
        sen_m[(st, bool(sp))] = 100 * (dv - rv) / tot

    # presidential polls
    p = pd.read_csv(ARCH / "president_polls_2024.csv", low_memory=False)
    p = p[p.cycle == 2024]
    # keep Harris-Trump questions only
    qs_h = set(p[p.candidate_name.fillna("").str.contains("Harris")].question_id)
    p = p[p.question_id.isin(qs_h)]
    p["state"] = p.state.fillna("US")
    pp = _pick_poll_values(p, el, ["state"])
    for st, g in pp.groupby("state"):
        if st == "US":
            rows.append(dict(cycle=2024, type_simple="Pres-G", location="US", poll_margin=g.margin.mean(),
                             poll_sd=g.margin.std(), n_polls=len(g), actual_margin=PRES_NAT_2024))
            continue
        ab = STATE_ABBR.get(st)
        if ab is None or ab not in pres_m:
            continue  # congressional districts
        rows.append(dict(cycle=2024, type_simple="Pres-G", location=ab, poll_margin=g.margin.mean(),
                         poll_sd=g.margin.std(), n_polls=len(g), actual_margin=pres_m[ab]))
    # senate polls
    s = pd.read_csv(ARCH / "senate_polls_2024.csv", low_memory=False)
    s = s[s.cycle == 2024]
    s["special"] = False
    s.loc[(s.state == "Nebraska") & (s.seat_name == "Class II"), "special"] = True
    s.loc[(s.state == "California") & (s.race_id == 10013), "special"] = True  # CA partial-term special
    sp = _pick_poll_values(s, el, ["state", "special"])
    for (st, spc), g in sp.groupby(["state", "special"]):
        ab = STATE_ABBR.get(st)
        if (ab, bool(spc)) not in sen_m:
            continue
        rows.append(dict(cycle=2024, type_simple="Sen-G", location=ab, poll_margin=g.margin.mean(),
                         poll_sd=g.margin.std(), n_polls=len(g), actual_margin=sen_m[(ab, bool(spc))]))
    # governor polls
    gv = pd.read_csv(ARCH / "governor_polls_2024.csv", low_memory=False)
    gv = gv[gv.cycle == 2024]
    gp = _pick_poll_values(gv, el, ["state"])
    for st, g in gp.groupby("state"):
        ab = STATE_ABBR.get(st)
        if ab not in GOV_2024:
            continue
        dv, rv = GOV_2024[ab]
        rows.append(dict(cycle=2024, type_simple="Gov-G", location=ab, poll_margin=g.margin.mean(),
                         poll_sd=g.margin.std(), n_polls=len(g), actual_margin=dv - rv))
    # generic ballot
    gb = pd.read_csv(ARCH / "generic_ballot_polls_2024.csv", low_memory=False)
    gb = gb[gb.cycle == 2024].copy()
    gb["sd"] = pd.to_datetime(gb.start_date, format="%m/%d/%y")
    gb["ed"] = pd.to_datetime(gb.end_date, format="%m/%d/%y")
    gb["tte"] = (pd.Timestamp(el) - (gb.sd + (gb.ed - gb.sd) / 2)).dt.days
    gb = gb[(gb.tte <= WINDOW_DAYS) & (gb.tte >= 0)]
    gb["margin"] = gb.dem - gb.rep
    gbp = gb.groupby("poll_id").margin.mean()
    rows.append(dict(cycle=2024, type_simple="House-G-US", location="US", poll_margin=gbp.mean(),
                     poll_sd=gbp.std(), n_polls=len(gbp), actual_margin=HOUSE_VOTE[2024]))
    r = pd.DataFrame(rows)
    r["race_id"] = ["2024_" + t + "_" + l for t, l in zip(r.type_simple, r.location)]
    r.loc[r.duplicated("race_id", keep=False), "race_id"] += "_" + r.groupby("race_id").cumcount().astype(str)
    r["source"] = "538_archive_2024+MEDSL"
    return r


def classify(r: pd.DataFrame) -> pd.DataFrame:
    r = r.copy()
    r["error"] = r.poll_margin - r.actual_margin
    r["midterm"] = r.cycle.isin(MIDTERM_PRES_PARTY.keys())
    is_state = r.location.str.fullmatch(r"[A-Z]{2}") & (r.location != "US")
    r["kind"] = r.type_simple.map({"Sen-G": "Senate", "Gov-G": "Governor", "House-G": "House",
                                   "House-G-US": "GenericBallot", "Pres-G": "Pres"})
    r.loc[(r.kind == "Pres") & (r.location == "US"), "kind"] = "PresNational"
    r.loc[(r.kind == "Pres") & ~is_state, "kind"] = "PresCD"
    r.loc[(r.kind == "Pres") & is_state, "kind"] = "PresState"
    r["state"] = np.where(is_state, r.location, r.location.str[:2])
    r["statewide"] = r.kind.isin(["Senate", "Governor", "PresState"])
    r["region"] = r.state.map(REGION)
    r["bachelors"] = r.state.map(BACHELORS)
    # race competitiveness: |actual| < 15 for "competitive" subset
    r["competitive"] = r.actual_margin.abs() < 15
    return r


def rms(x: pd.Series) -> float:
    x = pd.Series(x).dropna()
    return float(np.sqrt((x ** 2).mean())) if len(x) else float("nan")


def main() -> None:
    ensure_downloads()
    races = pd.concat([races_538_raw(), races_2024()], ignore_index=True)
    races = classify(races)
    races = races[races.cycle >= 1998]
    races.to_csv(OUT / "race_level_errors.csv", index=False)
    res: dict = {}

    # 1) cycle x kind mean error
    kinds = ["Senate", "Governor", "House", "PresState", "PresNational", "GenericBallot"]
    ck = races[races.kind.isin(kinds)].groupby(["cycle", "kind"]).agg(
        mean_err=("error", "mean"), n=("error", "size"), med_err=("error", "median")).reset_index()
    ck_w = ck.pivot(index="cycle", columns="kind", values="mean_err")[kinds]
    ck_n = ck.pivot(index="cycle", columns="kind", values="n")[kinds]
    sw = races[races.statewide]
    cyc = sw.groupby("cycle").agg(statewide_mean_err=("error", "mean"), statewide_n=("error", "size"),
                                  share_same_dir=("error", lambda e: float((np.sign(e) == np.sign(e.mean())).mean())),
                                  share_D_overstated=("error", lambda e: float((e > 0).mean())))
    # competitive-only (|actual| < 15) — less contaminated by blowout-race noise
    swc = sw[sw.competitive]
    cyc["comp_mean_err"] = swc.groupby("cycle").error.mean()
    cyc["comp_n"] = swc.groupby("cycle").error.size()
    cyc["comp_same_dir"] = swc.groupby("cycle").error.apply(lambda e: float((np.sign(e) == np.sign(e.mean())).mean()))
    cyc["midterm"] = cyc.index.isin(MIDTERM_PRES_PARTY.keys())
    table = ck_w.join(cyc)
    table.to_csv(OUT / "cycle_level_errors.csv")
    ck_n.to_csv(OUT / "cycle_level_counts.csv")
    res["cycle_table"] = table.round(2).reset_index().to_dict(orient="records")

    # 2) SD / RMS of national (cycle) error, by cycle type
    nat = {}
    for label, mask in [("midterm", table.midterm), ("presidential", ~table.midterm), ("all", table.index > 0)]:
        t = table[mask]
        nat[label] = {
            "cycles": [int(c) for c in t.index],
            "statewide_mean_err_SD": float(t.statewide_mean_err.std(ddof=1)),
            "statewide_mean_err_RMS": rms(t.statewide_mean_err),
            "comp_mean_err_RMS": rms(t.comp_mean_err),
            "senate_RMS": rms(t.Senate), "governor_RMS": rms(t.Governor), "house_RMS": rms(t.House),
            "presstate_RMS": rms(t.PresState), "generic_RMS": rms(t.GenericBallot),
            "generic_mean": float(t.GenericBallot.mean()),
            "mean_of_statewide_err": float(t.statewide_mean_err.mean()),
        }
    res["national_error"] = nat

    # 3) residual race-level error after removing cycle x kind mean
    r = races[races.kind.isin(["Senate", "Governor", "House", "PresState"])].copy()
    r["cyc_kind_mean"] = r.groupby(["cycle", "kind"]).error.transform("mean")
    r["cyc_mean"] = r.groupby("cycle").error.transform("mean")  # pooled national
    r["resid"] = r.error - r.cyc_kind_mean
    # expected sampling noise in each race's poll average
    r["samp_var"] = (r.poll_sd ** 2) / r.n_polls
    resid = {}
    for k, g in r.groupby("kind"):
        g3 = g[g.n_polls >= 3]
        gc = g3[g3.competitive]
        sv = g3.samp_var.dropna().mean()
        resid[k] = {
            "n_races": int(len(g)), "resid_SD_all": float(g.resid.std()),
            "n_races_3plus": int(len(g3)), "resid_SD_3plus": float(g3.resid.std()),
            "resid_SD_3plus_competitive": float(gc.resid.std()), "n_comp": int(len(gc)),
            "mean_sampling_var_of_avg": float(sv),
            "resid_SD_3plus_net_of_sampling": float(math.sqrt(max(g3.resid.var() - sv, 0))),
            "resid_MAD_scaled_3plus": float(1.4826 * (g3.resid - g3.resid.median()).abs().median()),
            "resid_SD_midterm_3plus": float(g3[g3.midterm].resid.std()),
            "resid_SD_pres_3plus": float(g3[~g3.midterm].resid.std()),
        }
    res["race_residual"] = resid
    # residual by era
    sw3 = r[(r.kind != "House") & (r.n_polls >= 3)]
    res["statewide_resid_SD_by_era"] = {
        "1998-2008": float(sw3[sw3.cycle <= 2008].resid.std()),
        "2010-2024": float(sw3[sw3.cycle >= 2010].resid.std()),
        "2016-2024": float(sw3[sw3.cycle >= 2016].resid.std()),
    }
    # variance decomposition (statewide, >=3 polls): national share of total error variance
    tot_var = float((sw3.error ** 2).mean())
    nat_var = float((sw3.cyc_kind_mean ** 2).mean())
    res["variance_decomp_statewide"] = {
        "total_error_RMS": math.sqrt(tot_var), "national_component_RMS": math.sqrt(nat_var),
        "national_share_of_MSE": nat_var / tot_var,
    }

    # 4) state component: same state + cycle, different statewide offices
    pairs = []
    sw_r = r[(r.kind != "House")]
    for (cy, st), g in sw_r.groupby(["cycle", "state"]):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if g.kind[i] == g.kind[j] and g.kind[i] != "Senate":
                    continue
                pairs.append((cy, st, g.kind[i], g.kind[j], g.resid[i], g.resid[j], min(g.n_polls[i], g.n_polls[j])))
    pr = pd.DataFrame(pairs, columns=["cycle", "state", "k1", "k2", "r1", "r2", "minn"])
    pr.to_csv(OUT / "same_state_pairs.csv", index=False)
    pr3 = pr[pr.minn >= 3]
    cov = float(np.mean(pr3.r1 * pr3.r2))
    var = float(np.mean(np.r_[pr3.r1 ** 2, pr3.r2 ** 2]))
    res["state_component"] = {
        "n_pairs": int(len(pr3)), "corr": float(np.corrcoef(pr3.r1, pr3.r2)[0, 1]),
        "cov": cov, "state_SD": math.sqrt(max(cov, 0)), "total_resid_SD": math.sqrt(var),
        "race_specific_SD": math.sqrt(max(var - cov, 0)),
        "by_cycle_corr": {int(c): float(np.corrcoef(g.r1, g.r2)[0, 1]) for c, g in pr3.groupby("cycle") if len(g) >= 6},
    }

    # 5) regional / education structure, 2012-2024 statewide residuals vs pooled cycle mean
    reg = r[(r.kind != "House") & (r.cycle >= 2012)].copy()
    reg["resid_nat"] = reg.error - reg.cyc_kind_mean
    st_cy = reg.groupby(["cycle", "state"]).agg(resid=("resid_nat", "mean"), n=("resid_nat", "size"),
                                                 bachelors=("bachelors", "first"),
                                                 region=("region", "first")).reset_index()
    st_cy.to_csv(OUT / "state_cycle_residuals.csv", index=False)
    edu = {}
    for cy, g in st_cy.groupby("cycle"):
        g = g.dropna(subset=["bachelors"])
        if len(g) < 8:
            continue
        lr = stats.linregress(g.bachelors, g.resid)
        edu[int(cy)] = {"slope_pts_per_10pp_bach": float(lr.slope * 10), "r": float(lr.rvalue),
                        "p": float(lr.pvalue), "n_states": int(len(g))}
    res["education_regression"] = edu
    regm = st_cy.groupby(["cycle", "region"]).resid.mean().unstack().round(2)
    regm.to_csv(OUT / "region_cycle_residuals.csv")
    res["region_means"] = {int(k): v for k, v in regm.to_dict(orient="index").items()}
    # persistence: correlation of a state's residual across cycles
    wide = st_cy.pivot(index="state", columns="cycle", values="resid")
    pers = {}
    cyl = [c for c in wide.columns if c >= 2012]
    for i, a in enumerate(cyl):
        for b in cyl[i + 1:]:
            m = wide[[a, b]].dropna()
            if len(m) >= 8:
                pers[f"{a}-{b}"] = {"r": float(np.corrcoef(m[a], m[b])[0, 1]), "n": int(len(m))}
    res["state_resid_persistence"] = pers

    # 5b) "leader underestimated" / partisan-lean slope: residual vs poll margin, by cycle
    s3 = r[(r.kind != "House") & (r.n_polls >= 3)]
    lean = {}
    for cy, g in s3.groupby("cycle"):
        lr = stats.linregress(g.poll_margin, g.resid)
        lean[int(cy)] = {"slope": float(lr.slope), "r": float(lr.rvalue), "n": int(len(g))}
    lrp = stats.linregress(s3.poll_margin, s3.resid)
    slopes = np.array([v["slope"] for v in lean.values()])
    res["lean_slope"] = {"pooled_slope": float(lrp.slope), "pooled_p": float(lrp.pvalue), "by_cycle": lean,
                         "mean_cycle_slope": float(slopes.mean()), "sd_cycle_slope": float(slopes.std(ddof=1)),
                         "excess_kurtosis_resid": float(stats.kurtosis(s3.resid))}

    # 6) midterm regularities
    ms = pd.DataFrame(MIDTERM_SEATS, columns=["year", "president", "party", "house_chg", "senate_chg"])
    ms.to_csv(OUT / "midterm_seat_changes_1946_2022.csv", index=False)
    res["midterm_seats"] = {
        "house_mean": float(ms.house_chg.mean()), "house_median": float(ms.house_chg.median()),
        "house_sd": float(ms.house_chg.std()), "house_share_lost": float((ms.house_chg < 0).mean()),
        "senate_mean": float(ms.senate_chg.mean()), "senate_median": float(ms.senate_chg.median()),
        "senate_share_lost": float((ms.senate_chg < 0).mean()),
        "house_mean_since_1994": float(ms[ms.year >= 1994].house_chg.mean()),
        "n": int(len(ms)),
    }
    # generic ballot error and out-party direction
    gb = races[races.kind == "GenericBallot"].set_index("cycle")
    gbt = gb[["poll_margin", "actual_margin", "error", "n_polls"]].copy()
    gbt["house_vote_ref"] = pd.Series(HOUSE_VOTE)
    gbt["rcp_final_midterm"] = pd.Series(RCP_GENERIC_FINAL_MIDTERM)
    gbt["midterm"] = gbt.index.isin(MIDTERM_PRES_PARTY.keys())
    pres_party = pd.Series(MIDTERM_PRES_PARTY)
    # out-party-signed error: positive => polls overstated the out-party
    sign_out = pres_party.map({"R": 1, "D": -1})  # out-party D when pres R
    gbt["err_outparty_signed"] = gbt.error * sign_out.reindex(gbt.index)
    table_out = table[["statewide_mean_err"]].copy()
    table_out["outparty_signed_statewide_err"] = table_out.statewide_mean_err * sign_out.reindex(table_out.index)
    gbt.to_csv(OUT / "generic_ballot_errors.csv")
    res["generic_ballot"] = gbt.round(2).reset_index().to_dict(orient="records")
    res["midterm_outparty_signed_statewide_err"] = table_out.dropna().round(2).reset_index().to_dict(orient="records")

    # seats per point (D seats vs D-R House vote), 2012-2024 and 2006-2024
    hv = pd.DataFrame({"vote": pd.Series(HOUSE_VOTE), "seats": pd.Series(HOUSE_D_SEATS)}).dropna()
    spp = {}
    for lbl, lo in [("2012-2024", 2012), ("2006-2024", 2006)]:
        h = hv[hv.index >= lo]
        lr = stats.linregress(h.vote, h.seats)
        spp[lbl] = {"seats_per_point_margin": float(lr.slope), "intercept_seats_at_tie": float(lr.intercept),
                    "r": float(lr.rvalue), "resid_SD_seats": float(np.std(h.seats - (lr.intercept + lr.slope * h.vote), ddof=2)),
                    "years": [int(x) for x in h.index]}
    res["seats_per_point"] = spp

    # 7) probability translation
    s_tot = {}
    prob = []
    for s in [4.0, 5.0, 5.5, 6.0, 7.0]:
        s_tot[s] = None
    for m in [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15]:
        prob.append({"margin": m, **{f"s={s}": round(float(stats.norm.cdf(m / s)), 3) for s in s_tot}})
    res["prob_table"] = prob
    pd.DataFrame(prob).to_csv(OUT / "margin_to_prob.csv", index=False)

    (OUT / "polling_error_summary.json").write_text(json.dumps(res, indent=2, default=float))
    pd.set_option("display.width", 200)
    print(table.round(2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("cycle_table",)}, indent=1, default=float))


if __name__ == "__main__":
    main()
