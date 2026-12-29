"""Aggregate MEDSL 2018 precinct results to district/state vote shares (fills 538 2018 actuals).

Source: https://github.com/MEDSL/2018-elections-official (HOUSE/, SENATE/ precinct zips)
Output: data/research/derived/results_2018_house_senate.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/research/raw/medsl"
OUT = ROOT / "data/research/derived"
OUT.mkdir(parents=True, exist_ok=True)
URL = "https://github.com/MEDSL/2018-elections-official/raw/master/{o}/{o}_precinct_general.zip"

rows = []
for o, office in [("HOUSE", "House"), ("SENATE", "Senate")]:
    p = RAW / f"{o}_2018_precinct.zip"
    if not p.exists():
        import urllib.request
        urllib.request.urlretrieve(URL.format(o=o), p)
    df = pd.read_csv(p, usecols=["office", "party_simplified", "votes", "candidate", "district",
                                 "state_po", "special", "stage", "writein"], low_memory=False)
    df = df[(df.stage.str.upper() == "GEN")]
    df["votes"] = pd.to_numeric(df.votes, errors="coerce").fillna(0)
    df["district"] = df["district"].astype(str)
    key = ["state_po", "district", "special"]
    tot = df.groupby(key).votes.sum().rename("total")
    cand = df.groupby(key + ["candidate", "party_simplified"], dropna=False).votes.sum().reset_index()
    # candidate's party = line with most votes
    cand = cand.sort_values("votes", ascending=False)
    party = cand.drop_duplicates(key + ["candidate"])[key + ["candidate", "party_simplified"]]
    cv = df.groupby(key + ["candidate"]).votes.sum().reset_index().merge(party, on=key + ["candidate"])
    cv = cv[cv.candidate.notna() & (cv.candidate.str.upper() != "WRITEIN")]
    for pty, lab in [("DEMOCRAT", "D"), ("REPUBLICAN", "R")]:
        s = cv[cv.party_simplified == pty].groupby(key).votes.sum().rename(lab)
        tot = pd.concat([tot, s], axis=1) if isinstance(tot, pd.DataFrame) else pd.concat([tot.to_frame(), s], axis=1)
    t = tot.fillna(0).reset_index()
    t["D_pct"] = 100 * t.D / t.total
    t["R_pct"] = 100 * t.R / t.total
    t["office"] = office
    rows.append(t)
res = pd.concat(rows)
res["year"] = 2018
res.to_csv(OUT / "results_2018_house_senate.csv", index=False)
print(res.groupby("office").size(), res.head())
