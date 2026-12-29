"""How did toss-up races break, by cycle? (538 T-1 forecasts; source: fivethirtyeight/checking-our-work-data)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
r = pd.read_csv(ROOT / "data/research/derived/538/race_daily_favorite.csv.gz")
r = r[(r.days_out == 1) & r.probwin_D.notna() & r.probwin_outcome_D.notna()]
rows = []
for lo, hi in [(0.25, 0.75), (0.1, 0.9)]:
    s = r[r.probwin_D.between(lo, hi)]
    for (yr, off), g in s.groupby(["year", "office"]):
        exp = g.probwin_D.sum()
        act = g.probwin_outcome_D.sum()
        # how many SDs vs independent binomial
        sd = np.sqrt((g.probwin_D * (1 - g.probwin_D)).sum())
        rows.append(dict(band=f"{lo}-{hi}", year=yr, office=off, n=len(g), exp_D_wins=round(exp, 1),
                         act_D_wins=int(act), z_vs_independent=round((act - exp) / sd, 2),
                         share_broke_to_winner_side=round(max(act, len(g) - act) / len(g), 2)))
t = pd.DataFrame(rows)
print(t.to_string(index=False))
t.to_csv(ROOT / "data/research/derived/538/close_race_breaks.csv", index=False)
# dispersion of z across cycles: SD>1 means outcomes are correlated (independence understated variance)
for band, g in t.groupby("band"):
    print(band, "SD of z across cycle-office cells:", round(g.z_vs_independent.std(ddof=0), 2),
          "mean |z|:", round(g.z_vs_independent.abs().mean(), 2))
