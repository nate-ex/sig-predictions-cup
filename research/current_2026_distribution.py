"""Distribution of current (2026-10-01) Kalshi prices for SIG-mapped race markets.

Reads local snapshots written by the trading system (no network): data/external/kalshi_midterm_markets.json,
data/mappings/race_map.csv, data/snapshots/sig_prices_2026-10-01.json.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/research/derived/2026"
OUT.mkdir(parents=True, exist_ok=True)
k = pd.DataFrame(json.load(open(ROOT / "data/external/kalshi_midterm_markets.json"))["contracts"])
k["mid"] = (k.bid + k.ask) / 2
k["kspread"] = k.ask - k.bid
rm = pd.read_csv(ROOT / "data/mappings/race_map.csv")
sig = pd.DataFrame(json.load(open(ROOT / "data/snapshots/sig_prices_2026-10-01.json"))).T
sig["sig_exchange_id"] = sig.exchange_id.astype(int)
m = rm.merge(k[["external_id", "bid", "ask", "mid", "kspread", "volume_24h"]], left_on="kalshi_ticker",
             right_on="external_id", how="left").merge(
    sig[["sig_exchange_id", "best_bid", "best_ask"]], on="sig_exchange_id", how="left")
m.to_csv(OUT / "mapped_prices_2026-10-01.csv", index=False)
bins = [0, .02, .05, .10, .15, .25, .40, .60, .75, .85, .90, .95, .98, 1.0001]
m["bucket"] = pd.cut(m["mid"], bins, right=False)
t = m.groupby(["office", "bucket"], observed=True).size().unstack(0).fillna(0).astype(int)
print(t.to_string())
print("Kalshi spread by bucket:\n", m.groupby("bucket", observed=True).kspread.median())
print("SIG two-sided share:", (m.best_bid.notna() & m.best_ask.notna()).mean())
t.to_csv(OUT / "kalshi_price_distribution_2026-10-01.csv")
