"""Calibration / favourite-longshot analysis on snapshots.csv for kalshi or predictit.

usage: python research/calib_analysis.py kalshi|predictit

Price used per snapshot: mid if available (Kalshi bid/ask close), else last trade (PredictIt
only has last/close trade). Strategy P&L assumes the SIG market maker quotes mid +/- 4c:
  buy favourite at ask = p+0.04 -> pnl = result - (p+0.04)
  sell longshot at bid = p-0.04 -> pnl = (p-0.04) - result
Each market counted once per horizon. Two-sided markets (both R and D contracts) are
NOT independent; we report per-contract and per-event-deduplicated variants.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUCKETS = [0, 2, 5, 10, 15, 25, 40, 60, 75, 85, 90, 95, 98, 100.0001]
LABELS = ["0-2", "2-5", "5-10", "10-15", "15-25", "25-40", "40-60", "60-75", "75-85", "85-90", "90-95", "95-98", "98-100"]
HZ = ["Oct1", "T-35", "T-14", "T-7", "T-1"]


def load(src: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "research" / src / "snapshots.csv")
    df["p"] = df["mid"].where(df["mid"].notna(), df["last"])
    df = df[df.p.notna() & ~df.get("stale", False).astype(bool)].copy()
    df["pc"] = df.p * 100
    df["bucket"] = pd.cut(df.pc, BUCKETS, labels=LABELS, right=False)
    if "event_ticker" not in df.columns:
        df["event_ticker"] = df["ticker"]
    return df


def reliability(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h in HZ + ["ALL"]:
        d = df if h == "ALL" else df[df.horizon == h]
        for b in LABELS:
            g = d[d.bucket == b]
            n = len(g)
            if n == 0:
                rows.append(dict(horizon=h, bucket=b, n=0))
                continue
            mp, wr = g.p.mean(), g.result.mean()
            se = np.sqrt(max(mp * (1 - mp), 1e-4) / n)
            rows.append(dict(horizon=h, bucket=b, n=n, n_events=g.event_ticker.nunique(), mean_price=round(mp, 4),
                             win_rate=round(wr, 4), diff_cents=round((wr - mp) * 100, 2), binom_se_cents=round(se * 100, 2),
                             z=round((wr - mp) / se, 2)))
    return pd.DataFrame(rows)


def brier(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h in HZ:
        d = df[df.horizon == h]
        if d.empty:
            continue
        b = ((d.p - d.result) ** 2).mean()
        # exclude near-certain (<5 or >95) to see contested-race skill
        c = d[(d.pc >= 5) & (d.pc <= 95)]
        rows.append(dict(horizon=h, n=len(d), brier=round(b, 4), n_contested=len(c),
                         brier_contested=round(((c.p - c.result) ** 2).mean(), 4) if len(c) else None,
                         brier_coinflip_contested=0.25 if len(c) else None))
    return pd.DataFrame(rows)


def spreads(df: pd.DataFrame) -> pd.DataFrame:
    if "spread" not in df.columns or df.spread.notna().sum() == 0:
        return pd.DataFrame()
    d = df[df.spread.notna()]
    return d.groupby("bucket", observed=True).spread.agg(n="count", median=lambda s: round(s.median() * 100, 2),
                                                         mean=lambda s: round(s.mean() * 100, 2),
                                                         p90=lambda s: round(s.quantile(0.9) * 100, 2)).reset_index()


def strategies(df: pd.DataFrame, half: float = 0.04) -> pd.DataFrame:
    rows = []
    for h in HZ + ["ALL"]:
        d = df if h == "ALL" else df[df.horizon == h]
        for name, lo, hi, side in [("buy_fav_85_98_at_ask", 85, 98, 1), ("buy_fav_90_98_at_ask", 90, 98, 1),
                                   ("buy_fav_75_90_at_ask", 75, 90, 1),
                                   ("sell_long_2_15_at_bid", 2, 15, -1), ("sell_long_5_15_at_bid", 5, 15, -1),
                                   ("sell_long_10_25_at_bid", 10, 25, -1)]:
            g = d[(d.pc >= lo) & (d.pc < hi)]
            if g.empty:
                rows.append(dict(horizon=h, strategy=name, n=0))
                continue
            pnl = (g.result - (g.p + half)) if side == 1 else ((g.p - half) - g.result)
            pnl0 = (g.result - g.p) if side == 1 else (g.p - g.result)
            # event-level dedup: average within event first
            ev = pd.DataFrame({"e": g.event_ticker, "pnl": pnl}).groupby("e").pnl.mean()
            rows.append(dict(horizon=h, strategy=name, n=len(g), n_events=len(ev), mean_price_c=round(g.pc.mean(), 2),
                             win_rate=round(g.result.mean(), 4),
                             pnl_cents_at_mid=round(pnl0.mean() * 100, 2),
                             pnl_cents_after_4c=round(pnl.mean() * 100, 2),
                             se_cents_iid=round(np.sqrt((g.p * (1 - g.p)).mean() / len(g)) * 100, 2),
                             se_cents_events=round(np.sqrt((g.p * (1 - g.p)).mean() / len(ev)) * 100, 2),
                             pnl_cents_after_4c_event_dedup=round(ev.mean() * 100, 2),
                             n_upsets=int((g.result == 0).sum() if side == 1 else (g.result == 1).sum())))
    return pd.DataFrame(rows)


def main(src: str) -> None:
    df = load(src)
    out = ROOT / "data" / "research" / src
    r, b, s, st = reliability(df), brier(df), spreads(df), strategies(df)
    r.to_csv(out / f"reliability_{src}.csv", index=False)
    b.to_csv(out / f"brier_{src}.csv", index=False)
    if not s.empty:
        s.to_csv(out / f"spreads_{src}.csv", index=False)
    st.to_csv(out / f"strategies_{src}.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    print(df.groupby(["horizon"]).size())
    print(r[r.horizon == "ALL"].to_string(index=False))
    print(b.to_string(index=False))
    if not s.empty:
        print(s.to_string(index=False))
    print(st.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
