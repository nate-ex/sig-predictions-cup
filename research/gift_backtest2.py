"""Combined ladder settings, robustness splits, and the 'echo rung' idea."""
from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, "research")
from gift_backtest import LADDER_START, P, Planner, load, run  # noqa: E402
from gift_capture import D, TICK  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

T_GAP = pd.Timestamp("2026-10-12 00:00Z").timestamp()
SPLITS = {"early 10-02..10-05": (None, LADDER_START),
          "recent-a 10-06..10-11": (LADDER_START, T_GAP),
          "recent-b 10-15..10-20": (T_GAP, None)}


def combos() -> list[P]:
    base = P(label="A live (top15, past_mid .04)")
    return [
        base,
        replace(base, top_n=100, label="B top100"),
        replace(base, top_n=100, min_past_mid=0.03, label="C top100 + past_mid .03"),
        replace(base, top_n=100, min_past_mid=0.02, label="D top100 + past_mid .02"),
        replace(base, top_n=100, min_past_mid=0.03, weights=(0.5, 0.3, 0.2),
                label="E C + shallow weights"),
        replace(base, top_n=100, min_past_mid=0.03, weights=(0.5, 0.3, 0.2), cash_frac=1.0,
                label="F E + cash_frac 1.0"),
        replace(base, top_n=100, min_past_mid=0.03, cash_frac=1.0,
                reach=("25k", "50k", "100k"), weights=(0.4, 0.25, 0.2, 0.15),
                label="G F + reach 25k/50k/100k/ext"),
        replace(base, top_n=100, min_past_mid=0.03, weights=(0.5, 0.3, 0.2), cash_frac=1.0,
                min_conf=0.8, label="H F + min_conf .8"),
        replace(base, top_n=100, min_past_mid=0.02, weights=(0.5, 0.3, 0.2), cash_frac=1.0,
                label="I D + shallow + cash 1.0"),
        replace(base, top_n=100, min_past_mid=0.03, weights=(0.5, 0.3, 0.2), cash_frac=1.0,
                inclusive=True, label="F optimistic ties"),
    ]


def echo(b: pd.DataFrame, curves: dict, window_min: float, depth: str,
         min_through: float = 0.06, min_past_mid: float = 0.02, min_trigger_usd: float = 10_000,
         cash: float = 170_000 * 0.85, t0=None, t1=None) -> dict:
    """After a sweep (>= min_trigger_usd notional) on (ex, side) reaching R, rest one rung
    of `cash` dollars for `window_min` minutes at a price set from that sweep:
      depth 'reach'  -> one tick in front of R
      depth 'half'   -> halfway between the pre-sweep mid and R
    clamped to >= min_through past fair and >= min_past_mid past the pre-sweep mid of the
    NEXT sweep (the live snapshot). Only later sweeps can fill it (no lookahead)."""
    bb = b.sort_values("start")
    if t0 is not None:
        bb = bb[bb.start >= t0]
    if t1 is not None:
        bb = bb[bb.start < t1]
    armed: dict[tuple[int, str], tuple[float, float]] = {}  # key -> (until, yes price)
    tot = dict(fills=0, shares=0.0, gift_fair=0.0, flip_1h=0.0, flip_24h=0.0, adverse=0)
    for i, r in bb.iterrows():
        key = (int(r.ex), r.catch_side)
        sg = r.sgn
        a = armed.get(key)
        if a and r.start <= a[0]:
            y = a[1]
            if sg * (y - r.fair) >= min_through - 1e-9 and sg * (y - r.mid) >= min_past_mid - 1e-9:
                sp, q = curves[i]
                S = float(q[sp > sg * y + 1e-9].sum())
                cps = 1 - y if r.catch_side == "no" else y
                got = min(cash / cps, S)
                if got > 0:
                    tot["fills"] += 1
                    tot["shares"] += got
                    tot["gift_fair"] += got * sg * (y - r.fair)
                    for h in ("1h", "24h"):
                        m = r["mid_" + h]
                        if not pd.isna(m):
                            tot["flip_" + h] += got * sg * (y - m)
                    if not pd.isna(r.mid_24h) and sg * (y - r.mid_24h) < 0:
                        tot["adverse"] += 1
        usd = r.shares * (r.reach_p if r.catch_side == "no" else 1 - r.reach_p)
        if usd >= min_trigger_usd and r.past_mid >= 0.03:
            R = r.reach_p
            y = R - sg * TICK if depth == "reach" else round((r.mid + R) / 2 / TICK) * TICK
            armed[key] = (r.end + window_min * 60, round(y, 3))
    return tot


def main() -> None:
    b, curves = load()
    planner = Planner()
    rows = []
    for p in combos():
        for sn, (t0, t1) in SPLITS.items():
            res, f = run(p, planner, b, curves, t0, t1)
            res["split"] = sn
            rows.append(res)
            if p.label.split()[0] in ("A", "F") and "optimistic" not in p.label:
                f.to_csv(D / f"bt2_fills_{p.label[0]}_{sn.split()[0]}.csv", index=False)
        print(p.label, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(D / "backtest_combos.csv", index=False)
    cols = ["label", "fills", "shares", "gift_fair", "flip_1h", "flip_6h", "flip_24h",
            "adverse_24h", "top1_share"]
    for sn in SPLITS:
        print("\n==", sn)
        print(out[out.split == sn][cols].round(2).to_string(index=False))
    print("\n== echo rungs (one rung of 0.85 x 170k after a >=$10k sweep that moved >=3 pts)")
    er = []
    for w in (15, 60, 240):
        for d in ("reach", "half"):
            for sn, (t0, t1) in SPLITS.items():
                r = echo(b, curves, w, d, t0=t0, t1=t1)
                er.append(dict(window_min=w, depth=d, split=sn, **r))
    print(pd.DataFrame(er).round(0).to_string(index=False))


if __name__ == "__main__":
    main()
