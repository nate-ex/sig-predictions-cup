"""Polymarket price histories for resolved US race-level election markets (2022, 2024).

PUBLIC data only:
  - Gamma API  https://gamma-api.polymarket.com  (/events, /events/{id}, /public-search)
  - CLOB API   https://clob.polymarket.com/prices-history

Verified API behaviour (probed 2026-10-01):
  * /prices-history?market=<token>&interval=max&fidelity=1440 -> daily points (00:00 UTC stamps)
    for the full life of a resolved CLOB market. interval=max WITHOUT fidelity returns [] and
    interval=max&fidelity=60 also returns [] for resolved markets.
  * /prices-history?market=<token>&startTs=..&endTs=..&fidelity=60 -> hourly points, but the
    window must be <= ~15 days (16+ days -> "interval is too long"). We chunk 14-day windows.
  * 2022 markets were AMM (FPMM) markets. Gamma lists clobTokenIds for them, but
    /prices-history returns [] for every parameter combo, the data-api /trades returns [],
    and the Goldsky FPMM subgraph is deprecated. So 2022 has resolution data but NO prices.
  * No historical order-book / bid-ask endpoint exists; spreads cannot be reconstructed.

Usage:  .venv/bin/python research/polymarket_history.py [--refetch]
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "research" / "polymarket"
RAW = OUT / "raw"
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
ET = ZoneInfo("America/New_York")
ELECTION = {2022: date(2022, 11, 8), 2024: date(2024, 11, 5)}
HORIZONS = {"oct1": None, "T-35": 35, "T-14": 14, "T-7": 7, "T-1": 1}
BUCKETS = [0, 2, 5, 10, 15, 25, 40, 60, 75, 85, 90, 95, 98, 100]
VOL_BUCKETS = [0, 5, 15, 30, 50, 70, 85, 95, 100]
REFETCH = "--refetch" in sys.argv

client = httpx.Client(timeout=60, headers={"User-Agent": "research-script"})


def get(url: str, params: dict | None = None) -> object:
    for attempt in range(8):
        try:
            r = client.get(url, params=params)
        except httpx.HTTPError:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 429:
            time.sleep(10 * (attempt + 1))
            continue
        time.sleep(0.25)
        if r.status_code >= 500:
            time.sleep(3 * (attempt + 1))
            continue
        return r.json()
    raise RuntimeError(f"failed {url} {params}")


# ----------------------------------------------------------------------------- discovery
TAGS = ["house-races", "governor", "gubernatorial", "senate-elections", "senate-1",
        "uptspt-senate", "elections-2024", "us-elections", "house", "midterms", "congress"]
# 2022 grouped events are tagged only 'all'; found via /public-search, pinned here.
FIXED_IDS = ["5808", "5863", "834675", "3506", "5430", "834763", "902520", "903514", "12719"]
SEARCHES = ["house race 2024", "D vs R election", "governor election winner",
            "us senate election winner", "2022 senate election", "2022 governor election",
            "2022 house district", "senate control", "house control"]
KEEP = re.compile(
    r"(-us-senate-election-winner$|^nebraska-senate-special-election$|-governor-election-winner$"
    r"|^[a-z]{2}-\d{1,2}-(election|house-race)-|^which-party-will-control-the-us-senate-after-the-2024-election$"
    r"|^house-control-after-2024-election$|^2022-us-(senate|gubernatorial|house)-elections-"
    r"|^which-party-will-control-the-us-senate-after-the-2022-election$"
    r"|^which-party-will-win-the-us-house-in-the-2022-elections$|^will-lisa-murkowski-win-the-2022)")


def discover() -> list[dict]:
    cache = RAW / "events.json"
    if cache.exists() and not REFETCH:
        return json.loads(cache.read_text())
    ev: dict[str, dict] = {}
    for tag in TAGS:
        off = 0
        while off < 3000:
            d = get(f"{GAMMA}/events", dict(tag_slug=tag, closed="true", limit=100, offset=off,
                                            end_date_min="2022-06-01", end_date_max="2025-03-01"))
            if not isinstance(d, list) or not d:
                break
            for e in d:
                ev[e["id"]] = e
            off += 100
    for q in SEARCHES:
        d = get(f"{GAMMA}/public-search", dict(q=q, limit_per_type=50, events_status="closed"))
        for e in (d.get("events") or []):  # type: ignore[union-attr]
            ev.setdefault(e["id"], e)
    for i in FIXED_IDS:
        ev[i] = get(f"{GAMMA}/events/{i}")  # type: ignore[assignment]
    keep = []
    for e in ev.values():
        if not KEEP.search(e.get("slug", "")):
            continue
        yr = int(e.get("endDate", "0000")[:4])
        if yr not in (2022, 2024):
            continue
        if not e.get("markets") or "clobTokenIds" not in e["markets"][0]:
            e = get(f"{GAMMA}/events/{e['id']}")  # full markets
        keep.append(e)
    RAW.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(keep))
    return keep


# ----------------------------------------------------------------------------- parsing
STATES = {s.lower().replace(" ", "-"): s for s in [
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware",
    "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky",
    "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi",
    "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico",
    "New York", "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania",
    "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont",
    "Virginia", "Washington", "West Virginia", "Wisconsin", "Wyoming"]}
PARTY_WORD = {"democrat": "D", "democratic": "D", "democrats": "D", "republican": "R",
              "republicans": "R", "independent": "I", "other": "O"}


def jl(x):
    return json.loads(x) if isinstance(x, str) else (x or [])


def parse(events: list[dict]) -> pd.DataFrame:
    rows = []
    for e in events:
        slug = e["slug"]
        year = int(e["endDate"][:4])
        for m in e["markets"]:
            outs, prices, toks = jl(m.get("outcomes")), jl(m.get("outcomePrices")), jl(m.get("clobTokenIds"))
            if len(toks) != len(outs) or not toks:
                continue
            q = m["question"]
            state = district = None
            if "senate-election-winner" in slug or "senate-special" in slug:
                office = "senate"
                state = STATES.get(slug.split("-us-senate")[0].replace("-senate-special-election", ""))
                if "special" in slug:
                    district = "special"
            elif "governor-election-winner" in slug:
                office = "governor"
                state = STATES.get(slug.split("-governor")[0])
            elif re.match(r"^[a-z]{2}-\d", slug):
                office = "house"
                mm = re.match(r"^([a-z]{2})-(\d+)", slug)
                state, district = mm.group(1).upper(), str(int(mm.group(2)))
            elif "control" in slug or "win-the-us-house" in slug:
                office = "control_senate" if "senate" in slug else "control_house"
            elif slug.startswith("2022-us-senate") or "murkowski" in slug:
                office = "senate"
            elif slug.startswith("2022-us-gubernatorial"):
                office = "governor"
            elif slug.startswith("2022-us-house"):
                office = "house"
            else:
                continue
            if year == 2022 and office in ("senate", "governor", "house"):
                g = m.get("groupItemTitle") or ""
                mm = re.match(r"^([A-Z]{2})-(\d+)", q)
                if mm:
                    state, district = mm.group(1), str(int(mm.group(2)))
                else:
                    mm = re.search(r" in ([A-Z][A-Za-z ]+)\?", q) or re.match(r"^([A-Z][A-Za-z ]+?) - ", g)
                    state = mm.group(1).strip() if mm else ("Alaska" if "murkowski" in slug else None)
            race_id = f"{year}|{office}|{state or 'US'}|{district or ''}"
            yesno = [o.lower() for o in outs] == ["yes", "no"]
            for i, (o, tok) in enumerate(zip(outs, toks)):
                pr = float(prices[i]) if i < len(prices) else math.nan
                res = 1 if pr >= 0.99 else (0 if pr <= 0.01 else None)
                if yesno:
                    gi = (m.get("groupItemTitle") or "").strip()
                    if "murkowski" in slug:
                        label, party = "Lisa Murkowski", "R"
                    else:
                        party = PARTY_WORD.get(gi.lower().split()[0] if gi else "", None)
                        if party is None:
                            mm = re.search(r"Will (?:a|an) (\w+)", q)
                            party = PARTY_WORD.get(mm.group(1).lower(), "O") if mm else None
                            if "another party" in q or "other" in gi.lower():
                                party = "O"
                        label = gi or q
                    if o.lower() == "no":
                        label, party = f"NOT {label}", (f"not_{party}" if party else None)
                else:
                    label = o.strip()
                    party = PARTY_WORD.get(o.strip().lower())
                    if party is None:  # 2024 house: 'NY-04 election: Gillen (D) vs. D'Esposito (R)'
                        mm = re.search(r":\s*(.+?)\s*\(([DRI])\)\s*vs\.?\s*(.+?)\s*\(([DRI])\)", q)
                        if mm:
                            party = mm.group(2) if i == 0 else mm.group(4)
                rows.append(dict(
                    year=year, office=office, state=state, district=district, race_id=race_id,
                    event_slug=slug, market_slug=m.get("slug"), question=q, outcome=label,
                    party=party, yesno_market=yesno, outcome_index=i, token_id=tok,
                    final_price=pr, resolved_outcome=res, market_volume=float(m.get("volume") or 0),
                    end_date=m.get("endDate"), closed_time=m.get("closedTime"),
                    condition_id=m.get("conditionId"), amm=bool(m.get("fpmmLive"))))
    df = pd.DataFrame(rows).drop_duplicates("token_id")
    return df


# ----------------------------------------------------------------------------- prices
def fetch_token(tok: str, year: int) -> tuple[list, list]:
    f = RAW / f"{tok[:20]}_{tok[-12:]}.json"
    if f.exists() and not REFETCH:
        d = json.loads(f.read_text())
        return d["daily"], d["hourly"]
    daily = get(f"{CLOB}/prices-history", dict(market=tok, interval="max", fidelity=1440))
    daily = daily.get("history", []) if isinstance(daily, dict) else []
    hourly: list = []
    if daily or year >= 2023:  # 2022 AMM tokens: skip hourly if daily is empty (always empty)
        start = int(datetime(year, 9, 1, tzinfo=ET).timestamp())
        end = int(datetime(year, 11, 10, tzinfo=ET).timestamp())
        s = start
        while s < end:
            e = min(s + 14 * 86400, end)
            h = get(f"{CLOB}/prices-history", dict(market=tok, startTs=s, endTs=e, fidelity=60))
            if isinstance(h, dict) and "history" in h:
                hourly += h["history"]
            s = e
    f.write_text(json.dumps({"daily": daily, "hourly": hourly}))
    return daily, hourly


GLITCH_CENTS = 0.15


def deglitch(s: pd.DataFrame, window: int) -> pd.DataFrame:
    """Drop empty-book artefacts. In thin markets the history series briefly collapses to ~0.50
    (midpoint of an empty book) or other junk for a few hours to ~1 day, then snaps back
    (e.g. many 2024 state markets on Oct 16-17 2024). Remove points more than 15c away from a
    centred rolling median (window=73 hourly points ~3 days, or 7 daily points). Sustained real
    moves survive because the median catches up; real moves that fully revert within ~1 day
    are also removed (documented caveat)."""
    med = s["p"].rolling(window, center=True, min_periods=max(3, window // 6)).median()
    return s[(s["p"] - med).abs() <= GLITCH_CENTS]


def daily_closes(daily: list, hourly: list, clean: bool = True) -> pd.Series:
    """ET daily close = last observation with timestamp <= midnight ET ending that date.
    Uses hourly data where available (Sep 1 - Nov 10), else the 00:00-UTC daily points
    (mapped to the ET date they close, i.e. ~8pm ET of the previous day)."""
    out: dict[date, float] = {}
    for src, win in ((daily, 7), (hourly, 73)):  # hourly overwrites daily within its window
        if not src:
            continue
        s = pd.DataFrame(src).drop_duplicates("t").sort_values("t").reset_index(drop=True)
        if clean:
            s = deglitch(s, win)
        ts = pd.to_datetime(s["t"], unit="s", utc=True).dt.tz_convert(ET)
        # an observation at exactly 00:00:0x ET belongs to the previous day's close
        d = (ts - pd.Timedelta(seconds=59)).dt.date
        for k, v in s.groupby(d.values)["p"].last().items():
            out[k] = float(v)
    return pd.Series(out).sort_index()


def horizon_date(year: int, h: str) -> date:
    return date(year, 10, 1) if h == "oct1" else ELECTION[year] - timedelta(days=HORIZONS[h])  # type: ignore[operator]


def price_at(closes: pd.Series, d: date) -> float:
    s = closes[closes.index <= d]
    if s.empty:
        return math.nan
    if (d - s.index[-1]).days > 3:  # stale
        return math.nan
    return float(s.iloc[-1])


# ----------------------------------------------------------------------------- analysis
def binom_rows(df: pd.DataFrame, pcol: str, sample: str, horizon: str) -> list[dict]:
    rows = []
    x = df.dropna(subset=[pcol])
    cats = pd.cut((x[pcol] * 100).clip(upper=99.999), BUCKETS, include_lowest=True, right=False)
    for b, g in x.groupby(cats, observed=False):
        n = len(g)
        mp = g[pcol].mean() if n else math.nan
        wr = g["resolved_outcome"].mean() if n else math.nan
        se = math.sqrt(mp * (1 - mp) / n) if n else math.nan  # SE under H0: calibrated
        se_emp = math.sqrt(wr * (1 - wr) / n) if n else math.nan
        rows.append(dict(sample=sample, horizon=horizon, bucket=str(b), n=n,
                         mean_price=round(mp, 4) if n else None, win_rate=round(wr, 4) if n else None,
                         diff_cents=round(100 * (wr - mp), 2) if n else None,
                         se_cents_h0=round(100 * se, 2) if n else None,
                         se_cents_empirical=round(100 * se_emp, 2) if n else None))
    return rows


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    events = discover()
    mk = parse(events)
    print(f"events kept: {len(events)}; tokens: {len(mk)}")

    # Fetch one series per market: the YES token (yes/no markets) or outcome 0 (named binaries);
    # the complementary token's price is 1 - p (same order book).
    fetch = mk[(mk.outcome_index == 0)]
    closes: dict[str, pd.Series] = {}
    closes_raw: dict[str, pd.Series] = {}
    for n, r in enumerate(fetch.itertuples()):
        daily, hourly = fetch_token(r.token_id, r.year)
        closes[r.token_id] = daily_closes(daily, hourly)
        closes_raw[r.token_id] = daily_closes(daily, hourly, clean=False)
        if n % 25 == 0:
            print(f"  fetched {n}/{len(fetch)}", flush=True)
    # complements
    for r in mk[mk.outcome_index == 1].itertuples():
        base = mk[(mk.condition_id == r.condition_id) & (mk.outcome_index == 0)].token_id
        if len(base) and base.iloc[0] in closes:
            closes[r.token_id] = 1 - closes[base.iloc[0]]
            closes_raw[r.token_id] = 1 - closes_raw[base.iloc[0]]
    mk["has_history"] = mk.token_id.map(lambda t: t in closes and len(closes[t]) > 0)
    mk["price_source"] = np.where(mk.outcome_index == 0, "clob_prices_history", "complement_1_minus_p")
    mk.to_csv(OUT / "markets.csv", index=False)

    pdx = [pd.DataFrame(dict(token_id=t, date=closes_raw[t].index,
                             price=s.reindex(closes_raw[t].index).values.round(4),
                             price_raw=closes_raw[t].values.round(4)))
           for t, s in closes.items() if len(closes_raw[t])]
    prices = pd.concat(pdx) if pdx else pd.DataFrame(columns=["token_id", "date", "price"])
    prices.to_csv(OUT / "prices_daily.csv", index=False)

    snap = mk[mk.has_history].copy()
    for h in HORIZONS:
        snap[h] = [price_at(closes[t], horizon_date(y, h)) for t, y in zip(snap.token_id, snap.year)]
    snap["election_day"] = snap.year.map(lambda y: ELECTION[y].isoformat())
    cols = ["year", "office", "state", "district", "race_id", "outcome", "party", "token_id",
            "market_volume", "resolved_outcome"] + list(HORIZONS) + ["election_day"]
    snap[cols].to_csv(OUT / "snapshots.csv", index=False)

    # ---- samples
    # Primary: ONE token per race = the Republican candidate's "wins" contract (R YES token in the
    # 2024 D/R/Other market sets; 'Republican' outcome in named binaries; Murkowski YES for AK-22).
    # Picking by party (not by price) avoids selection on price and avoids double counting.
    races = snap[snap.office.isin(["senate", "governor", "house"])]
    one = races[(races.party == "R")].sort_values("market_volume", ascending=False)
    one = one.drop_duplicates("race_id")
    # Secondary: every "YES"-type token (D, R, Other separate markets in 2024; both sides of named
    # binaries). Double counts races (complements are mirror images) -> SEs understated ~sqrt(2-3).
    allyes = races[~races.party.astype(str).str.startswith("not_")]
    ctrl = snap[snap.office.str.startswith("control")]

    rel, scores, vol, drift = [], [], [], []
    for name, smp in [("one_per_race_R_side", one), ("all_yes_tokens_double_counted", allyes),
                      ("one_per_race_plus_control", pd.concat([one, ctrl[ctrl.party == "R"]]))]:
        for h in HORIZONS:
            rel += binom_rows(smp, h, name, h)
            x = smp.dropna(subset=[h])
            p = x[h].clip(1e-3, 1 - 1e-3)
            y = x.resolved_outcome.astype(float)
            scores.append(dict(sample=name, horizon=h, n=len(x),
                               brier=round(float(((x[h] - y) ** 2).mean()), 5),
                               log_loss=round(float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), 5),
                               brier_coinflip=0.25,
                               n_favorite_lost=int(((x[h] > 0.5) != (y > 0.5)).sum())))
    # ---- volatility (Oct 1 -> T-1 close) and drift, primary sample
    for label, cmap in (("clean", closes), ("raw", closes_raw)):
      for r in one.itertuples():
        s = cmap[r.token_id]
        y0 = r.year
        s = s[(s.index >= date(y0, 10, 1)) & (s.index <= horizon_date(y0, "T-1"))]
        if len(s) < 5:
            continue
        p = s.values
        lg = np.log(np.clip(p, 0.005, 0.995) / (1 - np.clip(p, 0.005, 0.995)))
        for i in range(1, len(p)):
            vol.append(dict(series=label, token_id=r.token_id, prev=p[i - 1], dp=p[i] - p[i - 1], dlogit=lg[i] - lg[i - 1]))
    v = pd.DataFrame(vol)
    vrows = []
    for label, v in (v.groupby("series") if len(v) else []):
        cats = pd.cut((v.prev * 100).clip(upper=99.999), VOL_BUCKETS, include_lowest=True, right=False)
        for b, g in v.groupby(cats, observed=False):
            vrows.append(dict(table=f"daily_vol_by_prev_price_{label}", bucket=str(b), n_days=len(g),
                              n_tokens=g.token_id.nunique(),
                              sd_dp_cents=round(100 * g.dp.std(), 3), mean_abs_dp_cents=round(100 * g.dp.abs().mean(), 3),
                              p95_abs_dp_cents=round(100 * g.dp.abs().quantile(0.95), 3) if len(g) else None,
                              sd_dlogit=round(g.dlogit.std(), 4)))
        vrows.append(dict(table=f"daily_vol_by_prev_price_{label}", bucket="ALL", n_days=len(v), n_tokens=v.token_id.nunique(),
                          sd_dp_cents=round(100 * v.dp.std(), 3), mean_abs_dp_cents=round(100 * v.dp.abs().mean(), 3),
                          p95_abs_dp_cents=round(100 * v.dp.abs().quantile(0.95), 3), sd_dlogit=round(v.dlogit.std(), 4)))
    d = one.dropna(subset=["oct1", "T-1"]).copy()
    d["toward"] = (d["T-1"] - d["oct1"]) * (2 * d.resolved_outcome - 1)
    d["toward_T35_T1"] = (d["T-1"] - d["T-35"]) * (2 * d.resolved_outcome - 1)
    cats = pd.cut((d.oct1 * 100).clip(upper=99.999), [0, 10, 25, 40, 60, 75, 90, 100], include_lowest=True, right=False)
    for b, g in list(d.groupby(cats, observed=False)) + [("ALL", d)]:
        n = len(g)
        vrows.append(dict(table="drift_oct1_to_T-1_toward_outcome", bucket=str(b), n_tokens=n,
                          mean_toward_cents=round(100 * g.toward.mean(), 2) if n else None,
                          se_cents=round(100 * g.toward.std() / math.sqrt(n), 2) if n > 1 else None,
                          median_toward_cents=round(100 * g.toward.median(), 2) if n else None,
                          mean_abs_change_cents=round(100 * (g["T-1"] - g.oct1).abs().mean(), 2) if n else None))
    pd.DataFrame(rel).to_csv(OUT / "reliability_polymarket.csv", index=False)
    pd.DataFrame(scores).to_csv(OUT / "scores_polymarket.csv", index=False)
    pd.DataFrame(vrows).to_csv(OUT / "volatility_polymarket.csv", index=False)

    # 2024: do separate D / R / Other YES markets sum to 1? (consistency of non-complementary books)
    s24 = snap[(snap.year == 2024) & snap.yesno_market & ~snap.party.astype(str).str.startswith("not_")
               & snap.office.isin(["senate", "governor"])]
    sums = s24.groupby("race_id")[list(HORIZONS)].sum(min_count=2)
    sums.to_csv(OUT / "dro_sum_check_2024.csv")
    print(pd.DataFrame(scores).to_string())
    print(pd.DataFrame(vrows).to_string())
    print("D+R+O YES sums 2024 (mean/sd by horizon):\n", sums.describe().loc[["count", "mean", "std", "min", "max"]])


if __name__ == "__main__":
    main()
