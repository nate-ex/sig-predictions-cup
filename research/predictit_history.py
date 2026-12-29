"""Pull historical PredictIt 2018/2020/2022(/2024) race-winner markets (public endpoints only).

Market discovery: PredictIt has no public list of closed markets, and the metadata API
(api/marketdata/markets/{id}) is limited to 20 requests/minute, so brute-force ID scanning is
too slow. Instead we enumerate market IDs + title slugs from the Internet Archive CDX index:
  http://web.archive.org/cdx/search/cdx?url=predictit.org/markets/detail/*&fl=original&collapse=urlkey
(coverage is incomplete: only markets whose page was ever archived).

Prices: GET https://www.predictit.org/Resource/DownloadMarketChartData?marketid={id}&timespan=90d
  -> CSV of daily OHLC *trade* prices + volume per contract for the last 90 days of the market's
     life (longer timespans return nothing). No bid/ask history.
Outcome: last daily close of each contract in the chart (>=0.90 -> 1, <=0.10 -> 0, else dropped).

Outputs to data/research/predictit/: markets.csv, prices_daily.csv, snapshots.csv
usage: python research/predictit_history.py
"""
from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "research" / "predictit"
RAW = OUT / "raw"
CH = RAW / "charts"
CH.mkdir(parents=True, exist_ok=True)
H = {"User-Agent": "Mozilla/5.0 (research)"}
ELECTION_DAY = {2018: "2018-11-06", 2020: "2020-11-03", 2022: "2022-11-08", 2024: "2024-11-05"}
CDX = "http://web.archive.org/cdx/search/cdx"
DELAY = 3.2  # API allows ~20 req/min (X-Rate-Limit-Limit-Minute: 20)

KEEP_RE = re.compile(r"^(Which party will (win|control)|Who will win the 20\d\d .*(Senate|House|gubernatorial|governor)|Will .* (be re ?elected|win))", re.I)
DROP_RE = re.compile(r"primary|nominat|runoff|margin|turnout|popular|seats|mayor|state senate|state house|legislat|attorney|secretary|"
                     r"Electoral College|delegat|caucus|\bby\b|county|vote share|Nobel|House special|special election in (?!Georgia)|"
                     r"Speaker|majority leader", re.I)

STATE_NAMES = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
    "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID",
    "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
    "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY", "North Carolina": "NC",
    "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX",
    "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
    "Wisconsin": "WI", "Wyoming": "WY",
}
ABBR = set(STATE_NAMES.values())


def wayback_ids() -> dict[int, str]:
    cache = RAW / "wayback_id_names.json"
    if cache.exists():
        return {int(k): v for k, v in json.loads(cache.read_text()).items()}
    txt = httpx.get(CDX, params={"url": "predictit.org/markets/detail/*", "fl": "original", "collapse": "urlkey",
                                 "limit": 200000}, timeout=300).text
    (RAW / "wayback_cdx_urls.txt").write_text(txt)
    ids: dict[int, str] = {}
    for line in txt.splitlines():
        m = re.search(r'/markets/detail/(\d+)/([^/?#%"\.,\s]+)', line)
        if m:
            s, i = m.group(2).replace("-", " "), int(m.group(1))
            if len(s) > len(ids.get(i, "")):
                ids[i] = s
    cache.write_text(json.dumps(ids))
    return ids


def classify(name: str) -> dict | None:
    ym = re.search(r"20(18|20|22|24)", name)
    if not ym or not KEEP_RE.search(name) or DROP_RE.search(name):
        return None
    year = int(ym.group(0))
    if re.search(r"control", name, re.I):
        office = "Control"
    elif re.search(r"House|district|Congress", name, re.I):
        office = "House"
    elif re.search(r"Senate", name, re.I):
        office = "Senate"
    elif re.search(r"gubernatorial|governor", name, re.I):
        office = "Governor"
    elif re.search(r"presiden", name, re.I):
        office = "President"
    else:
        return None
    state = ""
    for s, ab in sorted(STATE_NAMES.items(), key=lambda x: -len(x[0])):
        if re.search(rf"\b{s}\b", name):
            state = ab
            break
    if not state:
        m = re.search(r"\b([A-Z]{2})(?:'s|s)?\b", name)
        if m and m.group(1) in ABBR:
            state = m.group(1)
    dist = ""
    m2 = re.search(r"(\d{1,2})(st|nd|rd|th) (congressional )?district", name, re.I)
    if m2:
        dist = m2.group(1)
    m3 = re.search(r"\b([A-Z]{2})(\d{1,2})\b", name)
    if m3 and m3.group(1) in ABBR:
        state, dist = m3.group(1), m3.group(2)
    if re.search(r"at large", name, re.I):
        dist = "AL"
    if office == "Control":
        state = "US"
    return dict(year=year, office=office, state=state, district=dist)


def fetch_chart(mid: int) -> str:
    f = CH / f"{mid}.csv"
    if f.exists() and f.stat().st_size > 0:
        return f.read_text()
    for k in range(6):
        try:
            r = httpx.get("https://www.predictit.org/Resource/DownloadMarketChartData",
                          params={"marketid": mid, "timespan": "90d"}, headers=H, timeout=30)
        except httpx.HTTPError:
            time.sleep(10 * (k + 1))
            continue
        time.sleep(DELAY)
        if r.status_code == 200:
            f.write_text(r.text)
            return r.text
        if r.status_code in (429, 403, 503):
            print("  throttled", mid, r.status_code, flush=True)
            time.sleep(int(r.headers.get("retry-after", "20")) + 20 + 20 * k)
            continue
        break
    f.write_text("")
    return ""


def money(x):
    try:
        return float(str(x).replace("$", ""))
    except ValueError:
        return None


def main() -> None:
    ids = wayback_ids()
    sel = {i: (n, c) for i, n in ids.items() if (c := classify(n))}
    print("wayback market ids", len(ids), "race-winner markets", len(sel))
    mrows, prows = [], []
    for k, (mid, (name, c)) in enumerate(sorted(sel.items())):
        txt = fetch_chart(mid)
        if not txt.startswith("ContractName"):
            continue
        df = pd.read_csv(io.StringIO(txt))
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df.Date, format="%m/%d/%Y %I:%M:%S %p")
        df["close"] = df.CloseSharePrice.map(money)
        for cname, g in df.groupby("ContractName"):
            g = g.sort_values("date")
            fp = g.close.iloc[-1]
            res = 1 if fp >= 0.9 else 0 if fp <= 0.1 else None
            tk = f"PI{mid}-{re.sub(r'[^A-Za-z0-9]', '', str(cname))[:20]}"
            mrows.append(dict(c, market_id=mid, market_name=name, candidate=cname, ticker=tk, event_ticker=f"PI{mid}",
                              final_price=fp, last_date=g.date.iloc[-1].date(), first_date=g.date.iloc[0].date(),
                              result=res, volume_90d=g.TradeVolume.sum()))
            for _, r in g.iterrows():
                prows.append(dict(ticker=tk, date=r.date.strftime("%Y-%m-%d"), yes_bid=None, yes_ask=None, mid=None,
                                  last=r.close, volume=r.TradeVolume))
        if k % 50 == 0:
            print(k, mid, name)
    mdf, pdf = pd.DataFrame(mrows), pd.DataFrame(prows)
    mdf.to_csv(OUT / "markets.csv", index=False)
    pdf.to_csv(OUT / "prices_daily.csv", index=False)
    print("contracts", len(mdf), "unresolved(dropped)", int(mdf.result.isna().sum()))
    print(mdf.groupby(["year", "office"]).agg(contracts=("ticker", "size"), markets=("market_id", "nunique")))
    snaps(mdf[mdf.result.notna()], pdf).to_csv(OUT / "snapshots.csv", index=False)


def snaps(mdf: pd.DataFrame, pdf: pd.DataFrame) -> pd.DataFrame:
    pdf = pdf.copy()
    pdf["date"] = pd.to_datetime(pdf.date)
    by = {t: g.sort_values("date") for t, g in pdf.groupby("ticker")}
    out = []
    for _, m in mdf.iterrows():
        g = by.get(m.ticker)
        if g is None:
            continue
        ed = pd.Timestamp(ELECTION_DAY[int(m.year)])
        hz = {"Oct1": pd.Timestamp(f"{int(m.year)}-10-01"), "T-35": ed - pd.Timedelta(days=35),
              "T-14": ed - pd.Timedelta(days=14), "T-7": ed - pd.Timedelta(days=7), "T-1": ed - pd.Timedelta(days=1)}
        for h, d in hz.items():
            gg = g[g.date <= d]
            if gg.empty:  # chart window (last 90 days of market) starts after the target date
                continue
            r = gg.iloc[-1]
            out.append(dict(ticker=m.ticker, event_ticker=m.event_ticker, year=int(m.year), office=m.office,
                            state=m.state, horizon=h, date=r.date.date(), stale=(d - r.date).days > 3, mid=None,
                            last=r["last"], yes_bid=None, yes_ask=None, spread=None,
                            volume_to_date=gg.volume.sum(), result=int(m.result)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    main()
