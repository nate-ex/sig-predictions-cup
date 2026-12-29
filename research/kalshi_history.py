"""Pull settled 2022/2024 US election markets from Kalshi public REST + daily candles.

Public endpoints only (no auth):
  GET /series?category=Elections|Politics
  GET /events?series_ticker=...
  GET /historical/markets?event_ticker=...   (archived markets; fallback /markets?event_ticker=)
  GET /historical/markets/{ticker}/candlesticks?period_interval=1440 (fallback live
      /series/{s}/markets/{t}/candlesticks)

Outputs to data/research/kalshi/: markets.csv, prices_daily.csv, snapshots.csv
Run analysis with research/calib_analysis.py.
"""
from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

B = "https://api.elections.kalshi.com/trade-api/v2"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "research" / "kalshi"
RAW = OUT / "raw"
RAW.mkdir(parents=True, exist_ok=True)
SEM = asyncio.Semaphore(4)
_RL = {"next": 0.0}
RATE = 6.0  # requests/second (public API returns 429 above ~10/s)
FAILED: list[str] = []


async def _throttle() -> None:
    loop = asyncio.get_running_loop()
    now = loop.time()
    wait = max(0.0, _RL["next"] - now)
    _RL["next"] = max(now, _RL["next"]) + 1.0 / RATE
    if wait:
        await asyncio.sleep(wait)
ELECTION_DAY = {2024: "2024-11-05", 2022: "2022-11-08"}

SERIES_RE = re.compile(r"SENATE|HOUSE|GOV(?!SHUT)|PRESPARTY|^PRES$|^CONTROL[HS]$|^POWER$|SWEEP24")
EXCLUDE_RE = re.compile(r"nomin|primary|runoff|special|speaker|leader|minority|majority leader|turnout|margin|seats|combo|state senate|state house|lieutenant", re.I)


async def get(client: httpx.AsyncClient, path: str, params: dict | None = None) -> dict:
    for attempt in range(10):
        async with SEM:
            await _throttle()
            try:
                r = await client.get(B + path, params=params, timeout=60)
            except httpx.HTTPError:
                await asyncio.sleep(2 * (attempt + 1))
                continue
        if r.status_code == 429:
            await asyncio.sleep(2 + 2 * attempt)
            continue
        if r.status_code == 404:
            return {}
        if r.status_code >= 500:
            await asyncio.sleep(2 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    FAILED.append(f"{path} {params}")
    return {}


async def paged(client, path, params, key):
    out, cursor = [], None
    while True:
        p = dict(params, limit=200)
        if cursor:
            p["cursor"] = cursor
        d = await get(client, path, p)
        out += d.get(key) or []
        cursor = d.get("cursor")
        if not cursor:
            return out


def year_of(ev: dict) -> int | None:
    et = ev.get("event_ticker", "")
    if re.search(r"(-(20)?24|SWEEP24)$", et):
        return 2024
    if re.search(r"-(20)?22$", et):
        return 2022
    return None


def office_of(series: str, ev: dict) -> str:
    comp = ((ev.get("product_metadata") or {}).get("competition") or "")
    s = series.upper()
    if s in ("CONTROLH", "CONTROLS", "POWER") or "control" in ev.get("title", "").lower():
        return "Control"
    if s.startswith("PRES"):
        return "President"
    if "SENATE" in s or comp == "Senate":
        return "Senate"
    if "HOUSE" in s or comp == "House":
        return "House"
    if "GOV" in s or comp == "Governor":
        return "Governor"
    return comp or "Other"


STATES = set("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split())


def state_district(series: str) -> tuple[str, str]:
    s = series.upper().replace("-", "")
    m = re.match(r"^(?:KX)?(?:SENATEPARTY|SENATE|HOUSE|GOVPARTY|GOV|PRESPARTYSTATE|PRESPARTY)([A-Z]{2})(\d+|AL)?[A-Z]?$", s)
    if m and m.group(1) in STATES:
        return m.group(1), (m.group(2) or "")
    return "", ""


async def discover(client) -> list[dict]:
    cache = RAW / "markets_raw.json"
    if cache.exists():
        return json.loads(cache.read_text())
    series: dict[str, dict] = {}
    for cat in ("Elections", "Politics"):
        d = await get(client, "/series", {"category": cat})
        for s in d.get("series") or []:
            series[s["ticker"]] = s
    sel = [t for t in series if SERIES_RE.search(t)]
    print("candidate series", len(sel))
    evs_lists = await asyncio.gather(*[paged(client, "/events", {"series_ticker": t}, "events") for t in sel])
    events = []
    for t, evs in zip(sel, evs_lists):
        for ev in evs:
            y = year_of(ev)
            if y is None:
                continue
            if EXCLUDE_RE.search(f"{ev.get('title','')} {ev.get('sub_title','')} {series[t].get('title','')}"):
                continue
            events.append((t, y, ev))
    print("candidate events", len(events))

    async def mk(t, y, ev):
        ms = await paged(client, "/historical/markets", {"event_ticker": ev["event_ticker"]}, "markets")
        if not ms:
            ms = await paged(client, "/markets", {"event_ticker": ev["event_ticker"]}, "markets")
        return [dict(m, _series=t, _year=y, _event=ev) for m in ms]

    res = await asyncio.gather(*[mk(*e) for e in events])
    markets = [m for r in res for m in r]
    cache.write_text(json.dumps(markets))
    return markets


async def candles(client, m) -> list[dict]:
    t = m["ticker"]
    f = RAW / "candles" / f"{t}.json"
    if f.exists():
        return json.loads(f.read_text())
    f.parent.mkdir(exist_ok=True)
    start = int(datetime.fromisoformat(m["open_time"].replace("Z", "+00:00")).timestamp()) - 86400
    end = int(datetime.fromisoformat(m["close_time"].replace("Z", "+00:00")).timestamp()) + 86400
    end = min(end, start + 86400 * 4900)
    d = await get(client, f"/historical/markets/{t}/candlesticks", {"start_ts": start, "end_ts": end, "period_interval": 1440})
    cs = d.get("candlesticks") or []
    if not cs:
        d = await get(client, f"/series/{m['_series']}/markets/{t}/candlesticks", {"start_ts": start, "end_ts": end, "period_interval": 1440})
        cs = d.get("candlesticks") or []
    f.write_text(json.dumps(cs))
    return cs


def fnum(x):
    if x is None:
        return None
    if isinstance(x, dict):
        x = x.get("close_dollars", x.get("close"))
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v


def norm_price(v):
    # historical endpoint returns dollars (0-1); live endpoint may return cents
    if v is None:
        return None
    return v / 100 if v > 1.0001 else v


async def main():
    async with httpx.AsyncClient(headers={"User-Agent": "research"}) as client:
        markets = await discover(client)
        markets = [m for m in markets if m.get("result") in ("yes", "no")]
        print("settled markets", len(markets))
        css = await asyncio.gather(*[candles(client, m) for m in markets])

    mrows, prows = [], []
    for m, cs in zip(markets, css):
        cstrike = m.get("custom_strike") or {}
        st, dist = state_district(m["_series"])
        mrows.append(dict(
            year=m["_year"], office=office_of(m["_series"], m["_event"]), state=st, district=dist,
            party=cstrike.get("Party", ""), candidate=cstrike.get("Candidate", m.get("yes_sub_title", "")),
            ticker=m["ticker"], event_ticker=m["event_ticker"], series=m["_series"], title=m.get("title", ""),
            result=1 if m["result"] == "yes" else 0, volume=fnum(m.get("volume_fp") or m.get("volume")),
            open_time=m.get("open_time"), close_time=m.get("close_time"),
        ))
        for c in cs:
            yb = norm_price(fnum(c.get("yes_bid")))
            ya = norm_price(fnum(c.get("yes_ask")))
            last = norm_price(fnum(c.get("price")))
            prows.append(dict(
                ticker=m["ticker"],
                date=datetime.fromtimestamp(c["end_period_ts"] - 5 * 3600, tz=timezone.utc).strftime("%Y-%m-%d"),  # ET trading day
                yes_bid=yb, yes_ask=ya,
                mid=(yb + ya) / 2 if yb is not None and ya is not None else None,
                last=last, volume=fnum(c.get("volume_fp") or c.get("volume")),
                open_interest=fnum(c.get("open_interest_fp") or c.get("open_interest")),
            ))
    if FAILED:
        print("FAILED requests:", len(FAILED), FAILED[:5])
    mdf = pd.DataFrame(mrows)
    pdf = pd.DataFrame(prows)
    mdf.to_csv(OUT / "markets.csv", index=False)
    pdf.to_csv(OUT / "prices_daily.csv", index=False)
    print(mdf.groupby(["year", "office"]).size())
    build_snapshots(mdf, pdf).to_csv(OUT / "snapshots.csv", index=False)


def build_snapshots(mdf: pd.DataFrame, pdf: pd.DataFrame) -> pd.DataFrame:
    """Price at horizon = last daily candle on or before target date (candle end ~ 00:00 ET next day)."""
    pdf = pdf.copy()
    pdf["date"] = pd.to_datetime(pdf["date"])
    out = []
    by = {t: g.sort_values("date") for t, g in pdf.groupby("ticker")}
    for _, m in mdf.iterrows():
        g = by.get(m.ticker)
        if g is None:
            continue
        ed = pd.Timestamp(ELECTION_DAY[m.year])
        hz = {"Oct1": pd.Timestamp(f"{m.year}-10-01"), "T-35": ed - pd.Timedelta(days=35),
              "T-14": ed - pd.Timedelta(days=14), "T-7": ed - pd.Timedelta(days=7), "T-1": ed - pd.Timedelta(days=1)}
        for h, d in hz.items():
            gg = g[g.date <= d]
            if gg.empty:
                continue
            r = gg.iloc[-1]
            if (d - r.date).days > 3:
                stale = True
            else:
                stale = False
            mid = r["mid"]
            spread = r.yes_ask - r.yes_bid if pd.notna(r.yes_ask) and pd.notna(r.yes_bid) else None
            # degenerate quotes (no bid or no ask) -> use last
            if spread is not None and spread > 0.3:
                mid = None
            out.append(dict(ticker=m.ticker, event_ticker=m.event_ticker, year=m.year, office=m.office, state=m.state, horizon=h,
                            date=r.date.date(), stale=stale, mid=mid, last=r["last"], yes_bid=r.yes_bid,
                            yes_ask=r.yes_ask, spread=spread, volume_to_date=gg.volume.sum(),
                            result=m.result))
    return pd.DataFrame(out)


if __name__ == "__main__":
    asyncio.run(main())
