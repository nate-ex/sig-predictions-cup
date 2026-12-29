"""Keep manual deep buckets on the thinnest longshot books (Nate 10-02 ~11:40 ET).

Runs NEXT TO the app (stdlib only, no restart): every ``INTERVAL_S`` it reads the live
thinness table from the control API and syncs manual buckets through ``/bucket/manual``.
Every order still goes through the bucket bot and the risk manager; this script only
decides where the manual buckets should sit.

    python3 infra/thin_sync.py            # loop
    python3 infra/thin_sync.py --once     # one pass
    python3 infra/thin_sync.py --dry-run  # print the plan, change nothing
    python3 infra/thin_sync.py --resize-frac 0.5   # resize only past a 50% cash move

Target buyer: about ``BUYER`` dollars (Nate expects ~40k purchases). On each of the
``TOP_N`` books where such a buyer pushes the price furthest, three rungs: one tick in
front of where $25k runs out, halfway to where the buyer runs out, and one tick in front
of that. Each market is sized at about all of our cash, with no cap on the plan's total:
SIG has no balance-based cap on resting limit orders; when one fills, SIG cancels the
others it can no longer fund (account owner, 10-02).

Writes (10-02 PM: every catch or sale moved cash, so every pass deleted and re-added
every rung, burning the account's 24 writes/min): a rung is resized only when cash has
moved more than ``RESIZE_FRAC`` (30%, ``--resize-frac``) since it was sized (its note
records that cash), and repriced only past ``REPRICE_TICKS``. Rungs that disappeared
from the list are re-added in priority order (market rank, then the rung's weight)
without touching the others. A rung that is still listed but not resting (SIG cancelled
it) is left to the bucket bot, which re-places it. At most ``MAX_OPS`` changes a pass,
taken a whole market at a time in rank order (new rungs, then the old ones they replace).
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any

API = "http://127.0.0.1:8787"
DASH = "http://127.0.0.1:8080"
TAG = "auto-thin"
BUYER = 40_000.0
TOP_N = 10  # Nate 10-02 ~13:00 ET: only the 10 most profitable books (was 20)
KEEP_RANK = 13  # hysteresis: a market keeps its buckets until it drops below this rank
MAX_FAIR = 0.10  # longshots only: a market buy of YES is paid almost entirely above fair
MIN_CONF = 0.70  # same floor the bucket bot applies to the fair value
MIN_THROUGH = 0.12  # rung at least this far above fair
REPRICE_TICKS = 6  # leave a rung alone unless its price is off by more than this (3 pts)
TICK = 0.005
WEIGHTS = (0.40, 0.35, 0.25)
# SIG cancels a new order when what we already rest on that exchange plus the order goes
# much past our cash (10-02 afternoon: fine up to ~1.0x cash, mostly refused above), so a
# market's rungs total a bit under cash.
MARKET_CASH_FRAC = 0.85
MAX_OPS = 8  # adds + deletes per pass (the account has 24 writes a minute for everything)
MAX_ADDS = 5  # new rungs per pass
# Resize a rung only when cash has moved more than this since it was sized (10-02 PM:
# 0.15 of the rung's cost meant every catch or sale resized every rung).
RESIZE_FRAC = 0.30
SIZED_RE = re.compile(r"sized at cash (\d+(?:\.\d+)?)")
INTERVAL_S = 180.0  # 10-02 12:55 ET: at 60 s the churn used ~20 of 24 writes/min
TTL_H = 12
# Markets this script leaves alone (hand-placed ladders live there): ``--skip 963,870``.
SKIP: set[str] = set()


def call(path: str, body: Any = None, method: str = "GET", base: str = API) -> Any:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return {"ok": False, "http": e.code, "body": e.read().decode()[:300]}


def tick(p: float) -> float:
    return round(round(p / TICK) * TICK, 3)


def plan(rows: list[dict[str, Any]], cash: float,
         held: set[str]) -> dict[str, list[dict[str, Any]]]:
    """exchange_id -> wanted rungs [{price (NO price), yes, cost}] for the kept markets."""
    scored = []
    for r in rows:
        f = float(r["fair"])
        if str(r["exchange_id"]) in SKIP:
            continue
        if not (r.get("verified") and r.get("fair_fresh") and f <= MAX_FAIR
                and float(r.get("confidence") or 0) >= MIN_CONF):
            continue
        o = r["buy"]["orders"]
        if o["50000"]["exhausted"]:
            continue
        l25, l50 = float(o["25000"]["last"]), float(o["50000"]["last"])
        reach = l25 + (l50 - l25) * (BUYER - 25_000.0) / 25_000.0
        if reach - f < MIN_THROUGH + 0.03:
            continue
        scored.append((reach - f, r, l25, reach))
    scored.sort(key=lambda x: -x[0])
    out: dict[str, list[dict[str, Any]]] = {}
    for rank, (_, r, l25, reach) in enumerate(scored):
        ex = str(r["exchange_id"])
        if not (rank < TOP_N or (rank < KEEP_RANK and ex in held)):
            continue
        if len(out) >= TOP_N:
            break
        f = float(r["fair"])
        ys: dict[float, float] = {}
        for yp, w in zip((tick(l25 - TICK), tick((l25 + reach) / 2), tick(reach - TICK)),
                         WEIGHTS, strict=True):
            if yp - f >= MIN_THROUGH and yp < 0.99:
                ys[yp] = ys.get(yp, 0.0) + w
        tot = sum(ys.values())
        if tot <= 0:
            continue
        budget = MARKET_CASH_FRAC * cash
        out[ex] = [{"yes": yp, "price": round(1.0 - yp, 3), "cost": round(budget * w / tot),
                    "w": w / tot}
                   for yp, w in sorted(ys.items())]
    return out


def sized_cash(b: dict[str, Any]) -> float | None:
    """The cash a rung was sized at (from its note), None for rungs made before 10-02 PM."""
    m = SIZED_RE.search(b.get("note") or "")
    return float(m.group(1)) if m else None


def size_ok(b: dict[str, Any], w: dict[str, Any], cash: float) -> bool:
    """Keep the rung's size unless cash moved more than ``RESIZE_FRAC`` since it was sized
    (older rungs without that note: its cost vs the wanted cost, same tolerance)."""
    was = sized_cash(b)
    if was is not None and was > 0:
        return abs(cash - was) <= RESIZE_FRAC * was
    have = float(b.get("cost") or 0.0)
    return abs(float(w["cost"]) - have) <= RESIZE_FRAC * max(have, 1.0)


def diff(ours: list[dict[str, Any]], want: dict[str, list[dict[str, Any]]], cash: float
         ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(deletes, adds) for this pass, at most ``MAX_OPS`` (``MAX_ADDS`` adds). Existing
    rungs that still fit (price within ``REPRICE_TICKS``, size per ``size_ok``) are kept;
    missing rungs are added in priority order (market rank = ``want`` order, then the
    rung's weight); a market's changes are taken together (adds first, then the rungs
    they replace), markets nobody wants any more first."""
    taken: set[tuple[str, int]] = set()
    stale: dict[str, list[dict[str, Any]]] = {}
    for b in ours:
        ex = str(b["exchange_id"])
        rungs = want.get(ex, [])
        match = next((i for i, w in enumerate(rungs) if (ex, i) not in taken
                      and abs(w["price"] - float(b["price"])) <= REPRICE_TICKS * TICK + 1e-9
                      and size_ok(b, w, cash)), None)
        if match is not None and b.get("side") == "no":
            taken.add((ex, match))
        elif float(b.get("filled_qty") or 0) <= 0 or ex not in want:
            stale.setdefault(ex, []).append(b)
    groups: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = [
        ([], dels) for ex, dels in stale.items() if ex not in want]
    for ex, rungs in want.items():
        missing = sorted((w for i, w in enumerate(rungs) if (ex, i) not in taken),
                         key=lambda w: -float(w.get("w", 0.0)))
        adds = [{"exchange_id": ex, "catch_side": "no", "price": w["price"],
                 "cost": w["cost"], "ttl_h": TTL_H,
                 "note": (f"{TAG}: sell YES at {w['yes']} for a ${BUYER:,.0f} buyer; "
                          f"sized at cash {cash:.0f}")}
                for w in missing]
        if adds or stale.get(ex):
            groups.append((adds, stale.get(ex, [])))
    deletes: list[dict[str, Any]] = []
    out_adds: list[dict[str, Any]] = []
    for adds, dels in groups:
        room = MAX_OPS - len(deletes) - len(out_adds)
        add_room = MAX_ADDS - len(out_adds)
        if len(adds) + len(dels) <= room and len(adds) <= add_room:
            out_adds.extend(adds)
            deletes.extend(dels)
            continue
        # Does not fit. Pure (re-)adds: as many as fit, heaviest first. A replacement
        # waits for the next pass unless it is the first change (never split old/new).
        if not dels or not (deletes or out_adds):
            adds = adds[:max(0, min(add_room, room))]
            out_adds.extend(adds)
            deletes.extend(dels[:max(0, room - len(adds))])
        break  # strict priority: later markets wait for the next pass
    return deletes, out_adds


def keep_on_refusal(deletes: list[dict[str, Any]], adds: list[dict[str, Any]],
                    res: Any) -> list[dict[str, Any]]:
    """Drop the deletes of markets that were getting new rungs none of which was added."""
    added = {str(r.get("exchange_id")) for r in (res.get("added") or [])
             if isinstance(r, dict)} if isinstance(res, dict) else set()
    refused = {str(a["exchange_id"]) for a in adds} - added
    return [b for b in deletes if str(b["exchange_id"]) not in refused]


def sync(dry: bool = False) -> str:
    thin = call("/thinness")
    snap = call("/api/snapshot", base=DASH)
    cash = float((snap.get("money") or {}).get("cash") or 0.0)
    if not thin.get("rows") or cash < 1_000:
        return f"skip: rows={len(thin.get('rows') or [])} cash={cash:.0f}"
    man = call("/bucket/manual")
    cur = man.get("buckets") if isinstance(man, dict) else man
    ours = [b for b in (cur or [])
            if TAG in (b.get("note") or "") or "thin book" in (b.get("note") or "")]
    held = {str(b["exchange_id"]) for b in ours}
    want = plan(thin["rows"], cash, held)
    deletes, adds = diff(ours, want, cash)
    if dry:
        return (f"DRY cash={cash:.0f} markets={len(want)} keep={len(ours) - len(deletes)} "
                f"delete={[(b['exchange_id'], b['price']) for b in deletes]} "
                f"add={[(a['exchange_id'], a['price'], a['cost']) for a in adds]}")
    # New rungs first, then removals, so a market is never left empty mid-change (the
    # bot sends the cancels before the new orders anyway). A market whose new rungs were
    # all refused keeps its old ones.
    res: dict[str, Any] = (call("/bucket/manual", adds, method="POST") if adds
                           else {"ok": True, "added": []})
    deletes = keep_on_refusal(deletes, adds, res)
    for b in deletes:
        call(f"/bucket/manual/{b['id']}", method="DELETE")
    return (f"cash={cash:.0f} markets={len(want)} kept={len(ours) - len(deletes)} "
            f"deleted={len(deletes)} added={len(res.get('added') or [])} "
            f"rejected={json.dumps(res.get('rejected') or res.get('body') or [])[:200]}")


def main() -> None:
    dry, once = "--dry-run" in sys.argv, "--once" in sys.argv
    if "--skip" in sys.argv:
        SKIP.update(x for x in sys.argv[sys.argv.index("--skip") + 1].split(",") if x)
    if "--resize-frac" in sys.argv:
        global RESIZE_FRAC
        RESIZE_FRAC = float(sys.argv[sys.argv.index("--resize-frac") + 1])
    while True:
        try:
            msg = sync(dry)
        except Exception as exc:  # never die: the app may be restarting
            msg = f"error: {exc!r}"
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, flush=True)
        if dry or once:
            return
        time.sleep(INTERVAL_S)


if __name__ == "__main__":
    main()
