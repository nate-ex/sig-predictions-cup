"""Both-sided full-cash catch ladders on the hottest books (Nate 10-05 ~17:00 ET, idea 1).

Runs NEXT TO the app (stdlib only, no restart), like ``thin_sync.py``: every
``INTERVAL_S`` it reads the live thinness table from the control API and syncs manual
buckets through ``/bucket/manual``. Every order still goes through the bucket bot and the
risk manager; this script only decides where the manual buckets sit.

    python3 infra/ladder_sync.py            # loop
    python3 infra/ladder_sync.py --once     # one pass
    python3 infra/ladder_sync.py --dry-run  # print the plan, change nothing
    python3 infra/ladder_sync.py --top 30 --skip 963

Why both sides (10-05 tape, last 24 h): 27.7M traded; against our fair, 2.35M of gift on
longshots bought ABOVE fair and 1.50M on favorites sold BELOW fair (17.7M of volume, e.g.
1068: 1.26M shares at 0.86-0.95 with fair 0.985 in one minute). ``thin_sync`` only caught
the first kind. Here, per market side:

- ``catch_side="no"`` (catch a YES BUYER): we buy NO at YES prices a $25k / $50k / $100k
  buyer reaches (one tick in front), each at least ``MIN_THROUGH`` above fair.
- ``catch_side="yes"`` (catch a YES SELLER): we buy YES at YES prices a $25k / $50k /
  $100k seller reaches (one tick in front), each at least ``MIN_THROUGH`` below fair.

Within each side, markets are ranked by how far the $100k taker reaches past fair (the
two sides separately: longshot reaches are 20-45 pts, favorites 5-13, so one ranking
would leave favorites out); the top ``TOP_N`` of EACH side (hysteresis to ``KEEP_RANK``)
each get three rungs totalling ``MARKET_CASH_FRAC`` x cash.
SIG has no balance-based cap on resting orders; when one fills it cancels the others it
can no longer fund (account owner, 10-02), and the bucket bot re-places them as cash
returns. Churn rules as in ``thin_sync``: resize only past ``RESIZE_FRAC`` of cash moved,
reprice only past ``REPRICE_TICKS``, at most ``MAX_OPS`` changes a pass.

Cash (10-20): read from the control API's ``/status`` (``sweep_buckets.cash``, the bucket
bot's own live cash, ~20 ms) instead of the dashboard's ``/api/snapshot`` (~12-14 s, which
made passes fail on a slow moment). The dashboard is only a fallback, with a longer
timeout. Failed passes log ``error: <stage>: ...`` (stage = status/cash, thinness, manual,
add, delete) so the log says what broke.

Supervision (10-20, after 4.5 days with zero rungs): ``sigcup watchdog`` restarts this
script when it is not running and alerts when the log's last successful pass line
(``<ts> cash=... sides=...``) is > 10 min old; keep that line format. In loop mode it
holds a flock on ``logs/ladder_sync.lock`` so a second copy exits at once.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import IO, Any

API = "http://127.0.0.1:8787"
DASH = "http://127.0.0.1:8080"
TAG = "ladder2"
TOP_N = 15  # market sides with rungs PER SIDE (Nate 10-05: ~30 hot markets in total)
KEEP_RANK = 18  # hysteresis: a side keeps its rungs until it drops below this rank
MIN_CONF = 0.90  # only markets whose fair value we trust
MIN_THROUGH = 0.06  # every rung at least this far through fair (bot floor 0.05 + margin)
# Nate 10-06 ~00:20 ET: "we are buying too close to sig ... buy a little cheaper": every
# rung also at least this far beyond SIG's current mid (e.g. 987 was bought at 0.855 with
# the mid at 0.865), and the rungs sit where a $50k / $100k / ~$200k taker reaches.
MIN_PAST_MID = 0.04
REPRICE_TICKS = 6  # leave a rung alone unless its price is off by more than this (3 pts)
TICK = 0.005
SIZES = ("50000", "100000")  # rung 3: the 50k->100k slope extended to ~$200k
WEIGHTS = (0.35, 0.35, 0.30)
MARKET_CASH_FRAC = 0.85  # a market side's rungs total a bit under cash
MAX_OPS = 30  # adds + deletes per pass
MAX_ADDS = 30
RESIZE_FRAC = 0.30
SIZED_RE = re.compile(r"sized at cash (\d+(?:\.\d+)?)")
INTERVAL_S = 120.0
TTL_H = 12
SKIP: set[str] = set()
SIDES = ("no", "yes")
API_TIMEOUT_S = 20.0
DASH_TIMEOUT_S = 45.0  # /api/snapshot takes ~12-14 s (10-20); fallback only
LOCK_PATH = Path(__file__).resolve().parents[1] / "logs" / "ladder_sync.lock"


class StageError(Exception):
    """A pass failed at ``stage`` (logged as ``error: <stage>: <cause>``)."""

    def __init__(self, stage: str, cause: BaseException | str) -> None:
        super().__init__(f"{stage}: {cause!r}" if isinstance(cause, BaseException)
                         else f"{stage}: {cause}")


def call(path: str, body: Any = None, method: str = "GET", base: str = API,
         timeout: float = API_TIMEOUT_S) -> Any:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return {"ok": False, "http": e.code, "body": e.read().decode()[:300]}


def staged(stage: str, path: str, body: Any = None, method: str = "GET") -> Any:
    """``call`` against the control API; transport errors become ``StageError``."""
    try:
        return call(path, body, method=method)
    except Exception as exc:
        raise StageError(stage, exc) from exc


def fetch_cash() -> tuple[float, str]:
    """(cash, source). The bucket bot's live cash from ``/status``; the dashboard only
    if that is missing (bot not running / no fresh SIG balance yet)."""
    why = ""
    try:
        st = call("/status")
        sb = st.get("sweep_buckets") if isinstance(st, dict) else None
        c = sb.get("cash") if isinstance(sb, dict) else None
        if isinstance(c, (int, float)) and not isinstance(c, bool) and c > 0:
            return float(c), "status"
        why = (f"/status http {st.get('http')}" if isinstance(st, dict) and "http" in st
               else f"/status has no bucket-bot cash ({c!r})")
    except Exception as exc:
        why = f"/status: {exc!r}"
    try:
        snap = call("/api/snapshot", base=DASH, timeout=DASH_TIMEOUT_S)
        money = snap.get("money") if isinstance(snap, dict) else None
        return float((money or {}).get("cash") or 0.0), "dashboard"
    except Exception as exc:
        raise StageError("cash", f"{why}; dashboard fallback: {exc!r}") from exc


def tick(p: float) -> float:
    return round(round(p / TICK) * TICK, 3)


def eligible(r: dict[str, Any]) -> bool:
    return bool(str(r["exchange_id"]) not in SKIP and r.get("verified") and r.get("fair_fresh")
                and float(r.get("confidence") or 0) >= MIN_CONF)


def side_rungs(r: dict[str, Any], side: str) -> tuple[float, list[tuple[float, float]]] | None:
    """(score, [(YES price, weight)]) for one market side, None if not worth a ladder.
    ``side`` is the side WE BUY: "no" catches YES buyers (book "buy"), "yes" catches YES
    sellers (book "sell")."""
    f = float(r["fair"])
    book = r["buy" if side == "no" else "sell"]
    o = book.get("orders") or {}
    if any(k not in o for k in SIZES) or o["50000"].get("exhausted"):
        return None
    l50, l100 = (float(o[k]["last"]) for k in SIZES)
    reach = [l50, l100, min(max(l100 + (l100 - l50), 0.0), 1.0)]
    sign = 1.0 if side == "no" else -1.0  # "no": rungs above fair; "yes": below fair
    score = sign * (reach[1] - f)
    if score < MIN_THROUGH:
        return None
    mid = r.get("mid")
    ys: dict[float, float] = {}
    for lv, w in zip(reach, WEIGHTS, strict=True):
        yp = tick(lv - sign * TICK)  # one tick in front of where that taker runs out
        if mid is not None and sign * (yp - float(mid)) < MIN_PAST_MID - 1e-9:
            continue  # too close to SIG's own price: a small spread (Nate 10-06)
        if sign * (yp - f) >= MIN_THROUGH - 1e-9 and 0.005 <= yp <= 0.995:
            ys[yp] = ys.get(yp, 0.0) + w
    if not ys:
        return None
    return score, sorted(ys.items())


def plan(rows: list[dict[str, Any]], cash: float,
         held: set[tuple[str, str]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """(exchange_id, side we buy) -> wanted rungs [{price (side we buy), yes, cost, w}]."""
    scored: list[tuple[float, str, str, list[tuple[float, float]]]] = []
    for r in rows:
        if not eligible(r):
            continue
        for side in SIDES:
            got = side_rungs(r, side)
            if got is not None:
                scored.append((got[0], str(r["exchange_id"]), side, got[1]))
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    budget = MARKET_CASH_FRAC * cash
    for want_side in SIDES:
        ranked = sorted((x for x in scored if x[2] == want_side), key=lambda x: -x[0])
        # Hysteresis (review 10-06): sides we already hold keep their place while they
        # rank within KEEP_RANK; the rest fill up to TOP_N in rank order.
        keep = [x for i, x in enumerate(ranked) if i < KEEP_RANK and (x[1], x[2]) in held]
        rest = [x for x in ranked if x not in keep]
        for _, ex, side, ys in (keep + rest)[:TOP_N]:
            tot = sum(w for _, w in ys)
            out[(ex, side)] = [
                {"yes": yp, "price": round(1.0 - yp if side == "no" else yp, 3),
                 "cost": round(budget * w / tot), "w": w / tot} for yp, w in ys]
    return out


def sized_cash(b: dict[str, Any]) -> float | None:
    m = SIZED_RE.search(b.get("note") or "")
    return float(m.group(1)) if m else None


def size_ok(b: dict[str, Any], w: dict[str, Any], cash: float) -> bool:
    was = sized_cash(b)
    if was is not None and was > 0:
        return abs(cash - was) <= RESIZE_FRAC * was
    have = float(b.get("cost") or 0.0)
    return abs(float(w["cost"]) - have) <= RESIZE_FRAC * max(have, 1.0)


def yes_of(b: dict[str, Any]) -> float:
    """YES price of a manual bucket row (``price`` is the price of the side we buy)."""
    p = float(b["price"])
    return p if b.get("side") == "yes" else 1.0 - p


def diff(ours: list[dict[str, Any]], want: dict[tuple[str, str], list[dict[str, Any]]],
         cash: float, fairs: dict[str, float] | None = None,
         ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(deletes, adds) for this pass, at most ``MAX_OPS`` (``MAX_ADDS`` adds). Rungs that
    still fit are kept; a market side's changes go together (adds first, then the rungs
    they replace); sides nobody wants any more first, then in rank order."""
    taken: set[tuple[str, str, int]] = set()
    stale: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for b in ours:
        key = (str(b["exchange_id"]), str(b.get("side")))
        rungs = want.get(key, [])
        f = (fairs or {}).get(key[0])
        sign = 1.0 if key[1] == "no" else -1.0
        # A rung fair has moved to within MIN_THROUGH of is parked by the bot: never let
        # it stand in for a wanted rung (review 10-06), replace it.
        through_ok = f is None or sign * (yes_of(b) - f) >= MIN_THROUGH - 1e-9
        match = next((i for i, w in enumerate(rungs) if through_ok and (*key, i) not in taken
                      and abs(w["price"] - float(b["price"])) <= REPRICE_TICKS * TICK + 1e-9
                      and size_ok(b, w, cash)), None)
        if match is not None:
            taken.add((*key, match))
        elif float(b.get("filled_qty") or 0) <= 0 or key not in want:
            stale.setdefault(key, []).append(b)
    groups: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = [
        ([], dels) for key, dels in stale.items() if key not in want]
    for key, rungs in want.items():
        ex, side = key
        missing = sorted((w for i, w in enumerate(rungs) if (*key, i) not in taken),
                         key=lambda w: -float(w.get("w", 0.0)))
        verb = "sell YES" if side == "no" else "buy YES"
        adds = [{"exchange_id": ex, "catch_side": side, "price": w["price"],
                 "cost": w["cost"], "ttl_h": TTL_H,
                 "note": f"{TAG}: {verb} at {w['yes']}; sized at cash {cash:.0f}"}
                for w in missing]
        if adds or stale.get(key):
            groups.append((adds, stale.get(key, [])))
    deletes: list[dict[str, Any]] = []
    out_adds: list[dict[str, Any]] = []
    for adds, dels in groups:
        room = MAX_OPS - len(deletes) - len(out_adds)
        add_room = MAX_ADDS - len(out_adds)
        if len(adds) + len(dels) <= room and len(adds) <= add_room:
            out_adds.extend(adds)
            deletes.extend(dels)
            continue
        if not dels or not (deletes or out_adds):
            adds = adds[:max(0, min(add_room, room))]
            out_adds.extend(adds)
            deletes.extend(dels[:max(0, room - len(adds))])
        break
    return deletes, out_adds


def keep_on_refusal(deletes: list[dict[str, Any]], adds: list[dict[str, Any]],
                    res: Any) -> list[dict[str, Any]]:
    """Drop the deletes of market sides that were getting new rungs none of which was added."""
    added = {(str(r.get("exchange_id")), str(r.get("side"))) for r in (res.get("added") or [])
             if isinstance(r, dict)} if isinstance(res, dict) else set()
    refused = {(str(a["exchange_id"]), str(a["catch_side"])) for a in adds} - added
    return [b for b in deletes if (str(b["exchange_id"]), str(b.get("side"))) not in refused]


def sync(dry: bool = False) -> str:
    thin = staged("thinness", "/thinness")
    cash, src = fetch_cash()
    if not thin.get("rows") or cash < 1_000:
        http = f" thinness_http={thin['http']}" if "http" in thin else ""
        return f"skip: rows={len(thin.get('rows') or [])} cash={cash:.0f} cash_src={src}{http}"
    man = staged("manual", "/bucket/manual")
    if isinstance(man, dict) and "http" in man:
        raise StageError("manual", f"GET /bucket/manual http {man['http']}: {man.get('body')}")
    cur = man.get("buckets") if isinstance(man, dict) else man
    ours = [b for b in (cur or []) if TAG in (b.get("note") or "")]
    held = {(str(b["exchange_id"]), str(b.get("side"))) for b in ours}
    want = plan(thin["rows"], cash, held)
    fairs = {str(r["exchange_id"]): float(r["fair"]) for r in thin["rows"]}
    deletes, adds = diff(ours, want, cash, fairs)
    if dry:
        return (f"DRY cash={cash:.0f} sides={len(want)} "
                f"yes_sides={sum(1 for k in want if k[1] == 'yes')} "
                f"keep={len(ours) - len(deletes)} delete={len(deletes)} "
                f"add={[(a['exchange_id'], a['catch_side'], a['price'], a['cost']) for a in adds]}")
    res: dict[str, Any] = (staged("add", "/bucket/manual", adds, method="POST") if adds
                           else {"ok": True, "added": []})
    deletes = keep_on_refusal(deletes, adds, res)
    for b in deletes:
        staged("delete", f"/bucket/manual/{b['id']}", method="DELETE")
    return (f"cash={cash:.0f} sides={len(want)} kept={len(ours) - len(deletes)} "
            f"deleted={len(deletes)} added={len(res.get('added') or [])} "
            f"rejected={json.dumps(res.get('rejected') or res.get('body') or [])[:200]} "
            f"cash_src={src}")


def take_lock(path: Path | None = None) -> IO[str] | bool | None:
    """Exclusive flock so two loops never fight over the same rungs. Returns the open
    file (keep it open), False if another copy holds it, None if locking is unavailable
    (e.g. no permission): then we run without it, the watchdog's ps check still applies."""
    path = path or LOCK_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        f = path.open("a+")
    except OSError:
        return None
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return False
    except OSError:
        f.close()
        return None
    f.seek(0)
    f.truncate()
    f.write(f"{os.getpid()}\n")
    f.flush()
    return f


def main() -> None:
    global TOP_N, KEEP_RANK
    dry, once = "--dry-run" in sys.argv, "--once" in sys.argv
    if "--skip" in sys.argv:
        SKIP.update(x for x in sys.argv[sys.argv.index("--skip") + 1].split(",") if x)
    if "--top" in sys.argv:
        TOP_N = int(sys.argv[sys.argv.index("--top") + 1])
        KEEP_RANK = TOP_N + max(3, TOP_N // 5)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    lock = None if (dry or once) else take_lock()
    if lock is False:
        print(stamp, f"exit: another ladder_sync holds {LOCK_PATH}; not starting a second "
              "copy", flush=True)
        sys.exit(1)
    if lock is None and not (dry or once):
        print(stamp, f"warn: could not lock {LOCK_PATH}; running without it", flush=True)
    while True:
        try:
            msg = sync(dry)
        except StageError as exc:  # never die: the app may be restarting
            msg = f"error: {exc}"
        except Exception as exc:
            msg = f"error: {exc!r}"
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, flush=True)
        if dry or once:
            return
        time.sleep(INTERVAL_S)


if __name__ == "__main__":
    main()
