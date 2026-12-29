"""Plain-English web dashboard (FastAPI, 127.0.0.1:8080 by default).

Separate process from the trading app on purpose: it can be restarted freely, it holds no
SIG keys, and it only READS (Postgres read-only sessions, ``GET /status`` on the control
API, local files). The single write-like action is the kill button, which asks the
trading app to stop (``POST /kill``) or, if the app is down, runs ``sigcup kill``.

Routes:
    GET  /               full page (refreshes its content every 10 s)
    GET  /body           just the content (used by the 10 s refresh)
    GET  /api/snapshot   the same data as JSON
    GET  /report/{name}  sniper / probe markdown reports, rendered
    POST /api/kill       kill switch (needs header ``X-Sigcup-Kill: yes``, which a
                         cross-site web page cannot send, so other sites can't trigger it)
    GET  /healthz        liveness of the dashboard itself
"""

from __future__ import annotations

import dataclasses
import html
import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

import structlog
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from sigcup.ops.alerts import DEFAULT_REENABLE_HINT, fmt_duration, parse_dt
from sigcup.ops.dashboard_queries import (
    BUCKET_SIZES,
    DEFAULT_BUCKET_SIZE,
    LADDER_STALE_S,
    BucketEstimate,
    DashboardData,
    FillRow,
    GiftCapture,
    Health,
    Money,
    OrderRow,
    PnlPoint,
    PositionRow,
    ProbeRow,
    Snapshot,
    SniperSection,
    StrategyRow,
    bucket_estimates,
    fmt_age,
    fmt_cents,
    fmt_et,
    fmt_money,
    kill_word,
    open_clock,
)
from sigcup.ops.remote_kill import KillResult

log = structlog.get_logger(__name__)

HOST = "127.0.0.1"
DEFAULT_PORT = 8080
REFRESH_S = 5  # Nate 10-02: back to 5 s
KILL_HEADER = "X-Sigcup-Kill"
REPORTS = {"sniper": "sniper-report-2026-10-01.md", "probes": "probe-results-2026-10-01.md"}

KillFn = Callable[[str], Awaitable[KillResult]]

# --------------------------------------------------------------------------------------
# Small HTML helpers
# --------------------------------------------------------------------------------------


def e(x: Any) -> str:
    return html.escape("" if x is None else str(x), quote=True)


def tip(text: str) -> str:
    """A little (?) with a hover explanation."""
    return f'<span class="tip" title="{e(text)}">?</span>'


def term(word: str, text: str) -> str:
    return f'<span class="term" title="{e(text)}">{e(word)}</span>'


def pnl(x: float | None) -> str:
    if x is None:
        return '<span class="muted">n/a</span>'
    cls = "pos" if x > 0.5 else "neg" if x < -0.5 else "flat"
    return f'<span class="{cls}">{e(fmt_money(x, signed=True))}</span>'


def none_yet(what: str = "No data yet") -> str:
    return f'<p class="empty">{e(what)}</p>'


def section(title: str, explain: str, body: str, sid: str) -> str:
    return (f'<section id="{sid}"><h2>{e(title)}</h2>'
            f'<p class="explain">{e(explain)}</p>{body}</section>')


def table(headers: Sequence[tuple[str, str]], rows: Sequence[Sequence[str]],
          cls: str = "") -> str:
    """``headers`` = (label, tooltip or ''); cells are pre-escaped HTML."""
    th = "".join(f"<th>{e(h)}{tip(t) if t else ''}</th>" for h, t in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


# --------------------------------------------------------------------------------------
# Very small markdown renderer (headings, bullets, bold, code, tables, paragraphs)
# --------------------------------------------------------------------------------------

_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`([^`]+)`")


def _inline(s: str) -> str:
    s = e(s)
    s = _BOLD.sub(r"<b>\1</b>", s)
    return _CODE.sub(r"<code>\1</code>", s)


def render_markdown(md: str) -> str:
    out: list[str] = []
    in_list = False
    table_rows: list[list[str]] = []

    def flush_table() -> None:
        nonlocal table_rows
        if table_rows:
            head, *rest = table_rows
            body = [r for r in rest if not all(set(c.strip()) <= set("-: ") for c in r)]
            out.append("<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in head)
                       + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r)
                                 + "</tr>" for r in body) + "</tbody></table>")
            table_rows = []

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    for raw in md.splitlines():
        line = raw.rstrip()
        if line.startswith("|") and line.endswith("|"):
            close_list()
            table_rows.append([c.strip() for c in line.strip("|").split("|")])
            continue
        flush_table()
        if not line.strip():
            close_list()
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            close_list()
            lvl = min(len(m.group(1)) + 2, 6)
            out.append(f"<h{lvl}>{_inline(m.group(2))}</h{lvl}>")
            continue
        m = re.match(r"^\s*[-*]\s+(.*)$", line)
        if m:
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(m.group(1))}</li>")
            continue
        close_list()
        out.append(f"<p>{_inline(line)}</p>")
    flush_table()
    close_list()
    return "\n".join(out)


# --------------------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------------------


def _minutes(since: datetime | None, now: datetime) -> str:
    return "unknown time" if since is None else fmt_duration((now - since).total_seconds())


def render_banner(s: Snapshot) -> str:
    """Top-of-page banners (2026-10-03: a 2 h halt went unnoticed). Red: trading is
    halted (kill switch / pause) or Telegram alerts are failing. Orange: the app is
    unhealthy. Empty string when all is well."""
    h = s.header
    out: list[str] = []
    if h.killed or h.paused:
        since = h.halted_since
        lines = []
        if h.killed:
            lines.append(f"Kill switch ENGAGED since {fmt_et(h.killed_at)}"
                         + (f" (by {h.kill_actor})" if h.kill_actor else "")
                         + f". Why: {h.kill_reason or 'no reason recorded'}")
        if h.paused:
            lines.append(f"Bots PAUSED since {fmt_et(h.paused_at)}. Why: "
                         f"{h.pause_reason or 'no reason recorded'}")
        what = "TRADING HALTED" if h.killed else "TRADING PAUSED"
        out.append(
            f'<div class="banner halt"><div class="btitle">{what} for '
            f"{e(_minutes(since, s.taken_at))}</div>"
            + "".join(f"<div>{e(x)}</div>" for x in lines)
            + "<div>Nothing trades until Nate re-enables it:</div>"
            f"<pre>{e(DEFAULT_REENABLE_HINT)}</pre></div>")
    g = s.gift
    if g is not None and g.zero_rungs and not (h.killed or h.paused):
        why = ("the bucket bot is not reporting at all" if not g.bucket_bot
               else f"{g.rungs_set} rungs are set up but none is resting on SIG"
               if g.rungs_set else "no rungs are set up")
        lad = _ladder_line(g, s.taken_at)
        out.append(
            '<div class="banner halt"><div class="btitle">ZERO RUNGS: WE CANNOT CATCH '
            "SWEEPS</div><div>The trading app is up, but no catch orders (rungs) are "
            f"waiting on SIG: {e(why)}. Every sweep right now is a gift we miss (10-11 to "
            "10-20 this went unnoticed and missed about $90k).</div>"
            f"<div>{e(lad)}</div><div>Check that infra/ladder_sync.py is running and "
            "the bucket bot is on.</div></div>")
    a = h.alerts
    if isinstance(a, dict) and a.get("degraded"):
        since_a = fmt_et(parse_dt(a.get("failing_since")))
        out.append(
            '<div class="banner halt"><div class="btitle">TELEGRAM ALERTS ARE FAILING'
            f"</div><div>{e(a.get('consecutive_failures'))} sends failed in a row since "
            f"{e(since_a)}. Last error: {e(a.get('last_error') or 'unknown')}</div>"
            "<div>Alerts are NOT reaching your phone. Watch this page or fix the "
            "Telegram bot.</div></div>")
    if h.quarantine:
        out.append(
            '<div class="banner unhealthy"><div class="btitle">MARKETS QUARANTINED '
            f"({len(h.quarantine)})</div>"
            + "".join(
                f"<div>{e(q.get('exchange_id'))}: ours={e(q.get('ours'))} "
                f"sig={e(q.get('sig'))}, no new buys until "
                f"{e(fmt_et(parse_dt(q.get('until'))))}. {e(q.get('reason') or '')}</div>"
                for q in h.quarantine)
            + "<div>Position adopted from SIG; selling still allowed; the rest of the "
            "account keeps trading.</div></div>")
    problems: list[str] = []
    if isinstance(a, dict) and a.get("telegram_configured") is False:
        problems.append("Telegram is not configured: alerts only go to the app log.")
    if not h.app_reachable:
        problems.append("The trading app is NOT answering its control API (crashed, "
                        "frozen or restarting).")
    if s.db_ok and h.last_activity is not None and (
            s.taken_at - h.last_activity).total_seconds() > 120:
        problems.append("No sign of life from the trading app for "
                        f"{fmt_age(h.last_activity, s.taken_at)} (nothing written to the "
                        "database).")
    if h.app_reachable and h.realtime_connected is False:
        problems.append("SIG's live price feed is DISCONNECTED.")
    if (g is not None and h.app_reachable and not (h.killed or h.paused)
            and _ladder_stale(g, s.taken_at)):
        problems.append(_ladder_line(g, s.taken_at)
                        + " It should run every 2 minutes; without it the rungs expire "
                        "within 12 h and are not moved with the market.")
    if problems:
        out.append('<div class="banner unhealthy"><div class="btitle">APP UNHEALTHY</div>'
                   + "".join(f"<div>{e(p)}</div>" for p in problems) + "</div>")
    return "".join(out)


def render_header(s: Snapshot) -> str:
    h = s.header
    word = kill_word(h)
    cls = {"TRADING ON": "on", "STOPPED": "off", "PAUSED": "paused"}.get(word, "unknown")
    why = ""
    if h.killed:
        why = f"Why: {h.kill_reason or 'no reason recorded'}"
    elif h.paused:
        why = f"Why: {h.pause_reason or 'no reason recorded'}"
    elif h.killed is None:
        why = "Can't read the kill switch state (the trading app treats this as STOPPED)."
    big = (f'<div class="bigstate {cls}" title="The kill switch. TRADING ON = bots may '
           f'trade. STOPPED = every order cancelled, bots halted, nothing trades until Nate '
           f're-enables it at the terminal.">{e(word)}'
           f'<div class="why">{e(why)}</div></div>')
    modes = "".join(
        f'<span class="chip {m.mode.lower()}" title="{e(_mode_tip(m.mode))}">'
        f"{e(m.family)}: {e(m.mode)}</span>" for m in h.strategies)
    if h.app_reachable:
        app = '<span class="ok">trading app answering</span>'
    else:
        app = ('<span class="bad">trading app NOT answering</span> '
               f'<span class="muted">(state read from {e(h.state_source)})</span>')
    age_s = (s.taken_at - h.last_activity).total_seconds() if h.last_activity else None
    beat_cls = "ok" if age_s is not None and age_s < 120 else "bad"
    beat = (f'<span class="{beat_cls}" title="When the trading app last wrote anything to '
            f'the database (prices, API calls, events). More than 2 minutes means it may be '
            f'stuck or down.">last sign of life: {e(fmt_age(h.last_activity, s.taken_at))}'
            f"</span>")
    rt = ""
    if h.realtime_connected is not None:
        rt = (f'<span class="{"ok" if h.realtime_connected else "bad"}" title="SIG\'s live '
              f'price feed. If it is off, bots work from slower REST snapshots.">live feed: '
              f'{"connected" if h.realtime_connected else "DISCONNECTED"}</span>')
    crashes = ""
    if h.task_crashes:
        items = ", ".join(f"{k} ({v[:80]})" for k, v in h.task_crashes.items())
        crashes = f'<div class="warnbar">Some parts of the trading app crashed and restarted: '\
                  f"{e(items)}</div>"
    return (f'<div class="header">{big}<div class="hinfo">'
            f'<div class="clock">{e(open_clock(s.taken_at, h.open_at))} '
            f'<span class="muted">(now {e(fmt_et(s.taken_at))})</span></div>'
            f'<div class="modes">Strategies {tip("LIVE = really trading on SIG. PAPER = only pretending (orders are checked and logged but never sent). OFF = switched off by a risk rule.")} {modes or none_yet()}</div>'  # noqa: E501
            f'<div class="status">{app} · {beat} {("· " + rt) if rt else ""}</div>'
            f"</div></div>{crashes}")


def _mode_tip(mode: str) -> str:
    return {
        "LIVE": "Really trading on SIG with real (tournament) money.",
        "PAPER": "Pretend mode: orders are checked and logged, never sent to SIG.",
        "OFF": "Switched off by a risk rule or by Nate. It sends nothing.",
    }.get(mode, "Unknown: the trading app is not answering.")


def render_money(m: Money, s: Snapshot) -> str:
    est = ('<p class="note">Numbers marked ~ are our own estimate from our fills; SIG\'s '
           "official number replaces them after the next check.</p>") if m.estimated else ""
    rank = "unranked yet" if m.rank is None else f"#{m.rank}"
    if m.rank is not None and m.rank_total:
        rank += f" of {m.rank_total:,}"
    sq = "~" if m.estimated else ""
    tiles = [
        ("Cash", f"{sq if 'estimate' in m.cash_source else ''}{fmt_money(m.cash)}",
         "SUSQies not tied up in positions. Everyone starts with 100,000. Source: "
         + (m.cash_source or "n/a")),
        ("Portfolio value",
         f"{sq if 'estimate' in m.value_source else ''}{fmt_money(m.portfolio_value)}",
         "Cash plus what our shares are worth at SIG's current prices. This is what the "
         "leaderboard ranks. Source: " + (m.value_source or "n/a")),
        ("Expected value at settlement", fmt_money(m.expected_settlement),
         "What the account is worth if every share we hold is worth OUR fair value (our "
         "best estimate of the real chance). Cash plus shares x our fair value. The final "
         "score is the cash we have after every market settles, so this is the number "
         "that matters."),
        ("P&L today", None, "Profit or loss since midnight ET (day 1: since the start)."),
        ("P&L since start (SIG's prices)", None,
         "Portfolio value minus the 100,000 we started with, using SIG's prices. SIG "
         "prices our shares at a slow ~5-hour average, which can sit far below what they "
         "are really worth."),
        ("P&L at our fair value", None,
         "The same profit/loss, but valuing our shares at OUR fair value instead of SIG's "
         "slow average price. If SIG's number dips but this one doesn't, nothing real "
         "happened."),
        ("Leaderboard rank", rank, "Our place on SIG's tournament leaderboard. 1st pays "
         "$30,000. " + (f"As of {fmt_et(m.rank_as_of)}." if m.rank_as_of else "")),
    ]
    cells = []
    for label, val, t in tiles:
        if label == "P&L today":
            v = pnl(m.pnl_today)
        elif label.startswith("P&L since start"):
            v = pnl(m.pnl_total)
        elif label == "P&L at our fair value":
            v = pnl(m.pnl_total_fv)
        else:
            v = e(val)
        star = " fvtile" if label in ("P&L at our fair value",
                                      "Expected value at settlement") else ""
        cells.append(f'<div class="tile{star}"><div class="label">{e(label)}{tip(t)}</div>'
                     f'<div class="val">{v}</div></div>')
    asof = (f'<p class="muted small">Value as of {e(fmt_et(m.value_as_of))}</p>'
            if m.value_as_of else "")
    return section("Money", "How much we have and how we are doing.",
                   f'<div class="tiles">{"".join(cells)}</div>{asof}{fv_explainer(m)}{est}'
                   f'{render_pnl_chart(s.pnl_history)}', "money")


def fv_explainer(m: Money) -> str:
    """One plain-English line: how far SIG's marks are from our fair value right now."""
    if m.pnl_total_fv is None or m.pnl_total is None:
        return ""
    gap = m.pnl_total_fv - m.pnl_total
    if abs(gap) < 0.5:
        msg = "SIG's prices and our fair values agree right now."
    elif gap > 0:
        msg = (f"SIG's slow average prices value our shares {fmt_money(gap)} BELOW our fair "
               "value. That gap is not a real loss: it disappears when the markets settle "
               "(if our fair values are right).")
    else:
        msg = (f"SIG's prices value our shares {fmt_money(-gap)} ABOVE our fair value: by "
               "our estimate some of SIG's paper profit will not survive settlement.")
    unreal = (f" Unrealized P&L: {fmt_money(m.unrealized_sig, signed=True)} at SIG's prices, "
              f"{fmt_money(m.unrealized_fv, signed=True)} at our fair value.")
    missing = (f" {m.fv_missing} position(s) have no fresh fair value and are counted at "
               "SIG's price." if m.fv_missing else "")
    return f'<p class="fvnote">{e(msg + unreal + missing)}</p>'


CHART_W, CHART_H, CHART_PAD_L, CHART_PAD_R, CHART_PAD_T, CHART_PAD_B = 900, 220, 64, 150, 12, 26
SERIES = (("pnl_fv", "P&L at our fair value", "#2a78d6", ""),
          ("pnl_sig", "SIG's P&L (their prices)", "#eb6834", "6 4"))


def render_pnl_chart(points: Sequence[PnlPoint]) -> str:
    """Inline SVG line chart (no scripts, no CDNs) of both P&L measures, last 24 h.
    Solid blue = at our fair value, dashed orange = SIG's; hover a dot for exact values."""
    title = "<h3>P&amp;L over the last 24 hours</h3>"
    pts = [p for p in points if p.pnl_sig is not None or p.pnl_fv is not None]
    if len(pts) < 2:
        return title + none_yet("Not enough history yet (the account check saves a point "
                                "every few seconds; the chart shows one per 5 minutes).")
    t0, t1 = pts[0].ts.timestamp(), pts[-1].ts.timestamp()
    vals = [v for p in pts for v in (p.pnl_sig, p.pnl_fv) if v is not None] + [0.0]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1:
        lo, hi = lo - 1, hi + 1
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad
    pw = CHART_W - CHART_PAD_L - CHART_PAD_R
    ph = CHART_H - CHART_PAD_T - CHART_PAD_B

    def x(ts: datetime) -> float:
        return CHART_PAD_L + (ts.timestamp() - t0) / max(t1 - t0, 1) * pw

    def y(v: float) -> float:
        return CHART_PAD_T + (hi - v) / (hi - lo) * ph

    parts = [f'<svg class="pnlchart" viewBox="0 0 {CHART_W} {CHART_H}" role="img" '
             f'aria-label="P&amp;L over the last 24 hours, SIG prices vs our fair value">']
    for v in (hi - pad, (hi + lo) / 2, lo + pad):  # recessive grid + labels
        parts.append(f'<line x1="{CHART_PAD_L}" x2="{CHART_PAD_L + pw}" y1="{y(v):.1f}" '
                     f'y2="{y(v):.1f}" stroke="#eef0f3"/>'
                     f'<text x="{CHART_PAD_L - 6}" y="{y(v) + 4:.1f}" text-anchor="end" '
                     f'class="ax">{e(fmt_money(v, signed=True))}</text>')
    parts.append(f'<line x1="{CHART_PAD_L}" x2="{CHART_PAD_L + pw}" y1="{y(0):.1f}" '
                 f'y2="{y(0):.1f}" stroke="#9ca3af"/>'
                 f'<text x="{CHART_PAD_L - 6}" y="{y(0) + 4:.1f}" text-anchor="end" '
                 f'class="ax">0</text>')
    for ts in (pts[0].ts, pts[len(pts) // 2].ts, pts[-1].ts):
        parts.append(f'<text x="{x(ts):.1f}" y="{CHART_H - 6}" text-anchor="middle" '
                     f'class="ax">{e(fmt_et(ts))}</text>')
    for attr, label, color, dash in SERIES:
        seq = [(p.ts, getattr(p, attr)) for p in pts if getattr(p, attr) is not None]
        if not seq:
            continue
        d = " ".join(f"{'M' if i == 0 else 'L'}{x(ts):.1f},{y(v):.1f}"
                     for i, (ts, v) in enumerate(seq))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"'
                     f'{dash_attr} stroke-linejoin="round"/>')
        last_ts, last_v = seq[-1]
        parts.append(f'<text x="{x(last_ts) + 8:.1f}" y="{y(last_v) + 4:.1f}" '
                     f'class="dl">{e(label.split(" (")[0])}: '
                     f'{e(fmt_money(last_v, signed=True))}</text>')
    for p in pts:  # hover targets: one invisible column per point
        tipt = (f"{fmt_et(p.ts)}  SIG: {fmt_money(p.pnl_sig, signed=True)}  "
                f"our fair value: {fmt_money(p.pnl_fv, signed=True)}")
        parts.append(f'<rect x="{x(p.ts) - 5:.1f}" y="{CHART_PAD_T}" width="10" '
                     f'height="{ph}" fill="transparent"><title>{e(tipt)}</title></rect>')
    parts.append("</svg>")
    legend = "".join(
        f'<span class="lg"><svg width="26" height="10"><line x1="0" x2="26" y1="5" y2="5" '
        f'stroke="{c}" stroke-width="2"' + (f' stroke-dasharray="{d}"' if d else "")
        + f'/></svg> {e(label)}</span>' for _a, label, c, d in SERIES)
    old = sum(1 for p in pts if p.pnl_fv is None)
    note = (' <span class="muted small">(older points have no fair-value number: it was '
            "added later)</span>") if old else ""
    return f'{title}<div class="legend">{legend}{note}</div>{"".join(parts)}'


def _positions_source(as_of: datetime | None, now: datetime | None) -> str:
    if as_of is None or now is None:
        return ("No SIG positions snapshot yet: rebuilt from our own fills (may include "
                "positions SIG has already closed).")
    old = (now - as_of).total_seconds() > 300
    line = f"From SIG's positions list as of {fmt_et(as_of)} ({fmt_age(as_of, now)})."
    if old:
        return line + " OLD: the account snapshotter may be down."
    return line


def render_positions(ps: list[PositionRow], as_of: datetime | None = None,
                     now: datetime | None = None) -> str:
    src = _positions_source(as_of, now)
    if not ps:
        return section("Positions", f"What we own right now. {src}",
                       none_yet("No positions yet (we haven't bought anything)."
                                if as_of is None else "No open positions on SIG."),
                       "positions")
    def fv_cell(p: PositionRow) -> str:
        if p.fair_value is None:
            return '<span class="muted">none</span>'
        if p.fv_stale:
            return (f'<span class="muted" title="Our fair value is older than 30 minutes, so '
                    f'it is not used.">{e(fmt_cents(p.fair_value))} (old)</span>')
        return e(fmt_cents(p.fair_value))

    rows = [[e(p.title), f'<b>{e(p.side)}</b>', f"{p.shares:,.0f}", e(fmt_cents(p.avg_cost)),
             e(fmt_cents(p.price)), fv_cell(p), e(fmt_money(p.value)), pnl(p.unrealized),
             pnl(p.pnl_at_fv), e(p.strategy)]
            for p in ps]
    tot_v = sum(p.value or 0 for p in ps)
    tot_u = sum(p.unrealized or 0 for p in ps)
    tot_f = sum(p.pnl_at_fv if p.pnl_at_fv is not None else (p.unrealized or 0) for p in ps)
    rows.append(["<b>Total</b>", "", "", "", "", "", f"<b>{e(fmt_money(tot_v))}</b>",
                 pnl(tot_u), pnl(tot_f), ""])
    hdr = [("Market", ""), ("Side", "YES = we win if it happens. NO = we win if it doesn't."),
           ("Shares", "Each share pays 1 SUSQie if our side wins, 0 if not."),
           ("Avg cost", "What we paid per share on average (in cents of a SUSQie)."),
           ("SIG price now", "What one share of our side trades for on SIG right now "
            "(middle of the best bid and ask)."),
           ("Our fair value", "What we think one share of our side is really worth (our "
            "estimate of the chance it wins). 'none' = we have no estimate for this market."),
           ("Value", "Shares x SIG's price now."),
           ("P&L at SIG's price", "Profit/loss at SIG's price (a slow ~5-hour average). "
            "Not locked in."),
           ("P&L at our FV", "Profit/loss if each share is worth our fair value. This is "
            "roughly what we keep at settlement if our estimates are right. Totals use "
            "SIG's price where we have no fresh fair value."),
           ("Opened by", "Which strategy bought it.")]
    return section("Positions", "What we own right now, at SIG's prices and at our own "
                   f"fair value. {src}", table(hdr, rows), "positions")


def render_strategies(ss: list[StrategyRow]) -> str:
    if not ss:
        return section("By strategy", "", none_yet(), "strategies")
    rows = []
    for s in ss:
        rej = "".join(f'<li><span class="n">{n}x</span> {e(text)}</li>'
                      for _code, text, n in s.rejections) or '<span class="muted">none</span>'
        edge = "n/a" if s.avg_edge is None else f"{s.avg_edge * 100:+.1f} pts"
        rows.append([f"<b>{e(s.family)}</b>", f'<span class="chip {s.mode.lower()}">'
                     f"{e(s.mode)}</span>", f"{s.intents:,}", f"{s.orders_sent:,}",
                     f"{s.orders_filled:,}", e(fmt_money(s.cost)), pnl(s.realized),
                     pnl(s.unrealized), e(edge),
                     f"{s.rejected:,} blocked by our risk manager"
                     + (f", {s.sig_refused} refused by SIG" if s.sig_refused else "")
                     + f"<ul class='rej'>{rej}</ul>"])
    hdr = [("Strategy", "Each bot's trading idea. New ones appear here automatically."),
           ("Mode", "LIVE = real; PAPER = pretend."),
           ("Ideas", "Trade ideas the strategy proposed (each one is checked by the risk "
            "manager before anything is sent)."),
           ("Orders sent", "Orders actually sent to SIG."),
           ("Filled", "Orders that traded at least partly."),
           ("Spent", "SUSQies paid for shares bought."),
           ("Realized P&L", "Profit already locked in (e.g. matched YES+NO pairs pay 1)."),
           ("Unrealized P&L", "Profit/loss on what we still hold, at today's prices."),
           ("Avg edge", "How much below our fair value we bought, in probability points. "
            "+5 pts = we paid 45¢ for something we think is worth 50¢."),
           ("Blocked (why)", "Ideas our risk manager refused, with the reason.")]
    return section("By strategy", "How each bot is doing.", table(hdr, rows), "strategies")


def render_orders(os_: list[OrderRow], hidden: int = 0) -> str:
    note = (f'<p class="muted small">{hidden:,} older order record(s) from before the '
            "trading app's last restart are not shown: the restart cancelled them on SIG."
            "</p>") if hidden else ""
    if not os_:
        return section("Open orders", "Orders waiting on SIG's order book.",
                       none_yet("No open orders right now.") + note, "orders")
    rows = [[e(fmt_et(o.created_at)), e(o.strategy), e(o.title), f"{e(o.action)} {e(o.side)}",
             e(fmt_cents(o.price)), f"{(o.quantity or 0):,.0f}", f"{o.filled:,.0f}",
             e(o.status_text)] for o in os_]
    hdr = [("Sent", ""), ("Strategy", ""), ("Market", ""), ("Order", ""),
           ("Limit price", "The most we will pay per share."),
           ("Shares", ""), ("Filled", "Shares that already traded."), ("Status", "")]
    return section("Open orders", f"Orders waiting on SIG's order book ({len(os_):,}).",
                   table(hdr, rows) + note, "orders")


def render_fills(fs: list[FillRow]) -> str:
    if not fs:
        return section("Recent fills", "Our trades that actually happened (newest first).",
                       none_yet("No fills yet."), "fills")
    rows = [[e(fmt_et(f.executed_at)), e(f.strategy), e(f.title), f"<b>{e(f.side)}</b>",
             f"{f.quantity:,.0f}", e(fmt_cents(f.price)), e(fmt_money(f.cost))] for f in fs]
    hdr = [("Time", ""), ("Strategy", ""), ("Market", ""), ("Bought", "Which side's shares "
           "we ended up with."), ("Shares", ""), ("Price", "Per share, our side."),
           ("Cost", "")]
    return section("Recent fills", "Our last 50 trades that actually happened, newest first.",
                   table(hdr, rows), "fills")


def _thin_table(entries: Sequence[Mapping[str, Any]], verb: str, size: str) -> str:
    def cents(v: Any) -> str:
        return e(fmt_cents(float(v))) if isinstance(v, int | float) else "n/a"

    rows = []
    for r in entries:
        move, ppd = r.get("move"), r.get("catch_profit_per_dollar")
        after = cents(r.get("reach")) + (
            ' <span class="muted">(book runs out)</span>' if r.get("exhausted") else "")
        rows.append([
            e(r.get("title") or r.get("exchange_id")), cents(r.get("fair")), after,
            "n/a" if not isinstance(move, int | float) else f"<b>{move * 100:+.1f} pts</b>",
            e(fmt_money(r.get("dollars_to_move_10pts"))), cents(r.get("catch_price")),
            "n/a" if not isinstance(ppd, int | float) else f"{ppd * 100:+.0f}%",
        ])
    return table([
        ("Market", ""),
        ("Fair value (YES)", "Our estimate of the true YES probability."),
        (f"Price after a {size} {verb}", f"The last YES price a {size} market {verb} would "
         "trade at, walking the order book as it is now (our own orders left out)."),
        ("Moves price by", "How far that is from fair value, in points (1 pt = 1 cent of "
         "probability). Bigger = thinner market."),
        ("Money to move it 10 pts", f"Dollars a {verb}er needs to push the price 10 points "
         "past fair value."),
        ("Where we'd wait", "The YES price one step in front of where that order runs out "
         "of money: an order of ours resting there would be hit."),
        ("Our profit per $1", "If we were hit there and fair value is right: profit "
         "divided by the cash that order ties up."),
    ], rows)


def render_thinness(t: Mapping[str, Any] | None) -> str:
    title = "Where a buyer/seller moves the price most"
    explain = ("Thin markets: places where one big market order would shove the price far "
               "from fair value. Verified markets with a fresh fair value at or below 10c "
               "or at or above 90c. Recomputed every few seconds from order books we "
               "already hold (no extra SIG requests). Information only: nothing here "
               "places orders.")
    buy = list((t or {}).get("buy") or [])
    sell = list((t or {}).get("sell") or [])
    if not t or not (buy or sell):
        return section(title, explain, none_yet("No thinness data yet."), "thinness")
    size = fmt_money(t.get("size"))
    body = ("<h3>A buyer moves the price most here</h3>"
            + (_thin_table(buy, "buy", size) if buy else none_yet("None right now."))
            + "<h3>A seller moves the price most here</h3>"
            + (_thin_table(sell, "sell", size) if sell else none_yet("None right now.")))
    return section(title, explain, body, "thinness")


def _px(p: float | None) -> str:
    return "n/a" if p is None else f"{p:.2f}"


def _size_word(size: float) -> str:
    return f"${size / 1000:g}k" if size >= 1000 else f"${size:,.0f}"


def clamp_size(size: float | None) -> float:
    if size is None or size != size or size <= 0:
        return DEFAULT_BUCKET_SIZE
    return min(float(size), 1_000_000.0)


def _bucket_row(b: BucketEstimate) -> list[str]:
    no = b.side == "no"
    prices = " / ".join(_px(r.yes_price) for r in b.rungs) or "n/a"
    if not no:
        prices = f'{prices} <span class="muted">(we BUY here; counts a big SELLER)</span>'
    status = f"{b.resting} of {len(b.rungs)} resting"
    waiting = sorted({r.state for r in b.rungs if not r.resting and r.state})
    if waiting:
        status += f' <span class="muted">({e("; ".join(waiting))})</span>'
    if not b.available:
        na = '<span class="muted">n/a</span>'
        return [e(b.title), _px(b.fair) if b.fair is not None else na, prices,
                status, '<span class="muted">not available right now</span>', na, na, na,
                na, na]
    hit = [r for r in b.rungs if r.reached]
    per = " / ".join(f"{r.per_share:+.2f}" for r in hit if r.per_share is not None)
    return [
        e(b.title), _px(b.fair), prices, status, f"<b>{_px(b.pushed_to)}</b>",
        f"{b.reached} of {len(b.rungs)}",
        per or '<span class="muted">none reached</span>',
        e(fmt_money(b.shares)), pnl(b.profit), e(fmt_money(b.cash)),
    ]


def _books_read_line(p: Mapping[str, Any] | None) -> str:
    """One line: how old the order books behind this table are ("" = no data)."""
    age = _f(p.get("oldest_book_age_s")) if p else None
    if age is None:
        return ""
    return (f'<p class="muted small">Order books for these markets were last read '
            f"{age:.0f} s ago (oldest).</p>")


def _ladder_stale(g: GiftCapture, now: datetime) -> bool:
    """ladder_sync has not had a good pass for LADDER_STALE_S (unknown = not stale)."""
    lad = g.ladder
    if lad.source == "unknown":
        return False
    return lad.last_ok is None or (now - lad.last_ok).total_seconds() > LADDER_STALE_S


def _ladder_line(g: GiftCapture, now: datetime) -> str:
    lad = g.ladder
    if lad.source == "unknown":
        return ("ladder_sync (the script that places our rungs): can't tell from here "
                "whether it is running.")
    if lad.source == "log":
        line = f"ladder_sync last good pass: {fmt_age(lad.last_ok, now)}"
        if lad.last_line and not lad.last_line.startswith("cash="):
            line += f" (latest line {fmt_age(lad.last_line_ts, now)}: {lad.last_line[:120]})"
        return line + "."
    return (f"ladder_sync last asked this dashboard for cash {fmt_age(lad.last_ok, now)} "
            "(it does this once per pass).")


def render_gift(s: Snapshot) -> str:
    title = "Gift capture: are we catching the sweeps?"
    explain = ("A sweep is one big order that eats through a thin order book, trading far "
               "past the fair price. Our rungs (orders waiting far from the price) are there "
               "to be on the other side of those trades: the gap between the sweep price "
               "and the price just before it is the 'gift'. If we have no rungs, we catch "
               "nothing.")
    g = s.gift
    if g is None:
        return section(title, explain, none_yet(), "gift")
    if not g.app_reachable:
        rung_val, rung_bad = "unknown (app not answering)", True
    elif not g.bucket_bot:
        rung_val, rung_bad = "0 (bucket bot not reporting)", True
    else:
        rung_val, rung_bad = f"{g.rungs} of {g.rungs_set}", g.rungs == 0
    side_word = {"no": "Catch a big BUYER", "yes": "Catch a big SELLER"}
    side_tip = {"no": "Rungs that sell YES (buy NO) high, for when someone buys big.",
                "yes": "Rungs that buy YES low, for when someone sells big."}
    tiles = [(
        "Rungs waiting now", rung_val, rung_bad,
        "Catch orders resting on SIG right now, out of those set up. 0 = we can't catch "
        "anything.")]
    for rs in g.sides:
        tiles.append((side_word.get(rs.side, rs.side),
                      f"{rs.rungs} rungs · {rs.markets} markets · "
                      f"{fmt_money(rs.resting_cost)} resting", False,
                      side_tip.get(rs.side, "")))
    stale = _ladder_stale(g, s.taken_at)
    tiles.append(("ladder_sync", _ladder_line(g, s.taken_at), stale,
                  "The helper script that decides where our rungs sit. It runs every 2 "
                  "minutes; rungs it placed expire after 12 h if it stops."))
    if g.earliest_expiry is not None:
        left = (g.earliest_expiry - s.taken_at).total_seconds()
        tiles.append(("First rung expires", "already expired" if left <= 0 else
                      f"in {fmt_duration(left)}", left < 3600,
                      "If ladder_sync stops, rungs vanish when they expire."))
    cells = "".join(
        f'<div class="tile {"badtile" if bad else ""}"><div class="label">{e(k)}{tip(t)}'
        f'</div><div class="val small">{e(v)}</div></div>' for k, v, bad, t in tiles)
    app = ""
    if g.bucket_bot:
        app = (f'<p class="totals">Since the trading app started ({e(fmt_et(g.app_since, True))}): '
               f"it saw <b>{e(g.app_sweeps if g.app_sweeps is not None else 'n/a')}</b> "
               f"sweeps big enough to plan for; our buckets filled "
               f"<b>{e(g.app_fills if g.app_fills is not None else 'n/a')}</b> times; "
               f"gift at fill {pnl(g.app_gift)}.</p>")
    if g.windows is None:
        tape = none_yet("Sweep history: " + (
            f"could not be loaded ({g.tape_error})." if g.tape_error
            else "still loading (refreshed in the background every 5 minutes)."))
    else:
        rows = [[e(w.label), e(f"{w.sweeps:,}"), e(f"{w.caught:,}"),
                 pnl(w.gift_caught), f'<span class="{"neg" if w.gift_missed > 0.5 else "flat"}">'
                 f"{e(fmt_money(w.gift_missed))}</span>", e(fmt_money(w.gift))]
                for w in g.windows]
        tape = "<h3>Sweeps seen vs caught</h3>" + table(
            [("Window", ""),
             ("Sweeps seen", "Single big orders on SIG that moved the price at least 5 "
              "points through 2+ price levels (from SIG's trade record)."),
             ("We caught", "Sweeps where at least one of our orders filled."),
             ("Gift caught", "What we earned versus the price just before the sweep."),
             ("Gift missed", "Gift that went to other traders."),
             ("Total gift", "Everything the sweepers gave away versus the price just "
              "before.")], rows)
        if g.recent:
            tape += "<h3>Latest sweeps</h3>" + table(
                [("When", ""), ("Market", ""),
                 ("What happened", "A big buyer pushed YES up, or a big seller pushed it "
                  "down, from the price before to the furthest price."),
                 ("Shares", ""), ("Gift", ""), ("We caught", "Our shares, and our gift.")],
                [[e(fmt_et(r.ts, True)), e(r.title),
                  e(f"{'big BUYER' if r.direction == 'buy' else 'big SELLER'}: "
                    f"{r.ref:.3f} -> {r.far_px:.3f}"),
                  e(fmt_money(r.shares)), e(fmt_money(r.gift)),
                  (f"{e(fmt_money(r.caught_shares))} sh · {pnl(r.caught_gift)}"
                   if r.caught_shares > 0 else '<span class="neg">nothing</span>')]
                 for r in g.recent])
        elif not any(w.sweeps for w in g.windows):
            tape += none_yet("No sweeps in the last 7 days.")
        tape += ('<p class="muted small">From SIG\'s trade record, refreshed every 5 '
                 "minutes. 'Gift' is measured against the last price before the sweep, "
                 "not our fair value, so it is approximate.</p>")
    return section(title, explain, f'<div class="tiles">{cells}</div>' + app + tape, "gift")


def render_buckets(s: Snapshot, size: float = DEFAULT_BUCKET_SIZE) -> str:
    size = clamp_size(size)
    word = _size_word(size)
    title = "Our deep buckets: what we make if someone buys big"
    explain = ("Deep buckets are orders we leave waiting far from the current price. If one "
               f"person suddenly buys {word} of a market, the price jumps and runs into our "
               "waiting orders, so we sell to them well above what the shares are worth. "
               "Information only: nothing here places orders.")
    links = "Purchase size: " + " ".join(
        (f"<b>[{_size_word(v)}]</b>" if abs(v - size) < 0.5
         else f'<a href="/?size={v}">{_size_word(v)}</a>') for v in BUCKET_SIZES)
    if all(abs(v - size) >= 0.5 for v in BUCKET_SIZES):
        links += f" <b>[{word}]</b>"
    links = f'<p class="sizes">{links}</p>'
    m = s.manual_buckets
    if m is None:
        return section(title, explain, links + none_yet(
            "Not available right now (the trading app did not answer, or deep buckets "
            "are not running)."), "buckets")
    ests = bucket_estimates(m, s.bucket_thin, size, titles=s.bucket_titles,
                            sell_basis=s.thin_sell_basis)
    resting = sum(b.resting for b in ests)
    rungs = sum(len(b.rungs) for b in ests)
    totals = (f'<p class="totals"><b>{len(ests)}</b> markets covered · '
              f"<b>{resting}</b> of {rungs} rungs resting · "
              f"<b>{e(fmt_money(_f(m.get('resting_cost'))))}</b> cash in resting orders · "
              f"<b>{(_f(m.get('fills')) or 0):.0f}</b> fills so far · profit at fill so far "
              f"{pnl(_f(m.get('gift')) or 0.0)}</p>")
    if not ests:
        return section(title, explain, links + totals + none_yet(
            "No deep buckets are set up right now."), "buckets")
    warn = ""
    if s.bucket_thin is None:
        warn = ('<p class="note">Order-book depth is not available right now, so the '
                "estimates are blank. Our prices and status below are still live.</p>")
    hdr = [
        ("Market", ""),
        ("Fair value (YES)", "Our estimate of the true YES probability."),
        ("Our sell prices", "The YES prices where our orders wait, cheapest first. Each "
         "one is a 'rung' of the ladder."),
        ("Status", "How many of those orders are sitting on SIG right now."),
        (f"A buyer of {word} pushes the price to", f"The YES price a single {word} market "
         "buy would reach, from the order book as it is now with our own orders left out."),
        ("Rungs reached", "How many of our waiting orders that buyer would run into."),
        ("We make per share", "For each rung reached: our sell price minus fair value. "
         "0.19 means 19 cents of profit on every share, if our fair value is right."),
        ("Shares we would sell", "Estimated shares the buyer takes from us, limited by "
         "their money and by the size of our orders."),
        ("Estimated profit", "Shares times profit per share, in SUSQies."),
        ("Cash it ties up", "Cash locked until the market settles: shares times "
         "(1 minus our sell price)."),
    ]
    foot = ('<p class="muted small">Approximate. We draw a straight line between the order '
            "sizes the app measures ($1k to $100k), use the order book as it is this second, "
            "assume one single order, and assume our fair value is right. Real results "
            "will differ.</p>")
    return section(title, explain, links + totals + _books_read_line(s.priority_books) + warn
                   + table(hdr, [_bucket_row(b) for b in ests]) + foot, "buckets")


def _f(x: Any) -> float | None:
    return float(x) if isinstance(x, int | float) and not isinstance(x, bool) else None


def render_sniper(s: SniperSection) -> str:
    stats = (f'<div class="tiles">'
             f'<div class="tile"><div class="label">Looked at{tip("Bargain candidates the sniper scanned (market + side + price).")}</div><div class="val">{s.candidates:,}</div></div>'  # noqa: E501
             f'<div class="tile"><div class="label">Chosen{tip("Candidates good enough to try to buy.")}</div><div class="val">{s.chosen:,}</div></div>'  # noqa: E501
             f'<div class="tile"><div class="label">Orders sent</div><div class="val">{s.orders:,}</div></div>'  # noqa: E501
             f'<div class="tile"><div class="label">Fills</div><div class="val">{s.fills:,}</div></div>'  # noqa: E501
             f'<div class="tile"><div class="label">Spent{tip("Sniper budget is 35,000 SUSQies.")}</div><div class="val">{e(fmt_money(s.cost))}</div></div>'  # noqa: E501
             f"</div>")
    top = ""
    if s.top_chosen:
        rows = [[e(fmt_et(r.get("ts") if isinstance(r.get("ts"), datetime) else None)),
                 e(r.get("exchange_id")), e(str(r.get("side") or "").upper()),
                 e(fmt_cents(r.get("price"))), e(fmt_cents(r.get("fair_value"))),
                 e("n/a" if r.get("edge") is None else f"{float(r['edge']) * 100:+.1f} pts"),
                 e(r.get("size"))] for r in s.top_chosen]
        top = "<h3>Latest chosen candidates</h3>" + table(
            [("Time", ""), ("Exchange", ""), ("Side", ""), ("Price", ""),
             ("Fair value (YES)", "Our estimate of the true YES probability."),
             ("Edge", "Fair value minus price, for our side."), ("Size", "Shares.")], rows)
    elif s.candidates == 0:
        top = none_yet("The sniper hasn't scanned yet (it fires at 12:00:00 ET).")
    rep = (' <a href="/report/sniper" target="_blank">Open the full sniper report</a>'
           if s.report_md else "")
    return section("Sniper", "The opening bot: buys mispriced shares the moment trading "
                   "opens." + (" " if rep else ""), stats + top + f"<p>{rep}</p>", "sniper")


def render_probes(ps: list[ProbeRow], has_report: bool) -> str:
    rows = [[f"<b>{e(p.probe_id)}</b>", e(p.question),
             f'<span class="pstat {e(p.status.replace(" ", "-"))}">{e(p.status)}</span>',
             e(p.answer) or '<span class="muted">-</span>', e(fmt_et(p.ts))] for p in ps]
    rep = ('<p><a href="/report/probes" target="_blank">Open the full probe report</a></p>'
           if has_report else "")
    body = table([("Probe", ""), ("Question", "What we are testing about SIG's rules."),
                  ("Status", ""), ("Answer", ""), ("When", "")], rows) if rows else none_yet()
    return section("Probes", "Tiny experiments (a few SUSQies each) that check how SIG "
                   "really works before we bet big on it.", body + rep, "probes")


def render_health(h: Health, s: Snapshot) -> str:
    err_pct = (h.errors_15m / h.calls_15m * 100) if h.calls_15m else 0.0
    drift = "n/a" if h.clock_drift_ms is None else f"{h.clock_drift_ms:+.0f} ms"
    drift_bad = h.clock_drift_ms is not None and abs(h.clock_drift_ms) > 500
    rec = h.last_recon
    if rec:
        rec_txt = (f"{'OK' if rec.get('ok') else 'MISMATCH'} at "
                   f"{fmt_et(rec.get('ts') if isinstance(rec.get('ts'), datetime) else None)}"
                   f" ({rec.get('trigger')})")
        rec_bad = not rec.get("ok")
    else:
        rec_txt, rec_bad = "not run yet", False
    items = [
        ("API errors (15 min)", f"{h.errors_15m} of {h.calls_15m} calls ({err_pct:.1f}%)",
         h.errors_15m > 0 and err_pct > 5,
         "Requests to SIG/Kalshi/Polymarket that failed in the last 15 minutes."),
        ("Rate-limit hits (429s)", str(h.n429_15m), h.n429_15m > 0,
         "Times SIG said 'slow down' in the last 15 minutes. Each one freezes that key "
         "for 60 s."),
        ("Live feed resyncs", f"{h.resyncs_15m} in 15 min ({h.resyncs_1h} in the last hour)",
         h.resyncs_15m > 3, "Times SIG's live feed had a gap (or a fill we couldn't place) "
         "and we re-downloaded the data. A few is normal. Routine order-expiry refreshes are "
         "not counted."),
        ("Clock drift", drift, drift_bad, "How far our clock is from SIG's. Above 2 s the "
         "kill switch fires on its own. As of " + fmt_et(h.clock_drift_ts) + "."),
        ("Position check", rec_txt, rec_bad, "Every 5 minutes we compare our records with "
         "SIG's. A mismatch over 2% fires the kill switch."),
    ]
    cells = "".join(
        f'<div class="tile {"badtile" if bad else ""}"><div class="label">{e(k)}{tip(t)}</div>'
        f'<div class="val small">{e(v)}</div></div>' for k, v, bad, t in items)
    errs = ""
    if h.top_errors:
        errs = "<h3>Most common errors (15 min)</h3>" + table(
            [("Service", ""), ("HTTP status", ""), ("Error code", ""), ("Count", "")],
            [[e(r.get("service")), e(r.get("status")), e(r.get("error_code")),
              e(r.get("n"))] for r in h.top_errors])
    alerts = ""
    if h.recent_alerts:
        alerts = "<h3>Recent alerts</h3><ul class='alerts'>" + "".join(
            f'<li class="{e(a["level"])}"><span class="muted">{e(fmt_et(a["ts"]))}</span> '
            f'<b>{e(a["title"])}</b> {e(a["body"])}</li>' for a in h.recent_alerts) + "</ul>"
    db = ""
    if s.errors:
        db = ('<details class="dberr"><summary>Some data could not be loaded '
              f'({len(s.errors)})</summary><ul>'
              + "".join(f"<li>{e(k)}: {e(v)}</li>" for k, v in s.errors.items())
              + "</ul></details>")
    return section("Health", "Is the plumbing working?",
                   f'<div class="tiles">{cells}</div>{errs}{alerts}{db}', "health")


def render_body(s: Snapshot, size: float = DEFAULT_BUCKET_SIZE) -> str:
    parts = [render_banner(s), render_header(s)]
    if not s.db_ok:
        parts.append('<div class="warnbar">Can\'t reach the database right now, so most '
                     "numbers below are missing. The trading app is unaffected; this page "
                     "retries every 10 s.</div>")
    if s.loading:
        parts.append('<p class="muted small">Still loading in the background: '
                     f"{e(', '.join(s.loading))}. Those parts fill in on the next "
                     "refresh.</p>")
    parts += [
        render_gift(s),
        render_buckets(s, size),
        render_money(s.money, s),
        render_positions(s.positions, s.positions_as_of, s.taken_at),
        render_strategies(s.strategies),
        render_orders(s.open_orders, s.orders_hidden),
        render_fills(s.fills),
        render_thinness(s.thinness),
        render_sniper(s.sniper),
        render_probes(s.probes, s.probe_report_md is not None),
        render_health(s.health, s),
        f'<p class="muted small">Updated {e(fmt_et(s.taken_at, with_date=True))}. '
        f"Refreshes every {REFRESH_S} s.</p>",
    ]
    return "\n".join(parts)


CSS = """
*{box-sizing:border-box}body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",
Roboto,Helvetica,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1d2330;font-size:15px}
main{max-width:1250px;margin:0 auto;padding:12px 18px 80px}
h2{margin:0 0 2px;font-size:20px}h3{font-size:15px;margin:14px 0 6px}
section{background:#fff;border-radius:10px;padding:14px 16px;margin:14px 0;
box-shadow:0 1px 3px rgba(0,0,0,.08)}
.explain{margin:0 0 10px;color:#5b6475;font-size:13px}
.header{display:flex;gap:18px;align-items:stretch;background:#fff;border-radius:10px;
padding:12px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
.bigstate{min-width:290px;border-radius:10px;color:#fff;font-size:34px;font-weight:800;
padding:14px 18px;text-align:center;letter-spacing:.5px}
.bigstate .why{font-size:13px;font-weight:500;margin-top:4px;letter-spacing:0}
.bigstate.on{background:#1f9d55}.bigstate.off{background:#d0312d}
.bigstate.paused{background:#e08a00}.bigstate.unknown{background:#6b7280}
.hinfo{display:flex;flex-direction:column;justify-content:center;gap:8px}
.clock{font-size:20px;font-weight:700}
.chip{display:inline-block;border-radius:12px;padding:2px 10px;margin:0 4px 2px 0;
font-size:13px;font-weight:700;background:#e5e7eb}
.chip.live{background:#dcfce7;color:#166534}.chip.paper{background:#e0e7ff;color:#3730a3}
.chip.off{background:#fee2e2;color:#991b1b}.chip.unknown{background:#e5e7eb;color:#374151}
.ok{color:#15803d;font-weight:600}.bad{color:#c81e1e;font-weight:700}
.muted{color:#7b8494}.small{font-size:12px}
.tiles{display:flex;flex-wrap:wrap;gap:10px}
.tile{flex:1 1 170px;background:#f8fafc;border:1px solid #e5e7eb;border-radius:8px;
padding:10px 12px}.tile .label{font-size:12px;color:#5b6475;text-transform:uppercase;
letter-spacing:.4px}.tile .val{font-size:24px;font-weight:700;margin-top:3px}
.tile .val.small{font-size:16px}.badtile{background:#fef2f2;border-color:#fca5a5}
.pos{color:#15803d;font-weight:700}.neg{color:#c81e1e;font-weight:700}.flat{color:#374151}
table{border-collapse:collapse;width:100%;font-size:14px}
th{text-align:left;background:#f1f3f6;font-size:12px;color:#4b5363;padding:6px 8px;
text-transform:uppercase;letter-spacing:.3px}td{padding:6px 8px;border-top:1px solid #eef0f3;
vertical-align:top}tbody tr:hover{background:#fafbfc}
.tip{display:inline-block;width:15px;height:15px;line-height:15px;text-align:center;
border-radius:50%;background:#cbd5e1;color:#1e293b;font-size:10px;margin-left:4px;
cursor:help;font-weight:700;text-transform:none}
.term{border-bottom:1px dotted #64748b;cursor:help}
.empty{color:#7b8494;font-style:italic;margin:6px 0}
.note{font-size:12px;color:#92400e;background:#fffbeb;padding:6px 8px;border-radius:6px}
.warnbar{background:#fff4e5;border:1px solid #f59e0b;color:#7c2d12;padding:8px 12px;
border-radius:8px;margin:10px 0;font-weight:600}
ul.rej{margin:4px 0 0;padding-left:16px;font-size:12px;color:#4b5363}ul.rej .n{font-weight:700}
.pstat{font-weight:700;font-size:12px;border-radius:10px;padding:1px 8px;background:#e5e7eb}
.pstat.done{background:#dcfce7;color:#166534}.pstat.failed{background:#fee2e2;color:#991b1b}
.pstat.skipped{background:#fef9c3;color:#854d0e}
ul.alerts{padding-left:16px;font-size:13px}ul.alerts li.critical{color:#b91c1c}
ul.alerts li.warn{color:#92400e}
.killbar{position:fixed;right:18px;bottom:18px;z-index:10}
#killbtn{background:#d0312d;color:#fff;font-size:20px;font-weight:800;border:0;
border-radius:12px;padding:16px 26px;cursor:pointer;box-shadow:0 4px 14px rgba(208,49,45,.45)}
#killbtn:hover{background:#b3221f}#killbtn:disabled{background:#9ca3af;cursor:wait}
#conn{position:fixed;left:0;right:0;top:0;background:#d0312d;color:#fff;text-align:center;
padding:6px;font-weight:700;display:none;z-index:11}
.tile.fvtile{background:#eff6ff;border-color:#bfdbfe}
.fvnote{font-size:13px;color:#1e3a8a;background:#eff6ff;padding:6px 8px;border-radius:6px}
svg.pnlchart{width:100%;height:auto;display:block}
svg.pnlchart text.ax{font-size:11px;fill:#7b8494}
svg.pnlchart text.dl{font-size:12px;fill:#1d2330;font-weight:600}
.legend{font-size:13px;color:#4b5363;margin:2px 0 4px}.legend .lg{margin-right:16px}
details.dberr{font-size:12px;color:#7b8494;margin-top:8px}
.sizes{margin:0 0 6px;font-size:14px}.sizes a{margin:0 3px}.totals{margin:0 0 8px}
.report{max-width:900px;margin:20px auto;background:#fff;padding:20px 28px;border-radius:10px}
.banner{border-radius:10px;padding:12px 16px;margin:0 0 10px;font-size:15px;color:#fff}
.banner.halt{background:#b91c1c}.banner.unhealthy{background:#c2410c}
.banner .btitle{font-size:24px;font-weight:800;letter-spacing:.4px;margin-bottom:4px}
.banner pre{background:rgba(0,0,0,.25);padding:6px 8px;border-radius:6px;white-space:pre-wrap;
font-size:12px;margin:6px 0 0}
"""

JS = """
const REFRESH_MS = __REFRESH_MS__;
async function refresh(){
  try{
    const r = await fetch('/body' + location.search, {cache:'no-store'});
    if(!r.ok) throw new Error(r.status);
    document.getElementById('main').innerHTML = await r.text();
    document.getElementById('conn').style.display='none';
  }catch(err){
    document.getElementById('conn').style.display='block';
  }
}
setInterval(refresh, REFRESH_MS);
async function killAll(){
  if(!confirm('This cancels ALL orders and stops all bots. Sure?')) return;
  const b = document.getElementById('killbtn'); b.disabled = true; b.textContent='Stopping...';
  try{
    const r = await fetch('/api/kill', {method:'POST',
      headers:{'X-Sigcup-Kill':'yes', 'Content-Type':'application/json'},
      body: JSON.stringify({reason:'kill button on dashboard'})});
    const j = await r.json();
    alert(j.message || JSON.stringify(j));
  }catch(err){
    alert('Could not reach the dashboard server. Run "sigcup kill" in a terminal NOW.');
  }
  b.disabled = false; b.textContent='STOP EVERYTHING'; refresh();
}
""".replace("__REFRESH_MS__", str(REFRESH_S * 1000))


def render_page(s: Snapshot, size: float = DEFAULT_BUCKET_SIZE) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>SIG Cup: {e(kill_word(s.header))}</title><style>{CSS}</style></head><body>"
        '<div id="conn">Dashboard server not answering. Numbers below may be old.</div>'
        f'<main id="main">{render_body(s, size)}</main>'
        '<div class="killbar"><button id="killbtn" onclick="killAll()" '
        'title="Kill switch: cancels every open order on SIG, stops all bots, and blocks new '
        'orders until Nate re-enables at the terminal.">STOP EVERYTHING</button></div>'
        f"<script>{JS}</script></body></html>"
    )


def render_report_page(title: str, md: str | None) -> str:
    body = render_markdown(md) if md else none_yet("This report doesn't exist yet.")
    return ('<!doctype html><html><head><meta charset="utf-8">'
            f"<title>{e(title)}</title><style>{CSS}</style></head><body>"
            f'<div class="report">{body}</div></body></html>')


# --------------------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------------------


def _jsonable(x: Any) -> Any:
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {k: _jsonable(v) for k, v in dataclasses.asdict(x).items()}
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, datetime):
        return x.isoformat()
    if isinstance(x, int | float | str | bool) or x is None:
        return x
    return str(x)


def _parse_size(raw: str | None) -> float:
    """``?size=40000`` (also "40k", "40,000"); anything odd falls back to the default."""
    if not raw:
        return DEFAULT_BUCKET_SIZE
    t = raw.strip().lower().replace(",", "").replace("$", "")
    mult = 1000.0 if t.endswith("k") else 1.0
    try:
        return clamp_size(float(t.rstrip("k")) * mult)
    except ValueError:
        return DEFAULT_BUCKET_SIZE


def create_app(data: DashboardData, kill: KillFn) -> FastAPI:
    app = FastAPI(title="sigcup dashboard", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/", response_class=HTMLResponse)
    async def index(size: str | None = None) -> HTMLResponse:
        return HTMLResponse(render_page(await data.snapshot(), _parse_size(size)),
                            headers={"Cache-Control": "no-store"})

    @app.get("/body", response_class=HTMLResponse)
    async def body(size: str | None = None) -> HTMLResponse:
        return HTMLResponse(render_body(await data.snapshot(), _parse_size(size)),
                            headers={"Cache-Control": "no-store"})

    @app.get("/api/snapshot")
    async def snapshot(request: Request) -> JSONResponse:
        snap = await data.snapshot()
        out = _jsonable(snap)
        out["sniper"].pop("report_md", None)
        out.pop("probe_report_md", None)
        out.pop("bucket_thin", None)  # large; the page shows what matters from it
        return JSONResponse(json.loads(json.dumps(out, default=str)))

    @app.get("/report/{name}", response_class=HTMLResponse)
    async def report(name: str) -> HTMLResponse:
        fname = REPORTS.get(name)
        if fname is None:
            raise HTTPException(status_code=404, detail="unknown report")
        return HTMLResponse(render_report_page(fname, data.files.report(fname)))

    @app.post("/api/kill")
    async def post_kill(
        payload: dict[str, Any] | None = None,
        x_sigcup_kill: str | None = Header(default=None, alias=KILL_HEADER),
    ) -> JSONResponse:
        if x_sigcup_kill != "yes":
            raise HTTPException(status_code=403, detail="missing kill confirmation header")
        reason = "kill button on dashboard"
        if isinstance(payload, dict) and isinstance(payload.get("reason"), str):
            reason = payload["reason"][:200] or reason
        log.warning("dashboard.kill_requested", reason=reason)
        res = await kill(reason)
        return JSONResponse({"ok": res.ok, "via": res.via, "message": res.message},
                            status_code=200 if res.ok else 502)

    @app.get("/healthz", response_class=PlainTextResponse)
    async def healthz() -> str:
        return "ok"

    return app


async def serve(app: FastAPI, port: int = DEFAULT_PORT) -> None:  # pragma: no cover
    config = uvicorn.Config(app, host=HOST, port=port, log_level="warning")
    await uvicorn.Server(config).serve()
