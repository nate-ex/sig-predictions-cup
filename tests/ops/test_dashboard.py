from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from sigcup.ops.dashboard import (
    create_app,
    render_body,
    render_markdown,
    render_page,
    render_pnl_chart,
)
from sigcup.ops.dashboard_queries import (
    SQL,
    DashboardData,
    LocalFiles,
    OrderRow,
    PgDataSource,
    bucket_estimates,
    build_fill_book,
    estimate_bucket,
    intent_edge,
    live_open_orders,
    parse_log_lines,
    parse_mode_label,
    pnl_history,
    reject_sentence,
    strategy_modes,
)
from sigcup.ops.remote_kill import KillResult, engage_kill
from sigcup.risk.state import KillFile

NOW = datetime(2026, 10, 1, 17, 0, tzinfo=UTC)  # 13:00 ET
T0 = datetime(2026, 10, 1, 16, 0, 1, tzinfo=UTC)


class FakeSource:
    def __init__(self, rows: dict[str, list[dict[str, Any]]] | None = None,
                 fail: BaseException | None = None) -> None:
        self.rows = rows or {}
        self.fail = fail
        self.calls: list[str] = []

    async def fetch(self, name: str, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.calls.append(name)
        assert sql.lstrip().upper().startswith("SELECT"), name
        if self.fail is not None:
            raise self.fail
        return list(self.rows.get(name, []))


def files(tmp_path: Path, kill: KillFile | None = None) -> LocalFiles:
    (tmp_path / "data" / "mappings").mkdir(parents=True)
    (tmp_path / "data" / "mappings" / "race_map.csv").write_text(
        "sig_market_id,sig_exchange_id,title\n388,1077,Will the Republicans win RI Senate?\n"
        "387,1076,Will the Democrats win RI Senate?\n")
    if kill is not None:
        (tmp_path / "data" / "kill_switch.json").write_text(kill.model_dump_json())
    (tmp_path / "logs").mkdir()
    (tmp_path / "reports").mkdir()
    return LocalFiles(tmp_path)


async def status_live() -> dict[str, Any]:
    return {"killed": False, "kill_reason": "", "paused": False, "pause_reason": "",
            "mode": "live:probe,sniper", "realtime_connected": True,
            "tasks": {"sniper": {"crashes": 0}, "fair_value": {"crashes": 1,
                                                              "last_error": "boom"}}}


def _sample_rows() -> dict[str, list[dict[str, Any]]]:
    ik1, ik2 = "11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"
    return {
        "last_activity": [{"ts": NOW - timedelta(seconds=5)}],
        "intent_counts": [
            {"family": "sniper", "intents": 5, "approved": 3, "rejected": 2, "mode": "live"},
            {"family": "leadlag", "intents": 1, "approved": 0, "rejected": 1,
             "mode": "paper"},
        ],
        "rejections": [{"family": "sniper", "reason": "edge_below_min", "n": 2},
                       {"family": "leadlag", "reason": "weird_new_code", "n": 1}],
        "orders": [
            {"idempotency_key": ik1, "exchange_id": "1077", "status": "filled",
             "order_id": "o1", "side": "yes", "action": "buy", "price": 0.40,
             "quantity": 100, "remaining_quantity": 0, "quantity_traded": 100,
             "total_cost": 40.0, "created_at": T0, "strategy": "sniper", "market_id": "388",
             "fair_value": 0.47, "intent_side": "yes", "intent_action": "buy",
             "intent_price": 0.40},
            {"idempotency_key": ik2, "exchange_id": "1076", "status": "resting",
             "order_id": "o2", "side": "no", "action": "buy", "price": 0.30,
             "quantity": 50, "remaining_quantity": 50, "quantity_traded": 0,
             "total_cost": 0.0, "created_at": T0, "strategy": "probe:P4",
             "market_id": "387", "fair_value": 0.6, "intent_side": "no",
             "intent_action": "buy", "intent_price": 0.30},
        ],
        "fills": [
            {"dedupe_key": "a", "order_id": "o1", "exchange_id": "1077", "market_id": "388",
             "side": "yes", "price": 0.40, "quantity": 100, "executed_at": T0,
             "strategy": "sniper", "intent_side": "yes", "intent_action": "buy"},
        ],
        "book_prices": [{"exchange_id": "1077", "mid": 0.5, "best_bid": 0.49,
                         "best_ask": 0.51, "ts": NOW}],
        "latest_events": [{"kind": "leaderboard_meta", "ts": NOW,
                           "payload": json.dumps({"my_rank": 42, "total": 3000})}],
        "recent_alerts": [{"ts": NOW, "kind": "alert",
                           "payload": {"level": "warn", "title": "LIVE trading enabled",
                                       "body": "<script>x</script>"}}],
        "resyncs": [{"recent": 1, "total": 3}],
        "api_health": [{"service": "sig", "calls": 100, "errors": 2, "n429": 1,
                        "last_ts": NOW}],
        "api_top_errors": [{"service": "sig", "status": 429, "error_code": "RATE_LIMITED",
                            "n": 1}],
        "recon": [{"ts": NOW, "trigger": "scheduled", "ok": True, "failures_1h": 0}],
        "sniper_counts": [{"candidates": 40, "chosen": 3, "runs": 1, "last_ts": T0}],
        "sniper_top": [{"ts": T0, "exchange_id": "1077", "side": "yes", "price": 0.4,
                        "fair_value": 0.47, "edge": 0.07, "size": 100}],
        "probe_results": [{"probe_id": "P1", "ts": NOW, "ok": True, "summary": "yes",
                           "detail": {"status": "ok", "answer": "Resting bids reserve cash",
                                      "question": "Do resting buy orders reserve balance?"}}],
    }


def sample_rows() -> dict[str, list[dict[str, Any]]]:
    rows = _sample_rows()
    # The page's open orders come from their own (fresh, indexed) query.
    rows["open_orders"] = [o for o in rows["orders"]
                           if o["status"] in ("pending", "sent", "resting", "unknown")]
    return rows


def data(tmp_path: Path, rows: dict[str, list[dict[str, Any]]] | None = None, *,
         status: Any = status_live, fail: BaseException | None = None,
         kill: KillFile | None = None) -> DashboardData:
    return DashboardData(FakeSource(rows, fail), status=status, files=files(tmp_path, kill),
                         now=lambda: NOW, cache_s=0)


# ------------------------------------------------------------------ pure helpers


def test_all_sql_is_select() -> None:
    for name, sql in SQL.items():
        assert sql.lstrip().upper().startswith("SELECT"), name
        for word in ("INSERT", "UPDATE ", "DELETE", "DROP", "TRUNCATE", "ALTER"):
            assert word not in sql.upper(), (name, word)


def test_parse_mode_label() -> None:
    assert parse_mode_label("live:probe,sniper") == {"probe", "sniper"}
    assert parse_mode_label("paper") == set()
    assert parse_mode_label(None) is None


def test_strategy_modes_disabled_and_unknown() -> None:
    kf = KillFile(disabled_strategies=["probe"])
    m = {s.family: s.mode for s in strategy_modes(["sniper", "probe", "mm"],
                                                  "live:sniper,probe", kf)}
    assert m == {"sniper": "LIVE", "probe": "OFF", "mm": "PAPER"}
    assert strategy_modes(["sniper"], None, None)[0].mode == "UNKNOWN"


def test_reject_sentence_known_and_unknown() -> None:
    assert "edge" in reject_sentence("edge_below_min")
    assert reject_sentence("brand_new_code") == "Blocked: brand new code."


def test_intent_edge() -> None:
    assert intent_edge(0.47, "yes", "buy", 0.40) == pytest.approx(0.07)
    assert intent_edge(0.47, "no", "buy", 0.50) == pytest.approx(0.03)
    # sell YES at 0.60 == buy NO at 0.40; fair NO = 0.53
    assert intent_edge(0.47, "yes", "sell", 0.60) == pytest.approx(0.13)
    assert intent_edge(None, "yes", "buy", 0.4) is None


def test_fill_book_netting_and_opener() -> None:
    fills = [
        {"exchange_id": "1", "market_id": "m", "side": "yes", "price": 0.40, "quantity": 10,
         "strategy": "sniper", "intent_side": "yes", "intent_action": "buy"},
        # probe buys 4 NO at YES price 0.55 -> NO cost 0.45; nets 4 pairs: 4*(1-.4-.45)=0.6
        {"exchange_id": "1", "market_id": "m", "side": "no", "price": 0.55, "quantity": 4,
         "strategy": "probe:P4", "intent_side": "no", "intent_action": "buy"},
    ]
    b = build_fill_book(fills)
    p = b.positions["1"]
    assert p.qty == pytest.approx(6) and p.cost == pytest.approx(2.4)
    assert p.opener == "sniper"
    assert b.realized_by_family["probe"] == pytest.approx(0.6)
    assert b.netted_pairs == pytest.approx(4)
    assert b.total_cost == pytest.approx(4.0 + 1.8)


def test_parse_log_lines_newest_wins() -> None:
    lines = [
        '{"account_value": 100000.0, "event": "app.pnl_cross_check", '
        '"timestamp": "2026-10-01T14:52:28Z"}',
        "not json",
        '{"drift_ms": 12.3, "event": "clock.drift", "timestamp": "2026-10-01T14:52:29Z"}',
        '{"text": "Heartbeat 10:52 ET\\nCash: 99,500 | Portfolio value: 100,100", '
        '"event": "alert", "timestamp": "2026-10-01T14:53:00Z"}',
        '{"account_value": 100250.5, "event": "app.pnl_cross_check", '
        '"timestamp": "2026-10-01T15:00:00Z"}',
    ]
    f = parse_log_lines(lines)
    assert f.account_value == 100250.5 and f.cash == 99500 and f.clock_drift_ms == 12.3
    assert f.account_value_ts == datetime(2026, 10, 1, 15, 0, tzinfo=UTC)


def test_markdown_escapes_html() -> None:
    out = render_markdown("# Title\n- **bold** <b>x</b>\n\n| a | b |\n|---|---|\n| 1 | 2 |")
    assert "<h3>Title</h3>" in out and "<b>bold</b>" in out
    assert "&lt;b&gt;x&lt;/b&gt;" in out
    assert "<td>1</td>" in out and "---" not in out


# ------------------------------------------------------------------ snapshot


async def test_empty_data_renders_no_data_yet(tmp_path: Path) -> None:
    snap = await data(tmp_path, {}, status=None).snapshot()
    assert snap.db_ok and snap.positions == [] and snap.fills == []
    assert snap.header.state_source == "state file" and snap.header.killed is False
    assert snap.money.pnl_total == 0.0 and snap.money.cash == 100_000
    page = render_page(snap)
    assert "No positions yet" in page and "No open orders" in page and "No fills yet" in page
    assert "trading app NOT answering" in page
    assert "STOP EVERYTHING" in page and "This cancels ALL orders and stops all bots. Sure?" in page
    assert "http://" not in page and "https://" not in page  # no CDNs
    assert {p.probe_id for p in snap.probes} >= {"P0", "P1", "P8"}
    assert all(p.status == "not run yet" for p in snap.probes)


async def test_db_down_degrades(tmp_path: Path) -> None:
    snap = await data(tmp_path, fail=ConnectionError("database unreachable (OSError)")
                      ).snapshot()
    assert not snap.db_ok and snap.errors
    html = render_body(snap)
    assert "Can't reach the database" in html and "TRADING ON" in html


async def test_sample_data(tmp_path: Path) -> None:
    snap = await data(tmp_path, sample_rows()).snapshot()
    h = snap.header
    assert h.app_reachable and h.killed is False
    modes = {m.family: m.mode for m in h.strategies}
    assert modes == {"sniper": "LIVE", "probe": "LIVE", "leadlag": "PAPER"}
    assert h.task_crashes == {"fair_value": "boom"}
    [pos] = snap.positions
    assert pos.title == "Will the Republicans win RI Senate?" and pos.side == "YES"
    assert pos.shares == 100 and pos.price == 0.5 and pos.value == pytest.approx(50)
    assert pos.unrealized == pytest.approx(10) and pos.strategy == "sniper"
    st = {s.family: s for s in snap.strategies}
    assert st["sniper"].orders_filled == 1 and st["sniper"].avg_edge == pytest.approx(0.07)
    assert st["sniper"].unrealized == pytest.approx(10) and st["sniper"].cost == 40
    assert st["sniper"].rejections[0][0] == "edge_below_min"
    assert st["probe"].orders_sent == 1
    assert [o.exchange_id for o in snap.open_orders] == ["1076"]
    m = snap.money
    assert m.estimated and m.cash == pytest.approx(99_960)
    assert m.portfolio_value == pytest.approx(100_010) and m.pnl_total == pytest.approx(10)
    assert m.rank == 42 and m.rank_total == 3000
    assert snap.sniper.candidates == 40 and snap.sniper.fills == 1
    p1 = next(p for p in snap.probes if p.probe_id == "P1")
    assert p1.status == "done" and "reserve" in p1.answer
    assert snap.health.n429_15m == 1 and snap.health.resyncs_15m == 1

    page = render_page(snap)
    assert "Will the Republicans win RI Senate?" in page and "#42 of 3,000" in page
    assert "smaller than the strategy" in page  # plain-English reject reason
    assert "&lt;script&gt;" in page and "<script>x" not in page
    assert "fair_value (boom)" in page


async def test_kill_state_from_file_when_app_down(tmp_path: Path) -> None:
    kf = KillFile(killed=True, kill_reason="daily loss stop")
    snap = await data(tmp_path, {}, status=None, kill=kf).snapshot()
    assert snap.header.killed is True and snap.header.kill_reason == "daily loss stop"
    html = render_body(snap)
    assert "STOPPED" in html and "daily loss stop" in html


async def test_log_account_value_used_when_newer_than_fills(tmp_path: Path) -> None:
    d = data(tmp_path, {})
    (tmp_path / "logs" / "live-2026-10-01.log").write_text(
        '{"account_value": 101500.0, "event": "app.pnl_cross_check", '
        '"timestamp": "2026-10-01T16:30:00Z"}\n')
    snap = await d.snapshot()
    assert snap.money.portfolio_value == 101_500 and snap.money.pnl_total == 1_500
    assert not snap.money.estimated or "estimate" in snap.money.cash_source


async def test_cache(tmp_path: Path) -> None:
    src = FakeSource({})
    d = DashboardData(src, files=files(tmp_path), now=lambda: NOW, cache_s=60)
    await d.snapshot()
    n = len(src.calls)
    await d.snapshot()
    assert len(src.calls) == n


# ------------------------------------------------------------------ P&L at our fair value


def fv_rows(fv_age_s: float = 30) -> dict[str, list[dict[str, Any]]]:
    """The 1077 NO example: cost 0.924, SIG mark 0.759 (YES 0.241), our FV 0.991."""
    return {
        "position_snapshots": [{"ts": NOW - timedelta(seconds=5), "source": "rest",
                                "exchange_id": "1077", "market_id": "388",
                                "quantity": -1000, "avg_cost": 0.924, "cost_basis": 924,
                                "current_price": 0.241, "unrealized_pnl": -165}],
        "fair_values": [{"exchange_id": "1077", "p": 0.009, "confidence": 0.9,
                         "ts": NOW - timedelta(seconds=fv_age_s)}],
        "latest_events": [{"kind": "account", "ts": NOW - timedelta(seconds=5),
                           "payload": {"balance": 50_000, "portfolio_value": 50_759}}],
    }


async def test_pnl_at_fair_value(tmp_path: Path) -> None:
    snap = await data(tmp_path, fv_rows()).snapshot()
    [p] = snap.positions
    assert p.side == "NO" and p.price == pytest.approx(0.759)
    assert p.fair_value == pytest.approx(0.991) and not p.fv_stale
    assert p.unrealized == pytest.approx(-165) and p.pnl_at_fv == pytest.approx(67)
    m = snap.money
    assert m.portfolio_value == 50_759 and m.pnl_total == pytest.approx(-49_241)
    assert m.unrealized_sig == pytest.approx(-165) and m.unrealized_fv == pytest.approx(67)
    # SIG value + shares x (FV - mark) == cash + shares x FV
    assert m.expected_settlement == pytest.approx(50_991)
    assert m.pnl_total_fv == pytest.approx(-49_009)
    assert m.fv_positions == 1 and m.fv_missing == 0
    page = render_page(snap)
    assert "P&amp;L at our fair value" in page and "Expected value at settlement" in page
    assert "50,991" in page and "-49,009" in page and "99.1¢" in page
    assert "232 BELOW our fair value" in page  # plain-English gap line
    assert "P&amp;L at our FV" in page and "+67" in page


async def test_stale_fair_value_is_not_used(tmp_path: Path) -> None:
    snap = await data(tmp_path, fv_rows(fv_age_s=7200)).snapshot()
    [p] = snap.positions
    assert p.fv_stale and p.fair_value == pytest.approx(0.991) and p.pnl_at_fv is None
    m = snap.money
    assert m.fv_missing == 1 and m.expected_settlement == pytest.approx(50_759)
    assert m.pnl_total_fv == pytest.approx(m.pnl_total)
    page = render_page(snap)
    assert "(old)" in page and "no fresh fair value" in page


async def test_no_fair_value_falls_back_to_sig_price(tmp_path: Path) -> None:
    rows = fv_rows()
    rows["fair_values"] = []
    snap = await data(tmp_path, rows).snapshot()
    [p] = snap.positions
    assert p.fair_value is None and p.pnl_at_fv is None
    assert snap.money.unrealized_fv == pytest.approx(-165)
    assert snap.money.pnl_total_fv == pytest.approx(snap.money.pnl_total)


def test_pnl_history_and_chart() -> None:
    rows = [
        {"ts": NOW - timedelta(minutes=10), "payload": json.dumps(
            {"portfolio_value": 99_000})},  # old event: no FV numbers
        {"ts": NOW - timedelta(minutes=5), "payload": {"pnl_total": -617.0,
                                                       "pnl_total_fv": 4_712.0}},
        {"ts": NOW, "payload": {"pnl_total": -500.0, "pnl_total_fv": 4_800.0}},
        {"ts": None, "payload": {}},
    ]
    pts = pnl_history(rows)
    assert [p.pnl_sig for p in pts] == [-1_000, -617, -500]
    assert [p.pnl_fv for p in pts] == [None, 4_712, 4_800]
    svg = render_pnl_chart(pts)
    assert '<svg class="pnlchart"' in svg and svg.count("<path") == 2
    assert "P&amp;L at our fair value: +4,800" in svg and "SIG&#x27;s P&amp;L: -500" in svg
    assert "older points have no fair-value number" in svg
    assert "<title>" in svg  # hover values
    assert "Not enough history" in render_pnl_chart(pts[:1])


async def test_snapshot_json_has_fv_fields(tmp_path: Path) -> None:
    rows = fv_rows()
    rows["pnl_history"] = [{"ts": NOW, "payload": {"pnl_total": 1.0, "pnl_total_fv": 2.0}}]

    async def kill(reason: str) -> KillResult:
        return KillResult(True, "x", "y")

    with TestClient(create_app(data(tmp_path, rows), kill)) as c:
        j = c.get("/api/snapshot").json()
    assert j["money"]["pnl_total_fv"] == pytest.approx(-49_009)
    assert j["money"]["expected_settlement"] == pytest.approx(50_991)
    assert j["positions"][0]["pnl_at_fv"] == pytest.approx(67)
    assert j["positions"][0]["fair_value"] == pytest.approx(0.991)
    assert j["pnl_history"][0]["pnl_fv"] == 2.0
    assert "orders_hidden" in j


# ------------------------------------------------------------------ live open orders only


async def test_orders_from_before_last_startup_are_hidden(tmp_path: Path) -> None:
    rows = sample_rows()
    rows["last_startup"] = [{"ts": T0 + timedelta(seconds=1)}]  # orders created at T0
    snap = await data(tmp_path, rows).snapshot()
    assert snap.open_orders == [] and snap.orders_hidden == 1
    html = render_body(snap)
    assert "No open orders right now." in html and "1 older order record" in html
    # strategy counts still use every row
    assert {s.family: s for s in snap.strategies}["probe"].orders_sent == 1


async def test_orders_after_startup_are_shown(tmp_path: Path) -> None:
    rows = sample_rows()
    rows["last_startup"] = [{"ts": T0 - timedelta(minutes=1)}]
    snap = await data(tmp_path, rows).snapshot()
    assert [o.exchange_id for o in snap.open_orders] == ["1076"] and snap.orders_hidden == 0
    rows["last_startup"] = [{"ts": None}]  # never started with recon: show all
    snap = await data(tmp_path / "b", rows).snapshot()
    assert len(snap.open_orders) == 1


def test_live_open_orders_helper() -> None:
    def row(ts: datetime | None) -> OrderRow:
        return OrderRow(ts, "catcher", "t", "1", "YES", "buy", 0.4, 10, 10, 0, "resting",
                        "resting")
    rs = [row(T0 - timedelta(hours=1)), row(T0), row(None), row(T0 + timedelta(hours=1))]
    live, hidden = live_open_orders(rs, T0)
    assert hidden == 1 and live == rs[1:]
    assert live_open_orders(rs, None) == (rs, 0)


# ------------------------------------------------------------------ web app


def test_routes_and_kill_header(tmp_path: Path) -> None:
    calls: list[str] = []

    async def kill(reason: str) -> KillResult:
        calls.append(reason)
        return KillResult(True, "trading app", "STOPPED.")

    app = create_app(data(tmp_path, sample_rows()), kill)
    with TestClient(app) as c:
        r = c.get("/")
        assert r.status_code == 200 and "Positions" in r.text
        assert c.get("/body").status_code == 200
        j = c.get("/api/snapshot").json()
        assert j["money"]["rank"] == 42
        assert c.get("/report/sniper").status_code == 200
        assert c.get("/report/../../etc").status_code == 404
        assert c.post("/api/kill", json={}).status_code == 403
        assert calls == []
        r = c.post("/api/kill", json={"reason": "test"}, headers={"X-Sigcup-Kill": "yes"})
        assert r.status_code == 200 and r.json()["ok"] and calls == ["test"]


@respx.mock
async def test_engage_kill_via_control_api() -> None:
    respx.post("http://127.0.0.1:8787/kill").mock(return_value=httpx.Response(
        200, json={"killed": True, "confirmed": True, "cancelled": {"sniper": 2}}))

    async def cli(reason: str) -> tuple[int, str]:
        raise AssertionError("cli must not run")

    res = await engage_kill("http://127.0.0.1:8787", "r", cli=cli)
    assert res.ok and res.via == "trading app"


@respx.mock
async def test_engage_kill_falls_back_to_cli() -> None:
    respx.post("http://127.0.0.1:8787/kill").mock(side_effect=httpx.ConnectError("down"))
    seen: list[str] = []

    async def cli(reason: str) -> tuple[int, str]:
        seen.append(reason)
        return 0, "KILLED."

    res = await engage_kill("http://127.0.0.1:8787", "why", cli=cli)
    assert res.ok and res.via == "command line" and seen == ["why"]

    async def bad(reason: str) -> tuple[int, str]:
        return 1, "ERROR"

    respx.post("http://127.0.0.1:8787/kill").mock(return_value=httpx.Response(500))
    res = await engage_kill("http://127.0.0.1:8787", "why", cli=bad)
    assert not res.ok


# ------------------------------------------------------------------ optional real DB


@pytest.mark.skipif(os.environ.get("SIGCUP_DB_TESTS") != "1",
                    reason="set SIGCUP_DB_TESTS=1 to run against local Postgres")
async def test_real_db_readonly() -> None:
    src = PgDataSource("postgresql://sigcup:sigcup@127.0.0.1:5433/sigcup")
    try:
        try:
            await src.fetch("ping", "SELECT 1 AS x")
        except ConnectionError:
            pytest.skip("local Postgres unreachable")
        d = DashboardData(src, files=LocalFiles(), cache_s=0)
        snap = await d.snapshot()
        assert snap.db_ok, snap.errors
        assert not snap.errors, snap.errors
        with pytest.raises(Exception, match="read-only"):
            await src.fetch("w", "CREATE TEMP TABLE x (a int)")
    finally:
        await src.aclose()


# ------------------------------------------------------------------ deep buckets


def _orders(lasts: dict[int, float], exhausted_at: int | None = None) -> dict[str, Any]:
    return {str(k): {"last": v, "vwap": v, "shares": 0.0, "dollars": float(k),
                     "exhausted": k == exhausted_at, "reach": v, "move": 0.0}
            for k, v in lasts.items()}


def thin_row(ex: str = "1077") -> dict[str, Any]:
    buy = {1000: 0.10, 5000: 0.12, 10000: 0.15, 25000: 0.20, 50000: 0.40, 100000: 0.60}
    sell = {1000: 0.07, 5000: 0.06, 10000: 0.05, 25000: 0.04, 50000: 0.02, 100000: 0.01}
    return {"exchange_id": ex, "title": "RI Senate (R)", "fair": 0.08, "confidence": 0.9,
            "verified": True, "fair_fresh": True, "best_bid": 0.07, "best_ask": 0.09,
            "mid": 0.08, "buy": {"orders": _orders(buy), "depth": {}},
            "sell": {"orders": _orders(sell), "depth": {}}}


def bucket(bid: str, price: float, qty: float, *, side: str = "no", ex: str = "1077",
           resting: float | None = None, state: str = "resting") -> dict[str, Any]:
    rq = qty if resting is None else resting
    return {"id": bid, "exchange_id": ex, "side": side, "price": price,
            "cost": round(qty * price), "qty": qty, "state": state, "resting_qty": rq,
            "resting_cost": round(rq * price), "through_fair": 0.1, "fills": 0,
            "filled_qty": 0, "filled_cost": 0, "gift": 0, "note": "", "expires_at": None}


def manual(buckets: list[dict[str, Any]]) -> dict[str, Any]:
    return {"count": len(buckets), "resting": sum(1 for b in buckets if b["resting_qty"] > 0),
            "resting_cost": sum(b["resting_cost"] for b in buckets), "fills": 2,
            "filled_cost": 900, "gift": 310, "buckets": buckets}


def test_bucket_estimate_reached_and_not_reached() -> None:
    # We buy NO at 0.80 / 0.71 / 0.55 = we sell YES at 0.20 / 0.29 / 0.45.
    bs = [bucket("c", 0.55, 1000), bucket("a", 0.80, 1000), bucket("b", 0.71, 1000)]
    est = estimate_bucket("1077", "no", bs, thin_row(), 40_000)
    assert [r.yes_price for r in est.rungs] == [0.20, 0.29, 0.45]
    # $40k is 60% of the way from $25k (0.20) to $50k (0.40).
    assert est.pushed_to == pytest.approx(0.32)
    assert est.reached == 2 and [r.reached for r in est.rungs] == [True, True, False]
    assert est.rungs[0].per_share == pytest.approx(0.12)
    assert est.rungs[1].per_share == pytest.approx(0.21)
    # Plenty of buyer money left at both rungs, so each sells its full 1,000 shares.
    assert est.shares == pytest.approx(2000)
    assert est.profit == pytest.approx(1000 * 0.12 + 1000 * 0.21)
    assert est.cash == pytest.approx(1000 * 0.80 + 1000 * 0.71)
    # A $10k buyer only gets to 0.15: nothing of ours is reached.
    small = estimate_bucket("1077", "no", bs, thin_row(), 10_000)
    assert small.available and small.reached == 0 and small.profit == 0
    assert small.pushed_to == pytest.approx(0.15)


def test_bucket_estimate_partial_fill_and_earlier_rungs_absorb() -> None:
    # Reaching 0.29 needs 25,000 + 25,000 * 0.09 / 0.20 = 36,250 of the 40,000.
    bs = [bucket("a", 0.80, 5000), bucket("b", 0.71, 50_000)]
    est = estimate_bucket("1077", "no", bs, thin_row(), 40_000)
    r1, r2 = est.rungs
    assert r1.shares == pytest.approx(5000)  # 15,000 left / 0.20 = 75,000 > 5,000
    # 40,000 - 36,250 - 1,000 absorbed by rung 1 = 2,750 dollars / 0.29 per share.
    assert r2.shares == pytest.approx(2750 / 0.29)
    assert r2.shares < r2.qty
    assert est.profit == pytest.approx(5000 * 0.12 + (2750 / 0.29) * 0.21)
    # A rung that is not resting yet counts with its planned size; a done rung with 0.
    waiting = estimate_bucket("1077", "no", [bucket("a", 0.80, 800, resting=0,
                                                    state="waiting to place")],
                              thin_row(), 40_000)
    assert waiting.shares == pytest.approx(800) and waiting.resting == 0
    done = estimate_bucket("1077", "no", [bucket("a", 0.80, 800, resting=0,
                                                 state="done (filled, refill off)")],
                           thin_row(), 40_000)
    assert done.shares == 0


def test_bucket_estimate_yes_side_mirror() -> None:
    # We buy YES at 0.03 and 0.015; a $40k seller pushes 0.04 -> 0.02 (60%): 0.028.
    bs = [bucket("b", 0.015, 1000, side="yes"), bucket("a", 0.03, 1000, side="yes")]
    est = estimate_bucket("1077", "yes", bs, thin_row(), 40_000)
    assert [r.yes_price for r in est.rungs] == [0.03, 0.015]
    assert est.pushed_to == pytest.approx(0.028)
    assert [r.reached for r in est.rungs] == [True, False]
    assert est.rungs[0].per_share == pytest.approx(0.05)
    assert est.shares == pytest.approx(1000)
    assert est.profit == pytest.approx(50) and est.cash == pytest.approx(30)


def test_bucket_estimate_book_runs_out() -> None:
    row = thin_row()
    row["buy"]["orders"] = _orders({1000: 0.10, 5000: 0.12, 10000: 0.15, 25000: 0.20},
                                   exhausted_at=25000)
    row["buy"]["orders"]["25000"].update(dollars=18_000.0, reach=0.99)
    est = estimate_bucket("1077", "no", [bucket("a", 0.20, 1000)], row, 40_000)
    # The book is empty after $18k, so the buyer reaches our 0.80 rung with $22k left.
    assert est.pushed_to == pytest.approx(0.99) and est.reached == 1
    assert est.shares == pytest.approx(1000) and est.profit == pytest.approx(720)


def test_bucket_estimates_missing_thinness_row_and_sorting() -> None:
    m = manual([bucket("x", 0.80, 1000, ex="9999"), bucket("a", 0.80, 1000),
                bucket("s", 0.71, 10, ex="1076")])
    rows = {"1077": thin_row(), "1076": thin_row("1076")}
    ests = bucket_estimates(m, rows, 40_000, titles={"9999": "Mystery market"})
    assert [b.exchange_id for b in ests] == ["1077", "1076", "9999"]  # best profit first
    missing = ests[-1]
    assert not missing.available and missing.profit == 0 and missing.pushed_to is None
    assert missing.title == "Mystery market" and missing.rungs[0].yes_price == 0.20
    assert all(not b.available for b in bucket_estimates(m, None, 40_000))
    assert bucket_estimates(None, rows, 40_000) == []


async def test_buckets_section_renders_with_and_without_data(tmp_path: Path) -> None:
    # No trading app at all: a short note, not an error.
    snap = await data(tmp_path, {}, status=None).snapshot()
    page = render_page(snap)
    assert "Our deep buckets: what we make if someone buys big" in page
    assert "Not available right now" in page
    assert page.index('id="buckets"') < page.index('id="thinness"')

    m = manual([bucket("a", 0.80, 1000), bucket("b", 0.71, 1000), bucket("c", 0.55, 1000)])

    async def status() -> dict[str, Any]:
        return {**(await status_live()), "sweep_buckets": {"manual": m}}

    calls = 0

    async def thin() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"sell_basis": "proceeds", "rows": [thin_row(), thin_row("555")]}

    d = DashboardData(FakeSource({}), status=status, thinness=thin, files=files(tmp_path / "a"),
                      now=lambda: T0 + timedelta(minutes=5), cache_s=0.0)
    snap = await d.snapshot()
    await d.snapshot()
    assert calls == 1  # the thinness table is cached for 5 s
    assert set(snap.bucket_thin or {}) == {"1077"}
    page = render_page(snap)  # default $40k
    assert "A buyer of $40k pushes the price to" in page
    assert "0.20 / 0.29 / 0.45" in page and "3 of 3 resting" in page
    assert "<b>0.32</b>" in page and "2 of 3" in page and "+0.12 / +0.21" in page
    assert "Will the Republicans win RI Senate?" in page
    assert "<b>1</b> markets covered" in page and "<b>2</b> fills so far" in page
    assert "+0.12" not in render_page(snap, 10_000)
    assert "A buyer of $10k" in render_page(snap, 10_000)

    # Thinness table down: prices and status still show, estimates are blank.
    d2 = DashboardData(FakeSource({}), status=status, files=files(tmp_path / "b"),
                       now=lambda: T0 + timedelta(minutes=5))
    page = render_page(await d2.snapshot())
    assert "0.20 / 0.29 / 0.45" in page and "not available right now" in page


async def test_buckets_section_shows_when_the_books_were_last_read(tmp_path: Path) -> None:
    m = manual([bucket("a", 0.80, 1000)])
    line = "Order books for these markets were last read"

    def status_fn(rt: dict[str, Any] | None) -> Any:
        async def status() -> dict[str, Any]:
            return {**(await status_live()), "sweep_buckets": {"manual": m}, "realtime": rt}
        return status

    async def page(rt: dict[str, Any] | None, sub: str) -> str:
        d = DashboardData(FakeSource({}), status=status_fn(rt), files=files(tmp_path / sub),
                          now=lambda: T0 + timedelta(minutes=5))
        return render_page(await d.snapshot())

    with_data = await page({"healthy": False, "priority_books": {
        "enabled": True, "oldest_book_age_s": 17.4, "median_book_age_s": 9.0}}, "a")
    assert f"{line} 17 s ago (oldest)" in with_data
    # No block, no realtime, or no age yet: the line is simply left out.
    assert line not in await page({"healthy": True}, "b")
    assert line not in await page(None, "c")
    assert line not in await page({"priority_books": {"oldest_book_age_s": None}}, "d")


def test_size_query_parameter(tmp_path: Path) -> None:
    async def kill(reason: str) -> KillResult:
        return KillResult(True, "trading app", "STOPPED.")

    app = create_app(data(tmp_path, sample_rows()), kill)
    with TestClient(app) as c:
        assert "<b>[$40k]</b>" in c.get("/").text
        r = c.get("/body?size=25000")
        assert r.status_code == 200 and "<b>[$25k]</b>" in r.text
        assert 'href="/?size=100000"' in r.text
        assert "<b>[$40k]</b>" in c.get("/?size=banana").text
        assert "bucket_thin" not in c.get("/api/snapshot").json()


# ------------------------------------------------------------------ halt / health banners


async def test_halt_banner_from_status_with_minutes_and_reenable(tmp_path: Path) -> None:
    async def status() -> dict[str, Any]:
        return {**(await status_live()), "killed": True, "kill_reason": "recon drift",
                "kill_actor": "auto:recon",
                "killed_at": (NOW - timedelta(minutes=135)).isoformat(),
                "alerts": {"telegram_configured": True, "degraded": False}}

    snap = await data(tmp_path, sample_rows(), status=status).snapshot()
    h = snap.header
    assert h.killed_at == NOW - timedelta(minutes=135) and h.kill_actor == "auto:recon"
    body = render_body(snap)
    assert body.index('class="banner halt"') < body.index('class="header"')
    assert "TRADING HALTED for 2 h 15 min" in body and "(by auto:recon)" in body
    assert "recon drift" in body and "sigcup.cli enable" in body
    assert "APP UNHEALTHY" not in body


async def test_halt_banner_from_state_file_when_app_down(tmp_path: Path) -> None:
    kf = KillFile(killed=False, paused=True, pause_reason="hourly loss stop",
                  paused_at=NOW - timedelta(minutes=7))
    snap = await data(tmp_path, {}, status=None, kill=kf).snapshot()
    body = render_body(snap)
    assert "TRADING PAUSED for 7 min" in body and "hourly loss stop" in body
    assert "APP UNHEALTHY" in body and "NOT answering" in body


async def test_no_banner_when_trading_and_healthy(tmp_path: Path) -> None:
    async def status() -> dict[str, Any]:
        return {**(await status_live()),
                "sweep_buckets": {"manual": manual([bucket("a", 0.80, 1000)])}}

    snap = await data(tmp_path, sample_rows(), status=status).snapshot()
    assert 'class="banner' not in render_body(snap)


async def test_alert_delivery_failing_banner(tmp_path: Path) -> None:
    async def status() -> dict[str, Any]:
        return {**(await status_live()), "alerts": {
            "telegram_configured": True, "degraded": True, "consecutive_failures": 4,
            "failing_since": (NOW - timedelta(minutes=20)).isoformat(),
            "last_error": "telegram sendMessage failed: HTTP 502"}}

    body = render_body(await data(tmp_path, sample_rows(), status=status).snapshot())
    assert "TELEGRAM ALERTS ARE FAILING" in body and "4 sends failed" in body
    assert "HTTP 502" in body and "since 12:40" in body


async def test_quarantine_banner_lists_each_exchange(tmp_path: Path) -> None:
    async def status() -> dict[str, Any]:
        return {**(await status_live()), "quarantine": [
            {"exchange_id": "1060", "since": NOW.isoformat(),
             "until": (NOW + timedelta(minutes=30)).isoformat(),
             "reason": "drift not explained", "ours": 0.0, "sig": -574.0}]}

    body = render_body(await data(tmp_path, sample_rows(), status=status).snapshot())
    assert "MARKETS QUARANTINED (1)" in body and "1060: ours=0.0 sig=-574.0" in body
    assert "drift not explained" in body


async def test_unhealthy_banner_feed_down_no_life_and_no_telegram(tmp_path: Path) -> None:
    async def status() -> dict[str, Any]:
        return {**(await status_live()), "realtime_connected": False,
                "alerts": {"telegram_configured": False, "degraded": False}}

    rows = sample_rows()
    rows["last_activity"] = [{"ts": NOW - timedelta(minutes=10)}]
    body = render_body(await data(tmp_path, rows, status=status).snapshot())
    assert "APP UNHEALTHY" in body and "DISCONNECTED" in body
    assert "No sign of life" in body and "Telegram is not configured" in body


# ------------------------------------------------------------------ positions: SIG snapshot


def _pos(ts: datetime, ex: str, q: float) -> dict[str, Any]:
    return {"ts": ts, "source": "rest", "exchange_id": ex, "market_id": "388",
            "quantity": q, "avg_cost": 0.4, "cost_basis": abs(q) * 0.4,
            "current_price": 0.5, "unrealized_pnl": 0}


async def test_positions_empty_when_newer_sig_snapshot_has_none(tmp_path: Path) -> None:
    """The snapshotter writes no position rows when SIG has none: the newer account
    event proves the old batch is stale (the closed position must not linger)."""
    rows = sample_rows()
    rows["position_snapshots"] = [_pos(NOW - timedelta(minutes=30), "1077", 100)]
    rows["latest_events"] = [*rows["latest_events"],
                             {"kind": "account", "ts": NOW - timedelta(seconds=20),
                              "payload": {"balance": 100_000}}]
    snap = await data(tmp_path, rows).snapshot()
    assert snap.positions == [] and snap.positions_as_of == NOW - timedelta(seconds=20)
    assert "No open positions on SIG" in render_body(snap)


async def test_positions_follow_latest_sig_batch_not_fills(tmp_path: Path) -> None:
    """Our fills say we hold 1077 (bought just now); SIG's latest batch (3 min old,
    the newest there is) says we only hold 1076: SIG wins."""
    rows = sample_rows()
    old = NOW - timedelta(minutes=3)
    rows["position_snapshots"] = [_pos(old, "1076", -50),
                                  _pos(old - timedelta(minutes=10), "1077", 100)]
    rows["latest_events"] = [*rows["latest_events"],
                             {"kind": "account", "ts": old, "payload": {}}]
    rows["fills"] = [{**rows["fills"][0], "executed_at": NOW - timedelta(seconds=30)}]
    snap = await data(tmp_path, rows).snapshot()
    assert [(p.exchange_id, p.side, p.shares) for p in snap.positions] == [("1076", "NO", 50)]
    assert snap.positions_as_of == old
    assert "positions list as of" in render_body(snap)


async def test_positions_from_fills_only_without_any_sig_snapshot(tmp_path: Path) -> None:
    snap = await data(tmp_path, sample_rows()).snapshot()
    assert [p.exchange_id for p in snap.positions] == ["1077"]
    assert snap.positions_as_of is None
    assert "rebuilt from our own fills" in render_body(snap)


# ------------------------------------------------------------------ speed: query tiers


def test_page_queries_are_bounded() -> None:
    """10-20: /api/snapshot took 12-21 s. Queries the page waits for must be bounded by
    time or by an index probe; the unbounded lifetime counters live in the slow tier."""
    from sigcup.ops.dashboard_queries import SLOW_QUERIES

    assert "interval '1 hour'" in SQL["resyncs"]
    assert "interval '10 minutes'" in SQL["position_snapshots"]
    for name in ("book_prices", "trade_prices", "fair_values", "latest_events"):
        assert "LATERAL" in SQL[name] and "LIMIT 1" in SQL[name], name
    assert "status = ANY" in SQL["open_orders"]
    assert SQL["last_activity"].count("now() - interval '1 day'") == 3
    for name in ("intent_counts", "rejections", "orders", "sniper_counts", "sniper_top",
                 "gift_sweeps", "pnl_history"):
        assert name in SLOW_QUERIES, name


class GatedSource(FakeSource):
    """Slow-tier queries block until ``gate`` is set (after the first round)."""

    def __init__(self, rows: dict[str, list[dict[str, Any]]]) -> None:
        super().__init__(rows)
        import asyncio

        self.gate = asyncio.Event()
        self.block = False

    async def fetch(self, name: str, sql: str, *args: Any) -> list[dict[str, Any]]:
        from sigcup.ops.dashboard_queries import SLOW_QUERIES

        if self.block and name in SLOW_QUERIES:
            await self.gate.wait()
        return await super().fetch(name, sql, *args)


async def test_slow_tier_is_cached_and_never_blocks_the_page(tmp_path: Path) -> None:
    import asyncio

    rows = sample_rows()
    src = GatedSource(rows)
    d = DashboardData(src, status=status_live, files=files(tmp_path), now=lambda: NOW,
                      cache_s=0, slow_ttl_s={"intent_counts": 0.0, "sniper_counts": 3600.0})
    snap = await d.snapshot()  # first load: waited for
    assert snap.loading == [] and snap.sniper.candidates == 40
    assert {s.family for s in snap.strategies} >= {"sniper", "leadlag"}
    n_sniper = src.calls.count("sniper_counts")
    src.block = True
    rows["intent_counts"] = []  # what the (blocked) refresh would return
    snap = await asyncio.wait_for(d.snapshot(), 2.0)  # stale intent_counts: not waited for
    assert next(s for s in snap.strategies if s.family == "sniper").intents == 5
    assert src.calls.count("sniper_counts") == n_sniper  # still fresh: not re-run
    src.gate.set()
    await asyncio.sleep(0.01)
    snap = await d.snapshot()
    assert next(s for s in snap.strategies if s.family == "sniper").intents == 0
    await d.aclose()


async def test_slow_tier_first_load_timeout_shows_loading(tmp_path: Path) -> None:
    src = GatedSource(sample_rows())
    src.block = True
    d = DashboardData(src, status=status_live, files=files(tmp_path), now=lambda: NOW,
                      cache_s=0, slow_ttl_s={"sniper_counts": 60.0}, slow_first_wait_s=0.01)
    snap = await d.snapshot()
    assert "sniper_counts" in snap.loading and snap.sniper.candidates == 0
    assert "Still loading in the background: " in render_body(snap)
    assert "sniper_counts" in render_body(snap)
    src.gate.set()
    await d.aclose()


async def test_slow_tier_error_keeps_last_rows_and_retries_later(tmp_path: Path) -> None:
    class Flaky(FakeSource):
        fail_slow = False

        async def fetch(self, name: str, sql: str, *args: Any) -> list[dict[str, Any]]:
            if self.fail_slow and name == "sniper_counts":
                raise TimeoutError("canceling statement due to statement timeout")
            return await super().fetch(name, sql, *args)

    src = Flaky(sample_rows())
    d = DashboardData(src, status=status_live, files=files(tmp_path), now=lambda: NOW,
                      cache_s=0, slow_ttl_s={"sniper_counts": 0.0})
    assert (await d.snapshot()).sniper.candidates == 40
    src.fail_slow = True
    await d.snapshot()  # starts the failing refresh
    if d._slow_task is not None:
        await d._slow_task
    snap = await d.snapshot()
    assert snap.sniper.candidates == 40  # last good rows kept
    assert "statement timeout" in snap.errors["sniper_counts"]
    await d.aclose()


async def test_pg_long_queries_get_their_own_timeout() -> None:
    executed: list[str] = []

    class Conn:
        async def execute(self, sql: str) -> None:
            executed.append(sql)

        async def fetch(self, sql: str, *args: Any, timeout: float | None = None  # noqa: ASYNC109
                        ) -> list[dict[str, Any]]:
            executed.append(f"fetch timeout={timeout}")
            return [{"x": 1}]

        def transaction(self, readonly: bool = False) -> Any:
            assert readonly
            return _Ctx(None)

    class _Ctx:
        def __init__(self, v: Any) -> None:
            self.v = v

        async def __aenter__(self) -> Any:
            return self.v

        async def __aexit__(self, *a: Any) -> None:
            return None

    class Pool:
        def acquire(self) -> Any:
            return _Ctx(Conn())

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            executed.append("pool.fetch")
            return [{"x": 2}]

    src = PgDataSource("postgresql://x", long_queries={"slow"}, long_timeout_ms=45_000)
    src._pool = Pool()
    assert await src.fetch("slow", "SELECT 1") == [{"x": 1}]
    assert executed == ["SET LOCAL statement_timeout = 45000", "fetch timeout=46.0"]
    assert await src.fetch("fast", "SELECT 1") == [{"x": 2}]
    assert executed[-1] == "pool.fetch"


# ------------------------------------------------------------------ gift capture

def _sweep(ts: datetime, ex: str = "1077", direction: str = "buy", ref: float = 0.20,
           far: float = 0.35, gift: float = 4_000.0) -> dict[str, Any]:
    return {"exchange_id": ex, "ts": ts, "direction": direction, "ref": ref, "far_px": far,
            "shares": 50_000, "levels": 6, "dollars": 12_000.0, "gift": gift}


def _fill(ts: datetime, side: str, price: float, qty: float, ex: str = "1077",
          ) -> dict[str, Any]:
    return {"dedupe_key": f"{ts}{side}", "order_id": "x", "exchange_id": ex,
            "market_id": "388", "side": side, "price": price, "quantity": qty,
            "executed_at": ts, "strategy": "bucket", "intent_side": side,
            "intent_action": "buy"}


def test_match_catches_and_windows() -> None:
    from sigcup.ops.dashboard_queries import gift_windows, match_catches, sweep_rows

    s_buy = NOW - timedelta(hours=2)
    s_sell = NOW - timedelta(days=3)
    sweeps = sweep_rows([_sweep(s_sell, direction="sell", ref=0.60, far=0.45, gift=900),
                         _sweep(s_buy)], {"1077": "RI Senate (R)"})
    assert [s.direction for s in sweeps] == ["buy", "sell"]  # newest first
    assert sweeps[0].title == "RI Senate (R)" and sweeps[0].move == pytest.approx(0.15)
    fills = [
        _fill(s_buy + timedelta(seconds=1), "no", 0.30, 1000),  # caught: sold YES at .30
        _fill(s_buy, "yes", 0.30, 500),  # wrong side for a buy sweep: not a catch
        _fill(s_buy + timedelta(seconds=30), "no", 0.30, 700),  # too late
        _fill(s_buy, "no", 0.30, 100, ex="999"),  # other market
    ]
    match_catches(sweeps, fills)
    assert sweeps[0].caught_shares == 1000
    assert sweeps[0].caught_gift == pytest.approx(100.0)  # 1000 x (0.30 - 0.20)
    assert sweeps[1].caught_shares == 0
    day, week = gift_windows(sweeps, NOW)
    assert (day.sweeps, day.caught, day.gift) == (1, 1, 4000)
    assert day.gift_caught == pytest.approx(100) and day.gift_missed == pytest.approx(3900)
    assert (week.sweeps, week.caught, week.gift) == (2, 1, 4900)
    assert week.gift_missed == pytest.approx(4800)


def test_match_catches_sell_sweep_and_one_fill_one_sweep() -> None:
    from sigcup.ops.dashboard_queries import match_catches, sweep_rows

    t = NOW - timedelta(minutes=5)
    sweeps = sweep_rows([_sweep(t, direction="sell", ref=0.60, far=0.45),
                         _sweep(t + timedelta(seconds=1), direction="sell", ref=0.60,
                                far=0.45)])
    match_catches(sweeps, [_fill(t, "yes", 0.50, 200)])  # bought YES at .50, 10 pts under
    assert sum(s.caught_shares for s in sweeps) == 200  # counted once, not twice
    assert sum(s.caught_gift for s in sweeps) == pytest.approx(20.0)


def test_rung_sides_and_expiry() -> None:
    from sigcup.ops.dashboard_queries import rung_sides

    b1 = bucket("a", 0.80, 1000) | {"expires_at": (NOW + timedelta(hours=3)).isoformat()}
    b2 = bucket("b", 0.75, 1000, ex="1076") | {"expires_at": (NOW + timedelta(hours=1))
                                                .isoformat()}
    b3 = bucket("c", 0.30, 1000, side="yes")
    b4 = bucket("d", 0.25, 1000, side="yes", resting=0, state="waiting")
    sides, resting, configured, cost, expiry = rung_sides(manual([b1, b2, b3, b4]))
    by = {s.side: s for s in sides}
    assert (resting, configured) == (3, 4) and expiry == NOW + timedelta(hours=1)
    assert (by["no"].rungs, by["no"].markets) == (2, 2)
    assert by["no"].resting_cost == pytest.approx(800 + 750)
    assert (by["yes"].rungs, by["yes"].resting_cost) == (1, 300)
    assert cost == pytest.approx(1850)
    assert rung_sides(None)[1:3] == (0, 0)


def test_parse_ladder_log() -> None:
    from sigcup.ops.dashboard_queries import parse_ladder_log

    st = parse_ladder_log([
        "2026-10-11T18:58:12Z error: URLError(ConnectionRefusedError(111))",
        "2026-10-11T19:00:12Z error: URL2026-10-20T16:34:20Z restart (Nate 10-20)",
        "2026-10-20T16:34:33Z cash=174201 sides=30 kept=0 deleted=0 added=30 rejected=[]",
        "garbage",
        "2026-10-20T16:36:45Z skip: rows=0 cash=174201",
    ])
    assert st.source == "log"
    assert st.last_ok == datetime(2026, 10, 20, 16, 34, 33, tzinfo=UTC)
    assert st.last_line.startswith("skip:")
    assert st.last_line_ts == datetime(2026, 10, 20, 16, 36, 45, tzinfo=UTC)
    assert parse_ladder_log([]).last_ok is None


async def test_gift_panel_and_zero_rung_banner(tmp_path: Path) -> None:
    rows = sample_rows()
    rows["gift_sweeps"] = [_sweep(NOW - timedelta(hours=1))]
    rows["fills"] = [*rows["fills"], _fill(NOW - timedelta(hours=1), "no", 0.30, 1000)]
    snap = await data(tmp_path, rows).snapshot()  # status_live: no bucket bot at all
    g = snap.gift
    assert g is not None and g.zero_rungs and not g.bucket_bot
    assert g.windows is not None and g.windows[0].caught == 1
    body = render_body(snap)
    assert "ZERO RUNGS: WE CANNOT CATCH SWEEPS" in body
    assert "the bucket bot is not reporting at all" in body
    assert body.index("ZERO RUNGS") < body.index('class="header"')
    assert body.index('id="gift"') < body.index('id="buckets"')
    assert "Sweeps seen vs caught" in body and "big BUYER: 0.200 -&gt; 0.350" in body

    # Rungs set up but none resting: still the alarm, with the reason.
    async def none_resting() -> dict[str, Any]:
        return {**(await status_live()), "sweep_buckets": {"manual": manual(
            [bucket("a", 0.80, 1000, resting=0, state="waiting")])}}

    body = render_body(await data(tmp_path / "b", rows, status=none_resting).snapshot())
    assert "1 rungs are set up but none is resting on SIG" in body

    # Killed: the halt banner explains it; no extra zero-rung banner.
    async def killed() -> dict[str, Any]:
        return {**(await status_live()), "killed": True, "kill_reason": "x"}

    body = render_body(await data(tmp_path / "c", rows, status=killed).snapshot())
    assert "ZERO RUNGS" not in body and "TRADING HALTED" in body

    # App down: unknown, not "zero" (the app-down banner covers it).
    snap = await data(tmp_path / "d", rows, status=None).snapshot()
    assert snap.gift is not None and not snap.gift.zero_rungs


async def test_gift_panel_with_rungs_and_ladder_log(tmp_path: Path) -> None:
    async def status() -> dict[str, Any]:
        return {**(await status_live()), "sweep_buckets": {
            "fills": 3, "gift_at_fill": 1234.0,
            "model": {"live_sweeps": 5, "ready_at": (NOW - timedelta(days=2)).isoformat()},
            "manual": manual([bucket("a", 0.80, 1000), bucket("b", 0.30, 500, side="yes")])}}

    d = data(tmp_path, sample_rows(), status=status)
    (tmp_path / "logs" / "ladder_sync.log").write_text(
        "2026-10-01T16:57:00Z cash=174201 sides=30 kept=30 deleted=0 added=0 rejected=[]\n")
    snap = await d.snapshot()
    g = snap.gift
    assert g is not None and not g.zero_rungs and g.rungs == 2
    assert (g.app_sweeps, g.app_fills, g.app_gift) == (5, 3, 1234.0)
    assert g.ladder.source == "log" and g.ladder.last_ok == NOW - timedelta(minutes=3)
    body = render_body(snap)
    assert 'class="banner' not in body
    assert "ladder_sync last good pass: 3 min ago" in body
    assert "1 rungs · 1 markets · 800 resting" in body
    assert "No sweeps in the last 7 days." in body

    # ladder_sync silent for 20 min: orange problem line + red tile.
    (tmp_path / "logs" / "ladder_sync.log").write_text(
        "2026-10-01T16:40:00Z cash=1 sides=1 kept=1 deleted=0 added=0 rejected=[]\n"
        "2026-10-01T16:42:00Z error: URLError(ConnectionRefusedError(111))\n")
    body = render_body(await d.snapshot())
    assert "APP UNHEALTHY" in body and "ladder_sync last good pass: 20 min ago" in body
    assert "error: URLError" in body


def test_ladder_liveness_unknown_without_log(tmp_path: Path) -> None:
    async def kill(reason: str) -> KillResult:
        return KillResult(True, "trading app", "STOPPED.")

    async def status() -> dict[str, Any]:
        return {**(await status_live()),
                "sweep_buckets": {"manual": manual([bucket("a", 0.80, 1000)])}}

    d = data(tmp_path, sample_rows(), status=status)  # no logs/ladder_sync.log here
    with TestClient(create_app(d, kill)) as c:
        c.get("/api/snapshot", headers={"User-Agent": "Python-urllib/3.12"})
        j = c.get("/api/snapshot").json()
        assert j["gift"]["ladder"]["source"] == "unknown"  # never a false "stale"
        assert "APP UNHEALTHY" not in c.get("/body").text
