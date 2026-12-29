from __future__ import annotations

from datetime import timedelta

import pytest

from sigcup.agents.analytics import (
    d_sign,
    dr_violations,
    external_ids,
    fill_direction,
    fv_edges,
    lead_lag,
    leaderboard_movers,
    market_rows,
    markouts,
    mm_behavior,
    position_rows,
    rejection_stats,
    venue_disagreements,
)
from tests.agents.fakes import NOW, book, fv, meta

S = timedelta(seconds=1)


def test_market_rows_and_fv_edges() -> None:
    metas = {"1": meta("1", "D"), "2": meta("2", "R")}
    rows = market_rows([book("1", 0.40, 0.48), book("2", 0.55, 0.63)],
                       [fv("1", 0.52), fv("2", 0.50)], metas, NOW)
    by = {r["exchange_id"]: r for r in rows}
    assert by["1"]["edge_buy_yes"] == pytest.approx(0.04)
    assert by["2"]["edge_buy_no"] == pytest.approx(0.05)
    edges = fv_edges(rows, 0.02)
    assert [(e["exchange_id"], e["buy"]) for e in edges] == [("2", "no"), ("1", "yes")]


def test_fv_edges_skips_stale_and_low_confidence() -> None:
    rows = market_rows([book("1", 0.40, 0.48), book("2", 0.40, 0.48)],
                       [fv("1", 0.60, ts=NOW - timedelta(minutes=11)),
                        fv("2", 0.60, conf=0.3)], {}, NOW)
    assert fv_edges(rows, 0.02) == []


def test_dr_violations_both_sides_and_third_party() -> None:
    metas = {"d": meta("d", "D", state="NE"), "r": meta("r", "R", state="NE", third=True),
             "d2": meta("d2", "D", state="DE"), "r2": meta("r2", "R", state="DE")}
    rows = market_rows([book("d", 0.30, 0.38), book("r", 0.35, 0.43),
                        book("d2", 0.92, 0.99), book("r2", 0.11, 0.19)], [], metas, NOW)
    v = {(x["race"], x["type"]): x for x in dr_violations(rows, metas, 0.01)}
    ne = v[("NE-senate", "buy_both_yes")]
    assert ne["sum_asks"] == pytest.approx(0.81) and ne["riskless"] is False
    de = v[("DE-senate", "buy_both_no")]
    assert de["sum_bids"] == pytest.approx(1.03) and de["riskless"] is True


def test_dr_no_violation_inside_buffer() -> None:
    metas = {"d": meta("d", "D"), "r": meta("r", "R")}
    rows = market_rows([book("d", 0.46, 0.50), book("r", 0.495, 0.54)], [], metas, NOW)
    assert dr_violations(rows, metas, 0.01) == []


def test_venue_disagreements() -> None:
    f = fv("1", 0.5, sources=[{"source": "kalshi", "p": 0.48, "spread": 0.01},
                              {"source": "polymarket", "p": 0.53, "spread": 0.02}])
    out = venue_disagreements([f, fv("2", 0.5)], {"1": meta("1", "D")}, 0.03)
    assert len(out) == 1 and out[0]["gap"] == pytest.approx(0.05)


def test_lead_lag_followed_and_unfollowed() -> None:
    metas = {"1": meta("1", "D", kalshi="K1"), "2": meta("2", "R", kalshi="K2")}
    ids = external_ids([], metas)
    books = [book("1", 0.46, 0.54, ts=NOW), book("1", 0.48, 0.56, ts=NOW + 3 * S),
             book("2", 0.46, 0.54, ts=NOW)]
    ext = [
        {"ts": NOW + 1 * S, "source": "kalshi", "external_id": "K1", "bid": 0.49, "ask": 0.51},
        {"ts": NOW + 2 * S, "source": "kalshi", "external_id": "K1", "bid": 0.51, "ask": 0.53},
        {"ts": NOW + 1 * S, "source": "kalshi", "external_id": "K2", "bid": 0.49, "ask": 0.51},
        {"ts": NOW + 2 * S, "source": "kalshi", "external_id": "K2", "bid": 0.46, "ask": 0.48},
    ]
    out = lead_lag(books, ext, ids, 0.01)
    k = out["per_source"]["kalshi"]
    assert k["moves"] == 2
    assert k["followed"]["n"] == 1 and k["followed"]["median_s"] == pytest.approx(1.0)
    assert k["not_followed"] == 1


def test_fill_direction() -> None:
    assert fill_direction("yes", "buy") == 1
    assert fill_direction("no", "buy") == -1
    assert fill_direction("no", "sell") == 1
    assert fill_direction("yes", None) == 1


def test_markouts_by_strategy() -> None:
    fills = [{"executed_at": NOW, "exchange_id": "1", "side": "no", "price": 0.60,
              "quantity": 100, "action": "buy", "strategy": "sniper", "intent_fair_value": 0.55}]
    series = [book("1", 0.56, 0.64, ts=NOW - S), book("1", 0.52, 0.60, ts=NOW + 30 * S),
              book("1", 0.62, 0.70, ts=NOW + 200 * S)]
    out = markouts(fills, series, NOW + timedelta(minutes=10))
    s = out["sniper"]
    # bought NO at YES-price 0.60; mid 0.56 at +60 s -> +4 c; mid 0.66 at +300 s -> -6 c
    assert s["markout_cents_wavg"]["60s"] == pytest.approx(4.0)
    assert s["markout_cents_wavg"]["300s"] == pytest.approx(-6.0)
    assert s["markout_cents_wavg"]["3600s"] is None  # horizon in the future
    assert s["expected_edge_cents_wavg"] == pytest.approx(5.0)
    assert s["cost"] == pytest.approx(40.0)


def test_d_sign_policy_definition() -> None:
    assert d_sign("D", 10) == 1
    assert d_sign("R", -10) == 1
    assert d_sign("R", 10) == -1
    assert d_sign("D", -10) == -1
    assert d_sign(None, 10) == 0


def test_position_rows_exposure() -> None:
    metas = {"1": meta("1", "D", kalshi="K1"), "2": meta("2", "R")}
    markets = {"1": {"sig_mid": 0.5, "fv": 0.55, "sig_bid": 0.46, "sig_ask": 0.54},
               "2": {"sig_mid": 0.3, "fv": 0.25}}
    positions = [{"exchange_id": "1", "quantity": 100, "avg_cost": 0.45, "cost_basis": None},
                 {"exchange_id": "2", "quantity": -200, "avg_cost": 0.70, "cost_basis": 140.0}]
    out = position_rows(positions, markets, metas, [], {("kalshi", "K1"): 0.56},
                        {("kalshi", "K1"): 0.50}, {"1": 0.50}, NOW)
    assert out["d_delta_total"] == pytest.approx(45.0 + 140.0)
    p1 = next(p for p in out["positions"] if p["exchange_id"] == "1")
    assert p1["upnl_at_mid"] == pytest.approx(5.0)
    assert p1["external"]["kalshi"]["chg_1h"] == pytest.approx(0.06)
    p2 = next(p for p in out["positions"] if p["exchange_id"] == "2")
    assert p2["side"] == "NO" and p2["side_value_at_mid"] == pytest.approx(0.7)


def test_leaderboard_movers() -> None:
    t0, t1 = NOW - timedelta(hours=1), NOW
    rows = [
        {"ts": t0, "period": "all", "rank": 1, "profile_id": "a", "username": "alice",
         "pnl": 100.0, "trades_count": 5},
        {"ts": t0, "period": "all", "rank": 2, "profile_id": "b", "username": "bob",
         "pnl": 50.0, "trades_count": 1},
        {"ts": t1, "period": "all", "rank": 1, "profile_id": "b", "username": "bob",
         "pnl": 900.0, "trades_count": 40},
        {"ts": t1, "period": "all", "rank": 2, "profile_id": "a", "username": "alice",
         "pnl": 120.0, "trades_count": 6},
        {"ts": t1, "period": "all", "rank": 3, "profile_id": "c", "username": "carol",
         "pnl": 80.0, "trades_count": 2},
    ]
    out = leaderboard_movers(rows)
    assert out["snapshots"] == 2
    assert out["biggest_movers"][0]["username"] == "bob"
    assert out["biggest_movers"][0]["pnl_change"] == pytest.approx(850.0)
    assert out["biggest_movers"][0]["rank_change"] == 1
    assert [n["username"] for n in out["new_in_top"]] == ["carol"]
    assert leaderboard_movers([]) == {"snapshots": 0}


def test_mm_behavior_refill() -> None:
    series = [book("1", 0.46, 0.54, ts=NOW), book("1", 0.46, 0.54, ts=NOW + S, depth=200),
              book("1", 0.46, 0.54, ts=NOW + 4 * S),
              book("9", 0.1, 0.2, ts=NOW, origin="rest")]
    out = mm_behavior(series)
    assert out["exchanges_with_changes"] == 1
    assert out["refill_events"] == 2  # bid and ask side each dropped and refilled
    assert out["median_refill_s"] == pytest.approx(3.0)


def test_rejection_stats() -> None:
    out = rejection_stats([{"strategy": "sniper", "approved": False, "reasons": ["FV_STALE"]},
                           {"strategy": "sniper", "approved": True, "reasons": []}])
    assert out["sniper"] == {"approved": 1, "rejected": 1, "top_reasons": {"FV_STALE": 1}}


def test_positions_from_fills_nets_and_keeps_avg_cost() -> None:
    from sigcup.agents.analytics import positions_from_fills

    t = NOW
    fills = [
        {"executed_at": t, "exchange_id": "1", "side": "no", "price": 0.60, "quantity": 100,
         "action": "buy"},
        {"executed_at": t + S, "exchange_id": "1", "side": "no", "price": 0.50,
         "quantity": 100, "action": "buy"},
        {"executed_at": t + 2 * S, "exchange_id": "1", "side": "no", "price": 0.55,
         "quantity": 50, "action": "sell"},
        {"executed_at": t, "exchange_id": "2", "side": "yes", "price": 0.3, "quantity": 10,
         "action": "buy"},
        {"executed_at": t + S, "exchange_id": "2", "side": "yes", "price": 0.4, "quantity": 10,
         "action": "sell"},
    ]
    out = positions_from_fills(fills)
    assert len(out) == 1
    p = out[0]
    # NO cost 0.40 and 0.50 -> avg 0.45; selling 50 keeps the average.
    assert p["quantity"] == pytest.approx(-150) and p["avg_cost"] == pytest.approx(0.45)
