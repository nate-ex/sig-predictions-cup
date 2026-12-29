"""Manual deep buckets (Nate 10-02 ~10:45 ET; POST /bucket/manual): add / list / delete,
placement in one batch, refill, cancel on a stale fair value or a lost edge, persistence."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from sigcup.core.models import AlertLevel, Fill, FillEvent, Side
from sigcup.ops.control_api import create_app
from sigcup.ops.kill_switch import KillSwitch
from sigcup.risk.state import RiskState
from tests.bots.test_sweep_buckets import OLD, BucketConfig, Env
from tests.risk.fakes import FakeWriteClient, no_sleep

EX = "1077"  # Env.add(): fair YES 0.01 -> NO fair 0.99


def _env(**kw: Any) -> Env:
    env = Env(BucketConfig(size_model="shares", min_write_spacing_s=0.1,
                           reprice_min_age_s=0.0, **{**OLD, **kw}))
    env.add()
    return env


def _add(env: Env, **kw: Any) -> dict[str, Any]:
    body = {"exchange_id": EX, "catch_side": "no", "price": 0.40, "cost": 5_000, **kw}
    return env.bot.add_manual(body)


def _manual_intents(env: Env) -> list[Any]:
    return [i for i in env.gw.intents if "manual" in i.reason]


def _fill(env: Env, intent: Any, qty: float | None = None) -> None:
    oid = next(r.order_id for r in env.gw.records.values() if r.intent_id == intent.intent_id)
    env.bus.publish_nowait(FillEvent(fill=Fill(
        order_id=oid, exchange_id=EX, market_id=f"m{EX}", side=intent.side,
        price=round(1 - intent.price, 3), quantity=qty or intent.quantity,
        executed_at=env.clock.now())))


async def test_add_place_list_delete() -> None:
    env = _env()
    res = _add(env, note="thin book")
    assert res["ok"], res
    b = res["bucket"]
    # Someone market-buys YES up to 0.60 -> we buy NO at 0.40: 5,000 / 0.40 = 12,500 sh.
    assert b["side"] == "no" and b["price"] == 0.40 and b["qty"] == 12_500
    assert b["state"] == "waiting to place" and b["through_fair"] == pytest.approx(0.59)
    await env.run_for(2)
    ints = _manual_intents(env)
    assert len(ints) == 1 and len(env.gw.batches) == 1
    i = ints[0]
    assert i.strategy == "bucket" and i.side is Side.NO and i.price == pytest.approx(0.40)
    assert i.quantity == 12_500 and i.min_edge == pytest.approx(0.10)
    row = env.bot.list_manual()[0]
    assert row["state"] == "resting" and row["resting_qty"] == 12_500
    assert row["resting_cost"] == 5_000
    s = env.bot.summary()["manual"]
    assert s["count"] == 1 and s["resting_cost"] == 5_000 and s["fills"] == 0
    # Delete: removed at once, its order is cancelled from the next tick.
    out = env.bot.remove_manual(b["id"])
    assert out["ok"] and out["orders_cancelling"] == 1 and env.bot.list_manual() == []
    await env.run_for(2)
    assert len(env.gw.cancels) == 1 and len(_manual_intents(env)) == 1
    assert not env.bot.remove_manual(b["id"])["ok"]
    assert env.gw.cancel_all_calls == 0


@pytest.mark.parametrize(("kw", "msg"), [
    ({"catch_side": "yes"}, "through our fair"),  # buying YES at 0.40 with fair 0.01
    ({"price": 0.95}, "through our fair"),  # NO fair 0.99: only 4 pts
    ({"price": 0.403}, "tick"),
    ({"price": 1.2}, "price must be in"),
    ({"exchange_id": "nope"}, "unknown exchange_id"),
    ({"catch_side": "maybe"}, "catch_side"),
    ({"cost": 0}, "cost must be > 0"),
    ({"cost": 0.1}, "buys no share"),
    ({"ttl_h": 0}, "ttl_h"),
    ({"refill": "no"}, "refill"),
    ({"size": 5}, "unknown field"),
])
def test_add_rejections(kw: dict[str, Any], msg: str) -> None:
    env = _env()
    res = _add(env, **kw)
    assert not res["ok"] and msg in res["error"], res
    assert env.bot.manual == {}


async def test_ladder_one_batch_and_bypasses_cash_model_and_max_buckets() -> None:
    env = _env(max_buckets=0, min_ev_per_hour=1e9)
    env.cash = None  # cash unknown: deep buckets place nothing, manual buckets still go
    assert _add(env, price=0.40)["ok"] and _add(env, price=0.30, cost=3_000)["ok"]
    assert _add(env, catch_side="yes", price=0.005, cost=100)["ok"] is False  # 0.5 pt
    await env.run_for(2)
    assert len(env.gw.batches) == 1  # the whole ladder in ONE write
    assert sorted(i.price for i in env.gw.intents) == pytest.approx([0.30, 0.40])
    assert all(i.strategy == "bucket" for i in env.gw.intents)
    await env.run_for(5)
    assert len(env.gw.batches) == 1  # resting: nothing is sent twice


async def test_refill_after_fill_and_refill_false() -> None:
    env = _env()
    a = _add(env, price=0.40)["bucket"]["id"]
    b = _add(env, price=0.30, cost=3_000, refill=False)["bucket"]["id"]
    await env.run_for(2)
    first = {round(i.price, 3): i for i in env.gw.intents}
    _fill(env, first[0.4])
    _fill(env, first[0.3])
    await env.run_for(3)
    prices = sorted(round(i.price, 3) for i in _manual_intents(env))
    assert prices == [0.3, 0.4, 0.4]  # 0.40 re-placed, 0.30 (refill false) not
    rows = {r["id"]: r for r in env.bot.list_manual()}
    assert rows[a]["fills"] == 1 and rows[a]["filled_cost"] == 5_000
    assert rows[a]["gift"] == pytest.approx(12_500 * 0.59, abs=1)
    assert rows[a]["state"] == "resting"
    assert rows[b]["state"].startswith("done") and rows[b]["resting_qty"] == 0
    s = env.bot.summary()
    assert s["manual"]["fills"] == 2 and s["fills"] == 2  # in the bot's fill accounting
    assert s["filled_cost"] == pytest.approx(5_000 + 3_000, abs=1)
    assert any(x.title.startswith("Manual bucket filled") for x in env.bot.alerts)


async def test_replaced_when_the_order_expires_and_dropped_at_ttl() -> None:
    env = _env(order_ttl_s=10.0)
    assert _add(env, ttl_h=30 / 3600)["ok"]  # the bucket itself lives 30 s
    ends = next(iter(env.bot.manual.values())).expires_at
    await env.run_for(2)
    assert len(_manual_intents(env)) == 1
    await env.run_for(16)  # the 10 s order expired (+ grace): placed again
    assert len(_manual_intents(env)) == 2
    await env.run_for(40)
    assert env.bot.manual == {}  # bucket TTL over: gone, nothing new
    n = len(_manual_intents(env))
    await env.run_for(15)
    assert len(_manual_intents(env)) == n
    # No order outlives its bucket by more than the 5 s minimum order life (and an order
    # still resting when its bucket ends is cancelled).
    assert all(i.expiration is not None and i.expiration <= ends + timedelta(seconds=5)
               for i in _manual_intents(env))
    assert not [o for o in env.bot.live_orders() if not o.cancel_requested]


async def test_cancel_on_stale_or_low_confidence_fair_and_unverified_mapping() -> None:
    for breaker in ("stale", "low_conf", "unverified"):
        env = _env()
        assert _add(env)["ok"]
        await env.run_for(2)
        assert len(_manual_intents(env)) == 1 and not env.gw.cancels
        for _ in range(10):
            if breaker == "stale":
                env.fv.vals[EX] = (0.01, 1.0, 120.0)
            elif breaker == "low_conf":
                env.fv.vals[EX] = (0.01, 0.3, 0.0)
            else:
                env.maps.add(EX, verified=False)
            await env.bot.step()
            env.clock.advance(0.5)
        assert len(env.gw.cancels) == 1, breaker
        assert len(_manual_intents(env)) == 1, breaker  # nothing placed meanwhile
        assert env.bot.list_manual()[0]["state"].startswith("held"), breaker
        warns = [a for a in env.bot.alerts if a.title == "Manual bucket held"]
        assert len(warns) == 1 and warns[0].level is AlertLevel.WARN, breaker
        # Back to normal: it goes back by itself.
        env.maps.add(EX)
        env.fv.set(EX, 0.01)
        await env.run_for(3)
        assert len(_manual_intents(env)) == 2, breaker


async def test_edge_gone_cancels_warns_once_and_waits() -> None:
    env = _env()
    assert _add(env)["ok"]
    await env.run_for(2)
    env.fv.set(EX, 0.55)  # NO fair 0.45: only 5 pts through 0.40 (< 10)
    await env.run_for(6)
    assert len(env.gw.cancels) == 1 and len(_manual_intents(env)) == 1
    assert sum(1 for a in env.bot.alerts if a.title == "Manual bucket held") == 1
    assert "through fair" in env.bot.list_manual()[0]["state"]
    # A 3-pt fair-value move alone does NOT cancel a manual bucket (deep buckets re-price).
    env.fv.set(EX, 0.01)
    await env.run_for(3)
    assert len(_manual_intents(env)) == 2
    env.fv.set(EX, 0.06)
    await env.run_for(5)
    assert len(env.gw.cancels) == 1 and len(_manual_intents(env)) == 2


async def test_persistence_across_restart(tmp_path: Path) -> None:
    path = tmp_path / "manual_buckets.json"
    env = _env()
    env.bot.manual_path = path
    mid = _add(env, note="keep me")["bucket"]["id"]
    saved = json.loads(path.read_text())
    assert [r["id"] for r in saved] == [mid] and saved[0]["note"] == "keep me"
    await env.run_for(2)
    _fill(env, _manual_intents(env)[0], qty=2_500)
    await env.run_for(1)
    # "Restart": a new bot reads the file, keeps the fills, and places the bucket again.
    env2 = _env()
    env2.bot.manual_path = path
    env2.bot._load_manual()
    row = env2.bot.list_manual()[0]
    assert row["id"] == mid and row["fills"] == 1 and row["filled_qty"] == 2_500
    await env2.run_for(2)
    assert len(_manual_intents(env2)) == 1
    env2.bot.remove_manual(mid)
    assert json.loads(path.read_text()) == []


def test_control_api_endpoints(tmp_path: Path) -> None:
    env = _env()
    ks = KillSwitch(state=RiskState(tmp_path / "k.json"), clients={"ops": FakeWriteClient()},
                    tournament_id="t-1", sleep=no_sleep)
    c = TestClient(create_app(kill_switch=ks, token=None, manual_buckets=lambda: env.bot))
    one = {"exchange_id": EX, "catch_side": "no", "price": 0.40, "cost": 5_000}
    r = c.post("/bucket/manual", json=one)
    assert r.status_code == 200 and r.json()["ok"] and len(r.json()["added"]) == 1
    # A list: each item accepted or rejected on its own.
    r = c.post("/bucket/manual", json=[{**one, "price": 0.30}, {**one, "catch_side": "yes"}])
    assert r.status_code == 200 and r.json()["ok"] is False
    assert len(r.json()["added"]) == 1 and r.json()["rejected"][0]["index"] == 1
    assert c.post("/bucket/manual", json={**one, "price": 0.403}).status_code == 422
    listed = c.get("/bucket/manual").json()
    assert listed["count"] == 2
    mid = listed["buckets"][0]["id"]
    assert c.delete(f"/bucket/manual/{mid}").status_code == 200
    assert c.delete(f"/bucket/manual/{mid}").status_code == 404
    assert c.get("/bucket/manual").json()["count"] == 1
    # Token configured -> required for the writes.
    c2 = TestClient(create_app(kill_switch=ks, token="s3cret", manual_buckets=lambda: env.bot))
    assert c2.post("/bucket/manual", json=one).status_code == 401
    # Bot not running -> 404.
    c3 = TestClient(create_app(kill_switch=ks, token=None, manual_buckets=lambda: None))
    assert c3.get("/bucket/manual").status_code == 404
