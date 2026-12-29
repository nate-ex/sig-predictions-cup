"""SIG cancels an order at admission (2026-10-02 afternoon): ``POST /orders/batch`` answers
200 and the item comes back ``open: false`` with nothing traded and no order id. The
bucket bot used to count that as "placed" and re-send the same order about every 3 s
(3,447 such answers in two hours). It is now a rejection: the side (deep / forecast
ladder), the near ladder on that side, or the manual bucket pauses for
``admission_cancel_cooldown_s`` and Nate gets ONE alert per affected side."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pytest
import structlog

from sigcup.bots.sweep_buckets import BucketConfig, admission_cancelled
from sigcup.core.models import OrderIntent, OrderRecord, OrderStatus
from tests.bots.test_sweep_buckets import OLD, Env, _fc, accept
from tests.bots.test_sweep_buckets_ladders import _fl_env, _near_env

ALERT = "SIG cancelled a bucket order on arrival"


def refuse(env: Env, when: Callable[[OrderIntent], bool] = lambda i: True) -> None:
    """SIG's admission cancel for the intents ``when`` picks; the rest are accepted."""

    async def submit_batch(intents: Sequence[OrderIntent]) -> list[Any]:
        env.gw.batches.append(list(intents))
        out = []
        for i in intents:
            dec, rec = accept(i)
            assert rec is not None and rec.order_id
            if when(i):
                rec = rec.model_copy(update={
                    "status": OrderStatus.CANCELLED, "order_id": None,
                    "remaining_quantity": 0.0, "http_status": 200})
            else:
                env.gw.records[rec.order_id] = rec
            out.append((dec, rec))
        return out

    env.gw.submit_batch = submit_batch  # type: ignore[method-assign]


def restore(env: Env) -> None:
    del env.gw.submit_batch  # type: ignore[attr-defined]


def alerts(env: Env) -> list[Any]:
    return [a for a in env.bot.alerts if a.title == ALERT]


def test_admission_cancelled_predicate() -> None:
    _, rec = accept(OrderIntent.model_validate(_intent_row()))
    assert rec is not None and not admission_cancelled(rec) and not admission_cancelled(None)
    gone = rec.model_copy(update={"status": OrderStatus.CANCELLED, "order_id": None})
    assert admission_cancelled(gone)
    # Something traded before the rest was cancelled: that is a fill, not a refusal.
    assert not admission_cancelled(gone.model_copy(update={"quantity_traded": 5.0}))
    assert not admission_cancelled(rec.model_copy(update={"status": OrderStatus.REJECTED}))


def _intent_row() -> dict[str, Any]:
    from tests.risk.fakes import intent

    return intent("1077", strategy="bucket").model_dump()


async def test_deep_bucket_pauses_instead_of_resending() -> None:
    env = Env()
    env.add()
    env.seed()
    refuse(env)
    with structlog.testing.capture_logs() as logs:
        await env.run_for(120)
    assert len(env.gw.batches) == 1, len(env.gw.batches)  # was: one batch every ~3 s
    assert env.bot.live_orders() == []
    lines = [e for e in logs if e["event"] == "bucket.admission_cancelled"]
    assert len(lines) == len(env.gw.intents)
    assert all(e["pause_s"] == 600.0 and e["ladder"] == "deep" for e in lines)
    assert not [e for e in logs if e["event"] == "bucket.placed"]
    assert len(alerts(env)) == 1 and "Not re-sent for 600s" in alerts(env)[0].body
    s = env.bot.summary()
    assert s["rejections"] == {"sig:admission_cancelled": len(env.gw.intents)}
    # After the pause it tries again (one batch), and is accepted this time: placed,
    # and the next refusal on that side would alert again.
    restore(env)
    await env.run_for(600)
    assert len(env.gw.batches) == 2 and env.bot.live_orders()
    assert env.bot._admission_alerted == set()
    assert len(alerts(env)) == 1


async def test_pause_is_tunable_and_one_alert_per_episode() -> None:
    env = Env(BucketConfig(size_model="shares", min_write_spacing_s=0.1,
                           reprice_min_age_s=0.0, admission_cancel_cooldown_s=60.0, **OLD))
    env.add()
    env.seed()
    refuse(env)
    await env.run_for(200)
    assert 3 <= len(env.gw.batches) <= 4  # every 60 s, not every 3 s
    assert len(alerts(env)) == 1  # still refused: no second alert


async def test_manual_bucket_pauses_only_that_bucket() -> None:
    env = Env(BucketConfig(size_model="shares", min_write_spacing_s=0.1,
                           reprice_min_age_s=0.0, **OLD))
    env.add()
    a = env.bot.add_manual({"exchange_id": "1077", "catch_side": "no", "price": 0.40,
                            "cost": 5_000})["bucket"]
    b = env.bot.add_manual({"exchange_id": "1077", "catch_side": "no", "price": 0.30,
                            "cost": 5_000})["bucket"]
    refuse(env, lambda i: abs(i.price - 0.40) < 1e-9)
    await env.run_for(120)
    sent = [round(i.price, 3) for i in env.gw.intents]
    assert sorted(sent) == [0.3, 0.4]  # each exactly once
    assert a["id"] in env.bot.manual_cooldown and b["id"] not in env.bot.manual_cooldown
    rows = {r["id"]: r for r in env.bot.list_manual()}
    assert rows[b["id"]]["state"] == "resting" and rows[a["id"]]["resting_qty"] == 0
    assert len(alerts(env)) == 1 and "manual bucket " + a["id"] in alerts(env)[0].body


async def test_near_ladder_pauses_that_side() -> None:
    env = _near_env()
    refuse(env)
    await env.run_for(300)
    assert len(env.gw.batches) == 1, len(env.gw.batches)
    assert env.bot.near_cooldown and not env.bot.cooldown
    assert len(alerts(env)) == 1  # one per side, not one per ladder level


async def test_forecast_ladder_pauses_that_side() -> None:
    env = _fl_env()
    assert env.bot.submit_forecast(_fc(confidence=0.9))["ok"]
    refuse(env)
    await env.run_for(120)  # the ladder re-plans every 30 s
    assert len(env.gw.batches) == 1, len(env.gw.batches)
    assert len(alerts(env)) == 1


def test_default_and_live_tunable() -> None:
    from sigcup.bots.sweep_buckets import BUCKET_RESTART_ONLY
    from sigcup.bots.sweep_buckets import BucketConfig as Live

    assert Live().admission_cancel_cooldown_s == 600.0
    assert "admission_cancel_cooldown_s" not in BUCKET_RESTART_ONLY


@pytest.mark.parametrize("status", [OrderStatus.RESTING, OrderStatus.FILLED])
async def test_normal_answers_are_unchanged(status: OrderStatus) -> None:
    env = Env()
    env.add()
    env.seed()
    await env.run_for(3)
    assert env.bot.live_orders() and not alerts(env)
    rec: OrderRecord = next(iter(env.gw.records.values()))
    assert not admission_cancelled(rec.model_copy(update={"status": status}))
