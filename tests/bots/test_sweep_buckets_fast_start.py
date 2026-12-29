"""Fast restart (2026-10-03): the bucket bot's step loop starts at once, the 30 h history
seed runs in the background, and the model-driven deep buckets wait for it while manual
buckets go out from the first step."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from sigcup.bots.sweep_buckets import BUCKET_RESTART_ONLY
from tests.bots.test_sweep_buckets import OLD, BucketConfig, Env

EX = "1077"  # Env.add(): fair YES 0.01 -> NO fair 0.99


class GatedStorage:
    """``storage.fetch`` that blocks until ``gate`` is set (a slow history seed)."""

    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.calls = 0

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.calls += 1
        await self.gate.wait()
        return []


def _env(**kw: Any) -> tuple[Env, GatedStorage]:
    env = Env(BucketConfig(size_model="shares", min_write_spacing_s=0.1,
                           reprice_min_age_s=0.0, **{**OLD, **kw}))
    env.add()
    env.seed()  # a model that WOULD place deep buckets once the bot may use it
    st = GatedStorage()
    env.bot.storage = st
    return env, st


def _manual(env: Env) -> list[Any]:
    return [i for i in env.gw.intents if "manual" in i.reason]


def _deep(env: Env) -> list[Any]:
    return [i for i in env.gw.intents if "manual" not in i.reason]


async def _spin(until: Callable[[], bool], n: int = 400) -> None:
    for _ in range(n):
        if until():
            return
        await asyncio.sleep(0)


async def _stop(env: Env, task: Awaitable[Any]) -> None:
    env.bot.stopped = True
    await asyncio.wait_for(task, 5)


async def test_manual_buckets_go_out_while_the_history_seed_loads() -> None:
    env, st = _env()
    bot = env.bot
    assert bot.add_manual({"exchange_id": EX, "catch_side": "no", "price": 0.40,
                           "cost": 5_000})["ok"]
    task = asyncio.ensure_future(bot.run())
    await _spin(lambda: bool(_manual(env)) and st.calls >= 1)
    # The loop is stepping although the seed has not returned a single row.
    assert st.calls >= 1 and bot.model_loading and bot.seed_attempts == 1
    assert len(_manual(env)) == 1 and _deep(env) == []
    assert bot.targets == {} and bot.summary()["model"]["loading"] is True
    assert "sweep model loading" in bot.status()
    started = [a.body for a in bot.alerts if a.title == "Sweep buckets started"]
    assert started and "loading in the background" in started[0]
    for _ in range(20):  # still loading: no deep bucket, however long it takes
        await asyncio.sleep(0)
    assert _deep(env) == []
    st.gate.set()  # the seed finishes -> model-driven deep buckets switch on
    await _spin(lambda: bool(_deep(env)))
    assert not bot.model_loading and bot.model_ready_at is not None and bot.seed_ok
    assert _deep(env), bot.summary()
    assert bot.summary()["model"]["loading"] is False
    await _stop(env, task)


async def test_rollback_blocks_the_loop_until_the_seed_is_in() -> None:
    env, st = _env(seed_in_background=False)
    bot = env.bot
    assert bot.add_manual({"exchange_id": EX, "catch_side": "no", "price": 0.40,
                           "cost": 5_000})["ok"]
    task = asyncio.ensure_future(bot.run())
    for _ in range(50):
        await asyncio.sleep(0)
    assert st.calls == 1 and env.gw.intents == []  # the old behaviour: nothing yet
    st.gate.set()
    await _spin(lambda: bool(_manual(env)) and bool(_deep(env)))
    assert _manual(env) and _deep(env) and not bot.model_loading
    await _stop(env, task)


async def test_crashing_seed_still_enables_the_deep_buckets_on_a_live_only_model() -> None:
    env, _ = _env(seed_retry_attempts=0)
    bot = env.bot

    async def boom() -> int:
        raise RuntimeError("seed bug")

    bot.seed = boom  # type: ignore[method-assign]
    task = asyncio.ensure_future(bot.run())
    await _spin(lambda: bool(_deep(env)))
    assert not bot.model_loading and bot.seed_error == "RuntimeError('seed bug')"
    assert _deep(env) and not bot.stopped  # the bot keeps running
    await _stop(env, task)


async def test_failed_first_seed_is_retried_in_the_background() -> None:
    env, st = _env(seed_retry_s=0.01)
    bot = env.bot
    st.gate.set()
    attempts = {"n": 0}
    real_seed = bot.seed

    async def flaky() -> int:
        attempts["n"] += 1
        if attempts["n"] == 1:
            bot.seed_attempts += 1
            bot.seed_error = "TimeoutError()"
            return 0  # seed_ok stays False
        return await real_seed()

    bot.seed = flaky  # type: ignore[method-assign]
    task = asyncio.ensure_future(bot.run())
    await _spin(lambda: bot.seed_ok, n=5000)
    assert bot.seed_ok and attempts["n"] == 2 and not bot.model_loading
    await _stop(env, task)


async def test_manual_hold_alert_waits_for_the_start_grace() -> None:
    env, _ = _env()
    bot = env.bot
    assert bot.add_manual({"exchange_id": EX, "catch_side": "no", "price": 0.40,
                           "cost": 5_000})["ok"]
    del env.fv.vals[EX]  # fair value not in yet (external feeds still connecting)
    bot.run_started_at = env.clock.now()
    await env.run_for(10)
    held = [a for a in bot.alerts if a.title == "Manual bucket held"]
    assert held == [] and bot.manual_hold  # held, but no WARN during the grace
    env.clock.advance(bot.cfg.manual_hold_alert_grace_s)
    await env.run_for(2)
    held = [a for a in bot.alerts if a.title == "Manual bucket held"]
    assert len(held) == 1  # still held after the grace: one WARN, as before
    assert _manual(env) == []


def test_seed_in_background_is_restart_only() -> None:
    assert "seed_in_background" in BUCKET_RESTART_ONLY
    assert BucketConfig().seed_in_background is True
