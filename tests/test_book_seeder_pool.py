"""BookSeederPool: REST book seeding spread over several read keys, each paced by its
own bucket (per-key limits unchanged), in priority order."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest

import sigcup.app_adapters as adapters
from sigcup.app_adapters import BookSeeder, BookSeederPool
from sigcup.core.models import KeyName, OrderBook
from sigcup.core.ratelimit import TokenBucket


class FakeClient:
    def __init__(self, key: KeyName, log: list[tuple[str, str]],
                 fail: set[str] | None = None, latency_s: float = 0.0) -> None:
        self.http = SimpleNamespace(key_name=key)
        self.log = log
        self.fail = fail or set()
        self.latency_s = latency_s

    async def get_market_orderbook(self, market_id: str, depth: int = 200) -> list[OrderBook]:
        self.log.append((self.http.key_name.value, market_id))
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        if market_id in self.fail:
            raise RuntimeError("boom")
        return []

    async def get_exchange_orderbook(self, exchange_id: str, depth: int = 200) -> Any:
        self.log.append((self.http.key_name.value, f"ex:{exchange_id}"))
        return SimpleNamespace(exchange_id=exchange_id)


def _apply(books: Sequence[OrderBook], requested_at: datetime) -> Sequence[OrderBook]:
    return books


def _pool(keys: Sequence[KeyName], *, rpm: float = 60_000, workers: int = 2,
          fail: set[str] | None = None, latency_s: float = 0.0,
          ) -> tuple[BookSeederPool, list[tuple[str, str]]]:
    log: list[tuple[str, str]] = []
    seeders = [BookSeeder(FakeClient(k, log, fail, latency_s), _apply,  # type: ignore[arg-type]
                          reads_per_min=rpm) for k in keys]
    return BookSeederPool(seeders, workers_per_key=workers), log


KEYS4 = (KeyName.EXTRA3, KeyName.EXTRA6, KeyName.EXTRA7, KeyName.LOGGER)


async def test_pool_seeds_every_market_once_in_priority_order_over_all_keys() -> None:
    pool, log = _pool(KEYS4, latency_s=0.001)
    mids = [f"m{i}" for i in range(60)]
    await pool.seed_markets([*mids, "m0", "m1"])  # duplicates are read once
    assert [m for _, m in log] == mids  # reads START in priority order
    assert Counter(m for _, m in log) == Counter(mids)
    used = Counter(k for k, _ in log)
    assert set(used) == {"extra3", "extra6", "extra7", "logger"}
    assert pool.reads == 60 and pool.failures == 0 and pool.seeded_markets == set(mids)
    assert pool.keys == ["extra3", "extra6", "extra7", "logger"]
    assert pool.stats()["last_full_seed_markets"] == 60


async def test_pool_failures_are_counted_and_skipped() -> None:
    pool, log = _pool(KEYS4[:2], fail={"m3"})
    n = await pool.seed_markets([f"m{i}" for i in range(8)])
    assert n == 0 and pool.failures == 1 and len(log) == 8
    assert "m3" not in pool.seeded_markets and "m4" in pool.seeded_markets


async def test_pool_respects_each_keys_own_pace() -> None:
    # 600/min = 10/s per key, burst 5: 30 markets on 2 keys -> each key reads 15,
    # which needs >= (15 - 5) / 10 = 1.0 s; one key alone would need 2.5 s.
    pool, log = _pool(KEYS4[:2], rpm=600, workers=3)
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    await pool.seed_markets([f"m{i}" for i in range(30)])
    elapsed = loop.time() - t0
    per_key = Counter(k for k, _ in log)
    assert sum(per_key.values()) == 30
    for k, n in per_key.items():
        assert n <= 5 + 10 * elapsed + 1, (k, n, elapsed)  # never above its own bucket
    assert 0.9 <= elapsed < 2.4  # parallel across keys, but each key still paced


async def test_single_market_resyncs_go_to_the_ready_key_round_robin() -> None:
    pool, log = _pool(KEYS4[:3])
    for i in range(6):
        await pool.seed_market(f"m{i}")
    assert [k for k, _ in log] == ["extra3", "extra6", "extra7"] * 2
    # an exhausted key is skipped while another is ready
    pool.seeders[0]._bucket.penalize(60)
    log.clear()
    for i in range(4):
        await pool.seed_market(f"x{i}")
    assert "extra3" not in {k for k, _ in log}
    out = await pool.fetch_exchanges(["e1"])
    assert out[0].exchange_id == "e1"


def test_pool_needs_a_seeder() -> None:
    with pytest.raises(ValueError):
        BookSeederPool([])


async def test_full_seed_of_237_markets_under_two_minutes_with_four_keys(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulated time: 4 keys x 70 reads/min (each key's own bucket) seed 237 markets in
    < 2 minutes; the old single key needed > 3 minutes."""

    async def run(keys: Sequence[KeyName]) -> float:
        t = [0.0]
        real_sleep = asyncio.sleep

        async def fake_sleep(s: float, *a: Any) -> None:
            t[0] += max(s, 0.0) / (len(keys) * 2)  # all workers sleep concurrently
            await real_sleep(0)

        pool, log = _pool(keys, rpm=70.0)
        for s in pool.seeders:
            s._bucket = TokenBucket(5.0, 5.0 * 60.0 / 70.0, clock=lambda: t[0])
        monkeypatch.setattr(adapters.asyncio, "sleep", fake_sleep)
        try:
            await pool.seed_markets([f"m{i}" for i in range(237)])
        finally:
            monkeypatch.setattr(adapters.asyncio, "sleep", real_sleep)
        assert len(log) == 237
        return t[0]

    four = await run(KEYS4)
    one = await run((KeyName.LOGGER,))
    assert four < 120.0, four
    assert one > 180.0, one
