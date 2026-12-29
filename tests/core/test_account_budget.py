"""AccountBudget: one SIG rate budget shared by every key (SIG changelog 2026-10-01)."""

from __future__ import annotations

import asyncio

import pytest

from sigcup.core.ratelimit import (
    AccountBudget,
    Kind,
    Priority,
    current_priority,
    sig_priority,
)


class FakeTime:
    """Monotonic clock + sleep that advances it and lets other tasks run."""

    def __init__(self) -> None:
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    async def sleep(self, s: float) -> None:
        self.now += s
        await asyncio.sleep(0)


def budget(ft: FakeTime, **kw: float) -> AccountBudget:
    return AccountBudget(clock=ft.clock, sleep=ft.sleep, **kw)


async def settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


# ----------------------------------------------------------------------------- budget


def test_in_app_rate_is_target_minus_external() -> None:
    b = AccountBudget(reads_per_min=80, writes_per_min=24, external_reads_per_min=18)
    assert b.per_min[Kind.READ] == 62 and b.per_min[Kind.WRITE] == 24
    # a misconfigured external budget can never stop the account completely
    assert AccountBudget(external_writes_per_min=500).per_min[Kind.WRITE] == 1.0


@pytest.mark.parametrize(("kind", "pri", "hard"), [
    (Kind.READ, Priority.URGENT, 100), (Kind.WRITE, Priority.URGENT, 30),
    (Kind.READ, Priority.LOW, 100), (Kind.WRITE, Priority.NORMAL, 30),
])
async def test_worst_sliding_minute_stays_under_sig_limit(
    kind: Kind, pri: Priority, hard: int
) -> None:
    """Hammer the budget for 3 minutes: no 60 s window exceeds target + burst, which is
    below SIG's hard limit (100 reads / 30 writes) with the defaults."""
    ft = FakeTime()
    b = budget(ft)
    stamps: list[float] = []
    while ft.now < 180.0:
        assert await b.acquire(kind, pri, key="k")
        stamps.append(ft.now)
    worst = max(sum(1 for t in stamps if s <= t < s + 60.0) for s in stamps)
    assert worst <= b.per_min[kind] + b.burst[kind] < hard
    # sustained rate is the target (not throttled far below it either)
    assert len([t for t in stamps if t >= 60.0]) >= 2 * b.per_min[kind] - b.burst[kind] - 2


async def test_all_keys_share_one_budget() -> None:
    """Eleven keys do not get eleven budgets: together they get one."""
    ft = FakeTime()
    b = budget(ft)
    done: list[str] = []

    async def worker(key: str) -> None:
        while ft.now < 60.0:
            await b.acquire(Kind.WRITE, Priority.HIGH, key=key)
            if ft.now < 60.0:
                done.append(key)

    await asyncio.gather(*[worker(f"k{i}") for i in range(11)])
    assert len(done) <= 24 + 5
    assert b.used_last_min(Kind.WRITE) <= 24 + 5


async def test_timeout_returns_false_and_leaves_no_waiter() -> None:
    ft = FakeTime()
    b = budget(ft)
    for _ in range(4):  # HIGH needs 2 tokens in the bucket: 4 of the 5 go at once
        assert await b.acquire(Kind.WRITE, Priority.HIGH, timeout_s=0.0)
    assert not await b.acquire(Kind.WRITE, Priority.HIGH, timeout_s=1.0)
    assert b.snapshot()["writes"]["waiting_total"] == 0
    assert b.total_timeouts == 1
    assert await b.acquire(Kind.WRITE, Priority.HIGH, timeout_s=5.0)  # 2.5 s per token


# ----------------------------------------------------------------------------- priorities


async def test_strict_priority_order_among_waiters() -> None:
    ft = FakeTime()
    b = budget(ft, aging_s=0)
    b._tokens[Kind.READ] = 0.0
    order: list[str] = []

    async def req(name: str, pri: Priority) -> None:
        await b.acquire(Kind.READ, pri, key=name)
        order.append(name)

    tasks = [asyncio.create_task(req(n, p)) for n, p in [
        ("leaderboard", Priority.LOW), ("books", Priority.NORMAL),
        ("balance", Priority.HIGH), ("recon", Priority.URGENT)]]
    await asyncio.gather(*tasks)
    assert order == ["recon", "balance", "books", "leaderboard"]


async def test_last_token_is_reserved_for_urgent() -> None:
    """Placement (HIGH) drains the bucket down to the reserved token; a cancel (URGENT)
    then still goes out immediately instead of waiting 2.5 s for a refill."""
    ft = FakeTime()
    b = budget(ft)
    for _ in range(4):
        assert await b.acquire(Kind.WRITE, Priority.HIGH, timeout_s=0.0)
    assert not await b.acquire(Kind.WRITE, Priority.HIGH, timeout_s=0.0)
    assert not await b.acquire(Kind.WRITE, Priority.NORMAL, timeout_s=0.0)
    assert await b.acquire(Kind.WRITE, Priority.URGENT, timeout_s=0.0)
    assert ft.now == 0.0


async def test_reads_and_writes_are_separate_budgets() -> None:
    ft = FakeTime()
    b = budget(ft)
    b._tokens[Kind.READ] = 0.0  # book seeding has drained the read bucket
    assert await b.acquire(Kind.WRITE, Priority.HIGH, timeout_s=0.0)


async def test_urgent_is_never_starved_by_a_flood_of_lower_traffic() -> None:
    ft = FakeTime()
    b = budget(ft)
    stop = False

    async def flood(key: str) -> None:
        while not stop:
            await b.acquire(Kind.WRITE, Priority.HIGH, key=key)

    floods = [asyncio.create_task(flood(f"bot{i}")) for i in range(6)]
    await settle()
    ft.now += 30.0
    waits: list[float] = []
    for _ in range(5):
        t0 = ft.now
        assert await b.acquire(Kind.WRITE, Priority.URGENT, key="cancel")
        waits.append(ft.now - t0)
        ft.now += 7.0
        await settle()
    stop = True
    for t in floods:
        t.cancel()
    await asyncio.gather(*floods, return_exceptions=True)
    # never behind the queue: at most one token refill (60/24 = 2.5 s)
    assert max(waits) <= 2.5 + 0.3


async def test_low_priority_is_not_starved_forever() -> None:
    """A steady stream of HIGH reads would keep a LOW read waiting forever under strict
    priority; aging promotes it (to HIGH at most) so it gets through."""
    ft = FakeTime()
    b = budget(ft, aging_s=20.0)
    stop = False

    async def flood(key: str) -> None:
        while not stop:
            await b.acquire(Kind.READ, Priority.HIGH, key=key)

    floods = [asyncio.create_task(flood(f"k{i}")) for i in range(4)]
    await settle()
    t0 = ft.now
    assert await b.acquire(Kind.READ, Priority.LOW, key="leaderboard")
    waited = ft.now - t0
    stop = True
    for t in floods:
        t.cancel()
    await asyncio.gather(*floods, return_exceptions=True)
    assert 40.0 <= waited <= 50.0  # two aging steps (LOW -> NORMAL -> HIGH), then its turn


async def test_aging_never_promotes_into_urgent() -> None:
    ft = FakeTime()
    b = budget(ft, aging_s=1.0)
    b._tokens[Kind.WRITE] = 0.0
    order: list[str] = []

    async def req(name: str, pri: Priority) -> None:
        await b.acquire(Kind.WRITE, pri, key=name)
        order.append(name)

    old = asyncio.create_task(req("token-mint", Priority.NORMAL))
    await settle()
    ft.now += 1.9  # the old waiter has aged to HIGH; bucket still short of a token
    b._last[Kind.WRITE] = ft.now
    cancel = asyncio.create_task(req("cancel", Priority.URGENT))
    await asyncio.gather(old, cancel)
    assert order == ["cancel", "token-mint"]


async def test_fair_across_keys_within_one_priority() -> None:
    """One key queuing 30 book reads does not make another key's single book read wait
    behind all of them: within a priority the least-recently-served key goes first."""
    ft = FakeTime()
    b = budget(ft, aging_s=0)
    b._tokens[Kind.READ] = 0.0
    order: list[str] = []

    async def req(key: str) -> None:
        await b.acquire(Kind.READ, Priority.NORMAL, key=key)
        order.append(key)

    tasks = [asyncio.create_task(req("seed")) for _ in range(30)]  # queued first
    tasks += [asyncio.create_task(req("sniper")), asyncio.create_task(req("recycler"))]
    await asyncio.gather(*tasks)
    assert order.index("sniper") <= 2 and order.index("recycler") <= 2
    assert order.count("seed") == 30


async def test_same_key_same_priority_is_first_come_first_served() -> None:
    ft = FakeTime()
    b = budget(ft, aging_s=0)
    b._tokens[Kind.WRITE] = 0.0
    order: list[int] = []

    async def req(i: int) -> None:
        await b.acquire(Kind.WRITE, Priority.HIGH, key="bucket")
        order.append(i)

    tasks = []
    for i in range(5):
        tasks.append(asyncio.create_task(req(i)))
        await settle()
    await asyncio.gather(*tasks)
    assert order == [0, 1, 2, 3, 4]


def test_sig_priority_context_var_nests_and_resets() -> None:
    assert current_priority() is None
    with sig_priority(Priority.LOW):
        assert current_priority() is Priority.LOW
        with sig_priority(Priority.URGENT):
            assert current_priority() is Priority.URGENT
        assert current_priority() is Priority.LOW
    assert current_priority() is None


# ----------------------------------------------------------------------------- kill bypass


async def test_bypass_sends_immediately_with_empty_bucket_queue_and_pause() -> None:
    ft = FakeTime()
    b = budget(ft)
    b._tokens[Kind.WRITE] = 0.0
    b.on_429(Kind.WRITE, 60.0)  # SIG told everyone to wait a minute
    waiting = [asyncio.create_task(b.acquire(Kind.WRITE, Priority.URGENT, key="bot"))
               for _ in range(3)]
    await settle()
    t0 = ft.now
    for _ in range(11):  # the kill switch fires cancel-all on every key at once
        assert await b.acquire(Kind.WRITE, Priority.URGENT, key="kill", bypass=True,
                               timeout_s=0.0)
    assert ft.now == t0
    assert b.total_bypass == 11
    assert b.snapshot()["writes"]["tokens_available"] < 0  # charged: others pay it back
    for t in waiting:
        t.cancel()
    await asyncio.gather(*waiting, return_exceptions=True)


async def test_bypass_is_spaced_only_after_its_own_429_and_resets_on_success() -> None:
    ft = FakeTime()
    b = budget(ft)
    assert await b.acquire(Kind.WRITE, bypass=True, timeout_s=0.0)
    b.on_429(Kind.WRITE, 60.0, bypass=True)  # SIG refused the cancel-all itself
    assert not await b.acquire(Kind.WRITE, bypass=True, timeout_s=0.0)
    t0 = ft.now
    assert await b.acquire(Kind.WRITE, bypass=True)
    assert ft.now - t0 == pytest.approx(2.0, abs=0.3)  # 2 s, not Retry-After's 60 s
    b.on_429(Kind.WRITE, None, bypass=True)
    t0 = ft.now
    assert await b.acquire(Kind.WRITE, bypass=True)
    assert ft.now - t0 == pytest.approx(4.0, abs=0.3)  # doubles, capped at 10 s
    for _ in range(5):
        b.on_429(Kind.WRITE, None, bypass=True)
    assert b._bypass_step[Kind.WRITE] == 10.0
    b.on_bypass_ok(Kind.WRITE)
    assert await b.acquire(Kind.WRITE, bypass=True, timeout_s=0.0)


async def test_bypass_debt_is_bounded() -> None:
    ft = FakeTime()
    b = budget(ft)
    for _ in range(200):
        await b.acquire(Kind.WRITE, bypass=True)
    assert b._tokens[Kind.WRITE] >= -24.0


# ----------------------------------------------------------------------------- 429 back-off


async def test_429_with_retry_after_pauses_that_kind_for_everyone() -> None:
    ft = FakeTime()
    b = budget(ft)
    assert b.on_429(Kind.READ, 60.0) == pytest.approx(60.0)
    assert not await b.acquire(Kind.READ, Priority.URGENT, timeout_s=59.0)
    assert await b.acquire(Kind.WRITE, Priority.HIGH, timeout_s=0.0)  # writes unaffected
    t0 = ft.now
    assert await b.acquire(Kind.READ, Priority.URGENT)
    assert ft.now - t0 == pytest.approx(60.0, abs=0.3)


async def test_429_without_retry_after_is_short_and_grows_on_repeats() -> None:
    """Engine throttle (Retry-After may be absent): 10 s, then 15 s, 22.5 s ... capped at
    60 s; NOT a blanket 60 s. A quiet spell resets it."""
    ft = FakeTime()
    b = budget(ft)
    assert b.on_429(Kind.WRITE) == pytest.approx(10.0)
    ft.now += 10.5
    assert b.on_429(Kind.WRITE) == pytest.approx(15.0)
    ft.now += 15.5
    assert b.on_429(Kind.WRITE) == pytest.approx(22.5)
    for _ in range(6):
        ft.now += b.pause_remaining(Kind.WRITE) + 0.5
        b.on_429(Kind.WRITE)
    assert b.pause_remaining(Kind.WRITE) == pytest.approx(60.0)
    ft.now += 60.0 + 121.0  # quiet for more than pause_reset_s after the pause ended
    assert b.on_429(Kind.WRITE) == pytest.approx(10.0)


async def test_several_keys_reporting_the_same_429_burst_count_once() -> None:
    ft = FakeTime()
    b = budget(ft)
    for _ in range(8):  # eight keys hit the wall in the same instant
        b.on_429(Kind.WRITE)
        ft.now += 0.05
    assert b.pause_remaining(Kind.WRITE) == pytest.approx(10.0 - 0.4)
    assert b.total_429 == 8


async def test_adaptive_pause_holds_orders_but_barely_delays_cancels() -> None:
    ft = FakeTime()
    b = budget(ft)
    b.on_429(Kind.WRITE)  # placement throttled by the engine, no Retry-After
    assert not await b.acquire(Kind.WRITE, Priority.HIGH, timeout_s=9.0)
    t0 = ft.now
    assert await b.acquire(Kind.WRITE, Priority.URGENT)
    assert ft.now - t0 == pytest.approx(2.0, abs=0.3)
    t0 = ft.now
    assert await b.acquire(Kind.WRITE, Priority.HIGH)
    assert ft.now - t0 == pytest.approx(8.0, abs=0.3)


async def test_retry_after_is_capped() -> None:
    ft = FakeTime()
    b = budget(ft)
    assert b.on_429(Kind.READ, 86_400.0) == pytest.approx(300.0)


# ----------------------------------------------------------------------------- status


async def test_snapshot_reports_usage_429s_and_queue_by_priority() -> None:
    ft = FakeTime()
    b = budget(ft, external_reads_per_min=18)
    for _ in range(3):
        await b.acquire(Kind.READ, Priority.NORMAL, key="extra3")
    await b.acquire(Kind.WRITE, Priority.HIGH, key="extra4")
    b.on_429(Kind.READ, 30.0)
    waiters = [asyncio.create_task(b.acquire(Kind.READ, p, key="ops"))
               for p in (Priority.URGENT, Priority.LOW, Priority.LOW)]
    await settle()
    snap = b.snapshot()
    r, w = snap["reads"], snap["writes"]
    assert r["used_last_min"] == 3 and w["used_last_min"] == 1
    assert r["in_app_target_per_min"] == 62 and r["external_reserved_per_min"] == 18
    assert r["account_target_per_min"] == 80 and w["in_app_target_per_min"] == 24
    assert r["http_429_last_min"] == 1 and snap["http_429_total"] == 1
    assert 20 < r["paused_s"] <= 30
    assert r["waiting"] == {"urgent": 1, "high": 0, "normal": 0, "low": 2}
    assert r["waiting_total"] == 3 and w["waiting_total"] == 0
    assert snap["used_by_key_last_min"] == {"extra3": {"read": 3, "write": 0},
                                            "extra4": {"read": 0, "write": 1}}
    for t in waiters:
        t.cancel()
    await asyncio.gather(*waiters, return_exceptions=True)
    ft.now += 61.0
    assert b.snapshot()["reads"]["used_last_min"] == 0
