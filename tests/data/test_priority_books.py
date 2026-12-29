"""Priority book refresh (data/priority_books.py): the books of the markets with manual
deep buckets are re-read over REST, paced, round-robin, never over a newer pushed book."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import pytest
from pydantic import BaseModel

from sigcup.clients.sig_realtime import BookCache
from sigcup.core.clock import FakeClock
from sigcup.core.models import BookLevel, BookVersion, OrderBook, Quote
from sigcup.data.priority_books import AppTuning, PriorityBookRefresher
from sigcup.data.storage import MemoryStorage
from sigcup.data.trade_poller import RestTradePoller, TradePollConfig
from sigcup.ops.runtime_tuning import RuntimeTuner, TuneError, TuneTarget

T0 = datetime(2026, 10, 2, 17, 0, 0, tzinfo=UTC)


def book(ex: str, seq: int, at: datetime, *, bid: float = 0.40,
         origin: Literal["rest", "realtime"] = "rest") -> OrderBook:
    return OrderBook(exchange_id=ex, market_id=f"m{ex}",
                     bids=[BookLevel(price=bid, quantity=10)],
                     asks=[BookLevel(price=0.60, quantity=10)],
                     as_of=BookVersion(sequence=seq, at=at), received_at=at,
                     origin=origin)


class Env:
    def __init__(self, exchanges: list[str], *, unhealthy: bool = True,
                 tuning: AppTuning | None = None) -> None:
        self.clock = FakeClock(T0)
        self.books = BookCache()
        self.bucket_exchanges = list(exchanges)
        self.unhealthy = unhealthy
        self.calls: list[str] = []
        self.server: dict[str, OrderBook] = {}  # what SIG's REST would return
        self.fail: set[str] = set()
        self.r = PriorityBookRefresher(
            bucket_exchanges=lambda: self.bucket_exchanges,
            market_of=lambda ex: None if ex == "unknown" else f"m{ex}",
            books=self.books, read_market=self.read, feed_unhealthy=lambda: self.unhealthy,
            clock=self.clock, tuning=tuning or AppTuning())

    async def read(self, market_id: str) -> None:
        """Same path as ``BookSeeder.seed_market_paced``."""
        self.calls.append(market_id)
        if market_id in self.fail:
            raise TimeoutError("slow SIG")
        requested_at = self.clock.now()
        b = self.server.get(market_id[1:])
        if b is not None:
            self.books.seed_from_rest(
                [b.model_copy(update={"received_at": requested_at})],
                requested_at=requested_at)

    async def run(self, seconds: int) -> None:
        for _ in range(seconds):
            await self.r.step()
            self.clock.advance(1.0)


async def test_round_robin_and_pacing_while_feed_unhealthy() -> None:
    env = Env(["1", "2", "3"])
    await env.run(60)
    # 30 a minute = one read every 2 s, each market in turn.
    assert len(env.calls) == 30
    assert env.calls[:6] == ["m1", "m2", "m3", "m1", "m2", "m3"]
    st = env.r.status()
    assert st["enabled"] and st["exchanges"] == 3 and st["markets"] == 3
    assert st["reads_last_min"] in (29, 30) and st["errors"] == 0
    assert st["oldest_book_age_s"] is not None and st["oldest_book_age_s"] <= 6.0
    assert st["median_book_age_s"] <= st["oldest_book_age_s"]


async def test_extra_exchanges_unknown_ones_and_off_switch() -> None:
    env = Env(["1"], tuning=AppTuning(priority_book_extra_exchanges=["2", "unknown", "1"]))
    assert env.r.exchanges() == ["1", "2", "unknown"]
    assert env.r.covered_markets() == {"m1", "m2"}
    await env.run(4)
    assert env.calls == ["m1", "m2"]
    env.r.tuning = AppTuning(priority_book_reads_per_min=0)
    await env.run(30)
    assert env.calls == ["m1", "m2"]
    assert env.r.covered_markets() == set() and not env.r.status()["enabled"]


async def test_healthy_feed_skips_fresh_pushed_books_and_reads_quiet_ones() -> None:
    env = Env(["1", "2"], unhealthy=False)
    for _ in range(40):
        # Exchange 1 keeps getting pushes; exchange 2 is quiet.
        env.books.apply(book("1", int(env.clock.now().timestamp()), env.clock.now(),
                             origin="realtime"))
        await env.r.step()
        env.clock.advance(1.0)
    assert set(env.calls) == {"m2"}
    # Quiet market: read at once (never seen), then again each time it is > 20 s old.
    assert len(env.calls) == 2


async def test_never_overwrites_a_newer_pushed_book() -> None:
    env = Env(["1"])
    env.server["1"] = book("1", 5, T0 - timedelta(seconds=30), bid=0.30)
    env.books.apply(book("1", 9, T0 - timedelta(seconds=1), bid=0.45, origin="realtime"))
    await env.r.step()
    assert env.calls == ["m1"]
    held = env.books.get("1")
    assert held is not None and held.best_bid == 0.45 and held.as_of is not None
    assert held.as_of.sequence == 9
    # A newer REST book does replace it.
    env.clock.advance(5.0)
    env.server["1"] = book("1", 12, env.clock.now(), bid=0.50)
    await env.r.step()
    held = env.books.get("1")
    assert held is not None and held.best_bid == 0.50


async def test_errors_are_counted_and_the_loop_moves_on() -> None:
    env = Env(["1", "2"])
    env.fail.add("m1")
    await env.run(8)
    assert env.calls == ["m1", "m2", "m1", "m2"]
    st = env.r.status()
    assert st["errors"] == 2 and "TimeoutError" in st["last_error"]
    assert st["books_never_read"] == 1


async def test_live_tune_changes_the_rate_and_persists(tmp_path: Path) -> None:
    env = Env(["1", "2"])
    tape_cfg = TradePollConfig(reads_per_min=12.0)
    holder = {"cfg": env.r.tuning}

    def apply(new: BaseModel) -> None:
        assert isinstance(new, AppTuning)
        holder["cfg"] = new
        env.r.tuning = new
        if new.trade_poll_reads_per_min is not None:
            tape_cfg.reads_per_min = new.trade_poll_reads_per_min

    def tuner() -> RuntimeTuner:
        t = RuntimeTuner(tmp_path / "o.json", now=env.clock.now)
        t.register(TuneTarget("app", AppTuning, lambda: holder["cfg"], apply))
        return t

    t = tuner()
    await env.run(60)
    assert len(env.calls) == 30
    res = t.tune("app", {"priority_book_reads_per_min": 12, "trade_poll_reads_per_min": 4,
                         "priority_book_extra_exchanges": ["3"]}, reason="test")
    assert res["persisted"]
    env.calls.clear()
    await env.run(60)
    assert len(env.calls) == 12 and "m3" in env.calls
    assert tape_cfg.reads_per_min == 4
    assert env.r.status()["reads_per_min_cap"] == 12
    with pytest.raises(TuneError):
        t.tune("app", {"priority_book_reads_per_min": 500}, reason="too many")
    with pytest.raises(TuneError):
        t.tune("app", {"nope": 1}, reason="unknown")
    # Restart: the saved values come back.
    holder["cfg"] = AppTuning()
    done = tuner().apply_overrides(only={"app"})
    assert len(done) == 3 and holder["cfg"].priority_book_reads_per_min == 12
    assert holder["cfg"].priority_book_extra_exchanges == ["3"]


class _Quotes:
    def __init__(self) -> None:
        self.quotes: dict[str, Quote] = {}
        self.refreshed_at: datetime | None = None


class _Tape:
    async def get_trades(self, exchange_id: str, **_: object) -> list[object]:
        return []


async def test_silent_refresh_skips_markets_the_priority_loop_covers() -> None:
    clock = FakeClock(T0)
    books = BookCache()
    quotes = _Quotes()
    for ex in ("1", "2"):
        books.apply(book(ex, 1, T0 - timedelta(seconds=90)))
        quotes.quotes[ex] = Quote(exchange_id=ex, market_id=f"m{ex}", latest_price=0.5,
                                  best_bid=0.48, best_ask=0.52, spread=0.04, ts=T0)
    quotes.refreshed_at = T0
    asked: list[str] = []
    p = RestTradePoller(
        _Tape(), MemoryStorage(), exchange_ids=lambda: ["1", "2"],  # type: ignore[arg-type]
        active=lambda: True, quotes=quotes, books=books, request_book_resync=asked.append,
        clock=clock, config=TradePollConfig(reads_per_min=0.0, book_refresh_per_min=20.0),
        skip_book_markets=lambda: {"m1"})
    await p.step()
    assert asked == ["m2"]


# -- priority reads go ahead of generic book reads in the account budget (10-02) --------


class _FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.frozen = False  # True: time stands still (requests pile up)

    def clock(self) -> float:
        return self.now

    async def sleep(self, s: float) -> None:
        import asyncio

        if not self.frozen:
            self.now += s
        await asyncio.sleep(0)


async def test_priority_read_reaches_the_account_budget_as_high_via_the_seeder() -> None:
    """The real path: refresher -> BookSeederPool -> BookSeeder -> SigClient -> SigHttp
    -> AccountBudget. The ``sig_priority`` tag must survive every await on the way, and
    must not leak to a generic read on the same seeder."""
    import random

    import httpx
    from pydantic import SecretStr

    from sigcup.app_adapters import BookSeeder, BookSeederPool
    from sigcup.clients.sig_client import SigClient, SigHttp
    from sigcup.core.models import KeyName
    from sigcup.core.ratelimit import AccountBudget, KeyRateLimiter, Kind, Priority

    ft = _FakeTime()
    seen: list[tuple[str, str]] = []

    class Spy(AccountBudget):
        async def acquire(self, kind: Kind, priority: Priority = Priority.NORMAL,
                          **kw: object) -> bool:
            seen.append((kind.value, priority.name))
            return await super().acquire(kind, priority, **kw)  # type: ignore[arg-type]

    account = Spy(clock=ft.clock, sleep=ft.sleep)
    paths: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        paths.append(req.url.path)
        return httpx.Response(200, json={"exchanges": []})

    seeders = []
    for key in (KeyName.LOGGER, KeyName.EXTRA3):
        http = SigHttp(key_name=key, api_key=SecretStr("sk-test"),
                       base_url="https://sig.test/api/v1",
                       limiter=KeyRateLimiter(key.value, clock=ft.clock), sleep=ft.sleep,
                       monotonic=ft.clock, rng=random.Random(7), account=account,
                       transport=httpx.MockTransport(handler))
        client = SigClient(http, tournament_id="t1", tournament_slug="midterms")
        seeders.append(BookSeeder(client, lambda books, at: list(books)))
    pool = BookSeederPool(seeders)

    async def read_market(market_id: str) -> None:  # app._start_priority_books
        await pool.seed_market(market_id)

    r = PriorityBookRefresher(
        bucket_exchanges=lambda: ["1", "2"], market_of=lambda ex: f"m{ex}",
        books=BookCache(), read_market=read_market, feed_unhealthy=lambda: True,
        clock=FakeClock(T0))
    assert await r.step() == "m1"
    assert seen == [("read", "HIGH")] and paths[-1].endswith("/markets/m1/orderbook")
    assert r.errors == 0
    # A generic resync on the same pool, outside the refresher: NORMAL as before.
    await pool.seed_market("m9")
    assert seen == [("read", "HIGH"), ("read", "NORMAL")]


async def test_priority_read_is_served_before_queued_book_reads_never_before_urgent() -> None:
    import asyncio

    from sigcup.core.ratelimit import AccountBudget, Kind, Priority, sig_priority
    from sigcup.core.ratelimit import current_priority as cur

    ft = _FakeTime()
    b = AccountBudget(clock=ft.clock, sleep=ft.sleep)
    b._tokens[Kind.READ] = 0.0
    ft.frozen = True
    order: list[str] = []

    async def generic(i: int) -> None:  # expiry resync / silent refresh
        await b.acquire(Kind.READ, cur() or Priority.NORMAL, key=f"reader{i % 3}")
        order.append("book")

    async def recon() -> None:
        await b.acquire(Kind.READ, Priority.URGENT, key="reader0")
        order.append("recon")

    async def priority_read(market_id: str) -> None:  # stands in for the seeder
        await asyncio.sleep(0)
        await b.acquire(Kind.READ, cur() or Priority.NORMAL, key="reader0")
        order.append("priority")

    tasks: list[asyncio.Task[object]] = [asyncio.create_task(generic(i))
                                         for i in range(30)]
    for _ in range(3):
        await asyncio.sleep(0)  # 30 generic reads are queued first
    assert b.snapshot()["reads"]["waiting"]["normal"] == 30
    r = PriorityBookRefresher(
        bucket_exchanges=lambda: ["1"], market_of=lambda ex: f"m{ex}", books=BookCache(),
        read_market=priority_read, feed_unhealthy=lambda: True, clock=FakeClock(T0))
    tasks.append(asyncio.create_task(r.step()))
    await asyncio.sleep(0)
    tasks.append(asyncio.create_task(recon()))
    for _ in range(3):
        await asyncio.sleep(0)
    assert order == [] and b.snapshot()["reads"]["waiting_total"] == 32
    ft.frozen = False
    await asyncio.gather(*tasks)
    assert order[:3] == ["recon", "priority", "book"] and order.count("book") == 30
    assert cur() is None  # the tag did not leak out of the refresher
    with sig_priority(Priority.LOW):  # an enclosing tag is restored afterwards
        r2 = PriorityBookRefresher(
            bucket_exchanges=lambda: ["1"], market_of=lambda ex: f"m{ex}",
            books=BookCache(), read_market=priority_read, feed_unhealthy=lambda: True,
            clock=FakeClock(T0))
        await r2.step()
        assert cur() is Priority.LOW
