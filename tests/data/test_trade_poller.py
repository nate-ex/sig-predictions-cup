"""REST trade-tape fallback (data/trade_poller.py): idle while the feed is healthy, paced
and prioritised while it is not, deduplicated against the Realtime copies."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from sigcup.core.clock import FakeClock
from sigcup.core.models import BookLevel, BookVersion, OrderBook, Quote, Trade
from sigcup.data.storage import MemoryStorage
from sigcup.data.trade_poller import RestTradePoller, TradePollConfig

T0 = datetime(2026, 10, 2, 10, 30, 0, tzinfo=UTC)


def trade(ex: str, tid: int, ago_s: float, *, micro: int = 0) -> Trade:
    return Trade(trade_id=str(tid), sequence=None, exchange_id=ex, market_id=f"m{ex}",
                 price=0.33, quantity=10,
                 executed_at=T0 - timedelta(seconds=ago_s) + timedelta(microseconds=micro))


class Tape:
    """``SigClient.get_trades``: newest first, ``since`` inclusive, ``until`` exclusive."""

    def __init__(self) -> None:
        self.by_ex: dict[str, list[Trade]] = {}
        self.calls: list[tuple[str, datetime | None, datetime | None]] = []
        self.fail: set[str] = set()

    def add(self, *trades: Trade) -> None:
        for t in trades:
            self.by_ex.setdefault(t.exchange_id, []).append(t)

    async def get_trades(self, exchange_id: str, *, since: datetime | None = None,
                         until: datetime | None = None,
                         max_items: int | None = None) -> list[Trade]:
        self.calls.append((exchange_id, since, until))
        if exchange_id in self.fail:
            raise TimeoutError("slow SIG")
        rows = [t for t in self.by_ex.get(exchange_id, [])
                if (since is None or t.executed_at >= since)
                and (until is None or t.executed_at < until)]
        rows.sort(key=lambda t: t.executed_at, reverse=True)
        return rows if max_items is None else rows[:max_items]


class Quotes:
    def __init__(self) -> None:
        self.quotes: dict[str, Quote] = {}
        self.refreshed_at: datetime | None = None

    def set(self, at: datetime, **last: float) -> None:
        for ex, px in last.items():
            self.quotes[ex.lstrip("x")] = Quote(
                exchange_id=ex.lstrip("x"), market_id=f"m{ex.lstrip('x')}", latest_price=px,
                best_bid=round(px - 0.01, 3), best_ask=round(px + 0.01, 3), spread=0.02, ts=at)
        self.refreshed_at = at


class Env:
    def __init__(self, exchanges: list[str], *, prime: Iterable[tuple[str, str]] | None = None,
                 **cfg: Any) -> None:
        self.clock = FakeClock(T0)
        self.tape = Tape()
        self.sink = MemoryStorage()
        self.quotes = Quotes()
        self.books: dict[str, OrderBook] = {}
        self.unhealthy = True
        self.book_resyncs: list[str] = []
        self.prime_calls: list[datetime] = []
        self.prime_fail = False
        self.handed: list[list[str]] = []
        self.hook_fail = False

        async def do_prime(since: datetime) -> list[tuple[str, str]]:
            self.prime_calls.append(since)
            if self.prime_fail:
                raise TimeoutError("db busy")
            return list(prime or [])

        self.p = RestTradePoller(
            self.tape, self.sink, exchange_ids=lambda: exchanges,
            active=lambda: self.unhealthy, quotes=self.quotes, books=self.books,
            request_book_resync=self.book_resyncs.append,
            prime=do_prime if prime is not None else None, clock=self.clock,
            config=TradePollConfig(**cfg), on_new_trades=self._hook)

    def _hook(self, trades: Sequence[Trade]) -> None:
        if self.hook_fail:
            raise RuntimeError("consumer bug")
        self.handed.append([t.trade_id or "" for t in trades])

    def stored(self) -> list[str]:
        return sorted(r["trade_id"] for r in self.sink.tables["trades"])

    async def ticks(self, n: int) -> int:
        used = 0
        for _ in range(n):
            used += await self.p.step()
            self.clock.advance(self.p.cfg.tick_s)
        return used


async def test_idle_while_the_feed_is_healthy() -> None:
    env = Env(["1", "2"])
    env.tape.add(trade("1", 1, 60))
    env.unhealthy = False
    assert await env.ticks(20) == 0
    assert env.tape.calls == [] and env.p.status()["active"] is False


async def test_backfills_every_exchange_within_the_read_pace() -> None:
    exs = [str(i) for i in range(1, 7)]
    env = Env(exs, reads_per_min=12.0, tick_s=5.0)
    for ex in exs:
        env.tape.add(trade(ex, int(ex) * 10, 3600), trade(ex, int(ex) * 10 + 1, 60))
    # 12 reads/min at a 5 s tick = 1 read per tick: never more than the pace.
    assert await env.ticks(3) == 3
    assert await env.ticks(3) == 3
    assert sorted(c[0] for c in env.tape.calls) == exs  # each exchange once (round-robin)
    assert len(env.stored()) == 12
    assert all(c[1] == T0 - timedelta(hours=12) for c in env.tape.calls[:1])
    st = env.p.status()
    assert st["reads"] == 6 and st["trades_new"] == 12 and st["exchanges_polled"] == 6
    # Second pass: nothing new, and each read starts just behind the newest trade seen.
    await env.ticks(6)
    assert len(env.stored()) == 12 and env.p.trades_new == 12
    assert env.tape.calls[6][1] == T0 - timedelta(seconds=62)


async def test_dedupes_against_realtime_copies_and_primed_ids() -> None:
    """The same trade is microseconds on the feed and milliseconds on REST (live:
    5574081 on exchange 1043); the table's unique key includes ts and misses it."""
    env = Env(["1043"], prime=[("1043", "5573578")])
    await env.sink.record_trade(trade("1043", 5574081, 100, micro=903))  # from the feed
    env.tape.add(trade("1043", 5574081, 100), trade("1043", 5573578, 103),
                 trade("1043", 5573539, 104))
    await env.ticks(1)
    assert env.p.primed and env.p.primed_ids == 1 and len(env.prime_calls) == 1
    assert env.stored() == ["5573539", "5574081"]  # only the unseen one was added
    assert env.p.trades_seen == 3 and env.p.trades_new == 1
    # ... and a late Realtime copy of a polled trade is not written twice either.
    await env.sink.record_trade(trade("1043", 5573539, 104, micro=17))
    assert len(env.sink.tables["trades"]) == 2


async def test_new_trades_are_handed_to_the_hook_once_per_visit() -> None:
    """2026-10-02: trades stored for the first time go to ``on_new_trades`` (the bucket
    bot's sweep model) in one call per visit; feed copies and primed ids never do; a
    failing hook is counted and the tape is still stored."""
    env = Env(["1043"], prime=[("1043", "5573578")])
    await env.sink.record_trade(trade("1043", 5574081, 100, micro=903))  # from the feed
    env.tape.add(trade("1043", 5574081, 100), trade("1043", 5573578, 103),
                 trade("1043", 5573539, 104), trade("1043", 5573538, 105))
    await env.ticks(1)
    assert env.handed == [["5573539", "5573538"]]  # one call, only the unseen trades
    assert env.p.status()["handed_to_bots"] == 2
    await env.ticks(13)  # the next visit re-reads the overlap: nothing new, no call
    assert len(env.tape.calls) >= 2 and len(env.handed) == 1
    env.hook_fail = True
    env.tape.add(trade("1043", 5574100, 1))
    await env.ticks(13)
    assert "5574100" in env.stored()  # stored although the consumer raised
    assert env.p.hook_errors == 1 and env.p.status()["handed_to_bots"] == 2
    assert env.p.failures == 0


async def test_no_polling_until_known_ids_are_primed() -> None:
    env = Env(["1"], prime=[])
    env.tape.add(trade("1", 1, 60))
    env.prime_fail = True
    assert await env.ticks(2) == 0 and env.tape.calls == []
    assert env.p.status()["last_error"].startswith("prime: TimeoutError")
    env.prime_fail = False
    assert await env.ticks(1) == 1 and env.stored() == ["1"]


async def test_changed_last_price_is_polled_first() -> None:
    exs = [str(i) for i in range(1, 30)]
    env = Env(exs)
    env.quotes.set(T0, **{f"x{e}": 0.30 for e in exs})
    await env.ticks(2)  # exchanges 1, 2 polled round-robin
    assert [c[0] for c in env.tape.calls] == ["1", "2"]
    env.tape.add(trade("17", 99, 1))
    env.quotes.set(env.clock.now(), x17=0.35)  # a trade moved the last price
    await env.ticks(2)
    assert [c[0] for c in env.tape.calls] == ["1", "2", "17", "3"]
    assert env.stored() == ["99"]


async def test_long_backlog_is_continued_on_later_visits() -> None:
    env = Env(["1", "2"], max_pages=1, reads_per_min=12.0)
    env.tape.add(*(trade("1", i, 10 + i) for i in range(450)))  # > 2 pages of 200
    await env.ticks(1)
    assert env.p.status()["backlog_continuations"] == 1 and len(env.stored()) == 200
    await env.ticks(2)  # the continuation goes before the other exchange
    assert [c[0] for c in env.tape.calls] == ["1", "1", "1"]
    assert len(env.stored()) == 450 and env.p.status()["backlog_continuations"] == 0
    # each continuation read ends where the previous one stopped (1 ms overlap, deduped)
    assert env.tape.calls[1][2] == T0 - timedelta(seconds=10 + 199) + timedelta(milliseconds=1)
    assert env.tape.calls[1][1] == T0 - timedelta(hours=12)
    await env.ticks(1)
    assert env.tape.calls[-1][0] == "2"


async def test_final_pass_after_recovery_then_idle() -> None:
    env = Env(["1", "2", "3"])
    await env.ticks(3)
    env.tape.add(trade("2", 7, -14))  # traded while the feed was still silent
    env.unhealthy = False
    await env.ticks(3)  # one last read per exchange: the feed may never send the gap
    assert [c[0] for c in env.tape.calls[3:]] == ["1", "2", "3"] and env.stored() == ["7"]
    assert await env.ticks(10) == 0 and len(env.tape.calls) == 6
    assert env.p.status()["final_pass_left"] == 0


async def test_read_failure_is_counted_and_polling_continues() -> None:
    env = Env(["1", "2"])
    env.tape.fail.add("1")
    env.tape.add(trade("2", 5, 30))
    await env.ticks(2)
    st = env.p.status()
    assert st["failures"] == 1 and st["reads"] == 2 and env.stored() == ["5"]
    assert "TimeoutError" in st["last_error"]


def _book(ex: str, bid: float, ask: float, received: datetime) -> OrderBook:
    return OrderBook(exchange_id=ex, market_id=f"m{ex}",
                     bids=[BookLevel(price=bid, quantity=10)],
                     asks=[BookLevel(price=ask, quantity=10)],
                     as_of=BookVersion(sequence=1, at=received), received_at=received)


async def test_optional_book_refresh_for_books_that_differ_from_the_bulk_quote() -> None:
    env = Env(["1", "2", "3"], book_refresh_per_min=5.0)
    old = T0 - timedelta(minutes=10)
    env.books["1"] = _book("1", 0.29, 0.31, old)  # matches the quote
    env.books["2"] = _book("2", 0.20, 0.31, old)  # stale top
    env.books["3"] = _book("3", 0.29, 0.40, T0 + timedelta(hours=1))  # newer than the quotes
    env.quotes.set(T0, x1=0.30, x2=0.30, x3=0.30)
    await env.ticks(1)
    assert env.book_resyncs == ["m2"] and env.p.book_refreshes == 1
    env.quotes.set(env.clock.now(), x1=0.30, x2=0.30, x3=0.30)
    await env.ticks(1)
    assert env.book_resyncs == ["m2"]  # not again within the per-market interval
    off = Env(["2"])  # default: off
    off.books["2"] = _book("2", 0.20, 0.31, old)
    off.quotes.set(T0, x2=0.30)
    await off.ticks(1)
    assert off.book_resyncs == []
