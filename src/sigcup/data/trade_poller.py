"""REST fallback for the public trade tape (and, optionally, stale books) while SIG's
Realtime feed is connected but not delivering.

Why (2026-10-02): from ~04:14 UTC SIG's Realtime delivered batches minutes to hours late
and from 08:30 UTC nothing at all, although every channel join was accepted and the
markets kept trading (verified against ``GET /exchanges/{id}/trades``). Trade capture fell
from ~5,000 prints an hour to zero. Nothing on the client can make SIG publish, so while
the feed is unhealthy this poller reads the tape over REST instead.

Budget: SIG allows 100 reads a minute per ACCOUNT. This poller is paced to
``reads_per_min`` (default 12) and every request is a LOW-priority read (the trades path
is LOW in ``sig_client.default_priority``), so reconciliation, balance and book reads
always go first. There is only a per-exchange tape endpoint (no tournament-wide one for a
participant key), so one read covers one exchange:

- exchanges whose ``latestPrice`` changed in the bulk quote refresh (3 reads a minute,
  already running) are polled first: a changed last price proves a trade;
- the rest are visited round-robin, least recently polled first (a full pass over ~237
  exchanges takes ~20 minutes at 12 reads a minute);
- each visit reads newest-first from the last trade seen on that exchange, at most
  ``max_pages`` pages; a longer backlog (first activation) is continued on later visits.

Trades are written to storage only, deduplicated by ``(exchange_id, trade_id)`` against
the Realtime copies (same ids). They are NOT published on the bus: bots treat a
``TradeEvent`` as a live print, and a tape read minutes later is not one.

``on_new_trades`` (2026-10-02, optional): called once per visit with the trades stored
for the first time, for a consumer that can use a LATE print by its execution time
(the bucket bot's sweep model, ``SweepBuckets.on_polled_trades``). It costs no reads.
Measured lag of a polled trade on 10-02 (12:00 UTC hour): median 3.4 min, p90 9 min.
A failing hook is logged and counted, never raised. ROLLBACK: pass no hook.

Optional (``book_refresh_per_min`` > 0, off by default): while the feed is unhealthy, a
market whose held book's top differs from the bulk quote is REST-read again through the
normal resync path (reason ``feed_silent``).
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Protocol

import structlog

from sigcup.core.clock import Clock, SystemClock
from sigcup.core.models import OrderBook, Quote, Trade

log = structlog.get_logger(__name__)

PAGE = 200  # GET /exchanges/{id}/trades max page size


class TradeTapeClient(Protocol):
    async def get_trades(self, exchange_id: str, *, since: datetime | None = None,
                         until: datetime | None = None,
                         max_items: int | None = None) -> list[Trade]: ...


class TradeSink(Protocol):
    def record_trade_if_new(self, trade: Trade) -> bool: ...

    def note_trade_ids(self, pairs: Iterable[tuple[str, str]]) -> int: ...


class QuoteSource(Protocol):
    quotes: dict[str, Quote]
    refreshed_at: datetime | None


class BookSource(Protocol):
    def get(self, exchange_id: str) -> OrderBook | None: ...


@dataclass
class TradePollConfig:
    enabled: bool = True
    reads_per_min: float = 12.0  # LOW-priority reads; the account allows 100 a minute
    tick_s: float = 5.0
    backfill_h: float = 12.0  # how far back the first visit of an exchange reads
    max_pages: int = 3  # pages (200 trades each) per visit; a longer backlog continues
    overlap_s: float = 2.0  # re-read margin behind the newest trade seen
    prime_retry_s: float = 30.0
    # Optional book refresh while the feed is unhealthy (0 = off).
    book_refresh_per_min: float = 0.0
    book_refresh_min_interval_s: float = 60.0


@dataclass
class _Continuation:
    floor: datetime  # read from here ...
    to: datetime  # ... up to here (exclusive): the part of the backlog not read yet


class RestTradePoller:
    def __init__(
        self,
        client: TradeTapeClient,
        sink: TradeSink,
        *,
        exchange_ids: Callable[[], Sequence[str]],
        active: Callable[[], bool],
        quotes: QuoteSource | None = None,
        books: BookSource | None = None,
        request_book_resync: Callable[[str], None] | None = None,
        prime: Callable[[datetime], Awaitable[Iterable[tuple[str, str]]]] | None = None,
        clock: Clock | None = None,
        config: TradePollConfig | None = None,
        on_new_trades: Callable[[Sequence[Trade]], Any] | None = None,
        skip_book_markets: Callable[[], set[str]] | None = None,
    ) -> None:
        # Markets another loop already re-reads (data/priority_books.py): the generic
        # silent-feed book refresh leaves them alone.
        self._skip_book_markets = skip_book_markets
        self._c = client
        self._sink = sink
        self._exchange_ids = exchange_ids
        self._active = active
        self._quotes = quotes
        self._books = books
        self._request_book = request_book_resync
        self._prime = prime
        self._on_new = on_new_trades
        self.handed_on = 0
        self.hook_errors = 0
        self._clock: Clock = clock or SystemClock()
        self.cfg = config or TradePollConfig()
        self._since: dict[str, datetime] = {}
        self._cont: dict[str, _Continuation] = {}
        self._last_poll: dict[str, datetime] = {}
        self._hot: dict[str, None] = {}  # ordered set: last price changed
        self._final: dict[str, None] = {}  # one last pass after the feed recovered
        self._last_price: dict[str, float | None] = {}
        self._quotes_seen_at: datetime | None = None
        self._allowance = 0.0
        self._book_times: deque[datetime] = deque()
        self._book_asked: dict[str, datetime] = {}
        self._was_active = False
        self.primed = prime is None
        self.primed_ids = 0
        self.activations = 0
        self.reads = 0
        self.visits = 0
        self.trades_seen = 0
        self.trades_new = 0
        self.failures = 0
        self.truncated = 0
        self.book_refreshes = 0
        self.last_error: str | None = None
        self.last_poll_at: datetime | None = None

    # -- selection ----------------------------------------------------------------------

    def _scan_quotes(self, now: datetime, active: bool) -> None:
        """Once per bulk quote refresh: exchanges whose last price changed are hot; with
        book refresh on, markets whose held book top differs from the quote are re-read."""
        q = self._quotes
        if q is None or q.refreshed_at is None or q.refreshed_at == self._quotes_seen_at:
            return
        first = self._quotes_seen_at is None
        self._quotes_seen_at = q.refreshed_at
        for ex, quote in q.quotes.items():
            had = ex in self._last_price
            prev = self._last_price.get(ex)
            self._last_price[ex] = quote.latest_price
            if not first and had and prev != quote.latest_price:
                self._hot[ex] = None
        if active:
            self._refresh_books(now, q)

    def _refresh_books(self, now: datetime, q: QuoteSource) -> None:
        cfg = self.cfg
        if cfg.book_refresh_per_min <= 0 or self._books is None or self._request_book is None:
            return
        minute = timedelta(seconds=60)
        while self._book_times and now - self._book_times[0] >= minute:
            self._book_times.popleft()
        gap = timedelta(seconds=cfg.book_refresh_min_interval_s)
        seen: set[str] = set()
        skip = self._skip_book_markets() if self._skip_book_markets is not None else set()
        for ex, quote in q.quotes.items():
            if len(self._book_times) >= cfg.book_refresh_per_min:
                break
            book = self._books.get(ex)
            if book is None or book.market_id in seen or book.received_at >= quote.ts:
                continue
            if book.market_id in skip:
                continue
            same = (_eq(book.best_bid, quote.best_bid) and _eq(book.best_ask, quote.best_ask))
            asked = self._book_asked.get(book.market_id)
            if same or (asked is not None and now - asked < gap):
                continue
            seen.add(book.market_id)
            self._book_asked[book.market_id] = now
            self._book_times.append(now)
            self.book_refreshes += 1
            self._request_book(book.market_id)

    def _next(self, known: Sequence[str]) -> str | None:
        """Continuations first, then hot exchanges, then (while the feed is unhealthy)
        the least recently polled; after recovery only the final-pass set."""
        valid = set(known)
        for pool in (self._cont, self._hot):
            for ex in list(pool):
                if ex in valid:
                    return ex
                pool.pop(ex, None)
        if self._was_active:
            if not known:
                return None
            return min(known, key=lambda e: (self._last_poll.get(e) is not None,
                                             self._last_poll.get(e)))
        for ex in list(self._final):
            if ex in valid:
                return ex
            self._final.pop(ex, None)
        return None

    # -- one visit ----------------------------------------------------------------------

    async def poll_exchange(self, exchange_id: str, now: datetime) -> int:
        """Read one exchange's tape. Returns the number of reads it cost."""
        cfg = self.cfg
        cap = PAGE * max(1, cfg.max_pages)
        cont = self._cont.get(exchange_id)
        if cont is not None:
            since, until = cont.floor, cont.to
        else:
            since = self._since.get(exchange_id, now - timedelta(hours=cfg.backfill_h))
            until = None
        self._hot.pop(exchange_id, None)
        self._final.pop(exchange_id, None)
        self._last_poll[exchange_id] = now
        self.last_poll_at = now
        self.visits += 1
        try:
            trades = await self._c.get_trades(exchange_id, since=since, until=until,
                                              max_items=cap)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.failures += 1
            self.reads += 1
            self.last_error = f"{type(exc).__name__}: {exc}"[:200]
            if self.failures == 1 or self.failures % 50 == 0:
                log.warning("trade_poll.failed", exchange_id=exchange_id,
                            failures=self.failures, error=self.last_error)
            return 1
        reads = max(1, -(-len(trades) // PAGE))
        self.reads += reads
        self.trades_seen += len(trades)
        new = [t for t in trades if self._sink.record_trade_if_new(t)]
        self.trades_new += len(new)
        if new and self._on_new is not None:
            try:
                self._on_new(new)
                self.handed_on += len(new)
            except Exception:  # a consumer bug must not stop the tape capture
                self.hook_errors += 1
                if self.hook_errors == 1 or self.hook_errors % 50 == 0:
                    log.exception("trade_poll.hook_failed", exchange_id=exchange_id,
                                  errors=self.hook_errors)
        if trades and cont is None:
            newest = max(t.executed_at for t in trades)
            self._since[exchange_id] = newest - timedelta(seconds=cfg.overlap_s)
        elif cont is None and exchange_id not in self._since:
            self._since[exchange_id] = since
        if len(trades) >= cap:  # more behind the page cap: continue on a later visit
            oldest = min(t.executed_at for t in trades)
            to = oldest + timedelta(milliseconds=1)  # "to" is exclusive; keep that ms
            if until is not None and to >= until:
                to = oldest  # a full cap inside one millisecond: step past it
            self.truncated += 1
            self._cont[exchange_id] = _Continuation(floor=since, to=to)
        else:
            self._cont.pop(exchange_id, None)
        return reads

    # -- loop ---------------------------------------------------------------------------

    async def _ensure_primed(self, now: datetime) -> bool:
        if self.primed or self._prime is None:
            return True
        try:
            pairs = await self._prime(now - timedelta(hours=self.cfg.backfill_h + 1.0))
            self.primed_ids = self._sink.note_trade_ids(pairs)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.last_error = f"prime: {type(exc).__name__}: {exc}"[:200]
            log.warning("trade_poll.prime_failed", error=self.last_error)
            return False
        self.primed = True
        log.info("trade_poll.primed", known_trade_ids=self.primed_ids)
        return True

    async def step(self) -> int:
        """One tick: returns the reads used."""
        cfg = self.cfg
        now = self._clock.now()
        active = bool(self._active())
        known = list(self._exchange_ids())
        if active and not self._was_active:
            self.activations += 1
            log.warning("trade_poll.activated", exchanges=len(known),
                        reads_per_min=cfg.reads_per_min)
        elif self._was_active and not active:
            self._final = dict.fromkeys(known)  # the feed may never deliver the gap
            log.info("trade_poll.feed_recovered", final_pass=len(known))
        self._was_active = active
        self._scan_quotes(now, active)
        if not active and not self._final and not self._cont:
            self._hot.clear()
            self._allowance = 0.0
            return 0
        if not await self._ensure_primed(now):
            return 0
        # Small burst only: an idle spell must not bank a minute's worth of reads.
        self._allowance = min(self._allowance + cfg.reads_per_min * cfg.tick_s / 60.0, 3.0)
        used = 0
        while self._allowance >= 1.0:
            ex = self._next(known)
            if ex is None:
                break
            reads = await self.poll_exchange(ex, self._clock.now())
            self._allowance -= reads
            used += reads
        return used

    async def run(self) -> None:
        if not self.cfg.enabled:
            return
        while True:
            try:
                await self.step()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("trade_poll.step_failed")
            waiting_for_prime = self._was_active and not self.primed
            await asyncio.sleep(self.cfg.prime_retry_s if waiting_for_prime
                                else self.cfg.tick_s)

    def status(self) -> dict[str, Any]:
        now = self._clock.now()
        polled = list(self._last_poll.values())
        return {
            "enabled": self.cfg.enabled,
            "active": self._was_active,
            "activations": self.activations,
            "primed": self.primed,
            "primed_ids": self.primed_ids,
            "reads_per_min_cap": self.cfg.reads_per_min,
            "reads": self.reads,
            "visits": self.visits,
            "exchanges_polled": len(self._last_poll),
            "trades_seen": self.trades_seen,
            "trades_new": self.trades_new,
            "handed_to_bots": self.handed_on,
            "hook_errors": self.hook_errors,
            "failures": self.failures,
            "backlog_continuations": len(self._cont),
            "hot": len(self._hot),
            "final_pass_left": len(self._final),
            "truncated_visits": self.truncated,
            "oldest_poll_age_s": (round((now - min(polled)).total_seconds(), 1)
                                  if polled else None),
            "last_poll_age_s": (round((now - self.last_poll_at).total_seconds(), 1)
                                if self.last_poll_at else None),
            "book_refreshes": self.book_refreshes,
            "last_error": self.last_error,
        }


def _eq(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) < 1e-9
