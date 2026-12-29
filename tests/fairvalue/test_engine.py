from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from itertools import pairwise

import pytest

from sigcup.core.bus import EventBus
from sigcup.core.clock import FakeClock
from sigcup.core.interfaces import FairValueProvider
from sigcup.core.models import ExternalQuote, ExternalQuoteEvent, FairValue, FairValueEvent, Party
from sigcup.fairvalue.engine import FairValueEngine

from .helpers import NOW, StaticMapping, kq, pq, row


def make(rows: list, **kw: object) -> tuple[FairValueEngine, EventBus, FakeClock, StaticMapping]:  # type: ignore[type-arg]
    bus = EventBus()
    clock = FakeClock(NOW)
    mapping = StaticMapping(rows)
    eng = FairValueEngine(bus, mapping, clock=clock, **kw)
    return eng, bus, clock, mapping


def drain(sub: object) -> list[FairValue]:
    out = []
    while (ev := sub.get_nowait()) is not None:  # type: ignore[attr-defined]
        assert isinstance(ev, FairValueEvent)
        out.append(ev.fair_value)
    return out


def q(clock: FakeClock, ticker: str, bid: float, ask: float, poly: bool = False) -> ExternalQuote:
    f = pq if poly else kq
    return f(ticker, bid, ask, age_s=0, now=clock.now())


def test_implements_provider_protocol() -> None:
    eng, *_ = make([])
    assert isinstance(eng, FairValueProvider)
    assert eng.get("nope") is None


def test_quote_produces_fair_value_and_event() -> None:
    eng, bus, clock, _ = make([row("1", kalshi="K")])
    sub = bus.subscribe(FairValueEvent)
    published = eng.on_quote(q(clock, "K", 0.49, 0.51))
    assert len(published) == 1
    fv = eng.get("1")
    assert fv is not None and fv.p == pytest.approx(0.50)
    assert drain(sub) == [fv]


def test_unmapped_quote_ignored() -> None:
    eng, _bus, clock, _ = make([row("1", kalshi="K")])
    assert eng.on_quote(q(clock, "OTHER", 0.49, 0.51)) == []
    assert eng.get("1") is None


def test_out_of_order_quote_ignored() -> None:
    eng, _, clock, _ = make([row("1", kalshi="K")])
    eng.on_quote(kq("K", 0.49, 0.51, age_s=0, now=clock.now()))
    eng.on_quote(kq("K", 0.69, 0.71, age_s=5, now=clock.now()))
    fv = eng.get("1")
    assert fv is not None and fv.p == pytest.approx(0.50)


def test_throttle_one_publish_per_second_with_flush() -> None:
    eng, bus, clock, _ = make([row("1", kalshi="K")])
    sub = bus.subscribe(FairValueEvent)
    eng.on_quote(q(clock, "K", 0.49, 0.51))
    for i in range(5):
        clock.advance(0.1)
        assert eng.on_quote(q(clock, "K", 0.50 + i * 0.01, 0.52 + i * 0.01)) == []
    assert len(drain(sub)) == 1
    # get() is never throttled.
    latest = eng.get("1")
    assert latest is not None and latest.p == pytest.approx(0.55)
    nxt = eng.next_flush_in()
    assert nxt is not None and nxt == pytest.approx(0.5)
    assert eng.flush_due() == []
    clock.advance(0.5)
    flushed = eng.flush_due()
    assert flushed == [latest]
    assert drain(sub) == [latest]
    assert eng.next_flush_in() is None
    # Next window: a new quote right away is held; after 1 s it publishes directly.
    clock.advance(0.2)
    assert eng.on_quote(q(clock, "K", 0.60, 0.62)) == []
    clock.advance(0.8)
    assert len(eng.flush_due()) == 1
    clock.advance(1.0)
    assert len(eng.on_quote(q(clock, "K", 0.70, 0.72))) == 1


def test_throttle_never_exceeds_rate_property() -> None:
    import random

    rng = random.Random(1)
    eng, bus, clock, _ = make([row("1", kalshi="K")])
    sub = bus.subscribe(FairValueEvent)
    times = []
    for _ in range(500):
        clock.advance(rng.uniform(0, 0.4))
        p = rng.uniform(0.1, 0.9)
        eng.on_quote(q(clock, "K", p - 0.01, p + 0.01))
        eng.flush_due()
        while (ev := sub.get_nowait()) is not None:
            times.append(ev.ts)
    gaps = [(b - a).total_seconds() for a, b in pairwise(times)]
    assert gaps and min(gaps) >= 1.0 - 1e-9


def test_race_partner_recomputed_and_published() -> None:
    d = row("1", Party.DEM, kalshi="KD")
    r = row("2", Party.REP, kalshi="KR")
    eng, _bus, clock, _ = make([d, r])
    eng.on_quote(q(clock, "KD", 0.54, 0.56))
    fv_d = eng.get("1")
    assert fv_d is not None and fv_d.p == pytest.approx(0.55)  # no partner yet
    clock.advance(2)
    published = eng.on_quote(q(clock, "KR", 0.49, 0.51))
    assert {f.exchange_id for f in published} == {"1", "2"}
    a, b = eng.get("1"), eng.get("2")
    assert a is not None and b is not None
    assert a.p + b.p == pytest.approx(1.0)
    # D leg's own input is 2 s old: projection must not make it look fresher.
    assert a.age_s(clock.now()) == pytest.approx(2.0)


def test_mapping_reload_drops_changed_rows() -> None:
    eng, _, clock, mapping = make(
        [row("1", kalshi="K"), row("2", Party.DEM, state="GA", kalshi="G")]
    )
    eng.on_quote(q(clock, "K", 0.29, 0.31))
    eng.on_quote(q(clock, "G", 0.59, 0.61))
    assert eng.get("1") is not None and eng.get("2") is not None
    # Sign flips on row 1; row 2 unchanged.
    mapping.set_rows(
        [row("1", kalshi="K", kalshi_sign=-1), row("2", Party.DEM, state="GA", kalshi="G")]
    )
    clock.advance(2)
    eng.reload_mapping()
    fv1 = eng.get("1")
    assert fv1 is not None and fv1.p == pytest.approx(0.70)  # recomputed from held quote
    # Remove row 1 entirely: no FV served.
    mapping.set_rows([row("2", Party.DEM, state="GA", kalshi="G")])
    eng.reload_mapping()
    assert eng.get("1") is None
    assert eng.get("2") is not None


def test_mapping_reload_new_ticker_without_quote_serves_nothing() -> None:
    eng, _, clock, mapping = make([row("1", kalshi="K")])
    eng.on_quote(q(clock, "K", 0.29, 0.31))
    mapping.set_rows([row("1", kalshi="K2")])
    eng.reload_mapping()
    assert eng.get("1") is None


async def test_storage_callback_async_and_sync() -> None:
    got: list[FairValue] = []

    async def store(fv: FairValue) -> None:
        got.append(fv)

    eng, _, clock, _ = make([row("1", kalshi="K")], storage=store)
    eng.on_quote(q(clock, "K", 0.49, 0.51))
    await asyncio.sleep(0)
    assert len(got) == 1

    sync_got: list[FairValue] = []
    eng2, _, clock2, _ = make([row("1", kalshi="K")], storage=sync_got.append)
    eng2.on_quote(q(clock2, "K", 0.49, 0.51))
    assert len(sync_got) == 1


async def test_storage_failure_does_not_break_engine() -> None:
    async def boom(fv: FairValue) -> None:
        raise RuntimeError("db down")

    eng, _, clock, _ = make([row("1", kalshi="K")], storage=boom)
    eng.on_quote(q(clock, "K", 0.49, 0.51))
    await asyncio.sleep(0)
    assert eng.get("1") is not None


async def test_run_loop_consumes_bus() -> None:
    bus = EventBus()
    eng = FairValueEngine(bus, StaticMapping([row("1", kalshi="K")]))  # system clock
    out = bus.subscribe(FairValueEvent)
    task = asyncio.create_task(eng.run())
    await asyncio.sleep(0)
    await bus.publish(ExternalQuoteEvent(quote=kq("K", 0.49, 0.51, age_s=0, now=datetime.now(UTC))))
    ev = await asyncio.wait_for(out.get(), timeout=1.0)
    assert isinstance(ev, FairValueEvent) and ev.fair_value.p == pytest.approx(0.50)
    # A throttled update is flushed by the loop itself within ~1 s.
    await bus.publish(ExternalQuoteEvent(quote=kq("K", 0.59, 0.61, age_s=0, now=datetime.now(UTC))))
    ev2 = await asyncio.wait_for(out.get(), timeout=2.0)
    assert isinstance(ev2, FairValueEvent) and ev2.fair_value.p == pytest.approx(0.60)
    assert (ev2.ts - ev.ts) >= timedelta(seconds=0.99)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_fair_value_dropped_when_sources_become_unusable() -> None:
    """Review fix: a fresh quote that is unusable (wide, no last trade) must remove the
    cached FV instead of leaving the previous value servable until it ages out."""
    eng, _, clock, _ = make([row("1", kalshi="K")])
    eng.on_quote(q(clock, "K", 0.49, 0.51))
    assert eng.get("1") is not None
    clock.advance(5)
    eng.on_quote(q(clock, "K", 0.20, 0.80))  # 0.60 spread, no last trade
    assert eng.get("1") is None
