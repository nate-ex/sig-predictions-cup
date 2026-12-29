"""Runs the Kalshi + Polymarket feeds together, plus discovery/capture CLI.

    python -m sigcup.clients.external_feeds discover          # writes data/external/*.json
    python -m sigcup.clients.external_feeds capture --seconds 60
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import structlog

from sigcup.clients.external_common import (
    ExternalContract,
    backoff_delay,
    counts_by_office,
    enrich_candidate_parties,
    load_contracts,
    save_contracts,
)
from sigcup.clients.kalshi_client import (
    KalshiClient,
    KalshiFeed,
    discover_kalshi_contracts,
    load_signer,
)
from sigcup.clients.polymarket_client import (
    PolymarketClient,
    PolymarketFeed,
    discover_polymarket_contracts,
)
from sigcup.core.bus import EventBus
from sigcup.core.config import PROJECT_ROOT, Settings
from sigcup.core.models import ExternalQuoteEvent, Source

log = structlog.get_logger(__name__)

KALSHI_JSON = PROJECT_ROOT / "data" / "external" / "kalshi_midterm_markets.json"
POLY_JSON = PROJECT_ROOT / "data" / "external" / "polymarket_midterm_markets.json"


async def discover_all(
    kalshi: KalshiClient | None = None,
    poly: PolymarketClient | None = None,
    *,
    save: bool = True,
    kalshi_path: Path = KALSHI_JSON,
    poly_path: Path = POLY_JSON,
) -> tuple[list[ExternalContract], list[ExternalContract]]:
    """Discover both sources concurrently, cross-fill candidate parties, save snapshots."""
    k = kalshi or KalshiClient()
    p = poly or PolymarketClient()
    try:
        kc, pc = await asyncio.gather(
            discover_kalshi_contracts(k), discover_polymarket_contracts(p)
        )
    finally:
        if kalshi is None:
            await k.aclose()
        if poly is None:
            await p.aclose()
    enriched = enrich_candidate_parties([*kc, *pc])
    kc = [c for c in enriched if c.source is Source.KALSHI]
    pc = [c for c in enriched if c.source is Source.POLYMARKET]
    if save:
        save_contracts(kalshi_path, kc)
        save_contracts(poly_path, pc)
    return kc, pc


class ExternalFeeds:
    """Owns both feeds; restarts a feed task with backoff if it ever crashes."""

    def __init__(
        self,
        bus: EventBus,
        settings: Settings,
        contracts: Sequence[ExternalContract],
        *,
        kalshi_client: KalshiClient | None = None,
        poly_client: PolymarketClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        key_id = (
            settings.kalshi_api_key_id.get_secret_value() if settings.kalshi_api_key_id else None
        )
        signer = load_signer(key_id, settings.kalshi_private_key_path)
        self.kalshi_client = kalshi_client or KalshiClient()
        self.poly_client = poly_client or PolymarketClient()
        kt = [c.external_id for c in contracts if c.source is Source.KALSHI]
        self.kalshi = KalshiFeed(bus, self.kalshi_client, kt, signer=signer)
        self.poly = PolymarketFeed(bus, self.poly_client, contracts)
        self._sleep = sleep
        self.restarts: dict[str, int] = {"kalshi": 0, "polymarket": 0}

    def stats(self) -> dict[str, Any]:
        return {
            "kalshi": {**self.kalshi.stats(), "restarts": self.restarts["kalshi"]},
            "polymarket": {**self.poly.stats(), "restarts": self.restarts["polymarket"]},
        }

    async def _supervise(self, name: str, run: Callable[[], Awaitable[None]]) -> None:
        attempt = 0
        while True:
            try:
                await run()
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.restarts[name] += 1
                log.error("external_feed.crashed", feed=name, error=f"{type(exc).__name__}: {exc}")
                await self._sleep(backoff_delay(attempt, cap=60.0))
                attempt += 1

    async def run(self) -> None:
        tasks = []
        if self.kalshi.tickers:
            tasks.append(self._supervise("kalshi", self.kalshi.run))
        if self.poly.tokens:
            tasks.append(self._supervise("polymarket", self.poly.run))
        await asyncio.gather(*tasks)

    async def aclose(self) -> None:
        await self.kalshi_client.aclose()
        await self.poly_client.aclose()


async def run_external_feeds(
    bus: EventBus, settings: Settings, contracts: Sequence[ExternalContract]
) -> None:
    """Run both feeds forever (cancel to stop). For health use ``ExternalFeeds.stats()``."""
    feeds = ExternalFeeds(bus, settings, contracts)
    try:
        await feeds.run()
    finally:
        await feeds.aclose()


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


async def _cli_discover() -> None:
    t0 = time.monotonic()
    kc, pc = await discover_all()
    print(f"discovery took {time.monotonic() - t0:.0f}s")
    for name, cs in (("kalshi", kc), ("polymarket", pc)):
        sem = collections.Counter(
            (c.office.value if c.office else "?", c.semantics.value if c.semantics else "?")
            for c in cs
        )
        races = {(c.office, c.state, c.district) for c in cs}
        print(name, len(cs), "contracts,", len(races), "races", counts_by_office(cs), dict(sem))


async def _cli_capture(seconds: float) -> None:
    contracts = [*load_contracts(KALSHI_JSON), *load_contracts(POLY_JSON)]
    bus = EventBus()
    sub = bus.subscribe(ExternalQuoteEvent, name="capture")
    feeds = ExternalFeeds(bus, Settings(), contracts)
    task = asyncio.create_task(feeds.run())
    per_id: dict[str, int] = collections.Counter()
    by_src: dict[str, int] = collections.Counter()
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        try:
            ev = await asyncio.wait_for(sub.get(), timeout=1.0)
        except TimeoutError:
            continue
        assert isinstance(ev, ExternalQuoteEvent)
        per_id[ev.quote.external_id] += 1
        by_src[ev.quote.source.value] += 1
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    await feeds.aclose()
    print("quotes by source:", dict(by_src))
    print("distinct contracts quoted:", len(per_id))
    import json

    print(json.dumps(feeds.stats(), indent=1, default=str))


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="sigcup.clients.external_feeds")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("discover")
    cap = sp.add_parser("capture")
    cap.add_argument("--seconds", type=float, default=60.0)
    args = ap.parse_args(argv)
    from sigcup.core.logging import configure_logging

    configure_logging("INFO", json=False)
    if args.cmd == "discover":
        asyncio.run(_cli_discover())
    else:
        asyncio.run(_cli_capture(args.seconds))


if __name__ == "__main__":
    main()
