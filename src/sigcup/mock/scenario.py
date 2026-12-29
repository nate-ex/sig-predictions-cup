"""End-to-end scenario on the mock server: real universe snapshot, a handful of verified
exchanges with known edges, fake Kalshi/Polymarket quotes on the bus, and an open time a
few seconds in the future. Used by ``tests/integration/test_e2e_mock.py`` and
``scripts/run_paper_e2e.py``.

Edges (mock market maker quotes around ``mock_fv`` with a 0.04 spread, so the ask is
``mock_fv + 0.02`` and the bid ``mock_fv - 0.02``; our fair value is ``ext_fv``):

- YES edge: mock 0.40 vs external 0.55  -> buy YES at ~0.42 (edge ~0.13)
- NO edge:  mock 0.60 vs external 0.45  -> buy NO  at ~0.42 (edge ~0.13)
- no edge:  mock 0.50 vs external 0.51  -> skipped
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import httpx

from sigcup.app import App, AppOptions, mock_settings
from sigcup.bots.sniper import SniperConfig
from sigcup.core.bus import EventBus
from sigcup.core.config import PROJECT_ROOT
from sigcup.core.models import (
    ExecMode,
    ExternalQuote,
    ExternalQuoteEvent,
    MappingRow,
    MappingStatus,
    Semantics,
    Source,
    utcnow,
)
from sigcup.data.mapping import MappingTable
from sigcup.mock.fixtures import Universe, load_snapshot
from sigcup.mock.server import MockConfig, MockState

SNAPSHOT = PROJECT_ROOT / "data" / "snapshots" / "sig_markets_2026-10-01.json"
RACE_MAP = PROJECT_ROOT / "data" / "mappings" / "race_map.csv"


@dataclass(frozen=True)
class Leg:
    exchange_id: str
    market_id: str
    title: str
    mock_fv: float
    ext_fv: float
    row: MappingRow

    @property
    def expected(self) -> str:
        if self.ext_fv - (self.mock_fv + 0.02) >= 0.04:
            return "yes"
        if (self.mock_fv - 0.02) - self.ext_fv >= 0.04:
            return "no"
        return "none"


@dataclass
class Scenario:
    universe: Universe
    mapping: MappingTable
    legs: list[Leg]
    open_at: datetime
    _quote_task: asyncio.Task[None] | None = field(default=None, repr=False)

    def quotes(self, now: datetime | None = None) -> list[ExternalQuote]:
        ts = now or utcnow()
        out: list[ExternalQuote] = []
        for leg in self.legs:
            p = leg.ext_fv
            bid, ask = round(p - 0.005, 4), round(p + 0.005, 4)
            if leg.row.kalshi_ticker:
                out.append(ExternalQuote(source=Source.KALSHI, external_id=leg.row.kalshi_ticker,
                                         bid=bid, ask=ask, last=p, volume_24h=50_000,
                                         last_trade_ts=ts, ts=ts))
            if leg.row.poly_token_id:
                out.append(ExternalQuote(source=Source.POLYMARKET,
                                         external_id=leg.row.poly_token_id, bid=bid, ask=ask,
                                         last=p, volume_24h=50_000, last_trade_ts=ts, ts=ts))
        return out

    async def publish_quotes(self, bus: EventBus) -> None:
        for q in self.quotes():
            await bus.publish(ExternalQuoteEvent(quote=q))

    def start_quotes(self, bus: EventBus, every_s: float = 2.0) -> None:
        async def loop() -> None:
            while True:
                await self.publish_quotes(bus)
                await asyncio.sleep(every_s)

        self._quote_task = asyncio.get_running_loop().create_task(loop())

    async def stop_quotes(self) -> None:
        if self._quote_task is not None:
            self._quote_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._quote_task


def build_scenario(
    *,
    open_in_s: float = 12.0,
    plan: Sequence[tuple[float, float]] = ((0.40, 0.55), (0.40, 0.56), (0.60, 0.45),
                                           (0.62, 0.46), (0.50, 0.51), (0.30, 0.31)),
    snapshot: Path = SNAPSHOT,
    race_map: Path = RACE_MAP,
) -> Scenario:
    """Pick one exchange per distinct race (party semantics on both sources, no flags),
    set the mock market maker's fair value and mark ONLY those rows verified."""
    universe = load_snapshot(snapshot)
    table = MappingTable.load(race_map)
    by_ex = {m.exchanges[0].exchange_id: m for m in universe.markets if len(m.exchanges) == 1}
    used_races: set[tuple[object, ...]] = set()
    picks: list[MappingRow] = []
    for r in table.rows():
        race = (r.office, r.state, r.district)
        if (race in used_races or r.sig_exchange_id not in by_ex or r.party is None
                or r.kalshi_semantics is not Semantics.PARTY
                or r.poly_semantics is not Semantics.PARTY
                or r.kalshi_sign != 1 or r.poly_sign != 1
                or r.third_party_flag or r.rcv_flag or r.runoff_flag or r.fusion_flag):
            continue
        used_races.add(race)
        picks.append(r)
        if len(picks) == len(plan):
            break
    if len(picks) < len(plan):
        raise RuntimeError("not enough clean mapping rows for the scenario")
    legs: list[Leg] = []
    for row, (mock_fv, ext_fv) in zip(picks, plan, strict=True):
        m = by_ex[row.sig_exchange_id]
        m.exchanges[0].fair_value = mock_fv
        legs.append(Leg(row.sig_exchange_id, m.market_id, m.title, mock_fv, ext_fv,
                        row.model_copy(update={"status": MappingStatus.VERIFIED})))
    mapping = MappingTable([leg.row for leg in legs])
    open_at = utcnow() + timedelta(seconds=open_in_s)
    return Scenario(universe=universe, mapping=mapping, legs=legs, open_at=open_at)


def mock_state_for(sc: Scenario, *, fast_limits: bool = True) -> MockState:
    """Mock server state serving the scenario universe, opening at ``sc.open_at``.
    ``fast_limits`` lifts the mock's 100/30 per-minute limits so tests run in seconds."""
    cfg = MockConfig(open_at=sc.open_at)
    if fast_limits:
        cfg.read_limit, cfg.write_limit = 100_000, 100_000
    return MockState(cfg, universe=sc.universe)


def sniper_config_for(sc: Scenario, *, early_s: float = 1.5) -> SniperConfig:
    """Compressed sniper timeline. The sniper fires ``early_s`` BEFORE the mock opens, so
    its first batches are refused "not open" and the retry loop is exercised."""
    return SniperConfig(
        open_at=sc.open_at - timedelta(seconds=early_s),
        precompute_lead_s=4.0, refresh_lead_s=2.0, not_open_window_s=10.0,
        rescan_window_s=6.0, rescan_interval_s=3.0, tail_s=1.0, markout_horizon_s=2.0,
    )


def build_mock_app(
    sc: Scenario,
    *,
    mode: ExecMode,
    base_url: str,
    state_dir: Path,
    transport: httpx.AsyncBaseTransport | None = None,
    bots: frozenset[str] = frozenset({"sniper"}),
    storage: Literal["postgres", "memory"] = "memory",
    database_url: str | None = None,
) -> App:
    """The full app against the mock. ``mode=LIVE`` sends sniper/probe orders TO THE MOCK."""
    settings = mock_settings(base_url, state_file=str(state_dir / "kill_switch.json"),
                             database_url=database_url)
    live = frozenset({"sniper", "probe"}) if mode is ExecMode.LIVE else frozenset()
    opts = AppOptions(
        target="mock", mode=mode, live_strategies=live, bots=bots, storage=storage,
        transport=transport, control_api=False, telegram=False, heartbeat=False,
        reads_per_min=6_000, seed_reads_per_min=6_000, install_signal_handlers=False,
        mapping=sc.mapping, open_at=sc.open_at, sniper_config=sniper_config_for(sc),
        sniper_report_path=None, rest_fill_poll_s=0.5, loss_tick_s=1.0,
    )
    return App(settings=settings, options=opts)


__all__ = ["Leg", "Scenario", "build_mock_app", "build_scenario", "mock_state_for",
           "sniper_config_for"]
