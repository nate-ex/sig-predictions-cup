"""Election sweep bot: paper-only, edge/size/caps, through the real risk manager."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import pytest

from sigcup.core.clock import FakeClock
from sigcup.core.models import (
    ExecMode,
    FairValue,
    KeyName,
    MappingRow,
    MappingStatus,
    OrderIntent,
    OrderRecord,
    OrderStatus,
    Party,
    RaceKey,
    RejectReason,
    RiskDecision,
    Side,
)
from sigcup.election.fv_bridge import ElectionFvBridge, ResultsQuality
from sigcup.election.model import RaceProjection
from sigcup.election.paper_bot import (
    STRATEGY,
    ElectionSweepBot,
    PaperOnlyViolation,
    SweepConfig,
    kelly_cost,
)
from sigcup.election.paper_replay import DictBooks, StaticMapping, build_paper_stack, make_book
from sigcup.election.paper_replay import PaperReplayConfig as PRC
from tests.election.helpers import SEN_GA, SEN_PA, T0

NOW = T0 + timedelta(hours=3)
CUTOFF = T0 + timedelta(hours=17)


def rows_for(race: RaceKey, base: int) -> list[MappingRow]:
    return [
        MappingRow(sig_market_id=f"m{base}", sig_exchange_id=str(base + i), title="t",
                   party=party, office=race.office, state=race.state, district=race.district,
                   status=MappingStatus.VERIFIED)
        for i, party in enumerate((Party.DEM, Party.REP))
    ]


def proj(race: RaceKey, p_d: float, c: float = 0.9, suspect: bool = False) -> RaceProjection:
    return RaceProjection(race=race, as_of=NOW, method="count", counted_fraction=c,
                          current_margin_d=0.0, projected_margin_d=1.0, sd=2.0,
                          p_win={"D": p_d, "R": 1 - p_d}, count_weight=0.8, suspect=suspect)


class Env:
    def __init__(self, tmp: Path, cfg: SweepConfig | None = None) -> None:
        self.clock = FakeClock(NOW)
        self.rows = rows_for(SEN_PA, 100) + rows_for(SEN_GA, 200)
        self.mapping = StaticMapping(self.rows)
        self.bridge = ElectionFvBridge(self.mapping, None, self.clock.now)
        self.books = DictBooks()
        self.cfg = cfg or SweepConfig(bankroll=100_000)
        self.stack = build_paper_stack(self.mapping, self.bridge, self.clock, self.cfg, tmp)
        self.stack.book.set_cash_balance(1_000_000, NOW)  # cash floor needs a known balance
        self.bot = ElectionSweepBot(
            gateway=self.stack.gateway, details=self.bridge.details, books=self.books,
            market_of=lambda ex: self.mapping.get(ex).sig_market_id,  # type: ignore[union-attr]
            now=self.clock.now, cutoff=CUTOFF, cfg=self.cfg,
        )

    def set_race(self, race: RaceKey, p_d: float, mid_d: float, *, n_sources: int = 2,
                 suspect: bool = False, depth: float = 1_000, age_s: float = 1.0) -> None:
        self.bridge.update(proj(race, p_d, suspect=suspect),
                           ResultsQuality(self.clock.now() - timedelta(seconds=age_s),
                                          n_sources, suspect))
        base = 100 if race == SEN_PA else 200
        bc = PRC(depth=depth, levels=3, half_spread=0.01)
        self.books.books[str(base)] = make_book(str(base), f"m{base}", mid_d, bc, NOW)
        self.books.books[str(base + 1)] = make_book(str(base + 1), f"m{base}", 1 - mid_d, bc,
                                                    NOW)


def test_kelly_cost() -> None:
    assert kelly_cost(0.8, 0.6, 100_000, 0.25) == pytest.approx(0.25 * 100_000 * 0.5)
    assert kelly_cost(0.5, 0.6, 100_000, 0.25) == 0.0
    assert kelly_cost(0.9, 1.0, 100_000, 0.25) == 0.0


async def test_edge_produces_paper_orders_through_risk(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.set_race(SEN_PA, 0.80, 0.60)
    res = await env.bot.tick()
    ok = res.approved()
    assert ok, res.decisions
    exs = {i.exchange_id for i, _, _ in ok}
    assert exs <= {"100", "101"}
    for intent, dec, rec in ok:
        assert dec.mode is ExecMode.PAPER
        assert rec is not None and rec.status is OrderStatus.PAPER
        assert intent.strategy == STRATEGY and intent.bot is KeyName.PROBES
        assert intent.expiration is not None
        if intent.exchange_id == "100":
            assert intent.side is Side.YES and intent.price <= 0.80 - 0.05
        else:
            assert intent.side is Side.NO
    # the paper executor released the reservation: nothing rests anywhere
    assert env.stack.book.open_entries() == []


async def test_no_edge_no_order(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.set_race(SEN_PA, 0.62, 0.60)
    res = await env.bot.tick()
    assert res.intents == [] and res.skipped.get("no edge") == 2


async def test_suspect_low_conf_stale_and_cutoff_skip(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.set_race(SEN_PA, 0.80, 0.60, suspect=True)
    env.set_race(SEN_GA, 0.99, 0.60, n_sources=1)  # single-source 99%: conf 0.49
    res = await env.bot.tick()
    assert res.intents == []
    assert res.skipped.get("suspect") == 2 and res.skipped.get("low confidence") == 2
    env2 = Env(tmp_path / "b")
    env2.set_race(SEN_PA, 0.80, 0.60, age_s=61)
    # the bridge's results component is still fresh enough (<120 s) but the bot's 60 s
    # fast-class check is not
    res2 = await env2.bot.tick()
    assert res2.intents == [] and res2.skipped.get("stale fv") == 2
    env2.clock.set(CUTOFF)
    res3 = await env2.bot.tick()
    assert res3.skipped == {"after cutoff": 1}


async def test_race_cap_shared_by_both_legs(tmp_path: Path) -> None:
    cfg = SweepConfig(bankroll=1_000_000, max_race_cost=3_000, max_order_cost=5_000)
    env = Env(tmp_path, cfg)
    env.set_race(SEN_PA, 0.95, 0.50, depth=100_000)
    res = await env.bot.tick()
    total = sum(i.max_cost for i, _, _ in res.approved())
    assert 0 < total <= 3_000 + 1e-6
    assert env.bot.cost_race[SEN_PA.label] <= 3_000 + 1e-6


async def test_early_budget_schedule(tmp_path: Path) -> None:
    cfg = SweepConfig(bankroll=1_000_000, max_total_cost=4_000, early_budget_frac=0.5,
                      max_race_cost=100_000, max_exchange_cost=100_000)
    env = Env(tmp_path, cfg)
    assert env.bot.total_budget(NOW) == 2_000  # 3 h after poll close: before midnight
    assert env.bot.total_budget(CUTOFF - timedelta(hours=1)) == 4_000
    env.set_race(SEN_PA, 0.95, 0.50, depth=100_000)
    res = await env.bot.tick()
    assert sum(i.max_cost for i, _, _ in res.approved()) <= 2_000 + 1e-6


async def test_cooldown_after_hit(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.set_race(SEN_PA, 0.80, 0.60)
    first = await env.bot.tick()
    assert first.approved()
    env.clock.advance(60)
    env.set_race(SEN_PA, 0.80, 0.60)
    second = await env.bot.tick()
    assert second.intents == [] and second.skipped.get("cooldown") == 2


async def test_kill_switch_rejects_and_reject_cooldown(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.stack.state.set_killed("test", "manual:test")
    env.set_race(SEN_PA, 0.80, 0.60)
    res = await env.bot.tick()
    assert res.intents and not res.approved()
    assert all(RejectReason.KILL_SWITCH in d.reasons for d in res.decisions)
    env.clock.advance(60)
    env.set_race(SEN_PA, 0.80, 0.60)
    again = await env.bot.tick()
    assert again.intents == [] and again.skipped.get("cooldown") == 2


class LiveGateway:
    """A misconfigured gateway that approves LIVE: the bot must refuse."""

    async def submit_batch(self, intents: Sequence[OrderIntent]
                           ) -> list[tuple[RiskDecision, OrderRecord | None]]:
        return [(RiskDecision(intent_id=i.intent_id, approved=True, mode=ExecMode.LIVE,
                              idempotency_key=uuid.uuid4()), None) for i in intents]


async def test_live_decision_halts_bot(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.bot.gw = LiveGateway()  # type: ignore[assignment]
    env.set_race(SEN_PA, 0.80, 0.60)
    with pytest.raises(PaperOnlyViolation):
        await env.bot.tick()
    assert env.bot.halted
    res = await env.bot.tick()
    assert res.skipped == {"halted": 1}


def test_paper_stack_has_no_write_clients(tmp_path: Path) -> None:
    env = Env(tmp_path)
    assert env.stack.executor._clients == {}
    assert env.stack.manager.config.global_mode is ExecMode.PAPER
    assert not env.stack.manager.config.live_strategies


def test_module_does_not_import_write_clients() -> None:
    import sigcup.election.paper_bot as pb

    src = Path(pb.__file__).read_text()
    assert "_sig_write" not in src and "sig_client" not in src


def test_fv_contract_is_plain_fair_value(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.set_race(SEN_PA, 0.80, 0.60)
    fv = env.bridge.get("100")
    assert isinstance(fv, FairValue) and fv.p == pytest.approx(0.8)
