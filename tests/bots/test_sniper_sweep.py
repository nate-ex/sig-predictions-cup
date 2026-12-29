"""Sniper minimum edge 15 pts (Nate ~19:30 ET 2026-10-01) + the live-sweep exception.

Normal candidates need >= 15 pts through fair (bot tier AND the risk floor). If the book
just moved >= 10 pts in our favour within the last few seconds and now sits through fair
(a live sweep), the old 4 pt (two sources) / 7 pt (one source) tiers apply, as strategy
"sniper:sweep" (risk family and spend bucket "sniper", exact-name 4 pt risk floor).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from sigcup.bots.sniper import (
    SWEEP_STRATEGY,
    Candidate,
    CandidateEngine,
    ExposureView,
    OpeningSniper,
)
from sigcup.core.models import RejectReason, Side
from sigcup.risk.limits import (
    DEFAULT_STRATEGIES,
    SNIPER_MIN_EDGE,
    SNIPER_SWEEP_MIN_EDGE,
    SNIPER_SWEEP_STRATEGY,
)
from tests.bots.test_sniper import (
    LIMITS,
    OPEN_AT,
    T_EV,
    LiveSniperConfig,
    World,
    ev_calls,
    ev_cfg,
    push,
)
from tests.bots.test_sniper import world as world  # pytest fixture
from tests.risk.fakes import intent, make_env

pytestmark = pytest.mark.live_edges


def eng(w: World, **cfg: object) -> CandidateEngine:
    return CandidateEngine(fair_values=w.fv, mappings=w.maps, books=w.books, limits=LIMITS,
                           config=LiveSniperConfig(**cfg))  # type: ignore[arg-type]


def ev(e: CandidateEngine, w: World, ex: str, at: datetime) -> Candidate:
    return e.evaluate(ex, now=at, quote=None, exposure=ExposureView())


def test_defaults_consistent_with_risk_floor() -> None:
    cfg = LiveSniperConfig()
    assert cfg.edge_tight == SNIPER_MIN_EDGE == DEFAULT_STRATEGIES["sniper"].min_edge == 0.15
    assert cfg.edge_loose >= cfg.edge_tight
    assert cfg.sweep_edge_tight == SNIPER_SWEEP_MIN_EDGE == 0.04
    assert DEFAULT_STRATEGIES[SNIPER_SWEEP_STRATEGY].min_edge == 0.04
    assert SWEEP_STRATEGY == SNIPER_SWEEP_STRATEGY


def test_normal_edge_is_15_pts(world: World) -> None:
    world.add("1", 0.60, 0.40, 0.50)  # ask 10 pts through fair: not enough any more
    world.add("2", 0.60, 0.40, 0.45)  # 15 pts: taken
    e = eng(world)
    now = world.clock.now()
    assert ev(e, world, "1", now).decision == "skip:no_edge"
    c = ev(e, world, "2", now)
    assert c.decision == "eligible" and c.strategy == "sniper" and c.min_edge == 0.15


def test_sweep_allows_old_tier(world: World) -> None:
    world.add("1", 0.60, 0.55, 0.62)
    e = eng(world)
    t0 = world.clock.now()
    assert ev(e, world, "1", t0).decision == "skip:no_edge"
    world.books.set("1", 0.50, 0.52, 1000)  # ask fell 10 pts in 2 s, 8 pts through fair
    c = ev(e, world, "1", t0 + timedelta(seconds=2))
    assert c.decision == "eligible", c.decision
    assert c.strategy == SWEEP_STRATEGY and c.min_edge == 0.04 and c.side is Side.YES
    assert c.price == 0.52


def test_sweep_no_side_bid_spike(world: World) -> None:
    world.add("1", 0.40, 0.36, 0.45)
    e = eng(world)
    t0 = world.clock.now()
    ev(e, world, "1", t0)
    world.books.set("1", 0.46, 0.50, 1000)  # bid jumped 10 pts, 6 pts above fair
    c = ev(e, world, "1", t0 + timedelta(seconds=1))
    assert c.decision == "eligible" and c.strategy == SWEEP_STRATEGY and c.side is Side.NO


def test_small_move_or_old_move_is_not_a_sweep(world: World) -> None:
    world.add("1", 0.60, 0.55, 0.62)
    world.add("2", 0.60, 0.55, 0.62)
    e = eng(world)
    t0 = world.clock.now()
    ev(e, world, "1", t0)
    ev(e, world, "2", t0)
    world.books.set("1", 0.50, 0.53, 1000)  # 9 pts move only
    assert ev(e, world, "1", t0 + timedelta(seconds=2)).decision == "skip:no_edge"
    world.books.set("2", 0.50, 0.52, 1000)  # 10 pts but 6 s later (window 5 s)
    assert ev(e, world, "2", t0 + timedelta(seconds=6)).decision == "skip:no_edge"


def test_sweep_needs_edge_tier(world: World) -> None:
    world.add("1", 0.60, 0.50, 0.65, both=False)  # one source: sweep tier 7 pts
    e = eng(world)
    t0 = world.clock.now()
    ev(e, world, "1", t0)
    world.books.set("1", 0.50, 0.55, 1000)  # 10 pt move, only 5 pts through fair
    assert ev(e, world, "1", t0 + timedelta(seconds=1)).decision == "skip:no_edge"
    world.books.set("1", 0.45, 0.525, 1000)
    c = ev(e, world, "1", t0 + timedelta(seconds=2))
    assert c.decision == "eligible" and c.min_edge == 0.07


def test_sweep_disabled(world: World) -> None:
    world.add("1", 0.60, 0.55, 0.62)
    e = eng(world, sweep_enabled=False)
    t0 = world.clock.now()
    ev(e, world, "1", t0)
    world.books.set("1", 0.50, 0.52, 1000)
    assert ev(e, world, "1", t0 + timedelta(seconds=2)).decision == "skip:no_edge"


async def test_event_path_fires_sweep_with_short_ttl(world: World) -> None:
    world.add("1", 0.60, 0.55, 0.62)
    world.clock.at(T_EV, lambda: push(world, "1", 0.55, 0.62))
    world.clock.at(T_EV + timedelta(seconds=1), lambda: push(world, "1", 0.50, 0.52))
    s = OpeningSniper(gateway=world.gw, fair_values=world.fv, mappings=world.maps,
                      books=world.books, clock=world.clock, bus=world.bus,
                      config=LiveSniperConfig(tail_s=0.0, **ev_cfg()),  # type: ignore[arg-type]
                      report_path=None)
    await s.run()
    sent = [i for c in ev_calls(world) for i in c.intents]
    assert sent and all(i.strategy == SWEEP_STRATEGY for i in sent)
    i = sent[0]
    assert i.side is Side.YES and i.price == 0.52 and i.min_edge == 0.04
    assert i.expiration is not None and i.created_at is not None
    assert (i.expiration - i.created_at).total_seconds() == 15.0
    assert OPEN_AT < i.created_at


def test_risk_floor_15_pts_and_sweep_exception(tmp_path: Path) -> None:
    env = make_env(tmp_path, live_strategies=frozenset({"sniper"}))
    env.fv.set("100", 0.50)
    d = env.manager.decide(intent("100", price=0.45, qty=10, min_edge=0.04), reserve=False)
    assert not d.approved and RejectReason.EDGE_BELOW_MIN in d.reasons
    ok = env.manager.decide(intent("100", price=0.35, qty=10, min_edge=0.15), reserve=False)
    assert ok.approved, ok.detail
    sw = intent("100", price=0.45, qty=10, min_edge=0.04, strategy=SNIPER_SWEEP_STRATEGY)
    d = env.manager.decide(sw, reserve=False)
    assert d.approved, d.detail
    assert env.manager.bucket_for(sw) == "sniper"
    d = env.manager.decide(sw.model_copy(update={"price": 0.47}), reserve=False)
    assert not d.approved and RejectReason.EDGE_BELOW_MIN in d.reasons  # 3 pts < 4
