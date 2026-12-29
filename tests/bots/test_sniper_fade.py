"""Fade the pump (Nate ~15:35 ET): the sniper takes absurd quotes on DECIDED markets
(>= 0.20 through fair) with the larger per-exchange cap from the risk config, tagged
"sniper:fade"; every other candidate keeps the normal per-exchange cap
(SniperConfig.normal_exchange_cap: 5,000 at 13:00, None = the risk limits since the
AGGRESSIVE profile, Nate ~17:45 ET 10-01). Mechanism tests pin NORMAL_CAP explicitly."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.bots.sniper import (
    FADE_STRATEGY,
    CandidateEngine,
    ExposureView,
)
from sigcup.core.config import RiskLimits
from sigcup.core.models import Side
from tests.bots.test_sniper import (  # noqa: F401
    SniperConfig,  # legacy 4 / 7 pt tiers
    World,
    ev_calls,
    ev_cfg,
    push,
    world,
)

# Stage-1 limits: the sniper bucket may go to 15,000 per exchange (risk config).
LIM = RiskLimits(sniper_budget=70_000, sniper_exchange_cap=15_000, max_order_cost=2_000,
                 max_abs_d_delta=50_000, max_capital_at_risk=120_000)


# The pre-AGGRESSIVE normal (non-fade) per-exchange cap, pinned by mechanism tests.
NORMAL_CAP = 5_000.0


def eng(w: World, fade_cap: Any = None, **cfg: Any) -> CandidateEngine:
    return CandidateEngine(fair_values=w.fv, mappings=w.maps, books=w.books, limits=LIM,
                           config=SniperConfig(**cfg), fade_cap=fade_cap)


def one(w: World, ex: str, **kw: Any) -> Any:
    out = eng(w, **kw).candidates(now=w.clock.now(), quotes={}, exposure=ExposureView())
    return next(c for c in out if c.exchange_id == ex)


def test_fade_on_decided_low_fv_bid(world: World) -> None:  # noqa: F811
    # RI-Sen R style: FV 0.02, someone bids 0.40 for 19,500 YES -> we buy NO at 0.60.
    world.add("1", 0.02, 0.40, 0.45, qty=19_500)
    c = one(world, "1")
    assert c.selected and c.strategy == FADE_STRATEGY and c.fade
    assert c.side is Side.NO and c.price == pytest.approx(0.60)
    assert c.min_edge == pytest.approx(0.20)
    assert c.qty == 19_500  # visible size; cap 15,000 / 0.60 = 25,000 shares
    world.add("2", 0.02, 0.40, 0.45, qty=40_000)
    assert one(world, "2").qty == 25_000  # per-exchange cap 15,000


def test_fade_mirror_ask_far_below_fair_on_decided_high(world: World) -> None:  # noqa: F811
    world.add("1", 0.98, 0.60, 0.70, qty=30_000)
    c = one(world, "1")
    assert c.fade and c.side is Side.YES and c.price == pytest.approx(0.70)
    assert c.qty == 21_428  # 15,000 / 0.70


def test_normal_sniper_keeps_5000_cap(world: World) -> None:  # noqa: F811
    # Not decided (FV 0.30): a 0.30-through bid is a normal sniper trade at 5,000 cap,
    # even though the risk limits allow 15,000 now.
    world.add("1", 0.30, 0.60, 0.65, qty=19_500)
    c = one(world, "1", normal_exchange_cap=NORMAL_CAP)
    assert c.selected and c.strategy == "sniper" and not c.fade
    assert c.qty == 12_500  # 5,000 / 0.40
    # Decided, but only 0.15 through fair -> normal path too.
    world.add("2", 0.02, 0.17, 0.20, qty=50_000)
    c = one(world, "2", normal_exchange_cap=NORMAL_CAP)
    assert c.strategy == "sniper" and c.qty == 6_024  # 5,000 / 0.83


def test_normal_sniper_default_cap_follows_risk_limits(world: World) -> None:  # noqa: F811
    # AGGRESSIVE default: no separate normal cap; the risk limits' 15,000 binds.
    assert SniperConfig().normal_exchange_cap is None
    world.add("1", 0.30, 0.60, 0.65, qty=50_000)
    c = one(world, "1")
    assert c.strategy == "sniper" and not c.fade
    assert c.qty == 37_500  # 15,000 / 0.40


def test_fade_needs_confidence_and_can_be_disabled(world: World) -> None:  # noqa: F811
    world.add("1", 0.02, 0.40, 0.45, qty=19_500, conf=0.75)
    assert one(world, "1", fade_min_confidence=0.8).strategy == "sniper"
    assert one(world, "1").strategy == FADE_STRATEGY  # default 0.7
    assert one(world, "1", fade_enabled=False).strategy == "sniper"


def test_fade_cap_from_risk_config_callable(world: World) -> None:  # noqa: F811
    world.add("1", 0.02, 0.40, 0.45, qty=40_000)
    pin = {"normal_exchange_cap": NORMAL_CAP}  # else the fade cap can't go below normal
    assert one(world, "1", fade_cap=lambda: 9_000.0, **pin).qty == 15_000  # 9,000 / 0.60
    assert one(world, "1", fade_cap=lambda: None, **pin).qty == 25_000  # unknown -> limits
    assert one(world, "1", fade_cap=lambda: 1 / 0,
               normal_exchange_cap=NORMAL_CAP).qty == 8_333  # failing -> normal 5,000
    assert one(world, "1", fade_cap=lambda: 1 / 0).qty == 25_000  # normal None -> limits
    assert one(world, "1", fade_cap=lambda: 30_000.0, fade_exchange_cap=12_000.0,
               **pin).qty == 20_000  # config lowers it
    # Exposure already on the exchange counts against the fade cap.
    c = eng(world, **pin).evaluate("1", now=world.clock.now(), quote=None,
                            exposure=ExposureView(per_exchange={"1": 12_000.0}))
    assert c.qty == 5_000  # (15,000 - 12,000) / 0.60


async def test_fade_event_path_tags_ttl_and_splits(world: World) -> None:  # noqa: F811
    world.add("1", 0.02, 0.01, 0.03, qty=1_000)  # decided, nothing absurd at the open
    s = world.sniper(cfg=ev_cfg(), limits=LIM, fade_cap=lambda: 15_000.0)
    t = s.cfg.open_at + timedelta(seconds=5)
    world.clock.at(t, lambda: push(world, "1", 0.40, 0.45, qty=19_500))
    await s.run()
    calls = ev_calls(world)
    assert calls, "fade fired on the pushed book"
    intents = [i for c in calls for i in c.intents]
    assert all(i.strategy == FADE_STRATEGY for i in intents)
    assert all(i.side is Side.NO and i.price == pytest.approx(0.60) for i in intents)
    assert all(i.max_cost <= 2_000 + 1e-9 for i in intents)  # split by max order cost
    assert sum(i.quantity for i in intents) == 19_500
    assert sum(i.max_cost for i in intents) <= 15_000 + 1e-6
    for i in intents:
        assert i.min_edge == pytest.approx(0.20)
        assert i.expiration is not None
        assert (i.expiration - calls[0].at).total_seconds() == pytest.approx(15.0)


async def test_non_decided_event_stays_normal(world: World,  # noqa: F811
                                              tmp_path: Path) -> None:
    world.add("1", 0.40, 0.35, 0.45)
    s = world.sniper(cfg=ev_cfg(normal_exchange_cap=NORMAL_CAP), limits=LIM,
                     fade_cap=lambda: 15_000.0)
    t = s.cfg.open_at + timedelta(seconds=5)
    world.clock.at(t, lambda: push(world, "1", 0.70, 0.75, qty=50_000))
    await s.run()
    intents = [i for c in ev_calls(world) for i in c.intents]
    assert intents and all(i.strategy == "sniper" for i in intents)
    assert sum(i.max_cost for i in intents) <= 5_000 + 1e-6
    assert all((i.expiration - i.created_at).total_seconds() == 180 for i in intents
               if i.expiration is not None and i.created_at is not None)
