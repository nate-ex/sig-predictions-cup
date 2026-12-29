"""Per-strategy risk configuration layered on top of the binding ``RiskLimits``.

``RiskLimits`` (core/config.py) holds the account-level numbers from policy section 2.
This module adds what the policy leaves per strategy: which strategies exist, their
minimum edge floor, staleness class, budgets, market classes, and which strategies may
trade LIVE. Only Nate may change any number here (decisions log).
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

from sigcup.core.config import RiskLimits, Settings
from sigcup.core.models import ExecMode, KeyName, Office, Speed

P1_TAG = "P1_RESERVATION_TEST"
"""Exception tag for the D2-approved P1 reservation probe (decisions log D2)."""

P1_PRICE = 0.005
P1_BUCKET = "probe:P1_RESERVATION_TEST"
"""Spend bucket for D2 intents: separate from the 300 probe budget."""


def strategy_family(strategy: str) -> str:
    """``"probe:P1"`` -> ``"probe"``; ``"sniper"`` -> ``"sniper"``."""
    return strategy.split(":", 1)[0].strip().lower()


class StrategyConfig(BaseModel):
    """Risk settings for one strategy family (``OrderIntent.strategy`` prefix)."""

    model_config = ConfigDict(frozen=True)

    name: str
    # Floor on the minimum edge. The effective minimum is max(floor, intent.min_edge):
    # a bot may demand more edge than this, never less.
    min_edge: float = 0.0
    # Staleness class. None = use the intent's speed. If set, the STRICTER of the two
    # applies (a bot cannot relax FAST to SLOW by labelling its intents).
    speed: Speed | None = None
    budget: float | None = None  # total spend (fills + open notional), None = no cap
    exchange_cap: float | None = None  # per-exchange spend, None = no cap
    # Market classes this strategy may trade. None = every class.
    market_classes: frozenset[Office] | None = None
    # Take-profit exception to "never sell below fair" (Nate ~evening 2026-10-01): a
    # VERIFIED risk-reducing SELL of the held side may go below fair only if price >=
    # cost + max(take_frac x (fair - cost), min_profit), fair >= cost. None = never.
    close_below_fair_take_frac: float | None = None
    close_below_fair_min_profit: float = 0.02


SNIPER_MIN_EDGE = 0.15  # Nate ~19:30 ET (was 0.04); keep == SniperConfig.edge_tight
SNIPER_SWEEP_STRATEGY = "sniper:sweep"
SNIPER_SWEEP_MIN_EDGE = 0.04  # == SniperConfig.sweep_edge_tight

DEFAULT_STRATEGIES: dict[str, StrategyConfig] = {
    "sniper": StrategyConfig(
        name="sniper",
        min_edge=SNIPER_MIN_EDGE,  # was 0.04 (spec G tiers 0.04 / 0.07)
        speed=Speed.FAST,
        budget=70_000,  # Nate 13:00 (was 35,000)
        exchange_cap=None,  # AGGRESSIVE (Nate ~17:45 ET): unlimited; was 15,000
    ),
    # Live-sweep exception (Nate ~19:30 ET): the book just moved >= 10 pts through fair
    # in the last few seconds -> the old 4 / 7 pt tiers. Exact-name config (risk family
    # and spend bucket stay "sniper"), so budget / cap mirror "sniper".
    SNIPER_SWEEP_STRATEGY: StrategyConfig(
        name=SNIPER_SWEEP_STRATEGY,
        min_edge=SNIPER_SWEEP_MIN_EDGE,
        speed=Speed.FAST,
        budget=70_000,
        exchange_cap=None,
    ),
    "probe": StrategyConfig(name="probe", min_edge=0.0, budget=300),
    # Catcher quotes (Nate, 2026-10-01 12:20 ET): deep resting bids behind SIG's market
    # maker, >= 0.10 through fair. Budget = fills + open notional (like the sniper's);
    # per-exchange cap limits how much one informed counterparty can sell us.
    "catcher": StrategyConfig(
        name="catcher",
        min_edge=0.06,  # Nate ~14:10: ladder L1 at 6 pts (was 0.10)
        speed=Speed.FAST,
        budget=150_000,  # Nate 16:40: deep 75k + shallow (was 90,000)
        # AGGRESSIVE (Nate ~17:45 ET): no per-exchange cap; was 15,000.
        exchange_cap=None,
    ),
    # Recycler (Nate, 2026-10-01 ~14:00 ET): closing sells at/above fair. Every order is
    # risk_reducing (skips budgets); budget 0 makes any order NOT verified as closing fail.
    # Take-profit: closing sells may go below fair down to cost + 1 pt, never below cost
    # (Nate ~21:15 ET 10-01 "sell at cost +1c" to free bucket cash; was 75% / 2 pts).
    "recycler": StrategyConfig(name="recycler", min_edge=0.0, speed=Speed.FAST,
                               budget=0.0, exchange_cap=0.0,
                               close_below_fair_take_frac=0.0,
                               close_below_fair_min_profit=0.0),  # Nate 10-02: >= cost
    # New-market sniper (Nate 16:00 approved; bots/new_markets.py): deep ladder (>= 40
    # pts through fair, <= 1,500 per level) + a snipe of the fresh book (>= 7 pts) on
    # newly listed, verified markets. Own family so it is LIVE only when "newmkt" is in
    # --live-strategies. Budget only binds while the bankroll is unknown (80% package).
    "newmkt": StrategyConfig(name="newmkt", min_edge=0.07, speed=Speed.FAST,
                             budget=30_000, exchange_cap=15_000),
    # Market maker (bots/market_maker.py), Nate ~17:20 ET: SMALL start. Two-sided quotes
    # >= 1 pt inside fair on verified, undecided markets; own key EXTRA8.
    "mm": StrategyConfig(name="mm", min_edge=0.01, speed=Speed.FAST,
                         budget=20_000, exchange_cap=5_000),
}


class RiskConfig(BaseModel):
    """Everything the risk manager needs besides live state."""

    model_config = ConfigDict(frozen=True)

    limits: RiskLimits = Field(default_factory=RiskLimits)
    strategies: Mapping[str, StrategyConfig] = Field(
        default_factory=lambda: dict(DEFAULT_STRATEGIES)
    )
    enabled_bots: frozenset[KeyName] = frozenset(KeyName)
    # Master switch: if PAPER, nothing is ever sent regardless of live_strategies.
    global_mode: ExecMode = ExecMode.PAPER
    # Strategy families allowed to trade LIVE when global_mode is LIVE.
    # Day 1 go-live: sniper + probes live, everything else paper (spec section 5).
    live_strategies: frozenset[str] = frozenset({"sniper", "probe"})

    def strategy(self, strategy: str) -> StrategyConfig | None:
        """Config for ``strategy``: an EXACT name match first (e.g. ``"sniper:fade"``),
        else its family (``"sniper"``). The spend bucket stays the family's."""
        exact = self.strategies.get(strategy.strip().lower())
        if exact is not None:
            return exact
        return self.strategies.get(strategy_family(strategy))

    def mode_for(self, strategy: str) -> ExecMode:
        if self.global_mode is not ExecMode.LIVE:
            return ExecMode.PAPER
        return ExecMode.LIVE if strategy_family(strategy) in self.live_strategies else (
            ExecMode.PAPER
        )


def risk_config_from_settings(settings: Settings, **overrides: object) -> RiskConfig:
    data: dict[str, object] = {"limits": settings.limits, "global_mode": settings.exec_mode}
    data.update(overrides)
    return RiskConfig.model_validate(data)
