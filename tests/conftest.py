"""Suite-wide fixtures.

FV v1 (calibration stretch + forecast-model files) changes fair values. Tests written
against v0 numbers (bots, app e2e) pin v0 behavior here: ``stretch_k = 1`` and no
forecast directory. FV v1 tests pass explicit ``BlendParams`` / ``ModelStore`` objects.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _pin_fair_value_v0(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIGCUP_FV_STRETCH_K", "1.0")
    monkeypatch.setenv("SIGCUP_FORECAST_DIR", "")


@pytest.fixture(autouse=True)
def _pin_sniper_edges_legacy(request: pytest.FixtureRequest,
                             monkeypatch: pytest.MonkeyPatch) -> None:
    """The sniper's normal minimum edge went 4 -> 15 pts (Nate ~19:30 ET 2026-10-01),
    in the bot (SniperConfig) and the risk floor (DEFAULT_STRATEGIES["sniper"]). Most of
    the suite uses "sniper" intents with ~10 pt edges as its generic opening order; those
    tests pin the legacy 4 / 7 pt tiers here. Tests marked ``live_edges`` (e.g.
    tests/bots/test_sniper_sweep.py) see the live defaults."""
    if request.node.get_closest_marker("live_edges") is not None:
        return
    import sigcup.app as app_mod
    import sigcup.bots.sniper as sniper_mod
    from sigcup.risk import limits

    monkeypatch.setitem(limits.DEFAULT_STRATEGIES, "sniper",
                        limits.DEFAULT_STRATEGIES["sniper"].model_copy(
                            update={"min_edge": 0.04}))
    live = sniper_mod.SniperConfig

    class LegacySniperConfig(live):  # type: ignore[valid-type,misc]
        edge_tight: float = 0.04
        edge_loose: float = 0.07
        sweep_enabled: bool = False

    monkeypatch.setattr(sniper_mod, "SniperConfig", LegacySniperConfig)
    monkeypatch.setattr(app_mod, "SniperConfig", LegacySniperConfig)
    import sigcup.mock.scenario as scenario_mod

    monkeypatch.setattr(scenario_mod, "SniperConfig", LegacySniperConfig)
