"""High-confidence forecast exemption (Nate 10-02 ~03:45 ET: "remove any cap when we
have high-confidence").

An opening BUY of the bucket family on an (exchange, side) with an ACTIVE sweep forecast
of confidence >= ``high_conf_forecast_min_confidence`` skips the per-order cost cap and
the per-race cap, and nothing else. The risk manager verifies the forecast against the
forecast store itself (here: the bot's real ``ForecastBook``).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from sigcup.app_wiring import WIRED_STRATEGIES
from sigcup.bots.sweep_buckets import ForecastBook, SweepForecast
from sigcup.core.config import RiskLimits
from sigcup.core.models import Action, KeyName, OrderIntent, Party, RejectReason, Side
from sigcup.risk.limits import DEFAULT_STRATEGIES
from sigcup.risk.manager import HIGH_CONF_EXEMPT
from tests.risk.fakes import BASELINE_LIMITS, Env, intent, make_env, position

R = RejectReason
ORDER_CAP = 15_000.0
RACE_CAP = 25_000.0
START = timedelta(minutes=5)  # window opens 5 min after the test clock
END = timedelta(minutes=20)

# The caps in question bind (15k per order, 25k per race); capital at risk is far away
# unless a test pins it.
LIMITS = BASELINE_LIMITS.model_copy(update={
    "max_order_cost": ORDER_CAP, "max_exchange_position_cost": 1e7,
    "max_capital_at_risk": 1e7, "max_abs_d_delta": 1e7, "max_race_cost": RACE_CAP,
    "bankroll_race_frac": 0.20,
})
STRATS = {**DEFAULT_STRATEGIES, "bucket": WIRED_STRATEGIES["bucket"],
          "catcher": DEFAULT_STRATEGIES["catcher"].model_copy(update={"budget": None})}


def _env(tmp_path: Path, limits: RiskLimits = LIMITS, *, confidence: float = 0.8,
         wire: bool = True) -> tuple[Env, ForecastBook]:
    e = make_env(tmp_path, limits=limits, strategies=STRATS,
                 live_strategies=frozenset({"bucket", "catcher", "sniper"}))
    e.mapping.add("1076", Party.DEM, state="RI")  # "D wins RI Senate"
    e.mapping.add("1077", Party.REP, state="RI")  # "R wins RI Senate"
    e.fv.set("1077", 0.01)  # fair NO 0.99
    e.fv.set("1076", 0.99)
    fb = ForecastBook(lead_s=60.0)
    now = e.clock.now()
    # The sweeper buys YES on 1077: we catch it with NO bids.
    fb.add(SweepForecast(exchange_id="1077", side=Side.YES, window_start=now + START,
                         window_end=now + END, expected_size=200_000, max_price=0.60,
                         confidence=confidence, source="test", forecast_id="f1"))

    def lookup(ex: str, side: Side, at: datetime) -> float | None:
        return max((f.confidence for f in fb.active(ex, side, at)), default=None)

    if wire:
        e.manager.set_forecast_confidence(lookup)
    return e, fb


def big(ex: str = "1077", *, side: Side = Side.NO, strategy: str = "bucket",
        qty: int = 100_000, price: float = 0.40, **kw: Any) -> OrderIntent:
    """40,000 worst-case cost: over the 15k order cap AND the 25k race cap."""
    return intent(ex, side=side, qty=qty, price=price, strategy=strategy,
                  bot=KeyName.EXTRA4, min_edge=0.20, **kw)


def _in_window(e: Env) -> None:
    e.clock.advance(START.total_seconds() + 60)
    e.fv.set("1077", 0.01)  # fresh again after the clock moved
    e.fv.set("1076", 0.99)


def test_exempt_inside_window_and_logged(tmp_path: Path) -> None:
    e, _ = _env(tmp_path)
    _in_window(e)
    d = e.manager.decide(big())
    assert d.approved, d.detail
    assert d.detail.startswith(HIGH_CONF_EXEMPT) and "0.80" in d.detail
    assert d.idempotency_key is not None
    # The exposure is still booked in full (capital at risk, race measure).
    assert e.book.view().race_exposure["RI senate"][0] == pytest.approx(40_000)


def test_without_forecast_lookup_caps_bind(tmp_path: Path) -> None:
    e, _ = _env(tmp_path, wire=False)
    _in_window(e)
    d = e.manager.decide(big())
    assert set(d.reasons) == {R.MAX_ORDER_COST, R.MAX_RACE_EXPOSURE}
    assert HIGH_CONF_EXEMPT not in d.detail


def test_lead_window_and_window_edges(tmp_path: Path) -> None:
    e, _ = _env(tmp_path)
    # 5 min before the window: not active.
    assert set(e.manager.decide(big()).reasons) == {R.MAX_ORDER_COST, R.MAX_RACE_EXPOSURE}
    e.clock.advance(START.total_seconds() - 61)  # 61 s before: still outside the lead
    e.fv.set("1077", 0.01)
    assert not e.manager.decide(big(), reserve=False).approved
    e.clock.advance(2)  # 59 s before: inside the 60 s lead
    e.fv.set("1077", 0.01)
    assert e.manager.decide(big(), reserve=False).approved
    e.clock.advance(59 + (END - START).total_seconds() - 1)  # 1 s before window_end
    e.fv.set("1077", 0.01)
    assert e.manager.decide(big(), reserve=False).approved
    e.clock.advance(1)  # window_end: over
    e.fv.set("1077", 0.01)
    d = e.manager.decide(big(), reserve=False)
    assert set(d.reasons) == {R.MAX_ORDER_COST, R.MAX_RACE_EXPOSURE}


@pytest.mark.parametrize(("conf", "ok"), [(0.79, False), (0.8, True), (1.0, True)])
def test_confidence_threshold(tmp_path: Path, conf: float, ok: bool) -> None:
    e, _ = _env(tmp_path, confidence=conf)
    _in_window(e)
    d = e.manager.decide(big())
    assert d.approved is ok
    if not ok:
        assert set(d.reasons) == {R.MAX_ORDER_COST, R.MAX_RACE_EXPOSURE}


def test_threshold_is_configurable(tmp_path: Path) -> None:
    lim = LIMITS.model_copy(update={"high_conf_forecast_min_confidence": 0.9})
    e, _ = _env(tmp_path, lim, confidence=0.85)
    _in_window(e)
    assert not e.manager.decide(big()).approved
    lim = LIMITS.model_copy(update={"high_conf_forecast_min_confidence": 0.6})
    e2, _ = _env(tmp_path / "b", lim, confidence=0.65)
    _in_window(e2)
    assert e2.manager.decide(big()).approved


def test_flag_off_caps_bind(tmp_path: Path) -> None:
    e, _ = _env(tmp_path, LIMITS.model_copy(update={"high_conf_forecast_exempt": False}))
    _in_window(e)
    d = e.manager.decide(big())
    assert set(d.reasons) == {R.MAX_ORDER_COST, R.MAX_RACE_EXPOSURE}


def test_defaults_are_on_at_080_for_bucket_only() -> None:
    lim = RiskLimits()
    assert lim.high_conf_forecast_exempt is True
    assert lim.high_conf_forecast_min_confidence == pytest.approx(0.8)
    assert lim.high_conf_forecast_families == frozenset({"bucket"})


@pytest.mark.parametrize("strategy", ["catcher", "sniper", "catcher:deep"])
def test_other_strategies_not_exempt(tmp_path: Path, strategy: str) -> None:
    e, _ = _env(tmp_path)
    _in_window(e)
    d = e.manager.decide(big(strategy=strategy))
    assert not d.approved
    assert {R.MAX_ORDER_COST, R.MAX_RACE_EXPOSURE} <= set(d.reasons)
    assert HIGH_CONF_EXEMPT not in d.detail


def test_other_side_and_other_exchange_not_exempt(tmp_path: Path) -> None:
    e, _ = _env(tmp_path)
    _in_window(e)
    # Buying YES on 1077 is the SWEEPER's side, not the catch side (fair YES 0.01 also
    # puts it on the wrong side of fair); 1076 NO has no forecast.
    d = e.manager.decide(big(side=Side.YES, price=0.40))
    assert R.MAX_ORDER_COST in d.reasons
    e.fv.set("1076", 0.01)
    d = e.manager.decide(big("1076"))
    assert {R.MAX_ORDER_COST, R.MAX_RACE_EXPOSURE} <= set(d.reasons)
    # A SELL is never exempt (sell YES 0.60 == buy NO 0.40).
    d = e.manager.decide(big(side=Side.YES, action=Action.SELL, price=0.60))
    assert R.MAX_ORDER_COST in d.reasons and HIGH_CONF_EXEMPT not in d.detail


def test_broken_lookup_means_no_exemption(tmp_path: Path) -> None:
    e, _ = _env(tmp_path)
    _in_window(e)

    def boom(ex: str, side: Side, at: datetime) -> float | None:
        raise RuntimeError("store down")

    e.manager.set_forecast_confidence(boom)
    assert set(e.manager.decide(big()).reasons) == {R.MAX_ORDER_COST, R.MAX_RACE_EXPOSURE}
    e.manager.set_forecast_confidence(lambda ex, side, at: float("nan"))
    assert not e.manager.decide(big()).approved


# ---- every other check still rejects an exempt intent ----------------------------------


def test_kill_switch_still_blocks(tmp_path: Path) -> None:
    e, _ = _env(tmp_path)
    _in_window(e)
    e.state.set_killed("manual", "test")
    assert e.manager.decide(big()).reasons == [R.KILL_SWITCH]


def test_pause_still_blocks(tmp_path: Path) -> None:
    e, _ = _env(tmp_path)
    _in_window(e)
    e.state.set_paused("hourly", "test")
    assert e.manager.decide(big()).reasons == [R.LOSS_STOP_PAUSED]


def test_stale_fair_value_still_blocks(tmp_path: Path) -> None:
    e, _ = _env(tmp_path)
    _in_window(e)
    e.fv.set("1077", 0.01, age_s=61)
    assert e.manager.decide(big()).reasons == [R.FV_STALE]


def test_low_fv_confidence_still_blocks(tmp_path: Path) -> None:
    e, _ = _env(tmp_path)
    _in_window(e)
    e.fv.set("1077", 0.01, confidence=0.4)
    assert e.manager.decide(big()).reasons == [R.FV_LOW_CONFIDENCE]


def test_unverified_mapping_still_blocks(tmp_path: Path) -> None:
    e, _ = _env(tmp_path)
    _in_window(e)
    e.mapping.add("1077", Party.REP, state="RI", verified=False)
    assert e.manager.decide(big()).reasons == [R.MAPPING_NOT_VERIFIED]


def test_min_edge_through_fair_still_blocks(tmp_path: Path) -> None:
    e, _ = _env(tmp_path)
    _in_window(e)
    # Fair NO 0.99: NO 0.80 is only 19 pts through fair (the bucket family needs 20).
    d = e.manager.decide(big(price=0.80, qty=50_000))
    assert d.reasons == [R.EDGE_BELOW_MIN]
    assert HIGH_CONF_EXEMPT in d.detail  # the audit note is on rejections too
    # And above fair: wrong side.
    e.fv.set("1077", 0.70)  # fair NO 0.30
    assert e.manager.decide(big(price=0.40)).reasons == [R.WRONG_SIDE_OF_FV]


def test_capital_at_risk_still_blocks(tmp_path: Path) -> None:
    e, _ = _env(tmp_path, LIMITS.model_copy(update={"max_capital_at_risk": 30_000.0}))
    _in_window(e)
    assert e.manager.decide(big()).reasons == [R.MAX_CAPITAL_AT_RISK]  # 40k > 30k
    assert e.manager.decide(big(qty=70_000)).approved  # 28k: over both exempt caps


def test_rate_limit_still_blocks(tmp_path: Path) -> None:
    e, _ = _env(tmp_path)
    _in_window(e)
    del e.manager._limiters[KeyName.EXTRA4.value]
    assert e.manager.decide(big()).reasons == [R.RATE_LIMIT]


def test_race_already_over_cap_exempt_order_still_passes(tmp_path: Path) -> None:
    """The exemption removes the per-race cap entirely for the exempt order; a normal
    order in the same race is then blocked by what the exempt one added."""
    e, _ = _env(tmp_path)
    _in_window(e)
    e.book.load_positions([position("1077", -60_000, 24_000)], e.clock.now())
    assert e.manager.decide(big()).approved  # race 24k -> 64k
    d = e.manager.decide(intent("1076", qty=100, price=0.40, strategy="catcher",
                                min_edge=0.06))
    assert d.reasons == [R.MAX_RACE_EXPOSURE]
