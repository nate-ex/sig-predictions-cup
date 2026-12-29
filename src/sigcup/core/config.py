"""Settings (from .env) and the binding risk limits (policy-risk-and-autonomy-2026-10-01.md).

Only Nate may change a limit. Changes go through decisions logged in
reports/decisions-log-2026-10-01.md and are reflected here in code review.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from sigcup.core.models import ExecMode, KeyName

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class RiskLimits(BaseModel):
    """Day-1 defaults from policy section 2. All amounts in SUSQies."""

    model_config = ConfigDict(frozen=True)

    # Nate 10-02 ~10:45 ET: all caps and risk limits removed. ROLLBACK: 15_000.
    max_order_cost: float = 10_000_000
    max_exchange_position_cost: float = 15_000  # Nate 15:45 (was 5,000)
    max_capital_at_risk: float = 120_000  # Nate 12:55: catcher option C (was 60,000)
    max_abs_d_delta: float = 50_000  # Nate ~14:25: aggressive (was 25,000)
    sniper_budget: float = 10_000_000  # AGGR 10-01: unlimited; was 70,000
    sniper_exchange_cap: float = 10_000_000  # AGGR 10-01: unlimited; was 15,000
    probe_budget: float = 300
    hourly_loss_stop: float = -30_000  # -> pause all bots + alert # AGGR 10-01; was -10,000)
    daily_loss_stop: float = -60_000  # -> kill switch, ET day # AGGR 10-01; was -25,000)
    write_utilization: float = 0.80  # of 30 writes/min/key
    read_utilization: float = 0.80  # of 100 reads/min/key
    fv_stale_fast_s: float = 60
    fv_stale_slow_s: float = 600
    min_confidence: float = 0.5  # size scales linearly 0.5 -> 1.0
    # Kill triggers (policy section 4)
    recon_drift_frac: float = 0.02
    # Position drift confined to <= recon_quarantine_max_exchanges exchanges (positions
    # read OK, confirmed, no unknown open orders): adopt SIG's positions and QUARANTINE
    # those exchanges (no new opening orders there for recon_quarantine_s; closing orders
    # allowed) + CRITICAL alert, instead of the global kill (2026-10-02: ~5 h lost to
    # halts; risk/quarantine.py). Drift on MORE exchanges at once, unknown open orders
    # and loss stops still kill. ROLLBACK: recon_drift_action = "kill".
    recon_drift_action: Literal["quarantine", "kill"] = "quarantine"
    recon_quarantine_s: float = 1_800
    recon_quarantine_max_exchanges: int = 3
    # Own-order drift explanation (SIG's fills list lags): the cost change implied by
    # the gap must match the covering orders' prices (implied average price within
    # [min, max] of their canonical limit prices +/- this tolerance, per share), else
    # the drift is not adopted silently (quarantine + CRITICAL). ROLLBACK: 1.0 (off).
    recon_cost_check_tol: float = 0.02
    # Overall bounds on the quarantine (10-03 review). Each makes the drift engage the
    # GLOBAL kill instead: a new unexplained drift on an exchange that is STILL
    # quarantined (recon_requarantine_kill; ROLLBACK False = extend it, as before);
    # more than recon_quarantine_max_per_hour distinct exchanges quarantined within
    # recon_quarantine_window_s (ROLLBACK: 1_000_000); one run's unexplained drift worth
    # more than recon_quarantine_max_bankroll_frac x bankroll (|gap| x SIG's / our
    # average cost per share, else $1; skipped while the bankroll is unknown; ROLLBACK:
    # 1_000). Drift explained by our own orders (adopted) never counts: the 963 incident
    # (~64k gap, ~162k account) was ours.
    recon_requarantine_kill: bool = True
    recon_quarantine_max_per_hour: int = 5
    recon_quarantine_window_s: float = 3_600
    recon_quarantine_max_bankroll_frac: float = 0.5
    # Reconciliation runs TRIGGERED by the position poll (account_position_change) or a
    # cancel that found our order closed (account_cancel_found_closed) at most this
    # often; they could run every 10 s and starve book reads (10-03 review). Other
    # resync triggers keep the Reconciler's 10 s floor. ROLLBACK: 10.
    recon_triggered_min_interval_s: float = 30
    max_consecutive_unknown: int = 5
    max_clock_drift_s: float = 300.0
    # Nate 10-03 ~13:00 ET ("fix the issues that are causing the kill switch to activate
    # every time there is a time lag ... remove these guardrails"): these two triggers
    # fire on SIG / event-loop lag, not on real faults (10-02 10:59 and 10-03 05:49 ET:
    # app-measured clock drift 2.2-2.5 s while the server's chrony was within
    # microseconds; 7 h halted). False = CRITICAL alert only, no kill. ROLLBACK: True.
    clock_drift_kill: bool = False
    unknown_status_kill: bool = False

    # --- Approved exceptions (Nate, 2026-10-01; see decisions log) ---
    # D2: P1 reservation test may rest up to 600 notional of 0.005 YES bids on
    # near-certain-YES markets, cancelled within 60 s. Only intents tagged with
    # exception_tag == "P1_RESERVATION_TEST" get this allowance.
    p1_exception_notional: float = 600
    p1_exception_max_rest_s: float = 60
    # D3: the HOURLY pause excludes the entry spread on SNIPER fills only, for the
    # first 2 hours after the open. The daily kill switch counts everything.
    hourly_stop_sniper_spread_exclusion: timedelta = Field(default=timedelta(hours=2))

    # --- Risk reform (Nate 15:35 "yes to all"; staged, see decisions log) ---------------
    # 1. D-delta v1: per leg, the fair-value loss under an adverse national swing
    #    (risk/swing.py). "cost" = the v0 rule (sign x cost vs max_abs_d_delta): ROLLBACK.
    d_delta_mode: Literal["swing", "cost"] = "swing"
    d_swing_sigma: float = 3.4  # national swing, margin points (1 sigma)
    d_swing_scale_senate: float = 6.0
    d_swing_scale_governor: float = 6.0
    d_swing_scale_house: float = 7.0
    d_swing_scale_chamber: float = 4.0
    d_swing_scale_unknown: float = 4.0  # office unknown -> most sensitive scale
    d_swing_p_clamp: float = 0.02  # fair value clamped to [0.02, 0.98]
    d_swing_cost_floor: float = 0.05  # each leg charged at least 5% of its cost
    # Each leg charged at most its cost (worst-case loss of a long contract). Not
    # bankroll/autoscaled (not in SCALED_LIMIT_FIELDS). ROLLBACK: False (uncapped).
    d_swing_cap_at_cost: bool = True
    # How a leg that GAINS in the account's adverse swing (a hedge) offsets it:
    # "loss" = its loss in the opposite swing (original rule); "gain" = its actual gain
    # in this swing, never more than "loss" (stricter; risk/swing.py: hedge_credit).
    d_swing_hedge_credit: Literal["loss", "gain"] = "loss"
    max_d_swing_1s: float = 20_000  # |loss in a 1-sigma adverse swing|
    d_swing_tail_sigmas: float = 2.5
    max_d_swing_tail: float = 45_000  # |loss in a 2.5-sigma adverse swing|
    # 2. Loss stops marked at OUR fair value ("fv"); SIG's VWAP P&L is alert-only.
    #    "sig" = the old rule (SIG marks, worse of ours and SIG's total): ROLLBACK.
    loss_mark_basis: Literal["fv", "sig"] = "fv"
    loss_fv_max_age_s: float = 1_800  # older FV -> SIG mark for that position
    sig_pnl_alert_drop: float = 4_000  # WARN if SIG's own P&L falls this much in 60 min
    # 3. Capital at risk counts only the worse side of each exchange's open buys
    #    ("expected"); "full" = both sides (old rule): ROLLBACK. Plus a cash floor:
    #    opening intents are rejected if cash - worst-case cost of open opening orders
    #    would fall below cash_floor (<= 0 disables).
    car_mode: Literal["expected", "full"] = "expected"
    # Weight of RESTING (unfilled) buy orders in expected capital at risk. SIG reserves
    # no cash for resting orders and shrinks them to fit the balance. Nate ~19:20 ET
    # 10-01: 0.25 (was 1.0 = ROLLBACK). A taker intent being checked (sniper,
    # newmkt:snipe, fade, ...) still counts in full; catcher/mm intents rest.
    # Nate 10-02 ~10:45 ET: all caps and risk limits removed (resting buys count 0 in capital
    # at risk; SIG reserves no cash for them). ROLLBACK: 0.25.
    car_resting_weight: float = 0.0
    # "bucket" (sweep buckets, Nate ~19:40 ET 10-01): resting buckets sized from cash.
    car_resting_families: frozenset[str] = frozenset({"catcher", "mm", "bucket"})
    cash_floor: float = 0.0  # AGGR 10-01: off; was 25,000
    cash_floor_both_sides: bool = False  # True = sum both sides (stricter than needed)
    cash_snapshot_max_age_s: float = 1_800  # older balance read -> treated as unknown
    # 4. Per-family overrides of max_exchange_position_cost (stage knob; empty = none).
    exchange_position_cost_by_family: dict[str, float] = Field(default_factory=dict)
    # 5. Deep orders (>= deep_order_min_edge through fair) of these families may cost up
    #    to deep_order_cost_cap; every other opening order keeps max_order_cost.
    #    ROLLBACK: deep_order_cost_cap = 0 (or <= max_order_cost).
    # Nate 10-02 ~10:45 ET: all caps and risk limits removed. ROLLBACK: 15_000.
    deep_order_cost_cap: float = 10_000_000
    deep_order_min_edge: float = 0.40
    deep_order_families: frozenset[str] = frozenset({"catcher"})

    # 6. 80% package (Nate 16:00): limits scale with the bankroll = SIG cash + holdings
    #    at our fair value. Capital at risk <= 80%, 2.5-sigma national-swing loss <= 40%,
    #    any single market's worst case <= 15%. Strategy budgets > 0 are replaced by the
    #    80% cap (budget 0 still blocks). Unknown bankroll -> the static limits above.
    #    ROLLBACK: bankroll_mode = False.
    bankroll_mode: bool = True
    # Nate 10-02 ~10:45 ET: all caps and risk limits removed (capital-at-risk cap effectively
    # off: 1000 x account value). ROLLBACK: 1.00.
    bankroll_car_frac: float = 1_000.0
    bankroll_d_tail_frac: float = 1_000.0  # AGGR 10-01: swing cap off; was 0.40
    bankroll_exchange_frac: float = 1_000.0  # AGGR 10-01: per-market cap off; was 0.15
    # 7. Per-race cap (Nate ~21:00 ET 10-01, risk-REDUCING): the worst-case cost of all
    #    legs betting the SAME way in one race (YES on D + NO on R, etc.; risk/exposure.py
    #    "race exposure") <= bankroll_race_frac x bankroll; max_race_cost while the
    #    bankroll is unknown (or bankroll_mode off). ROLLBACK: bankroll_race_frac = 1000
    #    (and max_race_cost = 10,000,000 for the unknown-bankroll fallback).
    # Nate 10-02 ~10:45 ET: all caps and risk limits removed (per-race cap off).
    # ROLLBACK: bankroll_race_frac = 0.20, max_race_cost = 25_000.
    bankroll_race_frac: float = 1_000.0
    max_race_cost: float = 10_000_000
    # 8. High-confidence forecast exemption (Nate 10-02 ~03:45 ET: "remove any cap when
    #    we have high-confidence"; risk-INCREASING, owner-approved). An opening BUY of a
    #    family below, on an (exchange, side) that the bot's forecast store says has an
    #    ACTIVE sweep forecast (window_start - lead .. window_end) with confidence >=
    #    the threshold, skips ONLY the per-order cost cap (max_order_cost) and the
    #    per-race cap (7.). The risk manager asks the forecast store itself (it does not
    #    trust a flag on the intent) and logs "high_conf_forecast_exempt" in the decision
    #    detail. Everything else still binds: kill/pause, verified mapping, FV freshness
    #    and confidence, the family's minimum edge through fair, capital at risk,
    #    rate limits, loss stops. ROLLBACK: high_conf_forecast_exempt = False.
    high_conf_forecast_exempt: bool = True  # Nate 10-02: ON
    high_conf_forecast_min_confidence: float = 0.80  # forecast confidence, not FV's
    high_conf_forecast_families: frozenset[str] = frozenset({"bucket"})

    def scaled(self, bankroll: float | None) -> RiskLimits:
        """Limits in force at ``bankroll`` (80% package). Unknown/non-positive bankroll
        or ``bankroll_mode`` off -> these static limits unchanged."""
        if not self.bankroll_mode or bankroll is None or bankroll <= 0:
            return self
        tail = self.bankroll_d_tail_frac * bankroll
        return self.model_copy(update={
            "max_capital_at_risk": self.bankroll_car_frac * bankroll,
            "max_d_swing_tail": tail,
            "max_d_swing_1s": tail,  # the package caps the 2.5-sigma loss only
            "max_exchange_position_cost": self.bankroll_exchange_frac * bankroll,
            "exchange_position_cost_by_family": {},
            "max_race_cost": self.bankroll_race_frac * bankroll,
        })

    def exchange_cap_for(self, family: str) -> float:
        """Per-exchange worst-case position cost limit for intents of ``family``."""
        return self.exchange_position_cost_by_family.get(family,
                                                         self.max_exchange_position_cost)


# RiskLimits fields POST /tune cannot change on the running app (ops/runtime_tuning.py):
# each is copied into another component when the app starts (reconciler, kill triggers,
# clock monitor, rate limiters, fair-value freshness of the wired modules, the sniper /
# probe strategy budgets). Everything else, the loss stops included, is tunable live.
LIMITS_RESTART_ONLY = frozenset({
    "recon_drift_frac", "max_consecutive_unknown", "max_clock_drift_s",
    "clock_drift_kill", "unknown_status_kill",
    "recon_drift_action", "recon_quarantine_s", "recon_quarantine_max_exchanges",
    "recon_cost_check_tol", "recon_requarantine_kill", "recon_quarantine_max_per_hour",
    "recon_quarantine_window_s", "recon_quarantine_max_bankroll_frac",
    "recon_triggered_min_interval_s",
    "fv_stale_fast_s", "fv_stale_slow_s", "write_utilization", "read_utilization",
    "probe_budget", "sniper_budget", "sniper_exchange_cap",
})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    sig_base_url: str = "https://sig.thesuper.market/api/v1"
    sig_fallback_base_url: str = "https://www.thesuper.market/api/v1"
    sig_tournament_slug: str = "midterm-elections"
    sig_tournament_id: str | None = None  # resolved at startup if unset

    # SIG rate budget, per ACCOUNT since 2026-10-01 (100 reads + 30 writes a minute shared
    # by every key and every process). Targets are 80% of that. ``sig_external_*`` is
    # what our OTHER processes use (account_snapshot container: 3 GETs every 10 s = 18
    # reads/min); the trading app's own budget is target - external. Change the
    # snapshot ``--interval`` in infra/docker-compose.yml and this number TOGETHER.
    sig_account_reads_per_min: float = 80.0
    sig_account_writes_per_min: float = 24.0
    sig_external_reads_per_min: float = 18.0
    sig_external_writes_per_min: float = 0.0

    sig_api_key_sniper: SecretStr | None = None
    sig_api_key_probes: SecretStr | None = None
    sig_api_key_logger: SecretStr | None = None
    sig_api_key_ops: SecretStr | None = None
    # Optional extra keys (same account). See KeyName.EXTRA*.
    sig_api_key_extra1: SecretStr | None = None
    sig_api_key_extra2: SecretStr | None = None
    sig_api_key_extra3: SecretStr | None = None
    sig_api_key_extra4: SecretStr | None = None
    sig_api_key_extra5: SecretStr | None = None
    sig_api_key_extra6: SecretStr | None = None
    sig_api_key_extra7: SecretStr | None = None
    sig_api_key_extra8: SecretStr | None = None

    kalshi_api_key_id: SecretStr | None = None
    kalshi_private_key_path: str = "secrets/kalshi_private_key.pem"

    anthropic_api_key: SecretStr | None = None
    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None

    database_url: str = "postgresql://sigcup:sigcup@localhost:5433/sigcup"
    redis_url: str = "redis://localhost:6380/0"

    # Every bot starts in PAPER. Switching to LIVE is an explicit go-live step.
    exec_mode: ExecMode = ExecMode.PAPER
    kill_switch_state_file: str = "data/kill_switch.json"
    control_api_port: int = 8787

    limits: RiskLimits = Field(default_factory=RiskLimits)

    def sig_key(self, name: KeyName) -> SecretStr:
        key = getattr(self, f"sig_api_key_{name.value}")
        if key is None:
            raise RuntimeError(f"SIG API key for '{name.value}' is not set in .env")
        return key  # type: ignore[no-any-return]

    def available_keys(self) -> list[KeyName]:
        """Keys set in .env (empty values count as unset), core keys first."""
        out: list[KeyName] = []
        for k in KeyName:
            v = getattr(self, f"sig_api_key_{k.value}")
            if v is not None and v.get_secret_value().strip():
                out.append(k)
        return out


def load_settings() -> Settings:
    return Settings()
