"""RiskManager: runs policy section 5 on every OrderIntent and returns a RiskDecision.

Checks run in policy order and collect ALL failing reasons (a rejection lists every
limit it would break, so the operator sees the whole picture):

1. kill switch (blocks everything, including risk-reducing orders) -> loss-stop pause
   (blocks non-risk-reducing) -> exchange quarantined by reconciliation after a position
   drift (blocks non-risk-reducing; risk/quarantine.py) -> bot enabled -> strategy
   configured/enabled/market class.
2. mapping verified -> FV present -> FV fresh -> FV confidence.  [skipped if risk-reducing]
3. price on tick within [0.005, 0.995] -> correct side of FV with >= min edge.
   [risk-reducing: never on the wrong side of a FRESH FV, no min edge; stale/missing
   FV does not block closing] -> D2 exception rules for tagged intents. Non-finite FV
   or min_edge is rejected (NaN would pass every comparison).
4. post-trade exposures (worst case, full fill): order cost, party known, exchange
   position, capital at risk, |D-delta|, per-race cap, strategy budget, strategy
   per-exchange cap. High-confidence forecast exemption (Nate 10-02 ~03:45 ET,
   ``RiskLimits.high_conf_forecast_*``): an opening BUY of the bucket family on an
   (exchange, side) with an ACTIVE forecast of confidence >= the threshold -- verified
   here against the forecast store, never taken from the intent -- skips the per-order
   cost cap and the per-race cap ONLY; the decision detail says so.
5. write token available on the bot's key (LIVE only; checked, NOT consumed).
6. approved -> UUID idempotency key + reservation in the ExposureBook (same
   synchronous step as the checks, so concurrent intents can never jointly breach).
7. every decision is logged (storage + DecisionEvent on the bus).

"Risk-reducing" means the bot set ``risk_reducing=True`` AND the ExposureBook confirms
the whole order nets against current holdings. A false claim is rejected (OTHER).
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime

import structlog

from sigcup.core.bus import EventBus
from sigcup.core.clock import Clock
from sigcup.core.interfaces import FairValueProvider, MappingProvider, Storage
from sigcup.core.models import (
    MAX_PRICE,
    MIN_PRICE,
    Action,
    DecisionEvent,
    ExecMode,
    IntentEvent,
    OrderIntent,
    RejectReason,
    RiskDecision,
    Side,
    Speed,
    is_on_tick,
)
from sigcup.core.ratelimit import KeyRateLimiter, Kind
from sigcup.risk.exposure import (
    D_COST,
    D_SWING,
    D_TAIL,
    EPS,
    ExposureBook,
    ExposureView,
)
from sigcup.risk.limits import (
    P1_BUCKET,
    P1_PRICE,
    P1_TAG,
    RiskConfig,
    StrategyConfig,
    strategy_family,
)
from sigcup.risk.state import RiskState

log = structlog.get_logger(__name__)

HIGH_CONF_EXEMPT = "high_conf_forecast_exempt"
"""Decision-detail marker of the high-confidence forecast exemption (audit: Postgres)."""

ForecastConfidence = Callable[[str, Side, datetime], float | None]
"""``(exchange_id, side WE buy, now) -> highest confidence of the sweep forecasts active
on that side now`` (None = none active). Read-only view of the bucket bot's forecast store
(``SweepBuckets.forecast_confidence``)."""


class _Reasons:
    def __init__(self) -> None:
        self.reasons: list[RejectReason] = []
        self.details: list[str] = []

    def add(self, reason: RejectReason, detail: str) -> None:
        if reason not in self.reasons:
            self.reasons.append(reason)
        self.details.append(f"{reason.value}: {detail}")

    def __bool__(self) -> bool:
        return bool(self.reasons)


class RiskManager:
    def __init__(
        self,
        *,
        config: RiskConfig,
        state: RiskState,
        book: ExposureBook,
        fair_values: FairValueProvider,
        mapping: MappingProvider,
        clock: Clock,
        limiters: Mapping[str, KeyRateLimiter] | None = None,
        storage: Storage | None = None,
        bus: EventBus | None = None,
        forecast_confidence: ForecastConfidence | None = None,
    ) -> None:
        self._forecast_confidence = forecast_confidence
        self.config = config
        self.state = state
        self.book = book
        self._fv = fair_values
        self._mapping = mapping
        self._clock = clock
        self._limiters = dict(limiters or {})
        self._storage = storage
        self._bus = bus
        book.configure(config.limits)

    # ---------------------------------------------------------------- helpers

    def kill_blocked(self) -> bool:
        """True if the kill switch is active (re-reads the shared state file)."""
        self.state.refresh()
        return self.state.killed

    def mode_for(self, intent: OrderIntent) -> ExecMode:
        return self.config.mode_for(intent.strategy)

    def bucket_for(self, intent: OrderIntent) -> str:
        if intent.exception_tag == P1_TAG:
            return P1_BUCKET
        return strategy_family(intent.strategy)

    def set_forecast_confidence(self, fn: ForecastConfidence | None) -> None:
        """Wire (or remove) the read-only forecast lookup behind the high-confidence
        forecast exemption. Without it the exemption never applies."""
        self._forecast_confidence = fn

    def high_conf_forecast(self, intent: OrderIntent, now: datetime) -> float | None:
        """Confidence of the active forecast that exempts ``intent`` from the per-order
        and per-race caps (Nate 10-02 ~03:45 ET), or None = no exemption. All must hold:
        exemption switched on; family in ``high_conf_forecast_families`` (bucket); a plain
        opening BUY (not risk-reducing, no exception tag); and the forecast store reports
        an ACTIVE forecast on (exchange, side bought) with confidence >= the threshold.
        A failing or missing lookup means no exemption (the caps apply)."""
        lim = self.config.limits
        fn = self._forecast_confidence
        thr = lim.high_conf_forecast_min_confidence
        if not lim.high_conf_forecast_exempt or fn is None or not math.isfinite(thr):
            return None
        if strategy_family(intent.strategy) not in lim.high_conf_forecast_families:
            return None
        if (intent.action is not Action.BUY or intent.risk_reducing
                or intent.exception_tag is not None):
            return None
        try:
            conf = fn(intent.exchange_id, intent.side, now)
        except Exception:  # a broken lookup must never loosen a limit
            log.exception("risk.forecast_confidence_failed", exchange_id=intent.exchange_id)
            return None
        if conf is None or not math.isfinite(conf) or conf < thr:
            return None
        return float(conf)

    def _speed(self, intent: OrderIntent) -> Speed:
        cfg = self.config.strategy(intent.strategy)
        if intent.speed is Speed.FAST or (cfg is not None and cfg.speed is Speed.FAST):
            return Speed.FAST
        return Speed.SLOW

    # ----------------------------------------------------------------- decide

    def decide(self, intent: OrderIntent, *, reserve: bool = True) -> RiskDecision:
        """Synchronous check + (on approval) reservation. Never awaits, so the check and
        the reservation are atomic with respect to other coroutines."""
        self.state.refresh()
        lim = self.config.limits
        if self.book.limits is not lim:  # config swapped (auto-scaler / operator)
            self.book.configure(lim)
        now = self._clock.now()
        r = _Reasons()
        family = strategy_family(intent.strategy)
        cfg = self.config.strategy(intent.strategy)
        mode = self.mode_for(intent)

        claimed_rr = intent.risk_reducing
        rr = claimed_rr and self.book.is_risk_reducing(intent)
        if claimed_rr and not rr:
            r.add(RejectReason.OTHER, "claimed risk_reducing but does not net against holdings")

        # 1. kill / pause / bot / strategy
        if self.state.killed:
            r.add(RejectReason.KILL_SWITCH, f"kill switch active ({self.state.kill_reason})")
        if self.state.paused and not rr:
            r.add(RejectReason.LOSS_STOP_PAUSED, f"paused ({self.state.pause_reason})")
        q = self.book.quarantine.active(intent.exchange_id, now)
        if q is not None and not rr:
            # Reconciliation quarantined this exchange after a position drift (instead
            # of the global kill): no new opening orders; closing orders pass.
            r.add(RejectReason.QUARANTINED, f"exchange quarantined: {q.describe()}")
        if intent.bot not in self.config.enabled_bots or not self.state.is_bot_enabled(
            intent.bot.value
        ):
            r.add(RejectReason.BOT_DISABLED, f"bot {intent.bot.value} disabled")
        row = self._mapping.get(intent.exchange_id)
        if cfg is None:
            r.add(RejectReason.STRATEGY_DISABLED, f"strategy '{family}' not configured")
        elif not self.state.is_strategy_enabled(family):
            r.add(RejectReason.STRATEGY_DISABLED, f"strategy '{family}' disabled at runtime")
        elif cfg.market_classes is not None and (
            row is None or row.office is None or row.office not in cfg.market_classes
        ):
            r.add(RejectReason.STRATEGY_DISABLED,
                  f"strategy '{family}' not enabled for this market class")

        # 2. mapping / fair value (risk-reducing orders skip these)
        fv = self._fv.get(intent.exchange_id)
        if fv is not None and not (
            math.isfinite(fv.p) and 0.0 <= fv.p <= 1.0 and math.isfinite(fv.confidence)
        ):
            # A NaN slips through every "<" comparison below: treat as no fair value.
            r.add(RejectReason.FV_MISSING, f"fair value not a valid probability ({fv.p!r}, "
                                           f"confidence {fv.confidence!r})")
            fv = None
        if not math.isfinite(intent.min_edge):
            r.add(RejectReason.OTHER, f"min_edge {intent.min_edge!r} is not a number")
        if not rr:
            if not self._mapping.is_verified(intent.exchange_id):
                r.add(RejectReason.MAPPING_NOT_VERIFIED, "mapping not verified")
            if fv is None:
                r.add(RejectReason.FV_MISSING, "no fair value")
            else:
                max_age = lim.fv_stale_fast_s if self._speed(intent) is Speed.FAST else (
                    lim.fv_stale_slow_s
                )
                age = fv.age_s(now)
                if age > max_age:
                    r.add(RejectReason.FV_STALE, f"fair value {age:.1f}s old > {max_age:.0f}s")
                if fv.confidence < lim.min_confidence:
                    r.add(RejectReason.FV_LOW_CONFIDENCE,
                          f"confidence {fv.confidence:.2f} < {lim.min_confidence}")

        # 3. price / edge / exception rules
        side, cprice = intent.canonical()
        if not is_on_tick(intent.price) or not (MIN_PRICE - EPS <= cprice <= MAX_PRICE + EPS):
            r.add(RejectReason.OFF_TICK, f"price {intent.price} off tick or out of range")
        # Policy section 2 "never buy above / never sell below fair value" applies to ALL
        # orders, including risk-reducing ones (a buggy closer must not dump at 0.005).
        # Closing orders need no minimum edge, and only a FRESH (slow-class) fair value
        # can block them, so a stale/missing FV never traps us in a position.
        fv_binding = fv is not None and (
            not rr or fv.age_s(now) <= lim.fv_stale_slow_s
        )
        if fv is not None and fv_binding:
            fv_side = fv.p if side is Side.YES else 1.0 - fv.p
            edge = fv_side - cprice
            min_edge = 0.0 if rr else max(
                intent.min_edge if math.isfinite(intent.min_edge) else 0.0,
                cfg.min_edge if cfg else 0.0,
            )
            if edge < -EPS and rr and self._close_below_fair_ok(intent, cfg, fv.p):
                pass  # take-profit closing sell below fair (never below cost)
            elif edge < -EPS:
                r.add(RejectReason.WRONG_SIDE_OF_FV,
                      f"pays {cprice:.3f} above fair {fv_side:.3f}")
            elif edge < min_edge - EPS:
                r.add(RejectReason.EDGE_BELOW_MIN, f"edge {edge:.4f} < min {min_edge:.4f}")
        self._check_exception(intent, family, r)

        # 4. exposures (worst case: full fill)
        bucket = self.bucket_for(intent)
        view = self.book.with_intent(intent, bucket=bucket, risk_reducing=rr)
        hc = None if rr else self.high_conf_forecast(intent, now)
        self._check_exposure(intent, rr, bucket, view, r, fv_p=fv.p if fv is not None else None,
                             exempt=hc is not None)
        hc_note = "" if hc is None else (
            f"{HIGH_CONF_EXEMPT}: active forecast confidence {hc:.2f} >= "
            f"{lim.high_conf_forecast_min_confidence:.2f}; per-order cap "
            f"{self.order_cost_cap(intent, fv.p if fv is not None else None):.0f} and "
            f"per-race cap not applied (order cost {intent.max_cost:.2f})")

        # 5. rate limit (checked, not consumed; paper sends nothing)
        if mode is ExecMode.LIVE:
            limiter = self._limiters.get(intent.bot.value)
            if limiter is None:
                r.add(RejectReason.RATE_LIMIT, f"no rate limiter for key {intent.bot.value}")
            elif limiter.buckets[Kind.WRITE].wait_time() > 0:
                r.add(RejectReason.RATE_LIMIT, f"no write token on key {intent.bot.value}")

        if r:
            return RiskDecision(
                intent_id=intent.intent_id,
                approved=False,
                reasons=r.reasons,
                detail="; ".join([*r.details, hc_note] if hc_note else r.details),
                exposure_after=view.to_snapshot(),
                mode=mode,
                decided_at=now,
            )
        key = uuid.uuid4()
        if reserve:
            self.book.reserve(intent, key, family=family, bucket=bucket, risk_reducing=rr,
                              paper=mode is ExecMode.PAPER)
        return RiskDecision(
            intent_id=intent.intent_id,
            approved=True,
            detail="risk_reducing" if rr else hc_note,
            idempotency_key=key,
            exposure_after=view.to_snapshot(),
            mode=mode,
            decided_at=now,
        )

    def _close_below_fair_ok(self, intent: OrderIntent, cfg: StrategyConfig | None,
                             fair_yes: float) -> bool:
        """Take-profit exception to "never sell below fair" (Nate ~evening 2026-10-01,
        recycler only via its StrategyConfig). Only for a verified risk-reducing SELL of
        the side we hold, with fair >= our average cost, and a price >= cost AND
        (>= cost + max(take_frac x (fair - cost), min_profit)). Never below cost."""
        if cfg is None or cfg.close_below_fair_take_frac is None:
            return False
        if intent.action is not Action.SELL:
            return False
        st = self.book.positions.get(intent.exchange_id)
        if st is None or abs(st.qty) <= EPS:
            return False
        held = Side.YES if st.qty > 0 else Side.NO
        if held is not intent.side:
            return False
        avg = float(st.cost) / abs(float(st.qty))
        fair = fair_yes if held is Side.YES else 1.0 - fair_yes
        price = float(intent.price)
        if not all(math.isfinite(v) for v in (avg, fair, price)):
            return False
        if fair < avg - EPS or price < avg - EPS:
            return False
        gain = price - avg
        return (gain >= cfg.close_below_fair_take_frac * (fair - avg) - EPS
                and gain >= cfg.close_below_fair_min_profit - EPS)

    def _check_exception(self, intent: OrderIntent, family: str, r: _Reasons) -> None:
        tag = intent.exception_tag
        if tag is None:
            return
        if tag != P1_TAG:
            r.add(RejectReason.OTHER, f"unknown exception tag '{tag}'")
            return
        lim = self.config.limits
        side, cprice = intent.canonical()
        if family != "probe":
            r.add(RejectReason.OTHER, "P1 exception is only for the probe strategy")
        # D2 approved exactly "0.005 YES bids".
        if intent.action is not Action.BUY or side is not Side.YES or abs(
            cprice - P1_PRICE
        ) > EPS:
            r.add(RejectReason.OTHER, "P1 exception allows only buy YES @ 0.005")
        if intent.expiration is None:
            r.add(RejectReason.OTHER, "P1 exception requires an expiration")
        else:
            rest_s = (intent.expiration - self._clock.now()).total_seconds()
            if rest_s <= 0 or rest_s > lim.p1_exception_max_rest_s + EPS:
                r.add(RejectReason.OTHER,
                      f"P1 expiration must be within {lim.p1_exception_max_rest_s:.0f}s")

    def exchange_cap_for(self, family: str) -> float:
        """Per-exchange worst-case cost limit in force now for ``family`` (bankroll-
        scaled under the 80% package)."""
        return self.config.limits.scaled(self.book.bankroll()).exchange_cap_for(family)

    def order_cost_cap(self, intent: OrderIntent, fv_p: float | None) -> float:
        """Per-order worst-case cost cap: ``max_order_cost``, or for an opening order of
        a deep family priced >= ``deep_order_min_edge`` through a valid fair value the
        higher ``deep_order_cost_cap`` (Nate 15:35: 2k; 3k for >= 40-pt-deep orders)."""
        lim = self.config.limits
        if fv_p is None or intent.risk_reducing or not math.isfinite(fv_p):
            return lim.max_order_cost
        if strategy_family(intent.strategy) not in lim.deep_order_families:
            return lim.max_order_cost
        side, cprice = intent.canonical()
        edge = (fv_p if side is Side.YES else 1.0 - fv_p) - cprice
        if edge >= lim.deep_order_min_edge - EPS:
            return max(lim.max_order_cost, lim.deep_order_cost_cap)
        return lim.max_order_cost

    def _check_exposure(
        self, intent: OrderIntent, rr: bool, bucket: str, view: ExposureView, r: _Reasons,
        *, fv_p: float | None = None, exempt: bool = False,
    ) -> None:
        """``exempt`` = verified high-confidence forecast exemption (Nate 10-02): the
        per-order cost cap and the per-race cap are skipped; every other check runs."""
        lim = self.config.limits.scaled(view.bankroll)  # 80% package: bankroll-relative
        pre = self.book.view() if rr else None
        family = strategy_family(intent.strategy)

        def over(post: float, limit: float, pre_val: float | None) -> bool:
            if post <= limit + EPS:
                return False
            # A verified risk-reducing order may proceed while over a limit as long as it
            # does not make that metric worse.
            return not (pre_val is not None and post <= pre_val + EPS)

        cap = self.order_cost_cap(intent, None if rr else fv_p)
        if intent.max_cost > cap + EPS and not exempt:
            r.add(RejectReason.MAX_ORDER_COST,
                  f"order cost {intent.max_cost:.2f} > {cap:.0f}")
        if not rr and not self.book.party_known(intent.exchange_id):
            r.add(RejectReason.PARTY_UNKNOWN, "party unknown: cannot compute D-delta")
        ex = intent.exchange_id
        ex_post = view.exchange_worst_cost.get(ex, 0.0)
        ex_cap = lim.exchange_cap_for(family)
        if over(ex_post, ex_cap, pre.exchange_worst_cost.get(ex, 0.0) if pre else None):
            r.add(RejectReason.MAX_EXCHANGE_POSITION,
                  f"exchange cost {ex_post:.2f} > {ex_cap:.0f}")
        car_post = (view.capital_at_risk_full if lim.car_mode == "full"
                    else view.capital_at_risk_expected)
        car_pre = None if pre is None else (
            pre.capital_at_risk_full if lim.car_mode == "full" else pre.capital_at_risk_expected)
        if over(car_post, lim.max_capital_at_risk, car_pre):
            r.add(RejectReason.MAX_CAPITAL_AT_RISK,
                  f"capital at risk {car_post:.2f} > {lim.max_capital_at_risk:.0f}")
        if lim.d_delta_mode == "cost":
            d_checks = [(D_COST, "|D-delta|", lim.max_abs_d_delta)]
        else:
            d_checks = [(D_SWING, "|D-delta 1-sigma swing loss|", lim.max_d_swing_1s),
                        (D_TAIL, f"|D-delta {lim.d_swing_tail_sigmas:g}-sigma swing loss|",
                         lim.max_d_swing_tail)]
        for key, label, d_lim in d_checks:
            post = view.abs_d.get(key, view.abs_d_delta)
            if over(post, d_lim, pre.abs_d.get(key, pre.abs_d_delta) if pre else None):
                r.add(RejectReason.MAX_D_DELTA, f"{label} {post:.2f} > {d_lim:.0f}")
        if not exempt:
            self._check_race(view, lim.max_race_cost, r)
        if rr:
            return  # risk-reducing orders do not spend strategy budget
        self._check_cash_floor(view, r)
        cfg = self.config.strategy(intent.strategy)
        spent = view.bucket_spend.get(bucket, 0.0)
        ex_spent = view.bucket_exchange_spend.get((bucket, ex), 0.0)
        if bucket == P1_BUCKET:
            if spent > lim.p1_exception_notional + EPS:
                r.add(RejectReason.STRATEGY_BUDGET,
                      f"P1 exception notional {spent:.2f} > {lim.p1_exception_notional:.0f}")
            return
        # 80% package: positive strategy budgets / per-exchange caps are replaced by the
        # bankroll caps above while the bankroll is known (budget 0 still blocks).
        scaled = lim.bankroll_mode and view.bankroll is not None
        if scaled and cfg is not None and (cfg.budget is None or cfg.budget > 0):
            return
        if cfg is not None and cfg.budget is not None and spent > cfg.budget + EPS:
            r.add(RejectReason.STRATEGY_BUDGET,
                  f"{bucket} spend {spent:.2f} > budget {cfg.budget:.0f}")
        if cfg is not None and cfg.exchange_cap is not None and ex_spent > (
            cfg.exchange_cap + EPS
        ):
            r.add(RejectReason.STRATEGY_EXCHANGE_CAP,
                  f"{bucket} spend on {ex} {ex_spent:.2f} > cap {cfg.exchange_cap:.0f}")

    @staticmethod
    def _check_race(view: ExposureView, cap: float, r: _Reasons) -> None:
        """Per-race cap (Nate ~21:00 ET 10-01): in the intent's race, neither direction's
        worst case (pro-D: YES on D + NO on R legs; pro-R: the reverse; risk/exposure.py)
        may end above ``cap`` -- unless the intent does not make that direction worse
        (the ``over()`` rule per direction): closing orders and hedges (legs betting the
        other way) pass even while the race is over its cap. Exchanges without a race
        mapping skip this check."""
        race = view.intent_race
        if race is None:
            return
        post = view.race_exposure.get(race, (0.0, 0.0))
        pre = view.intent_race_pre
        for i, who in ((0, "Democrat"), (1, "Republican")):
            if post[i] > cap + EPS and post[i] > pre[i] + EPS:
                loser = "Republican" if who == "Democrat" else "Democrat"
                r.add(RejectReason.MAX_RACE_EXPOSURE,
                      f"race {race}: worst case if the {loser} wins (pro-{who[0]} legs) "
                      f"{post[i]:.2f} > cap {cap:.0f}")

    def _check_cash_floor(self, view: ExposureView, r: _Reasons) -> None:
        """Opening intents only: SIG cash (last balance read minus fills since, inflows
        ignored, minus trades reported but not applied yet) minus the worst-case cost of
        all open opening orders incl. this one must stay >= ``cash_floor``. Unknown or
        stale balance -> reject (conservative)."""
        lim = self.config.limits
        if lim.cash_floor <= 0:
            return
        cash = view.cash_estimate
        if cash is None:
            r.add(RejectReason.MAX_CAPITAL_AT_RISK,
                  "cash floor: SIG cash balance unknown or stale")
            return
        opening = (view.opening_cost_both_sides if lim.cash_floor_both_sides
                   else view.opening_cost_worst_side)
        free = cash - view.pending_trade_cost - opening
        if free < lim.cash_floor - EPS:
            r.add(RejectReason.MAX_CAPITAL_AT_RISK,
                  f"cash floor: cash {cash:.0f} - open opening orders {opening:.0f} - "
                  f"pending {view.pending_trade_cost:.0f} = {free:.0f} < {lim.cash_floor:.0f}")

    def reject(self, intent: OrderIntent, reason: RejectReason, detail: str) -> RiskDecision:
        return RiskDecision(
            intent_id=intent.intent_id, approved=False, reasons=[reason], detail=detail,
            mode=self.mode_for(intent), decided_at=self._clock.now(),
        )

    def decide_group(self, legs: Sequence[OrderIntent]) -> list[RiskDecision]:
        """Multi-leg: every leg must pass with the COMBINED exposure of all legs (each
        leg is reserved before the next is checked). If any leg fails, all reservations
        are released and every leg is rejected."""
        decisions: list[RiskDecision] = []
        bots = {leg.bot for leg in legs}
        exchanges = [leg.exchange_id for leg in legs]
        group_problem = ""
        if len(bots) != 1:
            group_problem = "multi-leg legs must all use the same bot key"
        elif len(set(exchanges)) != len(exchanges):
            group_problem = "multi-leg legs must target distinct exchanges"
        for leg in legs:
            decisions.append(self.decide(leg))
        if not group_problem and all(d.approved for d in decisions):
            return decisions
        out: list[RiskDecision] = []
        for leg, d in zip(legs, decisions, strict=True):
            if d.idempotency_key is not None:
                self.book.release(d.idempotency_key)
            if d.approved:
                out.append(self.reject(leg, RejectReason.OTHER,
                                       group_problem or "another leg of the group was rejected"))
            elif group_problem:
                out.append(d.model_copy(update={
                    "reasons": [*d.reasons, RejectReason.OTHER]
                    if RejectReason.OTHER not in d.reasons else d.reasons,
                    "detail": f"{d.detail}; other: {group_problem}",
                }))
            else:
                out.append(d)
        return out

    # ---------------------------------------------------------------- logging

    async def log_decision(self, intent: OrderIntent, decision: RiskDecision) -> None:
        event = DecisionEvent(decision=decision, ts=decision.decided_at)
        log.info(
            "risk.decision",
            intent_id=str(intent.intent_id),
            bot=intent.bot.value,
            strategy=intent.strategy,
            exchange_id=intent.exchange_id,
            side=intent.side.value,
            action=intent.action.value,
            qty=intent.quantity,
            price=intent.price,
            approved=decision.approved,
            reasons=[x.value for x in decision.reasons],
            detail=decision.detail,
            mode=decision.mode.value,
        )
        if self._bus is not None:
            await self._bus.publish(event)
        if self._storage is not None:
            try:
                if not decision.approved:  # approved intents are persisted by the executor
                    await self._storage.record_event(IntentEvent(intent=intent))
                await self._storage.record_event(event)
            except Exception:  # storage must never block trading decisions
                log.exception("risk.decision_log_failed", intent_id=str(intent.intent_id))

    async def evaluate(self, intent: OrderIntent) -> RiskDecision:
        decision = self.decide(intent)
        await self.log_decision(intent, decision)
        return decision
