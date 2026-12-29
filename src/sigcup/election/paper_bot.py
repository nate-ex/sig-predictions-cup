"""Election-night sweep bot (PAPER ONLY): bridged fair values -> taker OrderIntents.

One deterministic bot covers the first two election-night strategies of the design doc
(§3): the **stale-quote sweep** (a new count or national-factor move pushes our FV past
a resting SIG quote by more than the minimum edge) and the **slow-count specialist**
(the late-count lean makes the headline leader the wrong favourite; the bridged FV
already contains that, so it is the same trade with a different source of edge).

Every intent goes through the normal ``OrderGateway`` (``RiskGatedExecutor`` ->
``RiskManager`` -> ``Executor``). This module never touches a write client. It refuses
to run anything but paper: if the gateway ever returns a non-PAPER decision the bot
raises ``PaperOnlyViolation`` and halts itself (going live needs Nate's approval, its
own key and a ``StrategyConfig`` entry for the ``election`` family in ``risk/limits.py``).

Per evaluation (``tick``):
1. for each exchange with a bridged FV: skip unless the results model contributes
   (``w_results >= min_results_weight``), the race is not suspect, confidence >=
   ``min_confidence`` and the FV is fresh (<= ``fv_max_age_s``; the risk manager
   re-checks);
2. walk the SIG book on the side the FV favours: take every level whose side-relative
   edge >= ``min_edge`` (YES: ``fv - ask``; NO: ``bid - fv``);
3. size = fractional Kelly on the bankroll x ``confidence_factor`` (policy: 0 at
   confidence 0.5, full at 1.0), capped by per-order cost, per-exchange cost, per-race
   cost and per-state cost (one state's late-count error hits every seat there);
4. intents carry a short ``expiration`` (taker style: nothing is meant to rest, so
   there is nothing to protect-pull) and a per-exchange cooldown stops re-hitting the
   same book before it has refreshed;
5. no new intents at/after ``cutoff`` (Nov 4 12:00 ET: positions lock there).

Holding rule (Nate): never sell at a loss; positions ride to settlement.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

import structlog
from pydantic import BaseModel, ConfigDict

from sigcup.bots.common import KeyWriteWindow, chunked, confidence_factor, floor_shares
from sigcup.core.interfaces import BookProvider, OrderGateway
from sigcup.core.models import (
    Action,
    BookLevel,
    ExecMode,
    KeyName,
    OrderIntent,
    OrderRecord,
    RiskDecision,
    Side,
    Speed,
)
from sigcup.election.fv_bridge import ElectionFvDetail

log = structlog.get_logger(__name__)

STRATEGY = "election:sweep"


class PaperOnlyViolation(RuntimeError):
    """The gateway returned a LIVE decision for an election-night paper intent."""


class SweepConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: KeyName = KeyName.PROBES  # paper only; going live needs its own key (EXTRA5+)
    strategy: str = STRATEGY
    min_edge: float = 0.05  # side-relative, after paying the spread (we take)
    min_confidence: float = 0.5
    fv_max_age_s: float = 60.0  # fast class (guardrail 4)
    kelly_fraction: float = 0.25
    bankroll: float = 100_000.0  # replaced by ``bankroll_fn`` if given
    max_order_cost: float = 5_000.0  # policy per-order cap (never autoscaled)
    max_exchange_cost: float = 15_000.0
    max_race_cost: float = 15_000.0
    max_state_cost: float = 40_000.0
    max_total_cost: float = 80_000.0  # = 80% package CaR at a 100k bankroll
    cooldown_s: float = 600.0  # per exchange, after an approved intent
    reject_cooldown_s: float = 300.0  # per exchange, after a risk rejection
    # Capital schedule: before ``reserve_until`` (default: midnight ET = cutoff - 12 h)
    # at most ``early_budget_frac`` of ``max_total_cost`` may be committed. The richest
    # trades (slow-count states at the noon lock) come late; don't spend it all at 8 PM.
    early_budget_frac: float = 0.5
    reserve_hours_before_cutoff: float = 12.0
    expiration_s: float = 30.0
    max_levels: int = 5
    require_results: bool = True  # only trade when the results model contributes
    # ... and contributes at least this much of the FV (smoothstep weight 0.25 ~ 33%
    # counted). Below it the FV is mostly the external venue and the "edge" is venue-vs-SIG
    # lag, which is the lead-lag bot's job, not this one's.
    min_results_weight: float = 0.25
    writes_per_min: int = 24  # 80% of 30 (one batch = one write)


@dataclass(frozen=True, slots=True)
class Candidate:
    exchange_id: str
    market_id: str
    side: Side
    price: float  # side-relative limit (worst level taken)
    quantity: int
    fv: float  # YES terms
    edge: float  # side-relative, volume-weighted over the levels taken
    confidence: float
    state: str
    race_label: str
    reason: str

    @property
    def cost(self) -> float:
        return self.price * self.quantity


@dataclass
class SweepResult:
    intents: list[OrderIntent] = field(default_factory=list)
    decisions: list[RiskDecision] = field(default_factory=list)
    records: list[OrderRecord | None] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)

    def approved(self) -> list[tuple[OrderIntent, RiskDecision, OrderRecord | None]]:
        return [
            (i, d, r)
            for i, d, r in zip(self.intents, self.decisions, self.records, strict=True)
            if d.approved
        ]


def kelly_cost(p_side: float, price: float, bankroll: float, fraction: float) -> float:
    """Fractional-Kelly stake (cash) for a binary paying 1 at side probability
    ``p_side`` bought at ``price``: f* = (p - price) / (1 - price)."""
    if not (0.0 < price < 1.0) or p_side <= price or bankroll <= 0:
        return 0.0
    return fraction * bankroll * (p_side - price) / (1.0 - price)


class ElectionSweepBot:
    def __init__(
        self,
        *,
        gateway: OrderGateway,
        details: Callable[[], Mapping[str, ElectionFvDetail]],
        books: BookProvider,
        market_of: Callable[[str], str],
        now: Callable[[], datetime],
        cutoff: datetime,
        cfg: SweepConfig | None = None,
        bankroll_fn: Callable[[], float | None] | None = None,
    ) -> None:
        self.gw = gateway
        self.details = details
        self.books = books
        self.market_of = market_of
        self.now = now
        self.cutoff = cutoff
        self.cfg = cfg or SweepConfig()
        self.bankroll_fn = bankroll_fn
        self.halted = False
        self._writes = KeyWriteWindow(capacity=self.cfg.writes_per_min)
        self._cool: dict[str, datetime] = {}
        # Cost committed per exchange / race / state (approved intents, assumed filled;
        # ``record_fill_shortfall`` gives back what did not fill).
        self.cost_ex: dict[str, float] = {}
        self.cost_race: dict[str, float] = {}
        self.cost_state: dict[str, float] = {}
        self.total_cost = 0.0

    # ------------------------------------------------------------ selection
    def total_budget(self, now: datetime) -> float:
        """Total committed-cost budget in force at ``now`` (capital schedule)."""
        cfg = self.cfg
        early_end = self.cutoff - timedelta(hours=cfg.reserve_hours_before_cutoff)
        if now < early_end:
            return cfg.max_total_cost * cfg.early_budget_frac
        return cfg.max_total_cost

    def _bankroll(self) -> float:
        if self.bankroll_fn is not None:
            b = self.bankroll_fn()
            if b is not None and b > 0:
                return b
        return self.cfg.bankroll

    def candidates(self, now: datetime) -> tuple[list[Candidate], dict[str, int]]:
        cfg = self.cfg
        skipped: dict[str, int] = {}

        def skip(why: str) -> None:
            skipped[why] = skipped.get(why, 0) + 1

        out: list[Candidate] = []
        bankroll = self._bankroll()
        for ex, d in sorted(self.details().items()):
            fv = d.fair_value
            if cfg.require_results and (not d.tradable_results
                                        or d.w_results < cfg.min_results_weight):
                skip("no results component")
                continue
            if d.suspect:
                skip("suspect")
                continue
            if fv.confidence < cfg.min_confidence:
                skip("low confidence")
                continue
            if fv.age_s(now) > cfg.fv_max_age_s:
                skip("stale fv")
                continue
            until = self._cool.get(ex)
            if until is not None and now < until:
                skip("cooldown")
                continue
            book = self.books.get(ex)
            if book is None:
                skip("no book")
                continue
            c = self._take(ex, d, book.asks, book.bids, bankroll)
            if c is None:
                skip("no edge")
                continue
            out.append(c)
        out.sort(key=lambda c: (-c.edge * c.cost, c.exchange_id))
        return self._allocate(out, now, skip), skipped

    def _allocate(self, cands: list[Candidate], now: datetime,
                  skip: Callable[[str], None]) -> list[Candidate]:
        """Best edge first: trim candidates so the batch as a whole respects the race,
        state and (scheduled) total budgets (D-YES and R-NO of one race share a cap)."""
        cfg = self.cfg
        total_left = self.total_budget(now) - self.total_cost
        race_used: dict[str, float] = {}
        state_used: dict[str, float] = {}
        out: list[Candidate] = []
        for c in cands:
            allowed = min(
                c.cost,
                total_left,
                cfg.max_race_cost - self.cost_race.get(c.race_label, 0.0)
                - race_used.get(c.race_label, 0.0),
                cfg.max_state_cost - self.cost_state.get(c.state, 0.0)
                - state_used.get(c.state, 0.0),
            )
            if allowed < c.cost - 1e-9:
                q = floor_shares(allowed, c.price)
                if q <= 0:
                    skip("budget")
                    continue
                c = replace(c, quantity=q)
            out.append(c)
            total_left -= c.cost
            race_used[c.race_label] = race_used.get(c.race_label, 0.0) + c.cost
            state_used[c.state] = state_used.get(c.state, 0.0) + c.cost
        return out

    def _take(self, ex: str, d: ElectionFvDetail, asks: Sequence[BookLevel],
              bids: Sequence[BookLevel], bankroll: float) -> Candidate | None:
        cfg = self.cfg
        p = d.fair_value.p
        conf = d.fair_value.confidence
        # (side, side prob, [(side price, qty)] best first)
        legs: list[tuple[Side, float, list[tuple[float, float]]]] = [
            (Side.YES, p, [(lv.price, lv.quantity) for lv in asks]),
            (Side.NO, 1.0 - p, [(round(1.0 - lv.price, 3), lv.quantity) for lv in bids]),
        ]
        state = d.race.state
        label = d.race.label
        room = min(
            cfg.max_exchange_cost - self.cost_ex.get(ex, 0.0),
            cfg.max_race_cost - self.cost_race.get(label, 0.0),
            cfg.max_state_cost - self.cost_state.get(state, 0.0),
            self.total_budget(self.now()) - self.total_cost,
            cfg.max_order_cost,
        )
        if room <= 0:
            return None
        cf = confidence_factor(conf, cfg.min_confidence, 1.0)
        for side, ps, levels in legs:
            qty = 0
            cost = 0.0
            worst = None
            for price, avail in levels[: cfg.max_levels]:
                if ps - price < cfg.min_edge - 1e-9:
                    break
                # Kelly stake at this level's price, net of what we already took.
                target = min(room, kelly_cost(ps, price, bankroll, cfg.kelly_fraction) * cf)
                can = floor_shares(target - cost, price)
                take = min(math.floor(avail), can)
                if take <= 0:
                    break
                qty += take
                cost += take * price
                worst = price
            if qty > 0 and worst is not None:
                edge = ps - cost / qty
                return Candidate(
                    exchange_id=ex, market_id=self.market_of(ex), side=side, price=worst,
                    quantity=qty, fv=p, edge=edge, confidence=conf, state=state,
                    race_label=label,
                    reason=(f"{label} {d.party}: fv {p:.3f} ({d.method}, "
                            f"c={d.counted_fraction:.0%}, w={d.w_results:.2f}) vs "
                            f"{side.value} {worst:.3f}"),
                )
        return None

    # ------------------------------------------------------------ execution
    async def tick(self) -> SweepResult:
        res = SweepResult()
        if self.halted:
            res.skipped["halted"] = 1
            return res
        now = self.now()
        if now >= self.cutoff:
            res.skipped["after cutoff"] = 1
            return res
        cands, res.skipped = self.candidates(now)
        if not cands:
            return res
        exp = now + timedelta(seconds=self.cfg.expiration_s)
        intents = [
            OrderIntent(
                bot=self.cfg.key, strategy=self.cfg.strategy, speed=Speed.FAST,
                exchange_id=c.exchange_id, market_id=c.market_id, side=c.side,
                action=Action.BUY, quantity=c.quantity, price=c.price, expiration=exp,
                fair_value=c.fv, min_edge=self.cfg.min_edge, reason=c.reason,
                created_at=now,
            )
            for c in cands
        ]
        by_ex = {c.exchange_id: c for c in cands}
        for chunk in chunked(intents, 50):
            if self._writes.available(now) <= 0:
                res.skipped["write budget"] = res.skipped.get("write budget", 0) + len(chunk)
                continue
            self._writes.record(now)
            out = await self.gw.submit_batch(chunk)
            for intent, (dec, rec) in zip(chunk, out, strict=True):
                if dec.mode is not ExecMode.PAPER:
                    self.halted = True
                    log.critical("election.paper_only_violation", intent=str(intent.intent_id))
                    raise PaperOnlyViolation(
                        f"gateway returned {dec.mode.value} for {intent.exchange_id}; "
                        "election sweep is paper-only"
                    )
                res.intents.append(intent)
                res.decisions.append(dec)
                res.records.append(rec)
                c = by_ex[intent.exchange_id]
                if dec.approved:
                    self._cool[c.exchange_id] = now + timedelta(seconds=self.cfg.cooldown_s)
                    self._commit(c.exchange_id, c.race_label, c.state, c.cost)
                else:
                    self._cool[c.exchange_id] = now + timedelta(
                        seconds=self.cfg.reject_cooldown_s)
        return res

    def _commit(self, ex: str, label: str, state: str, cost: float) -> None:
        self.cost_ex[ex] = self.cost_ex.get(ex, 0.0) + cost
        self.cost_race[label] = self.cost_race.get(label, 0.0) + cost
        self.cost_state[state] = self.cost_state.get(state, 0.0) + cost
        self.total_cost += cost

    def record_fill_shortfall(self, ex: str, label: str, state: str, unfilled_cost: float
                              ) -> None:
        """Give back committed cost that did not fill (expired remainder)."""
        if unfilled_cost > 0:
            self._commit(ex, label, state, -unfilled_cost)
