"""Shared contracts for every sigcup component.

Every workstream codes against these types. Do not change a field's meaning without
updating every consumer; add new optional fields instead of repurposing old ones.

Conventions
-----------
- All prices are YES-normalized probabilities in [0, 1] unless a field says otherwise.
  The NO price of a YES price ``p`` is ``1 - p``.
- ``OrderIntent.price`` is the *side-relative* limit price exactly as SIG's API expects
  (a ``buy no`` at 0.42 means paying 0.42 per NO share).
- All timestamps are timezone-aware UTC ``datetime`` objects.
- IDs from SIG (market, exchange, order) are strings of digits, kept as ``str``.
- Quantities are positive integers of shares; direction lives in ``side``/``action``.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TICK = 0.005
MIN_PRICE = 0.005
MAX_PRICE = 0.995


def utcnow() -> datetime:
    return datetime.now(UTC)


def is_on_tick(price: float) -> bool:
    """True if ``price`` is a valid SIG limit price (0.005 tick, 0.005..0.995)."""
    steps = round(price / TICK)
    return abs(steps * TICK - price) < 1e-9 and MIN_PRICE - 1e-9 <= price <= MAX_PRICE + 1e-9


def round_to_tick(price: float, direction: Literal["down", "up", "nearest"] = "nearest") -> float:
    """Snap a price to the 0.005 grid and clamp into [0.005, 0.995].

    Use ``down`` for prices we pay (never pay more than intended) and ``up`` for prices
    we receive.
    """
    import math

    x = price / TICK
    if direction == "down":
        steps = math.floor(x + 1e-9)
    elif direction == "up":
        steps = math.ceil(x - 1e-9)
    else:
        steps = round(x)
    return round(min(MAX_PRICE, max(MIN_PRICE, steps * TICK)), 3)


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------------------


class Side(StrEnum):
    YES = "yes"
    NO = "no"

    @property
    def opposite(self) -> Side:
        return Side.NO if self is Side.YES else Side.YES


class Action(StrEnum):
    BUY = "buy"
    SELL = "sell"


class Party(StrEnum):
    DEM = "D"
    REP = "R"


class Office(StrEnum):
    SENATE = "senate"
    GOVERNOR = "governor"
    HOUSE = "house"
    CHAMBER = "chamber"  # control of U.S. House / U.S. Senate


class MappingStatus(StrEnum):
    AUTO = "auto"  # machine-matched, NOT tradable
    VERIFIED = "verified"  # human-approved, tradable
    REJECTED = "rejected"


class Semantics(StrEnum):
    PARTY = "party"  # external contract is "party X wins seat"
    CANDIDATE = "candidate"  # external contract is "candidate Y wins"; convert via party


class Source(StrEnum):
    SIG = "sig"
    KALSHI = "kalshi"
    POLYMARKET = "polymarket"


class KeyName(StrEnum):
    """One SIG API key per bot (rate limits are per key)."""

    SNIPER = "sniper"
    PROBES = "probes"
    LOGGER = "logger"
    OPS = "ops"
    # Extra keys on the SAME account (Nate ~14:40 ET): more per-key rate-limit headroom.
    # Optional: absent in CI/tests; the app falls back to the core keys when one is
    # missing or fails its startup ``GET /account`` check.
    EXTRA1 = "extra1"  # catcher #2 (with PROBES)
    EXTRA2 = "extra2"  # recycler (instead of sharing SNIPER)
    EXTRA3 = "extra3"  # REST book seeding (splits the logger key's read load)
    EXTRA4 = "extra4"  # sniper overflow #2 (with SNIPER, OPS)
    EXTRA5 = "extra5"  # new-market sniper (listing watcher reads + its own orders)
    EXTRA6 = "extra6"  # REST book seeding pool (with EXTRA3, EXTRA7, LOGGER)
    EXTRA7 = "extra7"  # REST book seeding pool
    EXTRA8 = "extra8"  # market maker (Nate ~17:20 ET)


CORE_KEYS: tuple[KeyName, ...] = (KeyName.SNIPER, KeyName.PROBES, KeyName.LOGGER, KeyName.OPS)
EXTRA_KEYS: tuple[KeyName, ...] = (KeyName.EXTRA1, KeyName.EXTRA2, KeyName.EXTRA3,
                                   KeyName.EXTRA4, KeyName.EXTRA5, KeyName.EXTRA6,
                                   KeyName.EXTRA7, KeyName.EXTRA8)


class Speed(StrEnum):
    """Fair-value staleness class: fast strategies need FV <= 60 s, slow <= 10 min."""

    FAST = "fast"
    SLOW = "slow"


class ExecMode(StrEnum):
    PAPER = "paper"  # intents are risk-checked and logged, never sent
    LIVE = "live"


class OrderStatus(StrEnum):
    PENDING = "pending"  # persisted, not yet sent
    PAPER = "paper"  # paper mode: would have been sent
    SENT = "sent"  # request in flight
    RESTING = "resting"  # accepted, open on the book
    FILLED = "filled"
    PARTIAL = "partial"  # some filled, remainder closed (expired/cancelled/STP)
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    REJECTED = "rejected"  # terminal 4xx
    UNKNOWN = "unknown"  # 502 ORDER_STATUS_UNKNOWN not yet resolved


# --------------------------------------------------------------------------------------
# Market universe
# --------------------------------------------------------------------------------------


class RaceKey(_Model):
    """Identifies a race independent of party. ``district`` only for House races.

    Examples: (senate, "TX", None), (house, "AZ", 6), (chamber, "US-HOUSE", None).
    """

    office: Office
    state: str  # two-letter USPS code, or "US-HOUSE" / "US-SENATE" for chambers
    district: int | None = None

    @property
    def label(self) -> str:
        if self.office is Office.HOUSE:
            return f"{self.state}-{self.district:02d}" if self.district is not None else self.state
        return f"{self.state} {self.office.value}"


class Exchange(_Model):
    """A tradable SIG contract. Every order targets an ``exchange_id``."""

    exchange_id: str
    market_id: str
    option: str | None = None  # SIG label, usually "YES" for binaries
    initial_price: float | None = None
    latest_price: float | None = None  # tournament context; None until first trade


class Market(_Model):
    """A SIG market (the question). Race markets are binary: one exchange each."""

    market_id: str
    title: str
    status: Literal["open", "closed", "settled"]
    is_composite: bool = False
    is_multi_outcome: bool = False
    settlement_date: datetime | None = None
    settled_with: str | None = None
    categories: list[str] = Field(default_factory=list)
    exchanges: list[Exchange] = Field(default_factory=list)
    # Parsed from the title by data/universe.py; None if the title did not parse.
    race: RaceKey | None = None
    party: Party | None = None


class MappingRow(_Model):
    """One row of data/mappings/race_map.csv. Only ``verified`` rows are tradable."""

    sig_market_id: str
    sig_exchange_id: str
    title: str
    party: Party | None
    office: Office | None
    state: str | None
    district: int | None = None
    kalshi_ticker: str | None = None
    kalshi_semantics: Semantics | None = None
    # +1 if the Kalshi contract's YES == this SIG exchange's YES; -1 if inverted
    # (e.g. Kalshi asks "Will R win?" for a D exchange in a two-way race).
    kalshi_sign: Literal[1, -1] = 1
    poly_market_id: str | None = None
    poly_token_id: str | None = None
    poly_semantics: Semantics | None = None
    poly_sign: Literal[1, -1] = 1
    third_party_flag: bool = False
    rcv_flag: bool = False
    runoff_flag: bool = False
    fusion_flag: bool = False
    status: MappingStatus = MappingStatus.AUTO
    notes: str = ""

    @property
    def tradable(self) -> bool:
        return self.status is MappingStatus.VERIFIED

    def race(self) -> RaceKey | None:
        """The race this exchange belongs to (party-independent): every exchange of one
        race (the D market, the R market, independents) shares it. Chamber-control rows
        group by chamber (state "US-HOUSE" / "US-SENATE"). None if office/state is
        missing, or a House row has no district (cannot be grouped safely)."""
        if self.office is None or self.state is None:
            return None
        if self.office is Office.HOUSE:
            if self.district is None:
                return None
            return RaceKey(office=self.office, state=self.state, district=self.district)
        return RaceKey(office=self.office, state=self.state)


# --------------------------------------------------------------------------------------
# Books and quotes
# --------------------------------------------------------------------------------------


class BookLevel(_Model):
    price: float  # YES-normalized
    quantity: float


class BookVersion(_Model):
    """Engine version of a book. Compare by ``sequence``, then ``at``."""

    sequence: int
    at: datetime

    def newer_than(self, other: BookVersion | None) -> bool:
        if other is None:
            return True
        if self.sequence != other.sequence:
            return self.sequence > other.sequence
        return self.at > other.at


class OrderBook(_Model):
    """Full YES-normalized book of one exchange. Bids best-first (desc), asks best-first (asc)."""

    exchange_id: str
    market_id: str
    bids: list[BookLevel] = Field(default_factory=list)
    asks: list[BookLevel] = Field(default_factory=list)
    as_of: BookVersion | None = None  # None = served without engine version
    next_expiry_at: datetime | None = None  # refetch after this; expiries emit no event
    received_at: datetime = Field(default_factory=utcnow)
    origin: Literal["rest", "realtime", "mock"] = "rest"

    @property
    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    @property
    def mid(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / 2

    @property
    def spread(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid

    def supersedes(self, held: OrderBook | None) -> bool:
        """Apply-if-newer rule from the API docs. A held book with no ``as_of`` is
        always replaced by a versioned push."""
        if held is None or held.as_of is None:
            return True
        if self.as_of is None:
            return False
        return self.as_of.newer_than(held.as_of)


class Quote(_Model):
    """SIG top-of-book snapshot (from GET /exchanges/prices or a book)."""

    exchange_id: str
    market_id: str
    latest_price: float | None
    best_bid: float | None
    best_ask: float | None
    spread: float | None
    ts: datetime = Field(default_factory=utcnow)


class ExternalQuote(_Model):
    """A Kalshi/Polymarket quote, in the external contract's own YES terms.

    Sign/semantics conversion to a SIG exchange happens in fairvalue via MappingRow.
    """

    source: Literal[Source.KALSHI, Source.POLYMARKET]
    external_id: str  # Kalshi ticker or Polymarket token id
    bid: float | None
    ask: float | None
    last: float | None
    volume_24h: float | None = None
    last_trade_ts: datetime | None = None
    ts: datetime = Field(default_factory=utcnow)  # when we observed it

    @property
    def mid(self) -> float | None:
        if self.bid is None or self.ask is None:
            return None
        return (self.bid + self.ask) / 2

    @property
    def spread(self) -> float | None:
        if self.bid is None or self.ask is None:
            return None
        return self.ask - self.bid


# --------------------------------------------------------------------------------------
# Fair value
# --------------------------------------------------------------------------------------


class FairValueSource(_Model):
    source: Source
    external_id: str
    p: float  # already converted to this SIG exchange's YES terms
    weight: float  # normalized, sums to 1 across sources used
    spread: float | None
    age_s: float
    used_last_trade: bool = False


class FairValue(_Model):
    exchange_id: str
    p: float  # P(YES) of the SIG exchange
    confidence: float  # 0..1; < 0.5 blocks trading
    sources: list[FairValueSource] = Field(default_factory=list)
    source_disagreement: float | None = None  # |kalshi - polymarket| if both present
    ts: datetime = Field(default_factory=utcnow)  # computation time
    # Observation time of the NEWEST external input used. Staleness is measured from
    # this, not from ``ts``: recomputing an old quote must not make it look fresh.
    input_ts: datetime

    def age_s(self, now: datetime | None = None) -> float:
        return ((now or utcnow()) - self.input_ts).total_seconds()


# --------------------------------------------------------------------------------------
# Orders, risk, execution
# --------------------------------------------------------------------------------------


class OrderIntent(_Model):
    """A bot's request to trade. Bots create these; ONLY the risk-gated executor sends.

    Market orders are not representable: ``price`` is required and must be on tick.
    """

    intent_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    bot: KeyName  # which bot/key originates it
    strategy: str  # e.g. "sniper", "probe:P1"
    speed: Speed = Speed.FAST
    exchange_id: str
    market_id: str
    side: Side
    action: Action
    quantity: Annotated[int, Field(gt=0)]
    price: float  # side-relative limit price
    expiration: datetime | None = None
    fair_value: float | None = None  # FV p (YES terms) the bot used
    min_edge: float = 0.0  # strategy minimum edge, side-relative
    reason: str = ""
    risk_reducing: bool = False  # closing/reducing exposure; still risk-checked
    created_at: datetime = Field(default_factory=utcnow)
    # Approved one-off exceptions (e.g. "P1_RESERVATION_TEST"); see decisions log.
    exception_tag: str | None = None

    @field_validator("price")
    @classmethod
    def _on_tick(cls, v: float) -> float:
        if not is_on_tick(v):
            raise ValueError(f"price {v} not on 0.005 tick within [0.005, 0.995]")
        return round(v, 3)

    def canonical(self) -> tuple[Side, float]:
        """Return the (side, side-relative price) of the equivalent BUY.

        ``sell yes q@p`` == ``buy no q@(1-p)`` when it opens/extends the opposite side.
        (A sell fully backed by holdings closes conventionally; use ``risk_reducing``.)
        """
        if self.action is Action.BUY:
            return self.side, self.price
        return self.side.opposite, round(1 - self.price, 3)

    @property
    def yes_price(self) -> float:
        """Limit price in YES terms."""
        return self.price if self.side is Side.YES else round(1 - self.price, 3)

    @property
    def max_cost(self) -> float:
        """Worst-case cash cost if fully filled as a buy (policy: price x qty, NO price for NO)."""
        _, p = self.canonical()
        return p * self.quantity

    def edge(self) -> float | None:
        """Side-relative edge vs fair value: positive = good for us."""
        if self.fair_value is None:
            return None
        side, p = self.canonical()
        fv_side = self.fair_value if side is Side.YES else 1 - self.fair_value
        return fv_side - p


class MultiLegIntent(_Model):
    """Atomic multi-leg request (<=10 legs) -> POST /orders/multi-leg."""

    group_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    legs: list[OrderIntent] = Field(min_length=1, max_length=10)
    relationship_constraint: uuid.UUID | None = None


class RejectReason(StrEnum):
    KILL_SWITCH = "kill_switch"
    BOT_DISABLED = "bot_disabled"
    STRATEGY_DISABLED = "strategy_disabled"
    MAPPING_NOT_VERIFIED = "mapping_not_verified"
    FV_MISSING = "fv_missing"
    FV_STALE = "fv_stale"
    FV_LOW_CONFIDENCE = "fv_low_confidence"
    OFF_TICK = "off_tick"
    WRONG_SIDE_OF_FV = "wrong_side_of_fv"
    EDGE_BELOW_MIN = "edge_below_min"
    MAX_ORDER_COST = "max_order_cost"
    MAX_EXCHANGE_POSITION = "max_exchange_position"
    MAX_CAPITAL_AT_RISK = "max_capital_at_risk"
    MAX_D_DELTA = "max_d_delta"
    STRATEGY_BUDGET = "strategy_budget"
    STRATEGY_EXCHANGE_CAP = "strategy_exchange_cap"
    LOSS_STOP_PAUSED = "loss_stop_paused"
    RATE_LIMIT = "rate_limit"
    MARKET_NOT_OPEN = "market_not_open"
    PARTY_UNKNOWN = "party_unknown"
    MAX_RACE_EXPOSURE = "max_race_exposure"
    # Opening order on an exchange reconciliation quarantined after a position drift
    # (risk/quarantine.py); closing orders are not affected.
    QUARANTINED = "quarantined"
    OTHER = "other"


class ExposureSnapshot(_Model):
    """Account exposures, all in SUSQies at cost (see policy section 3)."""

    capital_at_risk: float = 0.0  # position cost + open buy notional (canonicalized)
    d_delta: float = 0.0  # signed; limit applies to abs()
    exchange_cost: dict[str, float] = Field(default_factory=dict)  # net position cost
    strategy_spent: dict[str, float] = Field(default_factory=dict)  # per strategy
    ts: datetime = Field(default_factory=utcnow)


class RiskDecision(_Model):
    intent_id: uuid.UUID
    approved: bool
    reasons: list[RejectReason] = Field(default_factory=list)
    detail: str = ""
    idempotency_key: uuid.UUID | None = None  # set (and persisted) only when approved
    exposure_after: ExposureSnapshot | None = None  # worst case, assuming full fill
    mode: ExecMode = ExecMode.PAPER
    decided_at: datetime = Field(default_factory=utcnow)

    @model_validator(mode="after")
    def _key_iff_approved(self) -> RiskDecision:
        if self.approved and self.idempotency_key is None:
            raise ValueError("approved decisions must carry an idempotency key")
        if not self.approved and not self.reasons:
            raise ValueError("rejections must carry at least one reason")
        return self


class AllEconomics(_Model):
    """SIG's `all` field (AllExecutionEconomics) on an order response."""

    full_notional_cost: float
    effective_entry_cost: float
    collateral_savings: float
    relationship_ids: list[str] = Field(default_factory=list)
    component_id: str | None = None
    guaranteed_payout_floor_after: float
    outstanding_advance_after: float
    collateral_repayment: float
    net_buying_power_impact: float


class OrderRecord(_Model):
    """Our durable record of one order's lifecycle (one row per idempotency key)."""

    idempotency_key: uuid.UUID
    intent_id: uuid.UUID
    key_name: KeyName
    exchange_id: str
    status: OrderStatus
    order_id: str | None = None  # SIG order id once known
    # Canonical fields as reported by SIG (may differ from the intent after conversion)
    side: Side | None = None
    action: Action | None = None
    price: float | None = None
    quantity: int | None = None
    remaining_quantity: float | None = None
    quantity_traded: float = 0.0
    total_cost: float = 0.0
    fill_price: float | None = None  # YES-normalized average
    terminal_reason_code: str | None = None
    all_economics: AllEconomics | None = None
    http_status: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    attempts: int = 0
    sent_at: datetime | None = None
    updated_at: datetime = Field(default_factory=utcnow)


class Fill(_Model):
    """One execution of one of our orders. ``price`` is YES-normalized; quantity positive."""

    fill_id: str | None = None  # REST fill id; realtime fills may lack it
    order_id: str | None
    exchange_id: str
    market_id: str
    side: Side
    price: float  # YES-normalized execution price; NO cost per share = 1 - price
    quantity: float
    executed_at: datetime
    origin: Literal["rest", "realtime", "mock"] = "rest"

    @property
    def cost(self) -> float:
        return self.quantity * (self.price if self.side is Side.YES else 1 - self.price)

    @property
    def dedupe_key(self) -> str:
        """Same key for the same execution whether it arrived via REST (has an id) or
        realtime (no id): order, exchange, ms-truncated UTC time, size, price."""
        ts = self.executed_at.astimezone(UTC).replace(tzinfo=None)
        ms = ts.isoformat(timespec="milliseconds")
        return f"{self.order_id}:{self.exchange_id}:{ms}:{self.quantity:g}:{self.price:.4f}"


class Position(_Model):
    """Net position in one exchange. ``quantity`` > 0 = YES shares, < 0 = NO shares."""

    exchange_id: str
    market_id: str
    quantity: float
    avg_cost: float  # side-relative per-share cost
    cost_basis: float  # SUSQies at cost (policy definition)
    current_price: float | None = None  # SIG valuation price (YES terms)
    unrealized_pnl: float | None = None
    ts: datetime = Field(default_factory=utcnow)

    @property
    def side(self) -> Side | None:
        if self.quantity > 0:
            return Side.YES
        if self.quantity < 0:
            return Side.NO
        return None


# --------------------------------------------------------------------------------------
# Event bus messages
# --------------------------------------------------------------------------------------


class Event(_Model):
    """Base for all bus messages. ``kind`` is the discriminator."""

    kind: str
    ts: datetime = Field(default_factory=utcnow)


class BookUpdate(Event):
    kind: Literal["book"] = "book"
    tournament_id: str | None = None
    book: OrderBook


class Trade(_Model):
    trade_id: str | None  # null id/sequence => resync that exchange
    sequence: int | None
    exchange_id: str
    market_id: str
    price: float  # YES-normalized
    quantity: float
    executed_at: datetime


class TradeEvent(Event):
    kind: Literal["trade"] = "trade"
    trade: Trade


class FillEvent(Event):
    kind: Literal["fill"] = "fill"
    fill: Fill


class OrderUpdateEvent(Event):
    kind: Literal["order_update"] = "order_update"
    order_id: str
    exchange_id: str
    market_id: str
    open: bool
    quantity_traded: float
    total_cost: float
    latest_trade_price: float | None = None
    at: datetime | None = None


class SettlementEvent(Event):
    kind: Literal["settlement"] = "settlement"
    market_id: str
    exchange_id: str | None = None
    settled_with: str | None = None  # outcome label, or "REFUND"
    payout: float | None = None  # present for our own (account) settlements
    raw: dict[str, Any] = Field(default_factory=dict)


class CollateralChangeEvent(Event):
    kind: Literal["collateral"] = "collateral"
    delta: float
    outstanding_advance_after: float
    component_id: str | None = None


class LeaderboardTick(Event):
    kind: Literal["leaderboard_tick"] = "leaderboard_tick"


class ViolationEvent(Event):
    kind: Literal["violation"] = "violation"
    relationship_id: str
    violation_amount: float
    payload: dict[str, Any] = Field(default_factory=dict)


class ResyncRequired(Event):
    """Emitted by realtime on gap/reconnect/resyncRequired/null-sequence trade.
    Consumers refetch the affected market (or everything if ``market_id`` is None)."""

    kind: Literal["resync"] = "resync"
    market_id: str | None = None
    reason: str


class ExternalQuoteEvent(Event):
    kind: Literal["external_quote"] = "external_quote"
    quote: ExternalQuote


class FairValueEvent(Event):
    kind: Literal["fair_value"] = "fair_value"
    fair_value: FairValue


class QuoteEvent(Event):
    kind: Literal["quote"] = "quote"
    quote: Quote


class IntentEvent(Event):
    kind: Literal["intent"] = "intent"
    intent: OrderIntent


class DecisionEvent(Event):
    kind: Literal["decision"] = "decision"
    decision: RiskDecision


class OrderRecordEvent(Event):
    kind: Literal["order_record"] = "order_record"
    record: OrderRecord


class KillEvent(Event):
    """Kill switch engaged (active=True) or re-enabled by Nate (active=False)."""

    kind: Literal["kill"] = "kill"
    active: bool
    reason: str
    actor: str  # "manual:cli", "manual:dashboard", "auto:daily_loss", ...
    # active=True only: the kill switch's cancel-all returned 200 on every key, so every
    # order we knew about is cancelled on SIG. Bots then mark their live orders closed
    # LOCALLY instead of sending one cancel each (10-03 review: ~700 NOT_FOUND cancels =
    # ~30 min of URGENT writes after a kill). A kill whose cancel-all confirms after the
    # first event publishes a second KillEvent(active=True, cancel_all_confirmed=True).
    cancel_all_confirmed: bool = False


class QuarantineEvent(Event):
    """Reconciliation quarantined an exchange (risk/quarantine.py): the risk manager now
    rejects new opening orders there, and every bot with RESTING opening orders on it
    cancels them (URGENT) so they cannot keep filling (10-03 review). Risk-reducing
    orders (recycler sells) stay."""

    kind: Literal["quarantine"] = "quarantine"
    exchange_id: str
    until: datetime
    reason: str


class PauseEvent(Event):
    """Pause (not kill): bots stop sending new intents; e.g. hourly loss stop."""

    kind: Literal["pause"] = "pause"
    active: bool
    scope: str  # "all" or a KeyName/strategy
    reason: str


class AlertLevel(StrEnum):
    INFO = "info"
    WARN = "warn"
    CRITICAL = "critical"


class AlertEvent(Event):
    kind: Literal["alert"] = "alert"
    level: AlertLevel
    title: str
    body: str = ""


AnyEvent = Annotated[
    BookUpdate
    | TradeEvent
    | FillEvent
    | OrderUpdateEvent
    | SettlementEvent
    | CollateralChangeEvent
    | LeaderboardTick
    | ViolationEvent
    | ResyncRequired
    | ExternalQuoteEvent
    | FairValueEvent
    | QuoteEvent
    | IntentEvent
    | DecisionEvent
    | OrderRecordEvent
    | KillEvent
    | QuarantineEvent
    | PauseEvent
    | AlertEvent,
    Field(discriminator="kind"),
]
