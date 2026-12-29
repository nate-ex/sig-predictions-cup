"""Reconciliation (guardrail 5, policy section 4): every 5 min and on ``ResyncRequired``.

Each run fetches tournament positions + open orders from SIG REST and compares them to
the ExposureBook:

- **Open orders.** A REST order is matched to our order by ``order_id``; failing that,
  to one of our UNKNOWN/SENT orders with the same exchange, canonical side and price
  (this is how ORDER_STATUS_UNKNOWN orders get resolved; best fit, see ``_fit_key``;
  logged as ``recon.order_bound``), to one of our orders the book
  dropped without an order id in the last ``UNACKED_KEEP_S`` (same exchange, canonical
  side and price, size <= ours; revived as RESTING, WARN "Re-adopted our own order (ack
  never arrived)"), or to an order id we placed and already closed (re-adopted).
  Anything still unmatched is an **unknown order** -> kill trigger. Our RESTING orders
  absent from REST for ``rest_lag_s`` are closed.
  UNKNOWN orders that never show up within ``unknown_grace_s`` are closed (any fill
  they had arrives through the fill feed / the positions comparison).
- **Positions.** Per exchange, ours (including reported-but-unapplied trades) vs SIG:
  drift if ``|ours - sig| > drift_frac x max(|ours|, |sig|)`` (2%) -> kill trigger,
  unless the gap equals exactly the fills stamped at the previous snapshot boundary
  (double count / not yet included). Smaller discrepancies only alert.
- **Explained drift (our own late fill).** Before treating drift as a kill trigger, the
  exchange's REST fills are read: if a (smallest) set of fills our ExposureBook never
  applied closes the gap to within ``drift_frac`` AND every one of them belongs to one
  of OUR orders (order id known to the book, or an in-flight order of ours whose ack is
  still pending with the same exchange/side, a compatible price, enough quantity, and
  the fill executed between the order's creation and its expiration, +/- 5 s),
  REST is adopted, a WARN "Position corrected from SIG (our own fill arrived late)" is
  sent and no kill happens. A fill's direction is its ORDER's canonical buy side: a
  fill of our closing SELL of NO moves us toward YES (SIG < ours in NO terms is
  explained by it); an in-flight SELL of side S matches REST fills reported on S. An
  unknown order id or an unexplained gap keeps the kill path below. (Incident
  2026-10-01: a fill arrived over realtime before the slow ack recorded the order id
  -> dropped -> false kill.)
- **Dropped orders and realtime evidence (incident 2026-10-01 21:09).** Owners of a fill
  include, besides in-flight entries, our orders the book DROPPED without an order id in
  the last ``UNACKED_KEEP_S`` (executor gave up: UNKNOWN closed after ``unknown_grace_s``
  -- which happens in ``_match_orders`` right before the explanation -- or rejected after
  being sent); a match revives the entry, binds the order id and applies the fill. Fills
  the realtime feed PARKED (order id unknown; ``parked_fills`` source) are candidate
  fills too, deduplicated against REST copies; a parked fill with no side takes the side
  of the single order of ours it can belong to (exchange, quantity, price), else it is
  ignored. Same exact-match rules; anything else keeps the kill.
- **Deferred drift (incident 2026-10-02 07:33, 1037).** A FAILED fills read is absence
  of evidence, not evidence. If the read raises and the gap can be covered by OUR OWN
  orders on the exchange (right direction; |gap| <= their unfilled-as-far-as-we-know
  quantity + the drift tolerance; orders with a bound order id -- including one this run
  just closed because it vanished from REST -- in-flight ones and ones dropped unacked),
  the drift is DEFERRED: no kill, REST is NOT adopted for that exchange, ``recon.
  drift_deferred`` + one WARN, ``book.drift_deferred`` blocks the recycler there, and
  the next run re-checks. After ``defer_max_runs`` consecutive deferred runs the next
  failing run kills as before; a successful read lets the normal explanation decide
  and ends the streak. Same rule if the confirm pass's own REST read raises. A gap our
  orders cannot cover kills as before.
- **Own orders, SIG's fills list lagging (incident 2026-10-02 18:53 ET, 963).** The fills
  read SUCCEEDS but shows no fill that explains the gap (SIG's list still lacked 83,718
  NO of ours 90 min later). If our own orders on the exchange -- the deferral set plus
  those closed with an order id in the last ``RECENT_CLOSED_KEEP_S`` WITHOUT knowing
  whether they filled (cancel answered NOT_FOUND, vanished from REST, expired; never a
  confirmed cancel) -- cover the gap in the right direction (|gap| <= what
  they could have filled + the drift tolerance), SIG is adopted with a WARN "Position
  corrected from SIG (our own orders; SIG's fills list lags)"; each closed order
  explains once. A gap they cannot cover kills as before.
  **Cost check (Nate 10-02 late: SIG auto-cancels orders it can no longer fund when one
  fills, so after a catch many of our orders vanish from REST -- usually CANCELLED, not
  filled -- and that coverage is easily inflated).** With ``cost_check_tol`` set (app:
  ``RiskLimits.recon_cost_check_tol``, 0.02/share), SIG's REST cost basis must match
  buying the gap from OUR (qty, cost) at a price within [min, max] of the covering
  orders' canonical limit prices +/- the tolerance per share; otherwise the drift is NOT
  adopted silently (``res.cost_inconsistent``; quarantine + CRITICAL, see below).
- Before killing, the run waits ``confirm_delay_s`` and re-checks with fresh REST data,
  so a fill landing between our feed and the REST read cannot kill us by itself.
- **Quarantine instead of the global kill (2026-10-02: ~5 h of trading lost to halts).**
  With ``drift_action="quarantine"`` (app: ``RiskLimits.recon_drift_action``), confirmed
  unexplained drift on at most ``quarantine_max_exchanges`` (3) exchanges, a successful
  confirm read and NO unknown open order: SIG's positions are adopted, each drifting
  exchange is quarantined for ``quarantine_s`` (30 min; ``book.quarantine``: the risk
  manager rejects new OPENING orders there, closing orders pass) and one CRITICAL alert
  names each exchange with ours vs SIG's; no kill. Still the global kill: unknown open
  orders, drift on more exchanges at once, a failed confirm read, or
  ``drift_action="kill"`` (ROLLBACK; also the constructor default). Overall bounds
  (10-03 review) that also kill: a new drift on an exchange still quarantined, more than
  ``quarantine_max_per_hour`` (5) distinct exchanges quarantined within
  ``quarantine_window_s`` (1 h), or the run's unexplained drift worth more than
  ``quarantine_max_bankroll_frac`` (0.5) of the bankroll. Each quarantine publishes a
  ``QuarantineEvent``: the bots cancel their RESTING opening orders there (URGENT).
- Triggered runs (``follow_resyncs``) for ``triggered_reasons`` (position poll changes,
  cancels that found our order closed) are spaced >= ``triggered_min_interval_s`` (30 s)
  apart so they cannot starve book reads; ``last_timer_run`` marks timer runs only (the
  app refreshes SIG's P&L / cash after those).
- REST is then adopted as truth, a ``reconciliation_runs`` row is written, and any
  discrepancy is alerted.

``bootstrap=True`` (startup): REST positions and orders are adopted without kill
triggers (orders we did not place in this process are adopted as "external").

**Inherited in-flight orders (restart, incident 2026-10-01 18:56).** A LIVE start calls
``load_inherited`` BEFORE the startup run: ``orders`` rows of the previous process that
are still pending/sent/unknown, not paper, created within ``window_s`` (SIG's 90 s
execution lease + slow acks) become "inherited in-flight" records for ``ttl_s``. While
active they count as ours, and ONLY with an exact match:

- a REST open order on the same exchange, same canonical side and price (or the row's
  own order id), size <= the row's quantity (best fit) is re-adopted, not an unknown-order
  kill (WARN "Re-adopted an order from before the restart");
- a drift on the same exchange is explained if REST fills not applied by the book are
  attributable to them (same rules as for our in-flight orders) or, without fill
  evidence, if the gap's direction matches the order's (canonical buy side) and |gap| <=
  its unused quantity (+ the drift tolerance). REST is adopted with a WARN "Position
  corrected from SIG (order from before the restart filled late)"; each record's quantity
  can explain at most its size, once.

Anything else (other exchange, wrong direction, bigger size, after ``ttl_s``) keeps the
normal kill path. Their rows are kept out of ``close_stale_orders`` while active and closed
with reason ``inherited_inflight`` once they expire.

**Stale order rows** (``owns_orders=True``, the LIVE process only): after every run the
``orders`` table is brought in line with what is really live. Every non-terminal row
(pending/sent/resting/unknown) that the ExposureBook no longer tracks is marked closed
(CANCELLED, or PARTIAL if it traded). At startup (bootstrap; the startup cancel-all has
just cancelled everything) that is every row created before the run
(reason ``stale_startup``); on later runs only rows older than ``rest_lag_s`` (reason
``recon_not_live``), so an order whose row was just written cannot be closed before the
book has seen it. A PAPER process never does this (it does not own the live orders).
"""

from __future__ import annotations

import asyncio
import itertools
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol

import structlog

from sigcup.clients.realtime_protocol import fill_side as rt_fill_side
from sigcup.clients.realtime_protocol import parse_fill as rt_parse_fill
from sigcup.clients.sig_parse import OrderInfo
from sigcup.core.bus import EventBus, Subscription
from sigcup.core.clock import Clock
from sigcup.core.interfaces import Storage
from sigcup.core.models import (
    Action,
    AlertEvent,
    AlertLevel,
    Fill,
    OrderStatus,
    Position,
    QuarantineEvent,
    ResyncRequired,
    Side,
)
from sigcup.risk.exposure import EPS, ExposureBook, apply_buy

log = structlog.get_logger(__name__)

SleepFn = Callable[[float], Awaitable[None]]
ParkedSource = Callable[[], Iterable[tuple[Mapping[str, Any], datetime]]]
"""Realtime fills parked with an unknown order id: (raw fill, received at)."""


class ReconReader(Protocol):
    """Structural subset of ``clients.sig_client.SigClient``."""

    async def get_positions(self, slug: str | None = None) -> list[Position]: ...

    async def list_orders(
        self,
        status: Literal["open", "closed", "expired", "all"] = "open",
        *,
        exchange_id: str | None = None,
        market_id: str | None = None,
    ) -> list[OrderInfo]: ...


class FillsReader(Protocol):
    """Optional extra of the reader (``SigClient.get_fills``, tournament portfolio)."""

    async def get_fills(
        self, *, exchange_id: str | None = None, market_id: str | None = None,
        slug: str | None = None,
    ) -> list[Fill]: ...


INHERIT_WINDOW_S = 300.0  # rows created this long before startup are inherited
INHERIT_TTL_S = 600.0  # inherited records explain drift / re-adopt for this long
INHERITED_REASON = "inherited_inflight"
EXPLAIN_MAX_FILLS = 12  # newest not-applied fills considered per exchange
EXPLAIN_TIME_SKEW_S = 5.0  # fill may be stamped slightly before our created_at
OWN_ORDERS_HISTORY_S = 600.0  # unexplained fills older than this before our orders: history
_INFLIGHT = (OrderStatus.PENDING, OrderStatus.SENT, OrderStatus.UNKNOWN)


def _signed(f: Fill) -> float:
    return float(f.quantity) if f.side is Side.YES else -float(f.quantity)


def _fit_key(o: OrderInfo, quantity: float, expiration: datetime | None,
             ) -> tuple[bool, bool, float, float]:
    """Best-fit ORDERING (not a filter) of our records that can be REST open order ``o``:
    exact size first; a record that had already expired when SIG created ``o`` last; then
    the record whose expiration is closest to the order's; then the smallest. A missing /
    incomparable timestamp is neutral. (Incident 2026-10-02 06:59: two identical sells
    5 min apart; the REST order of the second bound to the first, expired, record.)"""
    expired_before = False
    distance = 0.0
    if expiration is not None:
        try:
            if o.created_at is not None:
                expired_before = expiration <= o.created_at
            if o.expiration_date is not None:
                distance = abs((expiration - o.expiration_date).total_seconds())
        except TypeError:  # naive vs aware timestamps: no ordering evidence
            expired_before, distance = False, 0.0
    return (abs(quantity - o.quantity) > EPS, expired_before, distance, quantity)


def _side_compatible(e: Any, f: Fill) -> bool:
    """A REST fill (``side`` = outcome traded) can belong to in-flight entry ``e``:
    a buy of ``e.side``, or our SELL of ``e.order_side`` (canonical buy of the other)."""
    if e.side is f.side:
        return True
    return bool(getattr(e, "closing_sell", False)) and getattr(e, "order_side", None) is f.side


def _canonical_rel_price(e: Any, f: Fill) -> float:
    """Fill price in the entry's canonical-buy terms (fill.price is YES-normalized)."""
    return f.price if e.side is Side.YES else 1.0 - f.price


@dataclass
class InheritedOrder:
    """An order row the previous process sent (or was sending) whose outcome it never
    recorded. ``side``/``action``/``price`` are as sent (price side-relative)."""

    key: uuid.UUID
    exchange_id: str
    side: Side
    action: Action
    price: float
    quantity: float
    key_name: str
    created_at: datetime
    expires_at: datetime
    strategy: str | None = None
    order_id: str | None = None
    used: float = 0.0  # quantity already used to explain drift (committed)
    expiration: datetime | None = None  # the ORDER's expiration as sent (None: unknown)

    @property
    def buy_side(self) -> Side:
        return self.side if self.action is Action.BUY else self.side.opposite

    @property
    def buy_price(self) -> float:
        return self.price if self.action is Action.BUY else round(1.0 - self.price, 3)

    @property
    def direction(self) -> float:
        """Signed (+YES/-NO) position effect of a fill of this order."""
        return 1.0 if self.buy_side is Side.YES else -1.0

    @property
    def capacity(self) -> float:
        return max(0.0, self.quantity - self.used)

    def fill_compatible(self, f: Fill) -> bool:
        """REST fill (``side`` = outcome traded) can be ours: a buy of ``side``, or our
        SELL of ``side`` (reported on ``side``; canonical buy of the other)."""
        if f.exchange_id != self.exchange_id:
            return False
        if self.order_id is not None and f.order_id != self.order_id:
            return False
        return f.side is self.buy_side or (self.action is Action.SELL and f.side is self.side)

    def describe(self) -> str:
        return (f"{self.action.value} {self.quantity:g} {self.side.value.upper()} "
                f"@{self.price:g} on {self.exchange_id} (key {self.key_name}"
                f"{', ' + self.strategy if self.strategy else ''})")


def inherited_from_row(row: dict[str, Any], expires_at: datetime) -> InheritedOrder | None:
    try:
        if row.get("side") is None or row.get("action") is None \
                or row.get("price") is None or not row.get("quantity"):
            return None
        return InheritedOrder(
            key=uuid.UUID(str(row["idempotency_key"])),
            exchange_id=str(row["exchange_id"]),
            side=Side(row["side"]), action=Action(row["action"]),
            price=float(row["price"]), quantity=float(row["quantity"]),
            key_name=str(row.get("key_name") or ""),
            created_at=row["created_at"], expires_at=expires_at,
            strategy=row.get("strategy"),
            order_id=str(row["order_id"]) if row.get("order_id") else None,
            expiration=row["expiration"] if isinstance(row.get("expiration"), datetime)
            else None,
        )
    except (KeyError, ValueError, TypeError):
        return None


class KillTrigger(Protocol):
    def trigger(self, reason: str, actor: str) -> object: ...


@dataclass
class Drift:
    exchange_id: str
    ours: float
    sig: float
    # Side-relative cost basis of |ours| (book + pending trades) and of SIG's row (REST
    # costBasis, 0 when SIG shows no position). None: not known (cost check skipped).
    ours_cost: float | None = None
    sig_cost: float | None = None

    @property
    def frac(self) -> float:
        denom = max(abs(self.ours), abs(self.sig))
        return abs(self.ours - self.sig) / denom if denom > EPS else 0.0


@dataclass
class ReconResult:
    trigger: str
    ts: datetime
    ok: bool = True
    error: str | None = None
    drift: list[Drift] = field(default_factory=list)  # > drift_frac
    discrepancies: list[Drift] = field(default_factory=list)  # any difference
    unknown_orders: list[str] = field(default_factory=list)
    resolved_unknown: list[str] = field(default_factory=list)
    closed_orders: list[str] = field(default_factory=list)
    reopened: list[str] = field(default_factory=list)  # ours, closed early, seen again
    # REST open orders matched to one of our orders dropped without an order id
    revived_orders: list[str] = field(default_factory=list)
    positions_checked: int = 0
    orders_checked: int = 0
    killed: bool = False
    corrected: list[str] = field(default_factory=list)  # explained drift, REST adopted
    inherited_adopted: list[str] = field(default_factory=list)  # REST order ids
    inherited_explained: list[str] = field(default_factory=list)  # exchange ids
    # inherited key -> quantity used to explain drift this run (committed at the end)
    inherited_pending: dict[uuid.UUID, float] = field(default_factory=dict)
    stale_rows_closed: int = 0  # orders-table rows marked closed (not live any more)
    # Drift not judged this run: fills read failed, our own orders can cover the gap.
    deferred: list[Drift] = field(default_factory=list)
    # Our RESTING entries this run closed as absent from REST (may have filled).
    vanished: list[Any] = field(default_factory=list)
    # Closed orders of ours that explained drift this run (consumed at the end of the
    # run unless it killed, like ``inherited_pending``).
    own_closed_used: list[str] = field(default_factory=list)
    # Drift adopted from SIG with the exchange QUARANTINED instead of a global kill.
    quarantined: list[Drift] = field(default_factory=list)
    # Exchange -> why our own orders' coverage was rejected by the cost check.
    cost_inconsistent: dict[str, str] = field(default_factory=dict)
    # Why the drift (if any) killed instead of quarantining.
    kill_why: str | None = None


@dataclass
class _Deferral:
    count: int = 0  # consecutive runs deferred
    # Orders that covered the gap (key -> (entry, capacity)); remembered because the
    # book forgets a closed entry.
    orders: dict[uuid.UUID, tuple[Any, float]] = field(default_factory=dict)


def canonical_rest_order(o: OrderInfo) -> tuple[Side, float | None]:
    """REST order -> canonical BUY (side, side-relative price)."""
    if o.action is Action.BUY:
        return o.side, o.price_limit
    return o.side.opposite, (round(1.0 - o.price_limit, 3) if o.price_limit is not None
                             else None)


class Reconciler:
    def __init__(
        self,
        *,
        reader: ReconReader,
        book: ExposureBook,
        kill: KillTrigger,
        clock: Clock,
        storage: Storage | None = None,
        bus: EventBus | None = None,
        drift_frac: float = 0.02,
        confirm_delay_s: float = 5.0,
        unknown_grace_s: float = 120.0,
        min_interval_s: float = 10.0,
        rest_lag_s: float = 30.0,
        owns_orders: bool = False,
        sleep: SleepFn = asyncio.sleep,
        parked_fills: ParkedSource | None = None,
        defer_max_runs: int = 5,
        drift_action: Literal["quarantine", "kill"] = "kill",
        quarantine_s: float = 1_800.0,
        quarantine_max_exchanges: int = 3,
        cost_check_tol: float | None = None,
        requarantine_kill: bool = True,
        quarantine_max_per_hour: int = 5,
        quarantine_window_s: float = 3_600.0,
        quarantine_max_bankroll_frac: float = 0.5,
        triggered_min_interval_s: float = 30.0,
        triggered_reasons: Iterable[str] = ("account_position_change",
                                            "account_cancel_found_closed"),
    ) -> None:
        self._reader = reader
        self._book = book
        self._kill = kill
        self._clock = clock
        self._storage = storage
        self._bus = bus
        self.drift_frac = drift_frac
        self.confirm_delay_s = confirm_delay_s
        self.unknown_grace_s = unknown_grace_s
        self.min_interval_s = min_interval_s
        # A RESTING order younger than this that is absent from REST is kept (REST
        # projection lag); closing it early would undercount exposure and then raise a
        # false "unknown order" kill when it reappears.
        self.rest_lag_s = rest_lag_s
        # True only in the LIVE process: it may close stale rows in the ``orders`` table.
        self.owns_orders = owns_orders
        self._sleep = sleep
        self._parked_source = parked_fills
        # Consecutive runs a drift may be deferred while SIG's fills read keeps failing.
        self.defer_max_runs = defer_max_runs
        # Confirmed drift on <= quarantine_max_exchanges exchanges with no unknown open
        # orders: "quarantine" (adopt SIG, block opening orders there, CRITICAL) or
        # "kill" (global kill, the pre-10-02 rule). The app passes RiskLimits'
        # recon_drift_action (production default "quarantine"); the constructor default
        # stays the conservative legacy rule.
        self.drift_action = drift_action
        self.quarantine_s = quarantine_s
        self.quarantine_max_exchanges = quarantine_max_exchanges
        # Own-orders explanation cost check (per-share price tolerance); None = off.
        self.cost_check_tol = cost_check_tol
        # Overall quarantine bounds (10-03 review; RiskLimits.recon_requarantine_kill,
        # recon_quarantine_max_per_hour / _window_s / _max_bankroll_frac).
        self.requarantine_kill = requarantine_kill
        self.quarantine_max_per_hour = quarantine_max_per_hour
        self.quarantine_window_s = quarantine_window_s
        self.quarantine_max_bankroll_frac = quarantine_max_bankroll_frac
        # Resync reasons spaced >= triggered_min_interval_s (RiskLimits.
        # recon_triggered_min_interval_s); others keep min_interval_s.
        self.triggered_min_interval_s = triggered_min_interval_s
        self.triggered_reasons = frozenset(triggered_reasons)
        self._deferred: dict[str, _Deferral] = {}
        self._run_deferred: set[str] = set()  # exchanges counted in the current run
        self._lock = asyncio.Lock()
        self._inherited: dict[uuid.UUID, InheritedOrder] = {}
        self._run_alerts: set[str] = set()
        # id() of parked fills (current drift) whose time is OUR receive time, not SIG's
        # execution time: an upper bound only, so no "after expiry" verdict from it.
        self._time_unknown: set[int] = set()
        self.last_run: datetime | None = None
        self.last_timer_run: datetime | None = None  # timer-driven runs only
        self.last_result: ReconResult | None = None

    # ------------------------------------------------------- inherited in-flight orders

    async def load_inherited(self, *, window_s: float = INHERIT_WINDOW_S,
                             ttl_s: float = INHERIT_TTL_S) -> int:
        """Load the previous process's in-flight order rows (see module doc). Call
        BEFORE the startup run (it closes stale rows). On any failure nothing is
        inherited (normal kill rules apply)."""
        load = getattr(self._storage, "load_inflight_orders", None)
        if load is None:
            return 0
        now = self._clock.now()
        try:
            rows = await load(created_after=now - timedelta(seconds=window_s),
                              created_before=now)
        except Exception as exc:
            log.warning("recon.inherit_load_failed", error=f"{type(exc).__name__}: {exc}")
            return 0
        expires = now + timedelta(seconds=ttl_s)
        for row in rows:
            inh = inherited_from_row(row, expires)
            if inh is None:
                log.warning("recon.inherit_row_skipped", key=str(row.get("idempotency_key")))
                continue
            self._inherited[inh.key] = inh
            log.warning("recon.inherited_inflight", key=str(inh.key), order=inh.describe(),
                        status=row.get("status"), order_id=inh.order_id,
                        created_at=str(inh.created_at), expires_at=str(expires))
        if self._inherited:
            await self._alert(
                AlertLevel.INFO, "Inherited in-flight orders from before the restart",
                f"{len(self._inherited)} order(s) had no recorded outcome: "
                + "; ".join(i.describe() for i in list(self._inherited.values())[:5])
                + f". A late fill/resting order of theirs is adopted (no kill) for "
                  f"{ttl_s / 60:g} min.")
        return len(self._inherited)

    def inherited(self) -> list[InheritedOrder]:
        """Active (not expired) inherited records."""
        now = self._clock.now()
        return [i for i in self._inherited.values() if i.expires_at > now]

    def _match_inherited_order(self, o: OrderInfo, side: Side,
                               price: float | None) -> InheritedOrder | None:
        fits = []
        for i in self.inherited():
            if i.exchange_id != o.exchange_id:
                continue
            if i.order_id is not None:
                if i.order_id == o.order_id:
                    return i
                continue
            if i.buy_side is side and (price is None or abs(i.buy_price - price) < EPS) \
                    and i.quantity + EPS >= o.quantity:
                fits.append(i)
        if not fits:
            return None
        return min(fits, key=lambda i: _fit_key(o, i.quantity, i.expiration))

    def _explain_by_inherited(self, d: Drift, res: ReconResult) -> list[
            tuple[InheritedOrder, float]] | None:
        """Position-only evidence: the gap's direction matches inherited orders on the
        exchange and |gap| fits in their unused quantity (best fit by size)."""
        gap = d.sig - d.ours
        if abs(gap) <= EPS:
            return None
        tol = self.drift_frac * max(abs(d.ours), abs(d.sig))
        need = abs(gap)
        cands = [(i, i.capacity - res.inherited_pending.get(i.key, 0.0))
                 for i in self.inherited()
                 if i.exchange_id == d.exchange_id and i.direction * gap > 0]
        cands = [(i, cap) for i, cap in cands if cap > EPS]
        if not cands or sum(cap for _, cap in cands) + tol + EPS < need:
            return None
        singles = [(i, cap) for i, cap in cands if cap + tol + EPS >= need]
        if singles:
            i, cap = min(singles, key=lambda t: (abs(t[1] - need) > EPS, t[1]))
            return [(i, min(cap, need))]
        out: list[tuple[InheritedOrder, float]] = []
        left = need
        for i, cap in sorted(cands, key=lambda t: -t[1]):
            if left <= EPS:
                break
            take = min(cap, left)
            out.append((i, take))
            left -= take
        return out

    async def _alert_once(self, level: AlertLevel, title: str, body: str, key: str) -> None:
        """At most once per run (the confirm pass re-explains the same drift)."""
        if key in self._run_alerts:
            return
        self._run_alerts.add(key)
        await self._alert(level, title, body)

    async def _alert(self, level: AlertLevel, title: str, body: str) -> None:
        log.warning("recon.alert", level=level.value, title=title, body=body)
        if self._bus is not None:
            await self._bus.publish(AlertEvent(level=level, title=title, body=body))

    async def _fetch(self) -> tuple[list[Position], list[OrderInfo], datetime]:
        as_of = self._clock.now()
        positions = await self._reader.get_positions()
        orders = await self._reader.list_orders("open")
        return positions, orders, as_of

    def _match_orders(self, orders: list[OrderInfo], as_of: datetime, bootstrap: bool,
                      res: ReconResult) -> None:
        res.orders_checked = len(orders)
        rest_ids: set[str] = set()
        for o in orders:
            if not o.open:
                continue
            rest_ids.add(o.order_id)
            side, price = canonical_rest_order(o)
            entry = self._book.entry_by_order_id(o.order_id)
            if entry is not None:
                entry.open = True
                entry.remaining = float(o.quantity)
                if entry.status in (OrderStatus.UNKNOWN, OrderStatus.SENT):
                    entry.status = OrderStatus.RESTING
                continue
            # Best fit, not first fit (15:08 incident: two of our sells on one exchange at
            # one price, 3,174 and 1,218; first-fit bound the 1,218 REST order to the 3,174
            # record and left the real 3,174 order "unknown"). Exact size wins, else the
            # smallest record that can hold it. Between records of one size: not the one
            # that had expired before SIG created the order, then the closest expiration
            # (``_fit_key``; ordering only, a single expired record still binds).
            cand = None
            fits = []
            for e in self._book.open_entries():
                # One of OUR in-flight orders whose ack has not bound the id yet (SIG acks
                # take seconds under load; 15:03 incident). PENDING counts too (persisted,
                # request in flight). SIG may report no limit price: then match on
                # exchange + canonical side + size.
                if (e.order_id is None and not e.paper and e.exchange_id == o.exchange_id
                        and e.status in (OrderStatus.UNKNOWN, OrderStatus.SENT,
                                         OrderStatus.PENDING)
                        and e.side is side
                        and (price is None or abs(e.price - price) < EPS)
                        and e.quantity + EPS >= o.quantity):
                    fits.append(e)
            if fits:
                cand = min(fits, key=lambda e: _fit_key(o, e.quantity, e.expiration))
            if cand is not None:
                log.info("recon.order_bound", order_id=o.order_id, key=str(cand.key),
                         exchange_id=o.exchange_id, candidates=len(fits),
                         entry_status=cand.status.value,
                         entry_created_at=str(cand.created_at),
                         entry_expiration=str(cand.expiration),
                         order_created_at=str(o.created_at),
                         order_expiration=str(o.expiration_date))
                self._book.bind_order_id(cand.key, o.order_id)
                cand.status = OrderStatus.RESTING
                cand.open = True
                cand.remaining = float(o.quantity)
                res.resolved_unknown.append(str(cand.key))
                continue
            # One of OUR orders the book dropped without an order id (rejected after it
            # was sent, or UNKNOWN closed after unknown_grace_s by an earlier run) that
            # turns out to rest on SIG: same exact-match rules, best fit; WARN, no kill.
            dropped = [e for e in self._book.recent_unacked(o.exchange_id)
                       if e.side is side
                       and (price is None or abs(e.price - price) < EPS)
                       and e.quantity + EPS >= o.quantity]
            if dropped:
                best = min(dropped, key=lambda e: _fit_key(o, e.quantity, e.expiration))
                if self._book.revive_unacked(best.key, o.order_id,
                                             resting=float(o.quantity)) is not None:
                    res.revived_orders.append(o.order_id)
                    log.warning("recon.dropped_order_readopted", order_id=o.order_id,
                                key=str(best.key), exchange_id=o.exchange_id,
                                side=side.value, price=price, qty=o.quantity,
                                entry_created_at=str(best.created_at),
                                entry_expiration=str(best.expiration))
                    continue
            inh = self._match_inherited_order(o, side, price)
            if inh is not None:
                # An order the PREVIOUS process sent that rested after the startup
                # cancel-all (SIG's execution lease): ours, not unknown.
                inh.order_id = inh.order_id or o.order_id
                self._book.add_external_order(
                    order_id=o.order_id, exchange_id=o.exchange_id,
                    market_id=self._book.market_id_for(o.exchange_id),
                    side=side, price=price if price is not None else inh.buy_price,
                    remaining=float(o.quantity), expiration=o.expiration_date,
                )
                res.inherited_adopted.append(o.order_id)
                log.warning("recon.inherited_order_adopted", order_id=o.order_id,
                            key=str(inh.key), order=inh.describe())
                continue
            if bootstrap or self._book.was_ours(o.order_id):
                # Bootstrap: adopt. Or one of OUR orders we closed too early (REST lag):
                # it is not unknown; count it again as an open order.
                if not bootstrap:
                    res.reopened.append(o.order_id)
                self._book.add_external_order(
                    order_id=o.order_id, exchange_id=o.exchange_id,
                    market_id=self._book.market_id_for(o.exchange_id),
                    side=side, price=price if price is not None else 1.0,
                    remaining=float(o.quantity), expiration=o.expiration_date,
                )
                continue
            res.unknown_orders.append(o.order_id)
        grace = timedelta(seconds=self.unknown_grace_s)
        for e in self._book.open_entries():
            if e.paper:
                continue
            if e.status is OrderStatus.RESTING and e.order_id is not None \
                    and e.order_id not in rest_ids \
                    and (e.created_at is None
                         or e.created_at <= as_of - timedelta(seconds=self.rest_lag_s)):
                status = OrderStatus.EXPIRED if (
                    e.expiration is not None and e.expiration <= as_of) else (
                    OrderStatus.CANCELLED)
                self._book.close_entry(e.key, status, uncertain=True)
                res.closed_orders.append(e.order_id)
                res.vanished.append(e)
            elif e.status is OrderStatus.UNKNOWN and e.order_id is None and (
                e.created_at is not None and e.created_at <= as_of - grace
            ):
                self._book.close_entry(e.key, OrderStatus.CANCELLED)
                res.closed_orders.append(str(e.key))

    def _compare_positions(self, positions: list[Position], res: ReconResult) -> None:
        ours = self._book.expected_positions()
        sig = {p.exchange_id: float(p.quantity) for p in positions if abs(p.quantity) > EPS}
        sig_cost = {p.exchange_id: abs(float(p.cost_basis)) for p in positions
                    if abs(p.quantity) > EPS}
        res.positions_checked = len(set(ours) | set(sig))
        res.drift, res.discrepancies = [], []
        for ex in sorted(set(ours) | set(sig)):
            d = Drift(ex, ours.get(ex, 0.0), sig.get(ex, 0.0),
                      ours_cost=self._expected_cost(ex), sig_cost=sig_cost.get(ex, 0.0))
            if abs(d.ours - d.sig) <= 1e-6:
                continue
            res.discrepancies.append(d)
            if d.frac > self.drift_frac + EPS and not any(
                abs((d.ours - d.sig) - c) <= 1e-6
                for c in self._book.ambiguity_candidates(ex)
            ):
                # (A gap EXACTLY equal to fills stamped at the previous snapshot boundary
                # is a double count / not-yet-included fill, not drift: alert + adopt.)
                res.drift.append(d)

    def _expected_cost(self, exchange_id: str) -> float:
        """Side-relative cost basis of our expected position (``ExposureBook.
        expected_positions``: book position + reported-but-unapplied trades)."""
        st = self._book.positions.get(exchange_id)
        q, c = (st.qty, st.cost) if st is not None else (0.0, 0.0)
        for e in self._book.orders.values():
            if e.exchange_id == exchange_id and e.pending_traded > EPS:
                q, c, _, _ = apply_buy(q, c, e.side, e.pending_traded, e.price)
        return c if abs(q) > EPS else 0.0

    def _cost_check(self, d: Drift, cover: dict[uuid.UUID, tuple[Any, float]]
                    ) -> str | None:
        """Is SIG's cost change consistent with OUR covering orders having filled the
        gap? (Auto-cancel fact, Nate 10-02: when a catch fills SIG cancels the orders it
        can no longer fund, so many orders vanish from REST after a catch -- mostly
        cancelled, not filled -- and own-order coverage is easily inflated.) Simulate
        buying |gap| of the orders' canonical side at their lowest and highest canonical
        limit price from OUR (qty, cost); SIG's cost basis must lie in that range +/-
        ``cost_check_tol`` per share of the gap. Returns why it is NOT consistent, or
        None (consistent, or check off / costs unknown)."""
        tol = self.cost_check_tol
        if tol is None or d.ours_cost is None or d.sig_cost is None or not cover:
            return None
        need = abs(d.sig - d.ours)
        if need <= EPS:
            return None
        sides = {e.side for e, _ in cover.values()}
        if len(sides) != 1:
            return None  # cannot happen (_coverage filters by direction)
        side = sides.pop()
        prices = [float(e.price) for e, _ in cover.values()]
        lo, hi = min(prices), max(prices)
        _, c_lo, _, _ = apply_buy(d.ours, d.ours_cost, side, need, lo)
        _, c_hi, _, _ = apply_buy(d.ours, d.ours_cost, side, need, hi)
        lo_c, hi_c = min(c_lo, c_hi), max(c_lo, c_hi)
        slack = tol * need
        if lo_c - slack - EPS <= d.sig_cost <= hi_c + slack + EPS:
            return None
        # Implied average price of the gap (meaningful when no netting happened).
        implied = (d.sig_cost - d.ours_cost) / need
        return (f"SIG cost {d.sig_cost:,.2f} vs ours {d.ours_cost:,.2f}: the gap of "
                f"{need:g} {side.value.upper()} implies {implied:.3f}/share, our covering "
                f"orders' prices are {lo:.3f}-{hi:.3f} (expected cost "
                f"{lo_c:,.2f}-{hi_c:,.2f} +/- {slack:,.2f})")

    def _signed(self, f: Fill) -> float:
        """Signed (+YES/-NO) effect of a REST fill on OUR position: by the order's
        canonical buy side if the order is ours (a SELL of NO is +qty), by a compatible
        in-flight order's side if the ack is pending, else by ``fill.side``."""
        side = self._book.order_buy_side(f.order_id)
        if side is None:
            for e in self._owners(f.exchange_id):
                if _side_compatible(e, f):
                    side = e.side
                    break
        if side is None:
            for i in self.inherited():
                if i.fill_compatible(f):
                    side = i.buy_side
                    break
        if side is None:
            return _signed(f)
        return float(f.quantity) * (1.0 if side is Side.YES else -1.0)

    def _owners(self, exchange_id: str) -> list[Any]:
        """Our orders on ``exchange_id`` that may own a fill whose order id is unknown:
        in-flight (ack pending) entries, then entries dropped without an order id in the
        last ``UNACKED_KEEP_S`` (ack never arrived / executor gave up)."""
        live = [e for e in self._book.open_entries()
                if e.order_id is None and not e.paper and e.exchange_id == exchange_id
                and e.status in _INFLIGHT]
        return [*live, *self._book.recent_unacked(exchange_id)]

    def _coverage(self, d: Drift, res: ReconResult) -> dict[uuid.UUID, tuple[Any, float]]:
        """OUR orders on the exchange whose fills (not yet applied by the book) could
        move our position toward SIG's: key -> (entry, quantity it can still explain)."""
        gap = d.sig - d.ours
        out: dict[uuid.UUID, tuple[Any, float]] = {}
        state = self._deferred.get(d.exchange_id)
        if state is not None:
            out.update(state.orders)
        cands = [*self._book.open_entries(), *res.vanished,
                 *self._book.recent_unacked(d.exchange_id),
                 *self._book.recent_closed(d.exchange_id)]
        for e in cands:
            if e.paper or e.exchange_id != d.exchange_id:
                continue
            if e.order_id is None:
                if e.key in self._book.orders and e.status not in _INFLIGHT:
                    continue
                cap = float(e.quantity)
            else:
                # What SIG may have filled without us knowing: all but what we applied
                # and what still rests (``remaining`` is REST's size, 0 once closed).
                cap = float(e.quantity) - float(e.traded_applied) - (
                    float(e.remaining) if e.open else 0.0)
            if cap > EPS:
                out[e.key] = (e, cap)
        return {k: (e, cap) for k, (e, cap) in out.items()
                if (1.0 if e.side is Side.YES else -1.0) * gap > 0}

    async def _try_defer(self, d: Drift, res: ReconResult, why: str) -> bool:
        """Defer drift ``d`` (see module doc) if our own orders can cover the gap and
        the consecutive-run budget is not used up. False: normal kill path."""
        cover = self._coverage(d, res)
        tol = self.drift_frac * max(abs(d.ours), abs(d.sig))
        need = abs(d.sig - d.ours)
        have = sum(cap for _, cap in cover.values())
        if not cover or have + tol + EPS < need:
            log.warning("recon.drift_not_deferrable", exchange_id=d.exchange_id,
                        ours=d.ours, sig=d.sig, own_orders=len(cover), coverable=have,
                        why=why)
            return False
        state = self._deferred.setdefault(d.exchange_id, _Deferral())
        first = False
        if d.exchange_id not in self._run_deferred:
            if state.count >= self.defer_max_runs:
                log.warning("recon.drift_defer_exhausted", exchange_id=d.exchange_id,
                            ours=d.ours, sig=d.sig, consecutive=state.count, why=why)
                return False
            state.count += 1
            first = state.count == 1
            self._run_deferred.add(d.exchange_id)
        state.orders.update(cover)
        ids = [e.order_id or f"key:{e.key}" for e, _ in cover.values()]
        res.deferred.append(d)
        self._book.drift_deferred.add(d.exchange_id)
        log.warning("recon.drift_deferred", exchange_id=d.exchange_id, ours=d.ours,
                    sig=d.sig, orders=ids, coverable=have, consecutive=state.count,
                    max_runs=self.defer_max_runs, why=why)
        if first:
            await self._alert_once(
                AlertLevel.WARN, "Position drift not judged yet (SIG fills read failed)",
                f"{d.exchange_id} ours={d.ours:g} sig={d.sig:g}; our own order(s) "
                f"{', '.join(ids[:5])} can explain it but SIG's fills could not be read. "
                f"No kill, position not adopted, recycler paused on this exchange; "
                f"re-checked next run (kill after {self.defer_max_runs} failed runs).",
                f"defer:{d.exchange_id}")
        return True

    def _attribute(self, fills: list[Fill]) -> list[tuple[Fill, uuid.UUID | None]] | None:
        """Map every fill to one of OUR orders, or return None. Known order ids map to
        ``None`` (nothing to bind); fills of an in-flight order (ack pending, no order id
        yet) map to that entry's key."""
        out: list[tuple[Fill, uuid.UUID | None]] = []
        used: dict[uuid.UUID, float] = {}
        bound: dict[str, uuid.UUID] = {}
        for f in fills:
            oid = f.order_id
            if oid is None:
                return None
            if self._book.entry_by_order_id(oid) is not None or self._book.was_ours(oid):
                out.append((f, None))
                continue
            if oid in bound:
                key = bound[oid]
                used[key] = used.get(key, 0.0) + float(f.quantity)
                out.append((f, key))
                continue
            cand = None
            skew = timedelta(seconds=EXPLAIN_TIME_SKEW_S)
            for e in self._owners(f.exchange_id):
                # (An order cannot fill after it expired: an expired record of ours
                # cannot claim a later fill.)
                if (_side_compatible(e, f)
                        and _canonical_rel_price(e, f) <= e.price + 1e-6
                        and used.get(e.key, 0.0) + float(f.quantity) <= e.quantity + EPS
                        and (e.created_at is None or e.created_at <= f.executed_at + skew)
                        and (e.expiration is None or id(f) in self._time_unknown
                             or f.executed_at <= e.expiration + skew)):
                    cand = e
                    break
            if cand is None:
                inh = self._attribute_inherited(f, used)
                if inh is None:
                    return None
                used[inh.key] = used.get(inh.key, 0.0) + float(f.quantity)
                bound[oid] = inh.key
                out.append((f, inh.key))
                continue
            used[cand.key] = used.get(cand.key, 0.0) + float(f.quantity)
            bound[oid] = cand.key
            out.append((f, cand.key))
        return out

    def _parked_candidates(self, exchange_id: str, rest: list[Fill]) -> list[Fill]:
        """Realtime fills parked with an unknown order id on ``exchange_id`` (not known
        to the book, no REST copy among ``rest``), as Fills. Without a side in the raw
        fill, the side is that of the single order of ours it can belong to."""
        self._time_unknown = set()
        if self._parked_source is None:
            return []
        try:
            items = list(self._parked_source())
        except Exception as exc:
            log.warning("recon.parked_source_failed", error=exc.__class__.__name__)
            return []
        rest_pieces = {(f.order_id, round(float(f.quantity), 4)) for f in rest}
        owners = self._owners(exchange_id)
        out: list[Fill] = []
        for raw, received_at in items:
            try:
                if str(raw.get("exchangeId")) != exchange_id or raw.get("orderId") is None:
                    continue
                oid = str(raw["orderId"])
                if self._book.order_buy_side(oid) is not None \
                        or (oid, round(abs(float(raw["quantity"])), 4)) in rest_pieces:
                    continue
                stamped = bool(raw.get("executedAt") or raw.get("filledAt"))
                if not stamped:
                    raw = {**raw, "executedAt": received_at.isoformat()}
                side = rt_fill_side(raw, None)
                if side is None:
                    sides = set()
                    for e in owners:
                        s = e.order_side or e.side
                        probe = rt_parse_fill(raw, s)
                        if (_canonical_rel_price(e, probe) <= e.price + 1e-6
                                and probe.quantity <= e.quantity + EPS):
                            sides.add(s)
                    if len(sides) != 1:
                        continue
                    side = sides.pop()
                fill = rt_parse_fill(raw, side)
                if not stamped:
                    self._time_unknown.add(id(fill))
                out.append(fill)
            except (KeyError, ValueError, TypeError) as exc:
                log.warning("recon.parked_fill_unparseable", error=exc.__class__.__name__)
        return out

    def _attribute_inherited(self, f: Fill, used: dict[uuid.UUID, float]
                             ) -> InheritedOrder | None:
        """An inherited order (previous process) that can own REST fill ``f``."""
        q = float(f.quantity)
        for i in self.inherited():
            rel = f.price if i.buy_side is Side.YES else 1.0 - f.price
            if (i.fill_compatible(f) and rel <= i.buy_price + 1e-6
                    and used.get(i.key, 0.0) + q <= i.capacity + EPS
                    and i.created_at <= f.executed_at
                    + timedelta(seconds=EXPLAIN_TIME_SKEW_S)):
                return i
        return None

    async def _explain_drift(self, res: ReconResult) -> None:
        """Drop from ``res.drift`` every drift fully explained by our own fills that the
        book never applied (see module docstring); apply those fills (forced, so order
        and ledger accounting catch up) before REST is adopted."""
        get_fills = getattr(self._reader, "get_fills", None)
        if not res.drift or (get_fills is None and not self.inherited()
                             and self._parked_source is None):
            return
        remaining: list[Drift] = []
        for d in res.drift:
            fills: list[Fill] = []
            if get_fills is not None:
                try:
                    fills = await get_fills(exchange_id=d.exchange_id)
                except Exception as exc:
                    log.warning("recon.explain_fetch_failed", exchange_id=d.exchange_id,
                                error=exc.__class__.__name__)
                    if not await self._explain_inherited_only(d, res) \
                            and not await self._try_defer(d, res, "fills_read_failed"):
                        remaining.append(d)
                    continue
            rest = [f for f in fills if f.exchange_id == d.exchange_id
                    and not self._book.fill_applied(f)]
            parked = [f for f in self._parked_candidates(d.exchange_id, rest)
                      if not self._book.fill_applied(f)]
            cands = sorted([*rest, *parked],
                           key=lambda f: f.executed_at, reverse=True)[:EXPLAIN_MAX_FILLS]
            match: list[tuple[Fill, uuid.UUID | None]] | None = None
            for n in range(1, len(cands) + 1):
                for combo in itertools.combinations(cands, n):
                    q = d.ours + sum(self._signed(f) for f in combo)
                    if Drift(d.exchange_id, q, d.sig).frac > self.drift_frac + EPS:
                        continue
                    match = self._attribute(sorted(combo, key=lambda f: f.executed_at))
                    if match is not None:
                        break
                if match is not None:
                    break
            if match is None:
                if await self._explain_inherited_only(d, res):
                    continue
                if await self._explain_own_orders_only(d, res, [*rest, *parked]):
                    continue
                log.warning("recon.drift_unexplained", exchange_id=d.exchange_id,
                            ours=d.ours, sig=d.sig, candidates=len(cands),
                            parked=len(parked),
                            owners=len(self._owners(d.exchange_id)))
                remaining.append(d)
                continue
            inherited_used = False
            revived: set[uuid.UUID] = set()
            for f, key in match:
                inh = self._inherited.get(key) if key is not None else None
                if inh is not None:
                    # Previous process's order: the book has no entry for it (and a
                    # SELL's direction would be guessed wrong), so the fill is not applied;
                    # REST positions are adopted right after this.
                    inherited_used = True
                    res.inherited_pending[inh.key] = (
                        res.inherited_pending.get(inh.key, 0.0) + float(f.quantity))
                    continue
                if key is not None and f.order_id is not None \
                        and self._book.entry_by_order_id(f.order_id) is None:
                    if key not in self._book.orders:
                        # Dropped without an order id (ack never arrived): revive it.
                        if self._book.revive_unacked(key, f.order_id) is not None:
                            revived.add(key)
                    else:
                        self._book.bind_order_id(key, f.order_id)
                self._book.apply_fill(f, force=True)
            desc = ", ".join(
                f"order {f.order_id} {f.side.value.upper()} {f.quantity:g}@{f.price:g}"
                + (" (before the restart)" if k in self._inherited
                   else " (ack never arrived)" if k in revived
                   else " (ack pending)" if k is not None else "")
                + (" [realtime, parked]" if f.origin == "realtime" else "")
                for f, k in match)
            res.corrected.append(d.exchange_id)
            log.warning("recon.drift_explained", exchange_id=d.exchange_id, ours=d.ours,
                        sig=d.sig, fills=desc, inherited=inherited_used)
            if inherited_used:
                res.inherited_explained.append(d.exchange_id)
                await self._alert_once(
                    AlertLevel.WARN,
                    "Position corrected from SIG (order from before the restart filled late)",
                    f"{d.exchange_id} ours={d.ours:g} sig={d.sig:g}; explained by fills: "
                    f"{desc}. Adopted SIG positions; no kill.", f"inh:{d.exchange_id}")
            else:
                await self._alert(
                    AlertLevel.WARN, "Position corrected from SIG (our own fill arrived late)",
                    f"{d.exchange_id} ours={d.ours:g} sig={d.sig:g}; explained by our fills: "
                    f"{desc}. Adopted SIG positions; no kill.")
        res.drift = remaining

    async def _explain_own_orders_only(self, d: Drift, res: ReconResult,
                                       unexplained: list[Fill]) -> bool:
        """SIG's fills read SUCCEEDED but holds no fills that explain ``d`` (incident
        2026-10-02 18:53 ET, 963: SIG's fills list was still missing our fills 90 min
        later). Explain it by our OWN orders on the exchange -- open, just vanished from
        REST, dropped unacked, or closed with an order id in the last
        ``RECENT_CLOSED_KEEP_S`` -- if the gap is in their direction and no larger than
        what they could have filled (+ the drift tolerance). Same coverage rule as a
        deferral, but SIG's own positions read is then adopted with a WARN; each closed
        order explains once. A gap our orders cannot cover keeps the kill, and so does
        ANY not-applied SIG fill on the exchange executed while those orders lived (SIG
        did report something there, and it did not match our orders); fills from more
        than ``OWN_ORDERS_HISTORY_S`` before the oldest covering order are history."""
        cover = self._coverage(d, res)
        tol = self.drift_frac * max(abs(d.ours), abs(d.sig))
        need = abs(d.sig - d.ours)
        have = sum(cap for _, cap in cover.values())
        if not cover or have + tol + EPS < need:
            return False
        born = [e.created_at for e, _ in cover.values()]
        if None in born:
            if unexplained:
                return False
        else:
            # A fill from shortly before our oldest covering order is evidence too (1021:
            # a fill 60 s before the order existed); older ones are history (e.g. fills
            # of an earlier process this book never applied).
            since = min(b for b in born if b is not None) - timedelta(
                seconds=OWN_ORDERS_HISTORY_S)
            if any(f.executed_at >= since for f in unexplained):
                return False
        why = self._cost_check(d, cover)
        if why is not None:
            res.cost_inconsistent[d.exchange_id] = why
            log.warning("recon.own_orders_cost_inconsistent", exchange_id=d.exchange_id,
                        ours=d.ours, sig=d.sig, ours_cost=d.ours_cost, sig_cost=d.sig_cost,
                        orders=[e.order_id or f"key:{e.key}" for e, _ in cover.values()],
                        why=why)
            return False
        res.own_closed_used.extend(e.order_id for e, _ in cover.values()
                                   if e.order_id is not None)
        ids = [e.order_id or f"key:{e.key}" for e, _ in cover.values()]
        res.corrected.append(d.exchange_id)
        log.warning("recon.drift_explained_own_orders", exchange_id=d.exchange_id,
                    ours=d.ours, sig=d.sig, orders=ids, coverable=have,
                    older_unexplained_fills=len(unexplained))
        await self._alert_once(
            AlertLevel.WARN,
            "Position corrected from SIG (our own orders; SIG's fills list lags)",
            f"{d.exchange_id} ours={d.ours:g} sig={d.sig:g}; SIG's fills list does not "
            f"show it yet, but our own order(s) {', '.join(ids[:8])} can explain "
            f"{have:g}. Adopted SIG positions; no kill.", f"own:{d.exchange_id}")
        return True

    async def _explain_inherited_only(self, d: Drift, res: ReconResult) -> bool:
        """No fill evidence: explain ``d`` by inherited orders' direction and size."""
        use = self._explain_by_inherited(d, res)
        if use is None:
            return False
        for i, q in use:
            res.inherited_pending[i.key] = res.inherited_pending.get(i.key, 0.0) + q
        desc = "; ".join(f"{i.describe()} (used {q:g})" for i, q in use)
        res.corrected.append(d.exchange_id)
        res.inherited_explained.append(d.exchange_id)
        log.warning("recon.drift_explained_inherited", exchange_id=d.exchange_id,
                    ours=d.ours, sig=d.sig, orders=desc)
        await self._alert_once(
            AlertLevel.WARN,
            "Position corrected from SIG (order from before the restart filled late)",
            f"{d.exchange_id} ours={d.ours:g} sig={d.sig:g}; explained by order(s) sent "
            f"before the restart: {desc}. Adopted SIG positions; no kill.",
            f"inh:{d.exchange_id}")
        return True

    def _quarantine_blocker(self, res: ReconResult, confirmed: bool) -> str | None:
        """Why the confirmed drift in ``res`` must engage the GLOBAL kill instead of a
        per-exchange quarantine, or None (quarantine). Kill: ROLLBACK switch, any unknown
        open order (someone else may be trading our account), the confirm read failed
        (no fresh positions), or drift on more than ``quarantine_max_exchanges``
        exchanges at once (a systemic problem, not a late fill)."""
        if not res.drift:
            return "no drift" if res.unknown_orders else None
        if self.drift_action != "quarantine":
            return "recon_drift_action=kill"
        if res.unknown_orders:
            return "unknown open orders"
        if not confirmed:
            return "confirm read failed (no fresh positions)"
        if len(res.drift) > self.quarantine_max_exchanges:
            return (f"drift on {len(res.drift)} exchanges > "
                    f"{self.quarantine_max_exchanges}")
        now = self._clock.now()
        q = self._book.quarantine
        again = [d.exchange_id for d in res.drift if q.active(d.exchange_id, now)]
        if self.requarantine_kill and again:
            return f"new drift on already-quarantined exchange(s) {', '.join(again)}"
        window = timedelta(seconds=self.quarantine_window_s)
        recent = q.distinct_since(now - window) | {d.exchange_id for d in res.drift}
        if len(recent) > self.quarantine_max_per_hour:
            return (f"{len(recent)} exchanges quarantined within "
                    f"{self.quarantine_window_s / 60:g} min > {self.quarantine_max_per_hour}")
        value = sum(self._drift_value(d) for d in res.drift)
        try:
            bankroll = self._book.bankroll()
        except Exception:  # unknown bankroll: this bound is skipped (logged)
            log.exception("recon.bankroll_failed")
            bankroll = None
        if bankroll is None or bankroll <= 0:
            log.warning("recon.quarantine_value_unchecked", drift_value=round(value, 2))
        elif value > self.quarantine_max_bankroll_frac * bankroll:
            return (f"drift worth {value:,.0f} > {self.quarantine_max_bankroll_frac:g} x "
                    f"bankroll {bankroll:,.0f}")
        return None

    @staticmethod
    def _drift_value(d: Drift) -> float:
        """|gap| x per-share price: SIG's average cost there, else ours, else $1 (a
        share's maximum value: conservative)."""
        gap = abs(d.ours - d.sig)
        for qty, cost in ((d.sig, d.sig_cost), (d.ours, d.ours_cost)):
            if cost is not None and abs(qty) > EPS and cost > EPS:
                return gap * min(1.0, cost / abs(qty))
        return gap

    async def _quarantine(self, res: ReconResult) -> None:
        """Quarantine every drifting exchange (risk/quarantine.py): SIG's positions are
        adopted by the caller (not kept), new opening orders there are blocked for
        ``quarantine_s``, closing orders still pass; CRITICAL alert; no global kill."""
        now = self._clock.now()
        lines = []
        for d in res.drift:
            why = res.cost_inconsistent.get(d.exchange_id) or "drift not explained"
            self._book.quarantine.add(d.exchange_id, now, self.quarantine_s, why,
                                      ours=d.ours, sig=d.sig)
            lines.append(f"{d.exchange_id} ours={d.ours:g} sig={d.sig:g} ({why})")
            log.critical("recon.drift_quarantined", exchange_id=d.exchange_id,
                         ours=d.ours, sig=d.sig, ours_cost=d.ours_cost, sig_cost=d.sig_cost,
                         why=why, quarantine_s=self.quarantine_s)
        res.quarantined = list(res.drift)
        res.drift = []
        if self._bus is not None:
            # Bots cancel their RESTING opening orders there (they could keep filling).
            for d in res.quarantined:
                e = self._book.quarantine.active(d.exchange_id, now)
                if e is not None:
                    await self._bus.publish(QuarantineEvent(
                        exchange_id=d.exchange_id, until=e.until, reason=e.reason))
        await self._alert(
            AlertLevel.CRITICAL, "Position drift: exchange(s) QUARANTINED (no kill)",
            "; ".join(lines) + f". Adopted SIG's positions. No new opening orders on "
            f"{'this exchange' if len(lines) == 1 else 'these exchanges'} for "
            f"{self.quarantine_s / 60:g} min; closing orders (recycler) still allowed; "
            "everything else keeps trading. Check the fills on SIG.")

    async def run(self, trigger: str = "timer", *, bootstrap: bool = False) -> ReconResult:
        async with self._lock:
            return await self._run(trigger, bootstrap)

    async def _run(self, trigger: str, bootstrap: bool) -> ReconResult:
        self._run_alerts = set()
        self._run_deferred = set()
        res = ReconResult(trigger=trigger, ts=self._clock.now())
        try:
            positions, orders, as_of = await self._fetch()
        except Exception as exc:
            res.ok = False
            res.error = f"{exc.__class__.__name__}: {exc}"
            await self._alert(AlertLevel.WARN, "Reconciliation failed",
                              f"could not read SIG positions/orders ({res.error})")
            await self._record(res)
            return res
        self._match_orders(orders, as_of, bootstrap, res)
        self._compare_positions(positions, res)
        if not bootstrap:
            await self._explain_drift(res)
        if not bootstrap and (res.drift or res.unknown_orders):
            # Confirm with fresh data before pulling the trigger.
            confirmed = True
            await self._sleep(self.confirm_delay_s)
            try:
                positions, orders, as_of = await self._fetch()
                confirm = ReconResult(trigger=trigger, ts=self._clock.now())
                confirm.resolved_unknown = res.resolved_unknown
                confirm.closed_orders = res.closed_orders
                confirm.corrected = res.corrected
                confirm.inherited_adopted = res.inherited_adopted
                confirm.inherited_explained = res.inherited_explained
                confirm.revived_orders = res.revived_orders
                confirm.vanished = res.vanished
                self._match_orders(orders, as_of, False, confirm)
                self._compare_positions(positions, confirm)
                await self._explain_drift(confirm)
                res = confirm
            except Exception as exc:
                log.warning("recon.confirm_fetch_failed", error=exc.__class__.__name__)
                confirmed = False
                # No fresh data: a drift our own orders can cover is deferred, not
                # killed on the stale first pass; anything else kills as before.
                res.drift = [d for d in res.drift
                             if not await self._try_defer(d, res, "confirm_read_failed")]
            if res.drift or res.unknown_orders:
                res.kill_why = self._quarantine_blocker(res, confirmed)
                if res.kill_why is None:
                    await self._quarantine(res)
            if res.drift or res.unknown_orders:
                if res.drift:
                    log.critical("recon.drift_kill", why=res.kill_why,
                                 exchanges=[d.exchange_id for d in res.drift])
                parts = []
                if res.drift:
                    parts.append("position drift > 2%: " + ", ".join(
                        f"{d.exchange_id} ours={d.ours:g} sig={d.sig:g}" for d in res.drift[:10]))
                if res.unknown_orders:
                    parts.append("unknown open orders: " + ", ".join(res.unknown_orders[:10]))
                if res.drift and self.drift_action == "quarantine" and res.kill_why:
                    parts.append(f"not quarantined: {res.kill_why}")
                self._kill.trigger("reconciliation: " + "; ".join(parts), "auto:reconciliation")
                res.killed = True
        res.ok = not (res.drift or res.unknown_orders or res.quarantined)
        if not res.killed:  # each closed order explains drift once
            for oid in res.own_closed_used:
                self._book.consume_recent_closed(oid)
        for k, q in res.inherited_pending.items():
            if k in self._inherited:  # each inherited quantity explains drift once
                self._inherited[k].used += q
        keep = {d.exchange_id for d in res.deferred} if not res.killed else set()
        if res.killed:
            res.deferred = []
        self._deferred = {k: v for k, v in self._deferred.items() if k in keep}
        self._book.drift_deferred = set(keep)
        self._book.load_positions(positions, as_of, keep=keep)
        self._book.sweep()  # drop expired/closed entries (spend moves to the ledger)
        await self._close_stale_rows(res, as_of, bootstrap)
        if res.inherited_adopted:
            await self._alert(AlertLevel.WARN, "Re-adopted an order from before the restart",
                              "sent by the previous process, seen open on SIG: "
                              + ", ".join(res.inherited_adopted[:10]) + ". No kill.")
        if res.revived_orders:
            await self._alert(AlertLevel.WARN, "Re-adopted our own order (ack never arrived)",
                              "dropped as unacked/unknown, seen open on SIG: "
                              + ", ".join(res.revived_orders[:10]) + ". No kill.")
        if res.reopened:
            await self._alert(AlertLevel.WARN, "Reconciliation re-adopted our own orders",
                              "closed too early (REST lag?), seen open again: "
                              + ", ".join(res.reopened[:10]))
        quarantined = {d.exchange_id for d in res.quarantined}
        other = [d for d in res.discrepancies
                 if d.exchange_id not in res.corrected and d.exchange_id not in keep
                 and d.exchange_id not in quarantined]
        if other and not res.killed:
            await self._alert(AlertLevel.WARN, "Reconciliation discrepancy (adopted SIG)",
                              ", ".join(f"{d.exchange_id} ours={d.ours:g} sig={d.sig:g}"
                                        for d in other[:10]))
        self.last_run = res.ts
        if trigger == "timer":
            self.last_timer_run = res.ts
        self.last_result = res
        await self._record(res)
        return res

    async def _close_stale_rows(self, res: ReconResult, as_of: datetime,
                                bootstrap: bool) -> None:
        """Mark ``orders`` rows the book no longer tracks as closed (see module doc)."""
        if not self.owns_orders or self._storage is None:
            return
        close = getattr(self._storage, "close_stale_orders", None)
        if close is None:
            return
        keep = [e.key for e in self._book.open_entries()]
        before = as_of if bootstrap else as_of - timedelta(seconds=self.rest_lag_s)
        reason = "stale_startup" if bootstrap else "recon_not_live"
        active = {i.key for i in self.inherited()}
        expired = [k for k in self._inherited if k not in active]
        try:
            # Inherited rows (previous process, outcome unknown) stay open while active;
            # expired ones are closed by the second call with their own reason.
            res.stale_rows_closed = int(await close(keep=[*keep, *self._inherited],
                                                    created_before=before,
                                                    reason=reason, now=as_of))
            if expired:
                res.stale_rows_closed += int(await close(
                    keep=[*keep, *active], created_before=before,
                    reason=INHERITED_REASON, now=as_of))
                for k in expired:
                    del self._inherited[k]
        except Exception as exc:  # bookkeeping only: never fail the run over it
            log.warning("recon.close_stale_rows_failed", error=f"{type(exc).__name__}: {exc}")
            return
        if res.stale_rows_closed:
            log.info("recon.stale_rows_closed", n=res.stale_rows_closed, reason=reason)

    async def _record(self, res: ReconResult) -> None:
        if self._storage is None:
            return
        drift: list[dict[str, Any]] = [
            {"exchange_id": d.exchange_id, "ours": d.ours, "sig": d.sig, "frac": d.frac}
            for d in res.discrepancies
        ]
        detail = (f"error={res.error}" if res.error else
                  f"unknown_orders={res.unknown_orders} resolved={len(res.resolved_unknown)} "
                  f"closed={len(res.closed_orders)} killed={res.killed}"
                  + (f" corrected_late_fill={res.corrected}" if res.corrected else "")
                  + (f" inherited_explained={res.inherited_explained}"
                     if res.inherited_explained else "")
                  + (f" inherited_adopted={res.inherited_adopted}"
                     if res.inherited_adopted else "")
                  + (f" deferred={[d.exchange_id for d in res.deferred]}"
                     if res.deferred else "")
                  + (f" quarantined={[d.exchange_id for d in res.quarantined]}"
                     if res.quarantined else "")
                  + (f" cost_inconsistent={sorted(res.cost_inconsistent)}"
                     if res.cost_inconsistent else "")
                  + (f" stale_rows_closed={res.stale_rows_closed}"
                     if res.stale_rows_closed else ""))
        max_frac = max((d.frac for d in res.discrepancies), default=0.0)
        try:
            rec = getattr(self._storage, "record_reconciliation", None)
            if rec is not None:
                await rec(trigger=res.trigger, ok=res.ok, positions_checked=res.positions_checked,
                          orders_checked=res.orders_checked, max_drift_frac=max_frac,
                          drift=drift, detail=detail, ts=res.ts)
            else:
                await self._storage.record_api_call({
                    "service": "internal", "method": "RECON", "path": "reconciliation_run",
                    "ts": res.ts, "request": {"trigger": res.trigger, "ok": res.ok,
                                              "drift": drift, "detail": detail}})
        except Exception:
            log.exception("recon.record_failed")

    async def loop(self, interval_s: float = 300.0) -> None:
        while True:
            await self._sleep(interval_s)
            try:
                await self.run("timer")
            except Exception:
                log.exception("recon.loop_error")

    async def follow_resyncs(self, sub: Subscription) -> None:
        """Run after every account-level ``ResyncRequired`` (``market_id is None`` or a
        reason starting with ``account_``), coalesced to one run per ``min_interval_s``."""
        while True:
            event = await sub.get()
            if not isinstance(event, ResyncRequired):
                continue
            # Per-market book gaps/expiries are handled by the book cache; we only care
            # about account-level resyncs (user channel gaps, reconnects).
            if event.market_id is not None and not event.reason.startswith("account_"):
                continue
            gap = (max(self.min_interval_s, self.triggered_min_interval_s)
                   if event.reason in self.triggered_reasons else self.min_interval_s)
            if self.last_run is not None:
                since = (self._clock.now() - self.last_run).total_seconds()
                if since < gap:
                    await self._sleep(gap - since)
            while sub.get_nowait() is not None:  # coalesce the burst
                pass
            try:
                await self.run(f"resync:{event.reason}")
            except Exception:
                log.exception("recon.resync_error")
