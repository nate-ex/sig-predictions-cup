"""Paper election-night rehearsal: replay a historical night through the FULL stack.

    NYT replay snapshots -> SnapshotGuard -> RaceModel (+ national swing)
      -> ElectionFvBridge (blend with a simulated Kalshi/Polymarket FV)
      -> ElectionSweepBot -> RiskGatedExecutor -> RiskManager -> Executor (PAPER, no clients)
      -> simulated fills against a simulated SIG book -> settlement on the real winner

Nothing here can place a real order: the risk config is forced to ``ExecMode.PAPER``
with no live strategies, the executor has NO write clients, and the bot raises if a
decision ever comes back non-paper.

The big assumption: what SIG prices look like on the night
----------------------------------------------------------
We have no historical SIG books. The simulated SIG mid for "D wins" comes from one of
three crowd models, LAGGED by ``lag_min`` (SIG students react slower than Kalshi):

- ``headline``: the crowd extrapolates the CURRENT margin ("R +5 with 60% in"):
  P(D) = Phi(m_now / sd(c)), sd = sqrt((20 (1 - c))^2 + 1.5^2), blended from the
  pre-election prior over the first 20% counted. It sees the raw (unguarded) feed.
- ``sharp``: the crowd runs our model WITHOUT the late-count lean (same prior, same
  national factor). In 2024 this variant beat our full model, so it is the adversarial
  case: when it is right and we are not, we lose.
- ``latency``: the crowd IS our full model, just ``lag_min`` late. Measures pure speed.

The simulated external venue (Kalshi/Polymarket proxy) is the SAME crowd model without
the lag (venues lead SIG). The bridge blends it with the results model by counted share.
The book is ``mid +/- half_spread`` on tick with ``depth`` shares at each of
``levels`` levels, one tick apart. After a hit, the bot's per-exchange cooldown equals
the book refresh time, so each book is taken at most once per refresh.

Universe (no look-ahead): every Senate and Governor race with a D and an R; House races
with a pre-election prior within ``house_prior_band`` points (2020: 538 deluxe), or, if
there is no House prior (2024), whose same-numbered district was within
``house_proxy_band`` points in 2020 (a redistricting-noisy proxy for "SIG lists it").
"""

from __future__ import annotations

import asyncio
import math
import statistics
import tempfile
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import NormalDist

from sigcup.core.clock import FakeClock
from sigcup.core.config import RiskLimits
from sigcup.core.models import (
    BookLevel,
    ExecMode,
    FairValue,
    MappingRow,
    MappingStatus,
    Office,
    OrderBook,
    Party,
    Position,
    RaceKey,
    Side,
    Speed,
    round_to_tick,
)
from sigcup.data.storage import MemoryStorage
from sigcup.election.fv_bridge import BridgeParams, ElectionFvBridge, ResultsQuality
from sigcup.election.model import MAJORITY_RULES, ModelConfig, PreElectionPrior, RaceModel
from sigcup.election.paper_bot import ElectionSweepBot, SweepConfig
from sigcup.election.priors import NYT_TIMESERIES, REPO_ROOT, build_priors, load_nyt_timeseries
from sigcup.election.replay import (
    ELECTION_DAY,
    ET,
    ReplayRace,
    SwingTimeline,
    _res,
    _zero_lean,
    build_swing_timeline,
    load_pre_election_priors,
    load_replay_races,
)
from sigcup.execution.executor import Executor
from sigcup.risk.exposure import ExposureBook
from sigcup.risk.gateway import RiskGatedExecutor
from sigcup.risk.limits import DEFAULT_STRATEGIES, RiskConfig, StrategyConfig
from sigcup.risk.manager import RiskManager
from sigcup.risk.state import Ledger, RiskState

_N = NormalDist()
SCENARIOS = ("headline", "sharp", "latency")


# --------------------------------------------------------------------------------------
# Small providers
# --------------------------------------------------------------------------------------


class StaticMapping:
    """In-memory ``MappingProvider``."""

    def __init__(self, rows: Sequence[MappingRow]) -> None:
        self._rows = {r.sig_exchange_id: r for r in rows}

    def get(self, exchange_id: str) -> MappingRow | None:
        return self._rows.get(exchange_id)

    def is_verified(self, exchange_id: str) -> bool:
        r = self._rows.get(exchange_id)
        return r is not None and r.tradable

    def party(self, exchange_id: str) -> Party | None:
        r = self._rows.get(exchange_id)
        return r.party if r is not None else None

    def rows(self) -> Sequence[MappingRow]:
        return list(self._rows.values())


class DictFV:
    """``FairValueProvider`` over a dict (the simulated external venue)."""

    def __init__(self) -> None:
        self.values: dict[str, FairValue] = {}

    def get(self, exchange_id: str) -> FairValue | None:
        return self.values.get(exchange_id)


class DictBooks:
    """``BookProvider`` over a dict (the simulated SIG books)."""

    def __init__(self) -> None:
        self.books: dict[str, OrderBook] = {}

    def get(self, exchange_id: str) -> OrderBook | None:
        return self.books.get(exchange_id)


# --------------------------------------------------------------------------------------
# Config / results
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PaperReplayConfig:
    scenario: str = "headline"
    n_sources: int = 1  # 1 = strict single-feed rule; 2 = assume a 2nd feed agrees
    lag_min: float = 10.0
    step_min: float = 5.0
    half_spread: float = 0.02
    depth: float = 1_500.0  # shares per level
    levels: int = 3
    refresh_min: float = 10.0  # book liquidity refresh = bot cooldown
    bankroll: float = 100_000.0
    venue_confidence: float = 0.8
    house_prior_band: float = 10.0
    house_proxy_band: float = 15.0
    ev_noise: float = 0.05
    seed: int = 1
    timeseries: Path = NYT_TIMESERIES  # replayed night (NYT schema; 2022: replay2022.py)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    bridge: BridgeParams = field(default_factory=BridgeParams)


@dataclass
class SimPosition:
    exchange_id: str
    race: RaceKey
    party: str
    side: Side
    qty: float = 0.0
    cost: float = 0.0
    entry_edge_cost: float = 0.0  # sum(edge * cost) at entry, for cost-weighted edge
    first_fill: datetime | None = None

    def wins(self, winner: str) -> bool:
        yes_wins = self.party == winner
        return yes_wins if self.side is Side.YES else not yes_wins


@dataclass
class FillRow:
    t: datetime
    exchange_id: str
    race_label: str
    party: str
    side: Side
    qty: float
    price: float  # side-relative average
    fv: float  # YES terms
    edge: float  # side-relative, at entry
    won: bool | None = None


@dataclass
class PaperReplayResult:
    year: int
    cfg: PaperReplayConfig
    n_races: int
    n_exchanges: int
    n_intents: int = 0
    n_approved: int = 0
    rejections: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)
    fills: list[FillRow] = field(default_factory=list)
    positions: dict[str, SimPosition] = field(default_factory=dict)
    pnl: float = 0.0
    cost: float = 0.0
    peak_cost: float = 0.0
    pnl_by_office: dict[str, float] = field(default_factory=dict)
    pnl_by_window: dict[str, float] = field(default_factory=dict)
    cost_by_window: dict[str, float] = field(default_factory=dict)
    race_pnl: dict[str, float] = field(default_factory=dict)
    paper_modes: set[str] = field(default_factory=set)

    @property
    def roi(self) -> float:
        return self.pnl / self.cost if self.cost > 0 else 0.0

    @property
    def avg_entry_edge(self) -> float:
        c = sum(f.qty * f.price for f in self.fills)
        return sum(f.edge * f.qty * f.price for f in self.fills) / c if c > 0 else 0.0

    @property
    def avg_realized_edge(self) -> float:
        """Cost-weighted (outcome - price) per share, side terms."""
        c = sum(f.qty * f.price for f in self.fills)
        if c <= 0:
            return 0.0
        return sum(((1.0 if f.won else 0.0) - f.price) * f.qty * f.price
                   for f in self.fills) / c

    @property
    def win_rate(self) -> float:
        ps = [p for p in self.positions.values() if p.qty > 0]
        return sum(1 for p in ps if p.cost > 0 and self.race_pnl.get(p.exchange_id, 0) > 0) / len(
            ps) if ps else 0.0


# --------------------------------------------------------------------------------------
# Universe, mapping, crowd
# --------------------------------------------------------------------------------------


def select_universe(
    year: int,
    races: Sequence[ReplayRace],
    pre: dict[RaceKey, PreElectionPrior],
    cfg: PaperReplayConfig,
) -> list[ReplayRace]:
    proxy: dict[tuple[str, int], float] = {}
    if any(rr.race.office is Office.HOUSE and rr.race not in pre for rr in races):
        for (_y, st, off, dist, sp), snaps in load_nyt_timeseries(
            years=[year - 4], include_president=False
        ).items():  # NYT pull (2020) as the proxy source
            if off == "House" and not sp and snaps:
                f = snaps[-1]
                if f.d + f.r > 0:
                    proxy[(st, dist or 1)] = 100.0 * (f.d - f.r) / (f.d + f.r)
    out = []
    for rr in races:
        if rr.race.office is not Office.HOUSE:
            out.append(rr)
            continue
        p = pre.get(rr.race)
        if p is not None:
            if abs(p.margin_d) < cfg.house_prior_band:
                out.append(rr)
        else:
            m = proxy.get((rr.race.state, rr.race.district or 1))
            if m is not None and abs(m) < cfg.house_proxy_band:
                out.append(rr)
    return out


def build_rows(races: Sequence[ReplayRace]) -> tuple[list[MappingRow], dict[str, ReplayRace]]:
    rows: list[MappingRow] = []
    by_ex: dict[str, ReplayRace] = {}
    for i, rr in enumerate(races):
        runoff = (rr.race.state, rr.race.office) in MAJORITY_RULES
        for j, party in enumerate((Party.DEM, Party.REP)):
            ex = str(100_000 + 2 * i + j)
            rows.append(MappingRow(
                sig_market_id=str(50_000 + i), sig_exchange_id=ex,
                title=f"Will the {party.value} win {rr.race.label}?", party=party,
                office=rr.race.office, state=rr.race.state, district=rr.race.district,
                runoff_flag=runoff, status=MappingStatus.VERIFIED,
            ))
            by_ex[ex] = rr
    return rows, by_ex


def headline_p(rr: ReplayRace, i: int | None, p_prior: float) -> float:
    """Naive crowd: extrapolate the current (raw, unguarded) margin."""
    if i is None:
        return p_prior
    s = rr.snaps[i]
    if s.d + s.r < 500:
        return p_prior
    c = min(1.0, s.votes / max(1, rr.expected_total))
    m = 100.0 * (s.d - s.r) / (s.d + s.r)
    sd = math.sqrt((20.0 * (1.0 - c)) ** 2 + 1.5**2)
    a = min(1.0, c / 0.2)
    return (1.0 - a) * p_prior + a * _N.cdf(m / sd)


def make_book(ex: str, market_id: str, mid: float, cfg: PaperReplayConfig, t: datetime
              ) -> OrderBook:
    mid = min(0.99, max(0.01, mid))
    bid0 = round_to_tick(mid - cfg.half_spread, "down")
    ask0 = round_to_tick(mid + cfg.half_spread, "up")
    if ask0 <= bid0:
        ask0 = round_to_tick(bid0 + 0.005, "up")
    bids, asks = [], []
    for k in range(cfg.levels):
        b = round(bid0 - 0.005 * k, 3)
        a = round(ask0 + 0.005 * k, 3)
        if b >= 0.005:
            bids.append(BookLevel(price=b, quantity=cfg.depth))
        if a <= 0.995:
            asks.append(BookLevel(price=a, quantity=cfg.depth))
    return OrderBook(exchange_id=ex, market_id=market_id, bids=bids, asks=asks,
                     received_at=t, origin="mock")


def _window(t: datetime, d0: datetime) -> str:
    et = t.astimezone(ET)
    if et.date() == d0.date():
        return "19-24 ET"
    return "00-06 ET" if et.hour < 6 else "06-12 ET"


# --------------------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------------------


@dataclass
class _Ctx:
    """Shared, scenario-independent inputs for one year (built once, reused)."""

    year: int
    races: list[ReplayRace]
    pre: dict[RaceKey, PreElectionPrior]
    full: RaceModel
    nolean: RaceModel
    swing: SwingTimeline
    grid: list[datetime]
    cutoff: datetime
    prior_p: dict[RaceKey, float]


def build_context(year: int, cfg: PaperReplayConfig) -> _Ctx:
    races_all = load_replay_races(year, path=cfg.timeseries, ev_noise=cfg.ev_noise,
                                  seed=cfg.seed)
    lc = build_priors(load_nyt_timeseries(), exclude_years=[year])
    pre = load_pre_election_priors(year)
    mcfg = ModelConfig()
    full = RaceModel(lc, mcfg)
    nolean = RaceModel(_zero_lean(lc), mcfg)
    d0 = ELECTION_DAY[year]
    start = d0.replace(hour=19).astimezone(UTC)
    cutoff = (d0 + timedelta(days=1)).replace(hour=12).astimezone(UTC)
    step = timedelta(minutes=cfg.step_min)
    grid = []
    t = start
    while t < cutoff:
        grid.append(t)
        t += step
    lag = timedelta(minutes=cfg.lag_min)
    sgrid = sorted({*grid, *(g - lag for g in grid)})
    swing = build_swing_timeline(year, full, races_all, pre, sgrid, ev_noise=cfg.ev_noise,
                                 seed=cfg.seed, path=cfg.timeseries)
    races = select_universe(year, races_all, pre, cfg)
    prior_p = {rr.race: full.project(rr.race, None, pre.get(rr.race), None).p_d for rr in races}
    return _Ctx(year, races, pre, full, nolean, swing, grid, cutoff, prior_p)


def crowd_p(ctx: _Ctx, scenario: str, rr: ReplayRace, t: datetime) -> float:
    i = rr.at(t)
    sw = ctx.swing.at(t, rr.race.label)
    if scenario == "headline":
        return headline_p(rr, i, ctx.prior_p[rr.race])
    if scenario == "sharp":
        return ctx.nolean.project(rr.race, _res(rr, i), ctx.pre.get(rr.race), sw).p_d
    if scenario == "latency":
        return ctx.full.project(rr.race, _res(rr, i), ctx.pre.get(rr.race), sw).p_d
    raise ValueError(f"unknown scenario {scenario!r}")


def _risk_config(sweep: SweepConfig, limits: RiskLimits | None = None) -> RiskConfig:
    strategies = dict(DEFAULT_STRATEGIES)
    # Paper-only strategy entry (NOT in risk/limits.py; going live needs Nate's approval).
    strategies["election"] = StrategyConfig(
        name="election", min_edge=0.04, speed=Speed.FAST, budget=None,
        exchange_cap=sweep.max_exchange_cost,
    )
    return RiskConfig(limits=limits or RiskLimits(), strategies=strategies,
                      global_mode=ExecMode.PAPER, live_strategies=frozenset())


@dataclass
class PaperStack:
    """Risk manager + executor + gateway wired in PAPER mode with NO write clients."""

    state: RiskState
    book: ExposureBook
    manager: RiskManager
    executor: Executor
    gateway: RiskGatedExecutor
    storage: MemoryStorage


def build_paper_stack(
    mapping: StaticMapping,
    fair_values: ElectionFvBridge | DictFV,
    clock: FakeClock,
    sweep: SweepConfig,
    state_dir: Path,
    *,
    limits: RiskLimits | None = None,
) -> PaperStack:
    state = RiskState(state_dir / "kill.json", clock)
    book = ExposureBook(mapping, clock, Ledger(None), fair_values=fair_values)
    rcfg = _risk_config(sweep, limits)
    if rcfg.global_mode is not ExecMode.PAPER or rcfg.live_strategies:
        raise RuntimeError("election paper stack must be PAPER with no live strategies")
    storage = MemoryStorage()
    manager = RiskManager(config=rcfg, state=state, book=book, fair_values=fair_values,
                          mapping=mapping, clock=clock, storage=storage)
    executor = Executor(clients={}, storage=storage, book=book, clock=clock)
    gateway = RiskGatedExecutor(manager, executor, sweep.key)
    return PaperStack(state, book, manager, executor, gateway, storage)


async def run_paper_replay(
    year: int, cfg: PaperReplayConfig | None = None, *, ctx: _Ctx | None = None
) -> PaperReplayResult:
    cfg = cfg or PaperReplayConfig()
    ctx = ctx or build_context(year, cfg)
    rows, by_ex = build_rows(ctx.races)
    mapping = StaticMapping(rows)
    clock = FakeClock(ctx.grid[0])
    venue = DictFV()
    books = DictBooks()
    bridge = ElectionFvBridge(mapping, venue, clock.now, params=cfg.bridge)
    tmp = tempfile.TemporaryDirectory(prefix="sigcup-paper-")
    try:
        stack = build_paper_stack(mapping, bridge, clock, cfg.sweep, Path(tmp.name))
        book, gateway = stack.book, stack.gateway
        sweep = cfg.sweep.model_copy(update={
            "cooldown_s": cfg.refresh_min * 60.0, "bankroll": cfg.bankroll,
        })
        cash = [cfg.bankroll]
        bot = ElectionSweepBot(
            gateway=gateway, details=bridge.details, books=books,
            market_of=lambda ex: mapping.get(ex).sig_market_id,  # type: ignore[union-attr]
            now=clock.now, cutoff=ctx.cutoff, cfg=sweep,
            bankroll_fn=lambda: book.bankroll(clock.now()),
        )
        out = PaperReplayResult(year=year, cfg=cfg, n_races=len(ctx.races),
                                n_exchanges=len(rows))
        lag = timedelta(minutes=cfg.lag_min)
        d0 = ctx.grid[0].astimezone(ET)  # poll close of the replayed night
        rows_by_race: dict[RaceKey, list[MappingRow]] = defaultdict(list)
        for r in rows:
            rows_by_race[by_ex[r.sig_exchange_id].race].append(r)

        for t in ctx.grid:
            clock.set(t)
            book.set_cash_balance(cash[0], t)
            for rr in ctx.races:
                i = rr.at(t)
                sw = ctx.swing.at(t, rr.race.label)
                suspect = bool(rr.suspect[i]) if (i is not None and rr.suspect) else False
                proj = ctx.full.project(rr.race, _res(rr, i), ctx.pre.get(rr.race), sw,
                                        suspect=suspect)
                p_now = crowd_p(ctx, cfg.scenario, rr, t)
                p_sig = crowd_p(ctx, cfg.scenario, rr, t - lag)
                for row in rows_by_race[rr.race]:
                    ex = row.sig_exchange_id
                    yes = row.party is Party.DEM
                    pv = p_now if yes else 1.0 - p_now
                    venue.values[ex] = FairValue(exchange_id=ex, p=pv,
                                                 confidence=cfg.venue_confidence, ts=t,
                                                 input_ts=t)
                    books.books[ex] = make_book(ex, row.sig_market_id,
                                                p_sig if yes else 1.0 - p_sig, cfg, t)
                bridge.update(proj, ResultsQuality(feed_checked_at=t, n_sources=cfg.n_sources,
                                                   suspect=suspect))
            res = await bot.tick()
            for k, v in res.skipped.items():
                out.skipped[k] = out.skipped.get(k, 0) + v
            out.n_intents += len(res.intents)
            for dec in res.decisions:
                out.paper_modes.add(dec.mode.value)
                if not dec.approved:
                    for reason in dec.reasons:
                        out.rejections[reason.value] = out.rejections.get(reason.value, 0) + 1
            filled_any = False
            for intent, _dec, rec in res.approved():
                out.n_approved += 1
                assert rec is None or rec.status.value == "paper"
                ob = books.get(intent.exchange_id)
                assert ob is not None
                levels = ob.asks if intent.side is Side.YES else ob.bids
                qty_left = float(intent.quantity)
                qty = cost = 0.0
                for lv in levels:
                    px = lv.price if intent.side is Side.YES else round(1.0 - lv.price, 3)
                    if px > intent.price + 1e-9 or qty_left <= 0:
                        break
                    q = min(qty_left, lv.quantity)
                    qty += q
                    cost += q * px
                    qty_left -= q
                rr = by_ex[intent.exchange_id]
                mrow = mapping.get(intent.exchange_id)
                assert mrow is not None and mrow.party is not None
                party = mrow.party.value
                if qty_left > 0:
                    bot.record_fill_shortfall(intent.exchange_id, rr.race.label, rr.race.state,
                                              qty_left * intent.price)
                if qty <= 0:
                    continue
                filled_any = True
                avg = cost / qty
                fv = intent.fair_value if intent.fair_value is not None else 0.5
                edge = (fv if intent.side is Side.YES else 1.0 - fv) - avg
                pos = out.positions.get(intent.exchange_id)
                if pos is None or (pos.side is not intent.side and pos.qty <= 0):
                    pos = SimPosition(intent.exchange_id, rr.race, party, intent.side)
                    out.positions[intent.exchange_id] = pos
                if pos.side is not intent.side:
                    # Opposite side of a held position: SIG nets it. Track separately
                    # under a synthetic key so settlement stays exact.
                    key = f"{intent.exchange_id}:{intent.side.value}"
                    pos = out.positions.setdefault(
                        key, SimPosition(intent.exchange_id, rr.race, party, intent.side))
                pos.qty += qty
                pos.cost += cost
                pos.entry_edge_cost += edge * cost
                pos.first_fill = pos.first_fill or t
                cash[0] -= cost
                out.cost += cost
                w = _window(t, d0)
                out.cost_by_window[w] = out.cost_by_window.get(w, 0.0) + cost
                out.fills.append(FillRow(t, intent.exchange_id, rr.race.label, party,
                                         intent.side, qty, avg, fv, edge))
            if filled_any:
                net: dict[str, tuple[float, float, str]] = {}
                for p in out.positions.values():
                    sq = p.qty if p.side is Side.YES else -p.qty
                    q0, c0, _ = net.get(p.exchange_id, (0.0, 0.0, ""))
                    net[p.exchange_id] = (q0 + sq, c0 + p.cost,
                                          mapping.get(p.exchange_id).sig_market_id)  # type: ignore[union-attr]
                book.load_positions(
                    [Position(exchange_id=ex, market_id=m, quantity=q,
                              avg_cost=c / abs(q) if q else 0.0, cost_basis=c, ts=t)
                     for ex, (q, c, m) in net.items() if abs(q) > 1e-9], t)
                book.set_cash_balance(cash[0], t)
                out.peak_cost = max(out.peak_cost, out.cost)

        # ---- settlement on the eventual winner
        for key, p in out.positions.items():
            rr = by_ex[p.exchange_id]
            won = p.wins(rr.winner)
            pnl = (p.qty if won else 0.0) - p.cost
            out.race_pnl[key] = pnl
            out.pnl += pnl
            off = rr.race.office.value
            out.pnl_by_office[off] = out.pnl_by_office.get(off, 0.0) + pnl
        for f in out.fills:
            rr = by_ex[f.exchange_id]
            f.won = (f.party == rr.winner) == (f.side is Side.YES)
            w = _window(f.t, d0)
            out.pnl_by_window[w] = out.pnl_by_window.get(w, 0.0) + (
                (f.qty if f.won else 0.0) - f.qty * f.price)
        return out
    finally:
        tmp.cleanup()


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------


def quiet_logs() -> None:
    """Drop structlog output below WARNING (every paper decision logs at INFO)."""
    import logging

    import structlog

    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))


def run_matrix(
    years: Sequence[int] = (2020, 2024),
    scenarios: Sequence[str] = SCENARIOS,
    sources: Sequence[int] = (1, 2),
    base: PaperReplayConfig | None = None,
    progress: Callable[[str], None] | None = None,
    lags: Sequence[float] | None = None,
) -> list[PaperReplayResult]:
    """Every (year, lag, crowd, sources) combination. The year context (races, priors,
    swing timeline) is rebuilt per lag because the swing grid includes ``t - lag``."""
    base = base or PaperReplayConfig()
    out: list[PaperReplayResult] = []
    for y in years:
        for lag in lags if lags is not None else [base.lag_min]:
            b = replace(base, lag_min=lag)
            ctx = build_context(y, b)
            for sc in scenarios:
                for ns in sources:
                    cfg = replace(b, scenario=sc, n_sources=ns)
                    r = asyncio.run(run_paper_replay(y, cfg, ctx=ctx))
                    if progress:
                        progress(f"{y} lag {lag:>4.0f}m {sc:<8} sources={ns}: pnl "
                                 f"{r.pnl:+,.0f} on cost {r.cost:,.0f} ({len(r.fills)} fills)")
                    out.append(r)
    return out


def _fmt_money(x: float) -> str:
    return f"{x:+,.0f}"


def render_report(results: Sequence[PaperReplayResult], today: str) -> str:
    L: list[str] = []
    L.append(f"# Election-night paper replay: sweep bot P&L (generated {today})\n")
    L.append(
        "*Generated by `python -m sigcup.election paper-replay`. PAPER ONLY: every intent "
        "went through RiskGatedExecutor -> RiskManager -> Executor in PAPER mode with no "
        "write clients; fills are simulated against a SIMULATED SIG book. Truth = eventual "
        "winner. Read the assumptions before reading the money.*\n"
    )
    if results:
        c = results[0].cfg
        L.append("## Setup\n")
        L.append(f"- Bankroll {c.bankroll:,.0f}; per order <= {c.sweep.max_order_cost:,.0f}; "
                 f"per exchange/race <= {c.sweep.max_exchange_cost:,.0f}/"
                 f"{c.sweep.max_race_cost:,.0f}; per state <= {c.sweep.max_state_cost:,.0f}; "
                 f"total <= {c.sweep.max_total_cost:,.0f}; Kelly fraction "
                 f"{c.sweep.kelly_fraction}.")
        L.append(f"- Min edge {c.sweep.min_edge:.2f} after paying the spread; min confidence "
                 f"{c.sweep.min_confidence}; FV max age {c.sweep.fv_max_age_s:.0f} s.")
        L.append(f"- Simulated SIG book: crowd mid lagged (see Lag column), half-spread "
                 f"{c.half_spread:.3f}, {c.levels} levels x {c.depth:,.0f} shares, refresh "
                 f"{c.refresh_min:.0f} min. Venue (Kalshi proxy) = same crowd, no lag, "
                 f"confidence {c.venue_confidence}.")
        L.append(f"- Steps every {c.step_min:.0f} min from 19:00 ET to the noon cutoff; "
                 "late-count priors out-of-sample; risk limits = production RiskLimits "
                 "(80% package, bankroll-scaled) + a paper-only `election` StrategyConfig.")
        L.append("- `sources=1`: strict rule (single feed, no new risk at >= 95%). "
                 "`sources=2`: a second feed is assumed to agree.\n")
    L.append("## Summary\n")
    L.append("| Year | Lag (min) | Crowd | Sources | Races | Fills | Cost | P&L | ROI "
             "| Entry edge | Realized edge | 19-24 P&L | 00-06 P&L | 06-12 P&L | Risk rejects |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        rej = sum(r.rejections.values())
        L.append(
            f"| {r.year} | {r.cfg.lag_min:.0f} | {r.cfg.scenario} | {r.cfg.n_sources} "
            f"| {r.n_races} | {len(r.fills)} "
            f"| {r.cost:,.0f} | {_fmt_money(r.pnl)} | {r.roi:+.1%} | {r.avg_entry_edge:.3f} "
            f"| {r.avg_realized_edge:+.3f} | {_fmt_money(r.pnl_by_window.get('19-24 ET', 0))} "
            f"| {_fmt_money(r.pnl_by_window.get('00-06 ET', 0))} "
            f"| {_fmt_money(r.pnl_by_window.get('06-12 ET', 0))} | {rej} |"
        )
    for r in results:
        L.append(f"\n## {r.year} / lag {r.cfg.lag_min:.0f} min / {r.cfg.scenario} / "
                 f"sources={r.cfg.n_sources}\n")
        L.append(f"- intents {r.n_intents}, approved {r.n_approved}, fills {len(r.fills)}, "
                 f"decision modes {sorted(r.paper_modes) or ['-']}")
        if r.rejections:
            L.append("- risk rejections: " + ", ".join(
                f"{k} {v}" for k, v in sorted(r.rejections.items(), key=lambda kv: -kv[1])))
        sk = {k: v for k, v in r.skipped.items() if k not in ("no results component",)}
        if sk:
            L.append("- bot skips (exchange-steps): " + ", ".join(
                f"{k} {v}" for k, v in sorted(sk.items(), key=lambda kv: -kv[1])))
        L.append("- P&L by office: " + ", ".join(
            f"{k} {_fmt_money(v)}" for k, v in sorted(r.pnl_by_office.items())))
        ranked = sorted(r.race_pnl.items(), key=lambda kv: kv[1])
        if ranked:
            def lab(key: str, r: PaperReplayResult = r) -> str:
                p = r.positions[key]
                return (f"{p.race.label} {p.party}-{p.side.value} {p.qty:,.0f} sh @ "
                        f"{p.cost / p.qty:.3f}" if p.qty else key)
            L.append("- worst: " + "; ".join(f"{lab(k)} {_fmt_money(v)}" for k, v in ranked[:5]))
            L.append("- best: " + "; ".join(
                f"{lab(k)} {_fmt_money(v)}" for k, v in ranked[::-1][:5]))
        losers = [f for f in r.fills if not f.won]
        if r.fills:
            L.append(f"- fills that lost: {len(losers)}/{len(r.fills)}; median entry edge "
                     f"{statistics.median(f.edge for f in r.fills):.3f}")
    L.append("\n## How to read this\n")
    L.append(
        "- **headline** is our best guess of how SIG students trade the night. Its P&L is "
        "the size of the prize if they behave that way; it is NOT a forecast.\n"
        "- **sharp** is the stress test: a crowd that ignores the late-count lean but is "
        "otherwise as smart as us. Losses here mean the lean table is costing money in "
        "that year (2024: the no-lean variant had the better Brier).\n"
        "- **latency** isolates speed: same model, the crowd is just late.\n"
        "- `sources=1` vs `sources=2` prices the value of a second live results feed.\n"
        "- Optimistic: the expected-vote estimate is simulated at +/-5% (reality is worse "
        "early), books always refill, our fills never move the crowd, and nobody else "
        "competes for the stale quotes. Pessimistic: one evaluation every "
        f"{results[0].cfg.step_min if results else 5:.0f} min, taker-only, no resting orders.\n"
    )
    return "\n".join(L)


def write_report(results: Sequence[PaperReplayResult], out_dir: Path = REPO_ROOT / "reports",
                 today: str | None = None) -> Path:
    today = today or datetime.now(ET).date().isoformat()
    p = out_dir / f"election-paper-replay-{today}.md"
    p.write_text(render_report(results, today))
    return p
