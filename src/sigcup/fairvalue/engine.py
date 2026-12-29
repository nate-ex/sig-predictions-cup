"""FairValueEngine: bus-driven wrapper around the pure FV v1 blend.

- Subscribes to ``ExternalQuoteEvent``; keeps the latest quote per (source, external id)
  (out-of-order quotes, i.e. older ``ts`` than the one held, are ignored).
- On each quote, recomputes every exchange whose mapping references it, plus every
  other leg of the same race (the consistency projection couples them).
- ``get(exchange_id)`` always returns the latest COMPUTED fair value (risk manager and
  bots see the freshest number, unthrottled).
- Publishing ``FairValueEvent`` (and the optional storage callback) is throttled to at
  most one per exchange per ``min_publish_interval_s``. A value computed inside the
  window is held as pending and flushed when the window ends, so the bus is never more
  than one window behind (this subsumes "always publish if p moves > 0.01 after the
  window": every post-window change is published, big or small).
- ``reload_mapping()`` re-reads the mapping provider. Exchanges whose row changed or
  disappeared lose their cached fair value immediately (never serve a value computed
  under an old sign/ticker), then everything is recomputed from held quotes.

- FV v1 forecast models: a ``ModelStore`` over ``data/forecasts/`` (override with env
  ``SIGCUP_FORECAST_DIR``; empty string disables) is polled every ``model_poll_s``; on
  any file change everything is recomputed. ``detail(exchange_id)`` returns how the
  latest value was built (market / model / pre- and post-stretch).
- Calibration stretch ``k``: ``BlendParams.stretch_k`` (default 1.25); env
  ``SIGCUP_FV_STRETCH_K`` overrides it when the engine builds its default params.

Sync entry points (``on_quote``, ``flush_due``, ``reload_mapping``) make the engine
testable with ``FakeClock`` and no event loop; ``run()`` is the production loop.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import os
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import structlog
from pydantic import BaseModel, ConfigDict

from sigcup.core.bus import EventBus
from sigcup.core.clock import Clock, SystemClock
from sigcup.core.config import PROJECT_ROOT
from sigcup.core.interfaces import MappingProvider
from sigcup.core.models import (
    ExternalQuote,
    ExternalQuoteEvent,
    FairValue,
    FairValueEvent,
    MappingRow,
)
from sigcup.fairvalue.blend import (
    BlendParams,
    FvDetail,
    QuoteKey,
    RaceId,
    compute_race_detailed,
    quote_keys,
    race_id,
)
from sigcup.fairvalue.confidence import ConfidenceParams
from sigcup.fairvalue.models_ingest import ModelStore

log = structlog.get_logger(__name__)

StorageCallback = Callable[[FairValue], Awaitable[None] | None]

ENV_FORECAST_DIR = "SIGCUP_FORECAST_DIR"
ENV_STRETCH_K = "SIGCUP_FV_STRETCH_K"
DEFAULT_FORECAST_DIR = PROJECT_ROOT / "data" / "forecasts"


def default_model_store() -> ModelStore | None:
    """``data/forecasts`` (or ``$SIGCUP_FORECAST_DIR``; empty string = disabled)."""
    raw = os.environ.get(ENV_FORECAST_DIR)
    if raw is not None and not raw.strip():
        return None
    return ModelStore(Path(raw) if raw else DEFAULT_FORECAST_DIR)


def default_blend_params() -> BlendParams:
    """``BlendParams()`` with ``stretch_k`` from ``$SIGCUP_FV_STRETCH_K`` if valid."""
    raw = os.environ.get(ENV_STRETCH_K)
    if raw:
        try:
            k = float(raw)
        except ValueError:
            k = math.nan
        if math.isfinite(k) and 0.5 <= k <= 2.0:
            return BlendParams(stretch_k=k)
        log.error("fairvalue.bad_stretch_k_env", value=raw)
    return BlendParams()


_DEFAULT = object()


class EngineParams(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    min_publish_interval_s: float = 1.0  # spec: <= 1 publish per exchange per second
    model_poll_s: float = 30.0  # forecast-file change check interval (run loop)


@dataclass(slots=True)
class _Throttle:
    last_publish: datetime | None = None
    pending: FairValue | None = None


class FairValueEngine:
    """Implements ``sigcup.core.interfaces.FairValueProvider``."""

    def __init__(
        self,
        bus: EventBus,
        mapping: MappingProvider,
        *,
        clock: Clock | None = None,
        blend_params: BlendParams | None = None,
        confidence_params: ConfidenceParams | None = None,
        engine_params: EngineParams | None = None,
        storage: StorageCallback | None = None,
        models: ModelStore | object | None = _DEFAULT,
    ) -> None:
        self._bus = bus
        self._mapping = mapping
        self._clock: Clock = clock or SystemClock()
        self.blend_params = blend_params or default_blend_params()
        self.confidence_params = confidence_params or ConfidenceParams()
        self.engine_params = engine_params or EngineParams()
        self._storage = storage
        self._quotes: dict[QuoteKey, ExternalQuote] = {}
        self._latest: dict[str, FairValue] = {}
        self._throttle: dict[str, _Throttle] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._rows: dict[str, MappingRow] = {}
        self._by_quote: dict[QuoteKey, set[str]] = {}
        self._race_of: dict[str, RaceId | None] = {}
        self._members: dict[RaceId, list[str]] = {}
        self._details: dict[str, FvDetail] = {}
        self.models: ModelStore | None = (
            default_model_store() if models is _DEFAULT else models  # type: ignore[assignment]
        )
        self._last_model_poll = time.monotonic()
        if self.models is not None:
            try:
                self.models.maybe_reload()
            except Exception:  # bad files must never stop the engine
                log.exception("fairvalue.models_load_failed")
        log.info(
            "fairvalue.v1_config",
            stretch_k=self.blend_params.stretch_k,
            forecast_dir=None if self.models is None else str(self.models.directory),
            model_points=0 if self.models is None else len(self.models),
        )
        self.reload_mapping()

    # ------------------------------------------------------------------ provider API

    def get(self, exchange_id: str) -> FairValue | None:
        return self._latest.get(exchange_id)

    def snapshot(self) -> dict[str, FairValue]:
        return dict(self._latest)

    def detail(self, exchange_id: str) -> FvDetail | None:
        """How the latest fair value was built (market, model, pre/post stretch)."""
        return self._details.get(exchange_id)

    def details(self) -> dict[str, FvDetail]:
        return dict(self._details)

    # ------------------------------------------------------------------ models

    def reload_models(self, *, force: bool = False) -> bool:
        """Re-read forecast files if they changed; recompute everything if so."""
        self._last_model_poll = time.monotonic()
        if self.models is None:
            return False
        try:
            changed = self.models.maybe_reload(force=force)
        except Exception:
            log.exception("fairvalue.models_load_failed")
            return False
        if changed:
            self._recompute(self._rows.keys())
            self._log_model_gaps()
        return changed

    def _log_model_gaps(self) -> None:
        gaps = [d for d in self._details.values() if d.model_gap is not None]
        big = sorted(gaps, key=lambda d: -(d.model_gap or 0.0))[:20]
        log.info(
            "fairvalue.model_coverage",
            exchanges_with_model=len(gaps),
            exchanges=len(self._details),
            top_gaps=[
                (d.exchange_id, round(d.p_market, 3), round(d.p_model or 0.0, 3),
                 round(d.p_final, 3))
                for d in big
            ],
        )  # fmt: skip

    def _model_poll_in(self) -> float | None:
        if self.models is None:
            return None
        return max(
            0.0, self.engine_params.model_poll_s - (time.monotonic() - self._last_model_poll)
        )

    # ------------------------------------------------------------------ mapping

    def reload_mapping(self) -> None:
        new_rows: dict[str, MappingRow] = {r.sig_exchange_id: r for r in self._mapping.rows()}
        for eid in list(self._latest):
            if self._rows.get(eid) != new_rows.get(eid):
                self._latest.pop(eid, None)
                self._throttle.pop(eid, None)
                self._details.pop(eid, None)
        self._rows = dict(new_rows)
        self._by_quote = {}
        self._race_of = {}
        self._members = {}
        for eid, row in new_rows.items():
            for key in quote_keys(row):
                self._by_quote.setdefault(key, set()).add(eid)
            rid = race_id(row)
            self._race_of[eid] = rid
            if rid is not None:
                self._members.setdefault(rid, []).append(eid)
        log.info("fairvalue.mapping_loaded", rows=len(new_rows), quote_keys=len(self._by_quote))
        self._recompute(new_rows.keys())

    # ------------------------------------------------------------------ quotes

    def on_quote(self, quote: ExternalQuote) -> list[FairValue]:
        """Ingest one quote; returns the fair values PUBLISHED as a result."""
        key: QuoteKey = (quote.source, quote.external_id)
        held = self._quotes.get(key)
        if held is not None and quote.ts < held.ts:
            return []
        self._quotes[key] = quote
        affected = self._by_quote.get(key)
        if not affected:
            return []
        return self._recompute(affected)

    def _groups(self, exchange_ids: Iterable[str]) -> list[list[str]]:
        seen: set[str] = set()
        groups: list[list[str]] = []
        for eid in exchange_ids:
            if eid in seen or eid not in self._rows:
                continue
            rid = self._race_of.get(eid)
            group = list(self._members[rid]) if rid is not None else [eid]
            seen.update(group)
            groups.append(group)
        return groups

    def _recompute(self, exchange_ids: Iterable[str]) -> list[FairValue]:
        now = self._clock.now()
        published: list[FairValue] = []
        for group in self._groups(exchange_ids):
            rows: Sequence[MappingRow] = [self._rows[e] for e in group]
            try:
                fvs, details = compute_race_detailed(
                    rows,
                    self._quotes,
                    now,
                    self.blend_params,
                    self.confidence_params,
                    models=self.models,
                )
            except Exception:  # never let one bad race kill the engine
                log.exception("fairvalue.compute_failed", exchanges=group)
                continue
            for eid in group:
                if eid not in fvs and self._latest.pop(eid, None) is not None:
                    # Its sources just became unusable (wide/crossed/aged out): drop the
                    # old value instead of serving it until it goes stale by age.
                    self._throttle.pop(eid, None)
                    log.info("fairvalue.dropped", exchange_id=eid)
                if eid not in fvs:
                    self._details.pop(eid, None)
            for eid, fv in fvs.items():
                self._latest[eid] = fv
                self._details[eid] = details[eid]
                if self._offer(fv, now):
                    published.append(fv)
        return published

    # ------------------------------------------------------------------ throttling

    def _offer(self, fv: FairValue, now: datetime) -> bool:
        st = self._throttle.setdefault(fv.exchange_id, _Throttle())
        if (
            st.last_publish is None
            or (now - st.last_publish).total_seconds() >= self.engine_params.min_publish_interval_s
        ):
            self._publish(fv, st, now)
            return True
        st.pending = fv
        return False

    def flush_due(self) -> list[FairValue]:
        """Publish pending values whose throttle window has ended."""
        now = self._clock.now()
        out: list[FairValue] = []
        for st in self._throttle.values():
            if st.pending is None or st.last_publish is None:
                continue
            if (now - st.last_publish).total_seconds() >= self.engine_params.min_publish_interval_s:
                fv = st.pending
                self._publish(fv, st, now)
                out.append(fv)
        return out

    def next_flush_in(self) -> float | None:
        """Seconds until the earliest pending value becomes publishable (None if none)."""
        now = self._clock.now()
        waits = [
            self.engine_params.min_publish_interval_s - (now - st.last_publish).total_seconds()
            for st in self._throttle.values()
            if st.pending is not None and st.last_publish is not None
        ]
        return max(0.0, min(waits)) if waits else None

    def _publish(self, fv: FairValue, st: _Throttle, now: datetime) -> None:
        st.last_publish = now
        st.pending = None
        self._bus.publish_nowait(FairValueEvent(fair_value=fv, ts=now))
        if self._storage is not None:
            self._persist(fv)

    def _persist(self, fv: FairValue) -> None:
        assert self._storage is not None
        try:
            result = self._storage(fv)
        except Exception:
            log.exception("fairvalue.storage_failed", exchange_id=fv.exchange_id)
            return
        if inspect.isawaitable(result):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                log.warning("fairvalue.storage_no_loop", exchange_id=fv.exchange_id)
                if inspect.iscoroutine(result):
                    result.close()
                return
            task = loop.create_task(self._await_storage(result, fv.exchange_id))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    @staticmethod
    async def _await_storage(aw: Awaitable[None], exchange_id: str) -> None:
        try:
            await aw
        except Exception:
            log.exception("fairvalue.storage_failed", exchange_id=exchange_id)

    # ------------------------------------------------------------------ loop

    async def run(self) -> None:
        """Consume ExternalQuoteEvents forever, flushing throttled values on time."""
        sub = self._bus.subscribe(ExternalQuoteEvent, name="fairvalue")
        try:
            while True:
                waits = [w for w in (self.next_flush_in(), self._model_poll_in()) if w is not None]
                delay = min(waits) if waits else None
                try:
                    if delay is None:
                        event = await sub.get()
                    else:
                        event = await asyncio.wait_for(sub.get(), timeout=max(delay, 0.001))
                except TimeoutError:
                    event = None
                if isinstance(event, ExternalQuoteEvent):
                    self.on_quote(event.quote)
                self.flush_due()
                poll_in = self._model_poll_in()
                if poll_in is not None and poll_in <= 0.0:
                    self.reload_models()
        finally:
            sub.close()
