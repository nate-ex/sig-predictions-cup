"""Factories shared by fair-value tests."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Literal

from sigcup.core.models import (
    ExternalQuote,
    MappingRow,
    MappingStatus,
    Office,
    Party,
    Semantics,
    Source,
)

NOW = datetime(2026, 10, 1, 16, 0, 0, tzinfo=UTC)


def kq(
    ticker: str,
    bid: float | None,
    ask: float | None,
    *,
    last: float | None = None,
    vol: float | None = 10_000.0,
    age_s: float = 1.0,
    traded_ago_s: float | None = 3600.0,
    source: Literal[Source.KALSHI, Source.POLYMARKET] = Source.KALSHI,
    now: datetime = NOW,
) -> ExternalQuote:
    return ExternalQuote(
        source=source,
        external_id=ticker,
        bid=bid,
        ask=ask,
        last=last,
        volume_24h=vol,
        last_trade_ts=None if traded_ago_s is None else now - timedelta(seconds=traded_ago_s),
        ts=now - timedelta(seconds=age_s),
    )


def pq(token: str, bid: float | None, ask: float | None, **kw: object) -> ExternalQuote:
    return kq(token, bid, ask, source=Source.POLYMARKET, **kw)  # type: ignore[arg-type]


def row(
    eid: str,
    party: Party | None = Party.DEM,
    *,
    state: str = "TX",
    office: Office | None = Office.SENATE,
    kalshi: str | None = None,
    poly: str | None = None,
    kalshi_sign: Literal[1, -1] = 1,
    poly_sign: Literal[1, -1] = 1,
    kalshi_semantics: Semantics | None = Semantics.PARTY,
    poly_semantics: Semantics | None = Semantics.PARTY,
    status: MappingStatus = MappingStatus.VERIFIED,
    third_party: bool = False,
    rcv: bool = False,
    runoff: bool = False,
    fusion: bool = False,
) -> MappingRow:
    return MappingRow(
        sig_market_id="m" + eid,
        sig_exchange_id=eid,
        title=f"{state} {party}",
        party=party,
        office=office,
        state=state,
        kalshi_ticker=kalshi,
        kalshi_semantics=kalshi_semantics if kalshi else None,
        kalshi_sign=kalshi_sign,
        poly_market_id=("pm" + poly) if poly else None,
        poly_token_id=poly,
        poly_semantics=poly_semantics if poly else None,
        poly_sign=poly_sign,
        third_party_flag=third_party,
        rcv_flag=rcv,
        runoff_flag=runoff,
        fusion_flag=fusion,
        status=status,
    )


def quotes_map(qs: Sequence[ExternalQuote]) -> dict[tuple[Source, str], ExternalQuote]:
    return {(q.source, q.external_id): q for q in qs}


class StaticMapping:
    """Minimal MappingProvider for tests."""

    def __init__(self, rows: Sequence[MappingRow]) -> None:
        self._rows = list(rows)

    def set_rows(self, rows: Sequence[MappingRow]) -> None:
        self._rows = list(rows)

    def get(self, exchange_id: str) -> MappingRow | None:
        return next((r for r in self._rows if r.sig_exchange_id == exchange_id), None)

    def is_verified(self, exchange_id: str) -> bool:
        r = self.get(exchange_id)
        return r is not None and r.tradable

    def party(self, exchange_id: str) -> Party | None:
        r = self.get(exchange_id)
        return None if r is None else r.party

    def rows(self) -> Sequence[MappingRow]:
        return list(self._rows)
