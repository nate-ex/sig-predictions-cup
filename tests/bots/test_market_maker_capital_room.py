"""MM respects the account capital room kept free for the sniper (2026-10-01 evening)."""

from __future__ import annotations

import math

from sigcup.bots.market_maker import MarketMaker


def _mm(room: object) -> MarketMaker:
    mm = MarketMaker.__new__(MarketMaker)
    mm._capital_room = room  # type: ignore[assignment]
    return mm


def test_capital_room_value_and_failures() -> None:
    assert _mm(lambda: 1_234.0)._capital_room_now() == 1_234.0
    assert _mm(lambda: -50.0)._capital_room_now() == -50.0
    assert _mm(None)._capital_room_now() is None
    assert _mm(lambda: None)._capital_room_now() is None
    assert _mm(lambda: math.nan)._capital_room_now() is None

    def boom() -> float:
        raise RuntimeError("x")
    assert _mm(boom)._capital_room_now() is None
