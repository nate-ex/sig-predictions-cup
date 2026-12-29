"""Injectable clock so time-dependent logic (staleness, loss windows, 12:00:00 firing)
is testable. Production uses SystemClock; tests use FakeClock."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Protocol
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
OPEN_AT = datetime(2026, 10, 1, 12, 0, 0, tzinfo=ET)
CUTOFF_AT = datetime(2026, 11, 4, 12, 0, 0, tzinfo=ET)


class Clock(Protocol):
    def now(self) -> datetime: ...

    async def sleep_until(self, when: datetime) -> None: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)

    async def sleep_until(self, when: datetime) -> None:
        """Coarse sleep, then a tight final approach for sub-millisecond firing."""
        while True:
            remaining = (when - self.now()).total_seconds()
            if remaining <= 0:
                return
            if remaining > 0.05:
                await asyncio.sleep(remaining - 0.03)
            else:
                await asyncio.sleep(0)


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self._now = start

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)

    def set(self, when: datetime) -> None:
        self._now = when

    async def sleep_until(self, when: datetime) -> None:
        if when > self._now:
            self._now = when
        await asyncio.sleep(0)


def et_day(ts: datetime) -> str:
    """Calendar day in ET (daily loss stop boundary)."""
    return ts.astimezone(ET).date().isoformat()
