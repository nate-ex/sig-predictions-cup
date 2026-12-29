"""In-process asyncio event bus (day 1). Redis streams can replace it behind the same API.

Usage:
    bus = EventBus()
    sub = bus.subscribe(FillEvent, KillEvent)      # or bus.subscribe() for everything
    await bus.publish(FillEvent(fill=...))
    async for event in sub: ...

Delivery: every subscriber gets every matching event, in publish order. Queues are
unbounded so critical events (fills, kills) are never dropped; slow consumers are
logged when their backlog exceeds ``warn_backlog``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import structlog

from sigcup.core.models import Event

log = structlog.get_logger(__name__)


class Subscription:
    def __init__(self, bus: EventBus, types: tuple[type[Event], ...], name: str) -> None:
        self._bus = bus
        self.types = types
        self.name = name
        self.queue: asyncio.Queue[Event] = asyncio.Queue()

    def matches(self, event: Event) -> bool:
        return not self.types or isinstance(event, self.types)

    async def get(self) -> Event:
        return await self.queue.get()

    def get_nowait(self) -> Event | None:
        try:
            return self.queue.get_nowait()
        except asyncio.QueueEmpty:
            return None

    def close(self) -> None:
        self._bus._unsubscribe(self)

    def __aiter__(self) -> AsyncIterator[Event]:
        return self._iter()

    async def _iter(self) -> AsyncIterator[Event]:
        while True:
            yield await self.queue.get()


class EventBus:
    def __init__(self, warn_backlog: int = 10_000) -> None:
        self._subs: list[Subscription] = []
        self._warn_backlog = warn_backlog

    def subscribe(self, *types: type[Event], name: str = "anon") -> Subscription:
        sub = Subscription(self, types, name)
        self._subs.append(sub)
        return sub

    def _unsubscribe(self, sub: Subscription) -> None:
        if sub in self._subs:
            self._subs.remove(sub)

    async def publish(self, event: Event) -> None:
        self.publish_nowait(event)

    def publish_nowait(self, event: Event) -> None:
        for sub in self._subs:
            if sub.matches(event):
                sub.queue.put_nowait(event)
                size = sub.queue.qsize()
                if size and size % self._warn_backlog == 0:
                    log.warning("bus.backlog", subscriber=sub.name, backlog=size)

    def stats(self) -> dict[str, Any]:
        return {s.name: s.queue.qsize() for s in self._subs}
