"""Test doubles shared by the external-feed tests."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "external"


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text())


class FakeWS:
    """Replays ``messages`` then either hangs (``hang=True``) or drops the connection."""

    def __init__(self, messages: Sequence[str], *, hang: bool = False) -> None:
        self.sent: list[str] = []
        self._messages = list(messages)
        self._hang = hang

    async def send(self, message: str) -> None:
        self.sent.append(message)

    async def recv(self) -> str:
        if self._messages:
            await asyncio.sleep(0)
            return self._messages.pop(0)
        if self._hang:
            await asyncio.sleep(3600)
        raise ConnectionError("fake websocket closed")


class FakeConnector:
    """Each connect() consumes the next session: a FakeWS or an Exception to raise."""

    def __init__(self, sessions: Sequence[FakeWS | Exception]) -> None:
        self.sessions = list(sessions)
        self.calls: list[tuple[str, dict[str, str]]] = []

    @contextlib.asynccontextmanager
    async def __call__(self, url: str, headers: dict[str, str]) -> AsyncIterator[FakeWS]:
        self.calls.append((url, headers))
        if not self.sessions:
            await asyncio.sleep(3600)
        s = self.sessions.pop(0)
        if isinstance(s, Exception):
            raise s
        yield s


async def fast_sleep(_s: float) -> None:
    await asyncio.sleep(0)


def drain(sub: Any) -> list[Any]:
    out = []
    while (ev := sub.get_nowait()) is not None:
        out.append(ev)
    return out
