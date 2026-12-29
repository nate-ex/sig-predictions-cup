"""Minimal Telegram Bot API client (sendMessage, getUpdates).

Security: the bot token is part of every request URL
(``https://api.telegram.org/bot<TOKEN>/sendMessage``). We therefore NEVER log a URL,
a request object, or a raw httpx exception message without passing it through
``sigcup.core.logging.redact_value`` first. ``TelegramClient.__repr__`` hides the token.
"""

from __future__ import annotations

import asyncio
import random
import re
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import structlog
from pydantic import SecretStr

from sigcup.core.logging import redact_value

log = structlog.get_logger(__name__)

TELEGRAM_API = "https://api.telegram.org"
MAX_MESSAGE_CHARS = 4096


_TOKEN_SHAPE = re.compile(r"\d{5,15}:[A-Za-z0-9_-]{30,64}")


def looks_like_bot_token(token: str) -> bool:
    """BotFather tokens look like ``123456789:AA...`` (digits, colon, ~35 chars)."""
    return bool(_TOKEN_SHAPE.fullmatch(token.strip()))


class TelegramError(Exception):
    """Telegram request failed after retries. The message never contains the token."""


def safe_error(exc: BaseException, token: str | None = None) -> str:
    """Describe an exception without leaking the bot token."""
    text = f"{type(exc).__name__}: {exc}"
    if token:
        text = text.replace(token, "***REDACTED***")
    return str(redact_value(text))


class TelegramClient:
    """Sends messages to one chat. ``configured`` is False if token or chat id is missing;
    callers then fall back to console logging."""

    def __init__(
        self,
        token: SecretStr | None,
        chat_id: str | None,
        *,
        http: httpx.AsyncClient | None = None,
        base_url: str = TELEGRAM_API,
        max_attempts: int = 3,
        backoff_s: float = 1.0,
        timeout_s: float = 10.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._token = token
        self.chat_id = chat_id
        self._http = http
        self._owns_http = http is None
        self._base_url = base_url.rstrip("/")
        self._max_attempts = max(1, max_attempts)
        self._backoff_s = backoff_s
        self._timeout_s = timeout_s
        self._sleep = sleep

    def __repr__(self) -> str:
        return f"TelegramClient(chat_id={self.chat_id!r}, configured={self.configured})"

    @property
    def has_token(self) -> bool:
        return self._token is not None and bool(self._token.get_secret_value())

    @property
    def configured(self) -> bool:
        return self.has_token and bool(self.chat_id)

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=self._timeout_s)
        return self._http

    async def aclose(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    def _url(self, method: str) -> str:
        assert self._token is not None
        return f"{self._base_url}/bot{self._token.get_secret_value()}/{method}"

    async def _call(self, method: str, payload: dict[str, Any]) -> Any:
        """POST a Bot API method with retry/backoff. Returns ``result`` on success."""
        if not self.has_token:
            raise TelegramError("telegram bot token not configured")
        token = self._token.get_secret_value() if self._token else None
        last = "no attempt"
        for attempt in range(1, self._max_attempts + 1):
            delay = self._backoff_s * (2 ** (attempt - 1)) * (1 + random.random() * 0.25)
            try:
                resp = await self._client().post(self._url(method), json=payload)
            except httpx.HTTPError as exc:
                last = safe_error(exc, token)
            else:
                body: dict[str, Any] = {}
                try:
                    parsed = resp.json()
                    if isinstance(parsed, dict):
                        body = parsed
                except ValueError:
                    body = {}
                if resp.status_code == 200 and body.get("ok"):
                    return body.get("result")
                desc = str(redact_value(str(body.get("description", ""))))[:200]
                last = f"HTTP {resp.status_code} {desc}".strip()
                if resp.status_code == 429:
                    params = body.get("parameters") or {}
                    retry_after = params.get("retry_after") if isinstance(params, dict) else None
                    if isinstance(retry_after, int | float):
                        delay = max(delay, float(retry_after))
                elif 400 <= resp.status_code < 500:
                    # Bad chat id / token / payload: retrying will not help.
                    break
            if attempt < self._max_attempts:
                log.warning("telegram.retry", method=method, attempt=attempt, error=last)
                await self._sleep(delay)
        raise TelegramError(f"telegram {method} failed: {last}")

    async def send_message(self, text: str) -> None:
        """Send plain text (no parse mode, so no escaping pitfalls). Long text is split."""
        if not self.configured:
            raise TelegramError("telegram not configured (token or chat id missing)")
        for chunk in split_message(text):
            await self._call(
                "sendMessage",
                {"chat_id": self.chat_id, "text": chunk, "disable_web_page_preview": True},
            )

    async def get_updates(self) -> list[dict[str, Any]]:
        result = await self._call("getUpdates", {"timeout": 0})
        return [u for u in result if isinstance(u, dict)] if isinstance(result, list) else []


def split_message(text: str, limit: int = MAX_MESSAGE_CHARS) -> list[str]:
    """Split on line boundaries into chunks of at most ``limit`` characters."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if len(current) + len(line) > limit:
            chunks.append(current)
            current = ""
        current += line
    if current:
        chunks.append(current)
    return chunks


def extract_chats(updates: list[dict[str, Any]]) -> list[tuple[str, str | None]]:
    """(chat_id, first_name) pairs found in getUpdates output, de-duplicated, in order."""
    seen: dict[str, str | None] = {}
    for upd in updates:
        for key in ("message", "edited_message", "channel_post", "my_chat_member"):
            msg = upd.get(key)
            if not isinstance(msg, dict):
                continue
            chat = msg.get("chat")
            if not isinstance(chat, dict) or "id" not in chat:
                continue
            chat_id = str(chat["id"])
            name = chat.get("first_name") or chat.get("title")
            if chat_id not in seen:
                seen[chat_id] = str(name) if name is not None else None
    return list(seen.items())
