from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from pydantic import SecretStr

from sigcup.ops.dashboard_queries import DashboardData, LocalFiles
from sigcup.ops.remote_kill import KillResult
from sigcup.ops.telegram_bot import TelegramCommandBot, parse_command

TOKEN = "123456:SECRET-token_abc"
BASE = f"https://api.telegram.org/bot{TOKEN}"
NATE = "42"
NOW = datetime(2026, 10, 1, 17, 0, tzinfo=UTC)


class FakeSource:
    async def fetch(self, name: str, sql: str, *args: Any) -> list[dict[str, Any]]:
        if name in ("orders", "open_orders"):
            return [{"exchange_id": "1077", "status": "resting", "side": "yes",
                     "action": "buy", "price": 0.4, "quantity": 10, "quantity_traded": 0,
                     "strategy": "sniper", "created_at": NOW}]
        return []


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0
        self.sleeps: list[float] = []

    def mono(self) -> float:
        return self.t

    async def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


class Harness:
    def __init__(self, tmp_path: Path) -> None:
        (tmp_path / "logs").mkdir()
        files = LocalFiles(tmp_path)
        self.data = DashboardData(FakeSource(), files=files, now=lambda: NOW, cache_s=0)
        self.kills: list[str] = []
        self.clock = Clock()
        self.wall = 1_800_000_000.0

        async def kill(reason: str) -> KillResult:
            self.kills.append(reason)
            return KillResult(True, "trading app", "STOPPED. all cancelled")

        self.bot = TelegramCommandBot(
            token=SecretStr(TOKEN), chat_id=NATE, data=self.data, kill=kill,
            monotonic=self.clock.mono, wall=lambda: self.wall, sleep=self.clock.sleep)

    def msg(self, text: str, chat: str = NATE, uid: int = 1,
            age_s: float = 0.0) -> dict[str, Any]:
        return {"update_id": uid, "message": {"chat": {"id": int(chat)}, "text": text,
                                              "date": int(self.wall - age_s)}}


def sent_texts(route: respx.Route) -> list[str]:
    return [json.loads(c.request.content)["text"] for c in route.calls]


def ok() -> httpx.Response:
    return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})


def test_parse_command() -> None:
    assert parse_command("/Kill@SigBot CONFIRM") == ("kill", ["confirm"])
    assert parse_command("  /status ") == ("status", [])
    assert parse_command("hello") is None
    assert parse_command("/") is None


@respx.mock
async def test_other_chats_ignored(tmp_path: Path) -> None:
    send = respx.post(f"{BASE}/sendMessage").mock(return_value=ok())
    h = Harness(tmp_path)
    await h.bot.handle_update(h.msg("/kill", chat="999", uid=5))
    await h.bot.handle_update(h.msg("/kill CONFIRM", chat="999", uid=6))
    assert send.call_count == 0 and h.kills == [] and h.bot.ignored_chats == 2
    assert h.bot.offset == 7


@respx.mock
async def test_status_and_orders_replies_go_to_nate(tmp_path: Path) -> None:
    send = respx.post(f"{BASE}/sendMessage").mock(return_value=ok())
    h = Harness(tmp_path)
    await h.bot.handle_update(h.msg("/status"))
    await h.bot.handle_update(h.msg("/orders", uid=2))
    await h.bot.handle_update(h.msg("/positions", uid=3))
    await h.bot.handle_update(h.msg("/pnl", uid=4))
    await h.bot.handle_update(h.msg("/enable", uid=5))
    texts = sent_texts(send)
    assert all(json.loads(c.request.content)["chat_id"] == NATE for c in send.calls)
    assert "Open orders: 1" in texts[0] and "Cash: 100,000" in texts[0]
    assert "1 open order(s)" in texts[1] and "sniper: buy YES 10" in texts[1]
    assert texts[2] == "No positions yet."
    assert "sniper" in texts[3] and "probe" in texts[3]
    assert "terminal-only" in texts[4]


@respx.mock
async def test_kill_two_step(tmp_path: Path) -> None:
    send = respx.post(f"{BASE}/sendMessage").mock(return_value=ok())
    h = Harness(tmp_path)
    # Confirm without a pending /kill does nothing.
    await h.bot.handle_update(h.msg("/kill CONFIRM"))
    assert h.kills == []
    await h.bot.handle_update(h.msg("/kill", uid=2))
    assert h.kills == [] and "CONFIRM within 60 s" in sent_texts(send)[-1]
    h.clock.t += 30
    await h.bot.handle_update(h.msg("/kill confirm", uid=3))
    assert h.kills == ["manual kill from Telegram"]
    assert sent_texts(send)[-1] == "STOPPED. all cancelled"
    # The confirmation is used up.
    await h.bot.handle_update(h.msg("/kill CONFIRM", uid=4))
    assert len(h.kills) == 1


@respx.mock
async def test_kill_confirm_expires(tmp_path: Path) -> None:
    send = respx.post(f"{BASE}/sendMessage").mock(return_value=ok())
    h = Harness(tmp_path)
    await h.bot.handle_update(h.msg("/kill"))
    h.clock.t += 61
    await h.bot.handle_update(h.msg("/kill CONFIRM", uid=2))
    assert h.kills == [] and "Too late" in sent_texts(send)[-1]


@respx.mock
async def test_old_messages_ignored(tmp_path: Path) -> None:
    send = respx.post(f"{BASE}/sendMessage").mock(return_value=ok())
    h = Harness(tmp_path)
    await h.bot.handle_update(h.msg("/kill", age_s=600))
    assert send.call_count == 0


@respx.mock
async def test_reply_rate_limited(tmp_path: Path) -> None:
    respx.post(f"{BASE}/sendMessage").mock(return_value=ok())
    h = Harness(tmp_path)
    await h.bot.reply("a")
    await h.bot.reply("b")
    await h.bot.reply("c")
    assert h.clock.sleeps == [pytest.approx(1.0), pytest.approx(1.0)]


@respx.mock
async def test_skip_backlog_then_poll(tmp_path: Path) -> None:
    send = respx.post(f"{BASE}/sendMessage").mock(return_value=ok())
    h = Harness(tmp_path)
    old = h.msg("/kill CONFIRM", uid=10)
    gu = respx.post(f"{BASE}/getUpdates").mock(side_effect=[
        httpx.Response(200, json={"ok": True, "result": [old]}),
        httpx.Response(200, json={"ok": True, "result": [h.msg("/help", uid=11)]}),
    ])
    assert await h.bot.skip_backlog() == 1
    assert h.bot.offset == 11 and send.call_count == 0 and h.kills == []
    assert await h.bot.poll_once() == 1
    body = json.loads(gu.calls[-1].request.content)
    assert body["offset"] == 11 and body["timeout"] == 25
    assert "/kill" in sent_texts(send)[0]


@respx.mock
async def test_get_updates_error_hides_token(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    respx.post(f"{BASE}/getUpdates").mock(side_effect=httpx.ConnectError(f"fail {BASE}"))
    with pytest.raises(Exception) as ei:
        await h.bot.get_updates(0)
    assert TOKEN not in str(ei.value)
    assert TOKEN not in repr(h.bot)
