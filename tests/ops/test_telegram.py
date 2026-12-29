from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime

import httpx
import pytest
import respx
from pydantic import SecretStr
from structlog.testing import capture_logs

from sigcup.core.bus import EventBus
from sigcup.core.models import AlertEvent, AlertLevel, KillEvent, PauseEvent
from sigcup.ops.alerts import (
    AlertDispatcher,
    AlertRouter,
    Heartbeat,
    HeartbeatSnapshot,
    format_heartbeat,
    loss_stop_alert,
    recon_drift_alert,
    sniper_summary_alert,
)
from sigcup.ops.telegram import (
    TelegramClient,
    TelegramError,
    extract_chats,
    safe_error,
    split_message,
)

TOKEN = "123456:SECRET-token_abc"
SEND_URL = f"https://api.telegram.org/bot{TOKEN}/sendMessage"


class Sleeps:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, s: float) -> None:
        self.calls.append(s)


def client(**kw: object) -> TelegramClient:
    return TelegramClient(SecretStr(TOKEN), "42", **kw)  # type: ignore[arg-type]


def ok() -> httpx.Response:
    return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})


@respx.mock
async def test_send_message_payload() -> None:
    route = respx.post(SEND_URL).mock(return_value=ok())
    tg = client()
    await tg.send_message("hello")
    body = json.loads(route.calls.last.request.content)
    assert body["chat_id"] == "42" and body["text"] == "hello"
    assert "parse_mode" not in body
    await tg.aclose()


@respx.mock
async def test_retry_on_500_then_success() -> None:
    route = respx.post(SEND_URL).mock(
        side_effect=[httpx.Response(500, json={"ok": False}), ok()]
    )
    sleeps = Sleeps()
    await client(sleep=sleeps).send_message("x")
    assert route.call_count == 2 and len(sleeps.calls) == 1


@respx.mock
async def test_429_respects_retry_after() -> None:
    respx.post(SEND_URL).mock(
        side_effect=[
            httpx.Response(429, json={"ok": False, "parameters": {"retry_after": 7}}),
            ok(),
        ]
    )
    sleeps = Sleeps()
    await client(sleep=sleeps).send_message("x")
    assert sleeps.calls[0] >= 7


@respx.mock
async def test_400_not_retried_and_error_has_no_token() -> None:
    route = respx.post(SEND_URL).mock(
        return_value=httpx.Response(400, json={"ok": False, "description": "chat not found"})
    )
    with pytest.raises(TelegramError) as ei:
        await client(sleep=Sleeps()).send_message("x")
    assert route.call_count == 1
    assert TOKEN not in str(ei.value) and "chat not found" in str(ei.value)


@respx.mock
async def test_network_error_never_leaks_token_in_logs_or_exception() -> None:
    respx.post(SEND_URL).mock(side_effect=httpx.ConnectError(f"cannot reach {SEND_URL}"))
    with capture_logs() as logs, pytest.raises(TelegramError) as ei:
        await client(sleep=Sleeps(), max_attempts=2).send_message("x")
    assert TOKEN not in str(ei.value)
    assert TOKEN not in repr(logs)
    assert TOKEN not in repr(client())


def test_safe_error_redacts() -> None:
    exc = RuntimeError(f"boom {SEND_URL} and raw {TOKEN}")
    out = safe_error(exc, TOKEN)
    assert TOKEN not in out and "boom" in out


def test_unconfigured() -> None:
    assert not TelegramClient(None, "1").configured
    assert not TelegramClient(SecretStr(TOKEN), None).configured
    assert TelegramClient(SecretStr(TOKEN), None).has_token


def test_split_and_extract() -> None:
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(200))
    chunks = split_message(text, 1000)
    assert all(len(c) <= 1000 for c in chunks) and "".join(chunks) == text
    assert split_message("y" * 2500, 1000) == ["y" * 1000, "y" * 1000, "y" * 500]
    updates = [
        {"update_id": 1, "message": {"chat": {"id": 99, "first_name": "Nate"}, "text": "hi"}},
        {"update_id": 2, "message": {"chat": {"id": 99, "first_name": "Nate"}}},
        {"update_id": 3, "channel_post": {"chat": {"id": -100, "title": "alerts"}}},
    ]
    assert extract_chats(updates) == [("99", "Nate"), ("-100", "alerts")]


# --- dispatcher -----------------------------------------------------------------------


async def test_unconfigured_falls_back_to_console() -> None:
    d = AlertDispatcher(TelegramClient(None, None))
    with capture_logs() as logs:
        d.submit(AlertLevel.CRITICAL, "kill engaged")
    assert d.pending == 0
    assert any(e["event"] == "alert" and e["log_level"] == "critical" for e in logs)
    assert any(e["event"] == "alert.telegram_not_configured" for e in logs)


@respx.mock
async def test_burst_is_coalesced_into_one_message_critical_first() -> None:
    route = respx.post(SEND_URL).mock(return_value=ok())
    d = AlertDispatcher(client(), min_interval_s=0.05, coalesce_window_s=0.05)
    task = asyncio.create_task(d.run())
    d.submit(AlertLevel.INFO, "first info")
    d.submit(AlertLevel.WARN, "a warning")
    d.submit(AlertLevel.CRITICAL, "the kill")
    await asyncio.sleep(0.3)
    task.cancel()
    assert route.call_count == 1
    text = json.loads(route.calls.last.request.content)["text"]
    assert text.startswith("3 alerts (most severe: CRITICAL)")
    assert text.index("the kill") < text.index("a warning") < text.index("first info")


@respx.mock
async def test_rate_limit_spaces_messages() -> None:
    stamps: list[float] = []

    def record(_req: httpx.Request) -> httpx.Response:
        stamps.append(time.monotonic())
        return ok()

    respx.post(SEND_URL).mock(side_effect=record)
    d = AlertDispatcher(client(), min_interval_s=0.2, coalesce_window_s=0)
    d.submit(AlertLevel.INFO, "a")
    await d.flush()
    d.submit(AlertLevel.INFO, "b")
    await d.flush()
    assert len(stamps) == 2 and stamps[1] - stamps[0] >= 0.18


@respx.mock
async def test_long_message_chunks_are_paced() -> None:
    stamps: list[float] = []

    def record(_req: httpx.Request) -> httpx.Response:
        stamps.append(time.monotonic())
        return ok()

    respx.post(SEND_URL).mock(side_effect=record)
    d = AlertDispatcher(client(), min_interval_s=0.1, coalesce_window_s=0)
    d.submit(AlertLevel.WARN, "z" * 5000)
    await d.flush()
    assert len(stamps) == 2 and stamps[1] - stamps[0] >= 0.09


@respx.mock
async def test_telegram_failure_falls_back_to_console() -> None:
    respx.post(SEND_URL).mock(return_value=httpx.Response(502))
    d = AlertDispatcher(client(sleep=Sleeps(), max_attempts=2), coalesce_window_s=0)
    d.submit(AlertLevel.CRITICAL, "reconciliation drift")
    with capture_logs() as logs:
        await d.flush()
    failed = [e for e in logs if e["event"] == "alert.telegram_failed"]
    assert failed and failed[0]["log_level"] == "critical"
    assert "reconciliation drift" in failed[0]["text"]
    assert TOKEN not in repr(logs)
    assert d.stats.failures == 1


async def test_max_pending_drops_info_not_critical() -> None:
    d = AlertDispatcher(client(), max_pending=3)
    with capture_logs():
        d.submit(AlertLevel.CRITICAL, "c")
        for i in range(5):
            d.submit(AlertLevel.INFO, f"i{i}")
    assert d.pending == 3 and d.stats.dropped == 3


# --- router + templates ---------------------------------------------------------------


async def test_router_formats_kill_pause_alert() -> None:
    bus = EventBus()
    d = AlertDispatcher(client())
    router = AlertRouter(bus, d)
    task = asyncio.create_task(router.run())
    with capture_logs() as logs:
        await bus.publish(KillEvent(active=True, reason="daily loss", actor="auto:daily_loss"))
        await bus.publish(PauseEvent(active=True, scope="all", reason="hourly loss"))
        await bus.publish(AlertEvent(level=AlertLevel.WARN, title="T", body="B"))
        await asyncio.sleep(0.01)
    task.cancel()
    texts = [e["text"] for e in logs if e["event"] == "alert"]
    assert texts[0].startswith("KILL SWITCH ENGAGED") and "daily loss" in texts[0]
    assert texts[1].startswith("PAUSED: all bots")
    assert texts[2] == "T\nB"
    assert d.pending == 3


def test_templates() -> None:
    a = loss_stop_alert("hourly", -4100, -4000)
    assert a.level is AlertLevel.WARN and "this hour" in a.body and "-4,100" in a.body
    b = loss_stop_alert("daily", -10_200, -10_000)
    assert b.level is AlertLevel.CRITICAL and "this day" in b.body and "kill" in b.body
    r = recon_drift_alert("pos mismatch on 123", drift_frac=0.031, unknown_orders=1)
    assert r.level is AlertLevel.CRITICAL and "3.1%" in r.body
    s = sniper_summary_alert(placed=40, filled=12, spent=17_500, budget=35_000,
                             top_fills=["TX Sen D 500 @ 0.31"])
    assert "50%" in s.body and "TX Sen D" in s.body


def test_heartbeat_format() -> None:
    snap = HeartbeatSnapshot(
        ts=datetime(2026, 10, 1, 16, 30, tzinfo=UTC),
        mode="live", kill_active=False, balance=81_234.4, portfolio_value=101_500,
        pnl_day=1500, pnl_total=1500, open_orders=3, positions=12, my_rank=57,
        sniper_status="done: 12 fills",
        health={"status": "ok", "problems": [], "clock": {"drift_ms": 3.2},
                "api": {"error_rate": 0.0, "http_429": 0}, "ws": {"resyncs": 1}},
    )
    text = format_heartbeat(snap)
    assert text.splitlines()[0] == "Heartbeat 12:30 ET (LIVE)"
    assert "Cash: 81,234 | Portfolio value: 101,500" in text
    assert "P&L today: +1,500" in text
    assert "Open orders: 3 | Positions: 12" in text
    assert "Leaderboard rank: 57" in text
    assert "Health: OK (clock drift 3 ms, API errors 0.0%, 429s 0, ws resyncs 1)" in text
    empty = format_heartbeat(HeartbeatSnapshot())
    assert "Cash: n/a" in empty and "Health: n/a" in empty


async def test_heartbeat_beat_and_failure() -> None:
    d = AlertDispatcher(None)

    async def snap() -> HeartbeatSnapshot:
        return HeartbeatSnapshot(kill_active=True)

    async def broken() -> HeartbeatSnapshot:
        raise RuntimeError("db down")

    with capture_logs() as logs:
        await Heartbeat(d, snap).beat()
        await Heartbeat(d, broken).beat()
    alerts = [e for e in logs if e["event"] == "alert"]
    assert alerts[0]["log_level"] == "warning" and "Kill switch: ENGAGED" in alerts[0]["text"]
    assert "could not collect status" in alerts[1]["text"]


def test_token_shape() -> None:
    from sigcup.ops.telegram import looks_like_bot_token

    assert looks_like_bot_token("123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw0")
    assert not looks_like_bot_token("placeholder-token")
    assert not looks_like_bot_token(TOKEN)  # test token is deliberately short
