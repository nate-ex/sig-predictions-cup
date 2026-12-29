"""Telegram command bot: answers Nate's commands with plain-English status.

Long-polls ``getUpdates``. Only messages from ``Settings.telegram_chat_id`` are answered;
anything else is ignored and logged (chat id only, never the text). Replies always go to
Nate's chat through ``TelegramClient.send_message`` and are paced to at most 1 message
per second.

Commands: /status /positions /pnl /orders /kill /approve /reject /help. ``/kill`` is
two-step: it asks for ``/kill CONFIRM`` within 60 s, then asks the trading app to stop
(control API ``/kill``), falling back to the CLI kill if the app does not answer. There
is NO /enable: turning trading back on increases risk, so Nate does that at the terminal.
``/approve <id>`` / ``/reject <id>`` answer the new-market bot's requests (control API
``/newmkt``): they only verify/reject a flagged NEW listing's mapping, never place orders.

Safety on start: updates that were already waiting before the bot started (or are older
than ``max_age_s``) are skipped, so an old "/kill CONFIRM" can never fire by surprise.

Security: the bot token is part of every Telegram URL. Nothing here logs a URL, a request,
or a raw exception message (see ``sigcup.ops.telegram.safe_error``).
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import structlog
from pydantic import SecretStr

from sigcup.ops.control_api import TOKEN_HEADER
from sigcup.ops.dashboard_queries import (
    DashboardData,
    Snapshot,
    fmt_cents,
    fmt_money,
    kill_word,
    open_clock,
)
from sigcup.ops.remote_kill import KillResult
from sigcup.ops.telegram import TELEGRAM_API, TelegramClient, TelegramError, safe_error

log = structlog.get_logger(__name__)

CONFIRM_WINDOW_S = 60.0
POLL_TIMEOUT_S = 25
MIN_REPLY_INTERVAL_S = 1.0

HELP = (
    "Commands:\n"
    "/status - is trading on, money, open orders, positions\n"
    "/positions - top 15 positions with profit/loss\n"
    "/pnl - profit/loss by strategy\n"
    "/orders - open orders\n"
    "/kill - STOP EVERYTHING (cancel all orders, halt bots). Asks you to confirm.\n"
    "/approve <exchange id> - let the new-market bot trade a NEW listing it flagged\n"
    "/reject <exchange id> - never trade that new listing\n"
    "/help - this list\n"
    "To turn trading back on after a kill, use the terminal: sigcup enable --reason '...'"
)

KillFn = Callable[[str], Awaitable[KillResult]]
# /approve, /reject -> reply text. Only GATES a new listing (mapping verified/rejected);
# never places an order.
NewMarketFn = Callable[[str, list[str]], Awaitable[str]]
_EXCHANGE_ID = re.compile(r"^\d{1,12}$")


def control_api_newmkt(control_url: str, token: str | None = None, *,
                       http: httpx.AsyncClient | None = None,
                       timeout_s: float = 15.0) -> NewMarketFn:
    """``NewMarketFn`` over the trading app's control API (``POST /newmkt``); the app
    queues the command for the new-market bot, which confirms with its own alert. If
    the app does not answer, falls back to appending the bot's inbox file directly
    (works only where ``data/`` is writable; the dashboard container mounts it
    read-only, so there it reports the failure instead)."""
    from sigcup.bots.new_markets import telegram_command

    url = f"{control_url.rstrip('/')}/newmkt"

    async def send(cmd: str, ids: list[str]) -> str:
        headers = {TOKEN_HEADER: token} if token else {}
        client = http or httpx.AsyncClient(timeout=timeout_s)
        try:
            r = await client.post(url, json={"cmd": cmd, "exchange_ids": ids,
                                             "actor": "nate:telegram"}, headers=headers)
            body = r.json() if r.headers.get("content-type", "").startswith(
                "application/json") else {}
            if r.status_code == 200 and isinstance(body, dict):
                return str(body.get("message") or "Sent.")
            detail = body.get("detail") if isinstance(body, dict) else None
            return f"The trading app refused /{cmd} (HTTP {r.status_code}: {detail})."
        except (httpx.HTTPError, ValueError) as exc:
            log.error("telegram_bot.newmkt_control_api_failed", error=type(exc).__name__)
        finally:
            if http is None:
                await client.aclose()
        try:
            return telegram_command(cmd, ids) + " (trading app not answering: queued in file)"
        except OSError as exc:
            return (f"Could not reach the trading app and could not queue /{cmd} "
                    f"({type(exc).__name__}). Try again in a minute.")

    return send


def parse_command(text: str) -> tuple[str, list[str]] | None:
    """``"/Kill@SigBot confirm"`` -> ("kill", ["confirm"]). None if not a command."""
    text = (text or "").strip()
    if not text.startswith("/"):
        return None
    parts = text.split()
    cmd = parts[0][1:].split("@", 1)[0].lower()
    if not cmd:
        return None
    return cmd, [p.lower() for p in parts[1:]]


# --------------------------------------------------------------------------------------
# Reply text (pure functions of a Snapshot)
# --------------------------------------------------------------------------------------


def status_text(s: Snapshot) -> str:
    h, m = s.header, s.money
    modes = ", ".join(f"{x.family}={x.mode}" for x in h.strategies) or "n/a"
    state = kill_word(h)
    why = ""
    if h.killed:
        why = f"\nWhy: {h.kill_reason or 'no reason recorded'}"
    elif h.paused:
        why = f"\nWhy paused: {h.pause_reason or 'no reason recorded'}"
    app = "" if h.app_reachable else "\nWARNING: the trading app is not answering."
    est = " (estimate)" if m.estimated else ""
    rank = "unranked" if m.rank is None else f"#{m.rank}"
    return (
        f"{state}{why}{app}\n"
        f"Modes: {modes}\n"
        f"{open_clock(s.taken_at, h.open_at)}\n"
        f"Cash: {fmt_money(m.cash)} | Value: {fmt_money(m.portfolio_value)}{est}\n"
        f"P&L today: {fmt_money(m.pnl_today, True)} | since start: "
        f"{fmt_money(m.pnl_total, True)}\n"
        f"Rank: {rank}\n"
        f"Open orders: {len(s.open_orders)} | Positions: {len(s.positions)}"
        + ("" if s.db_ok else "\n(database unreachable: numbers may be missing)")
    )


def positions_text(s: Snapshot, top: int = 15) -> str:
    if not s.positions:
        return "No positions yet."
    ps = sorted(s.positions, key=lambda p: -(p.value or 0))[:top]
    lines = [f"Top {len(ps)} of {len(s.positions)} positions (value, P&L):"]
    for p in ps:
        lines.append(f"- {p.title[:60]} | {p.side} {p.shares:,.0f} @ {fmt_cents(p.avg_cost)}"
                     f" now {fmt_cents(p.price)} | {fmt_money(p.value)} "
                     f"({fmt_money(p.unrealized, True)})")
    tot = sum(p.unrealized or 0 for p in s.positions)
    lines.append(f"Total unrealized P&L: {fmt_money(tot, True)}")
    return "\n".join(lines)


def pnl_text(s: Snapshot) -> str:
    if not s.strategies:
        return "No strategy data yet."
    lines = ["P&L by strategy (realized + unrealized):"]
    for st in s.strategies:
        edge = "n/a" if st.avg_edge is None else f"{st.avg_edge * 100:+.1f} pts"
        lines.append(
            f"- {st.family} [{st.mode}]: {fmt_money(st.realized + st.unrealized, True)} "
            f"(realized {fmt_money(st.realized, True)}, open {fmt_money(st.unrealized, True)})"
            f" | spent {fmt_money(st.cost)} | {st.orders_filled}/{st.orders_sent} orders "
            f"filled | avg edge {edge} | {st.rejected} blocked")
    m = s.money
    lines.append(f"Account P&L since start: {fmt_money(m.pnl_total, True)}"
                 + (" (estimate)" if m.estimated else ""))
    return "\n".join(lines)


def orders_text(s: Snapshot, top: int = 20) -> str:
    if not s.open_orders:
        return "No open orders."
    lines = [f"{len(s.open_orders)} open order(s):"]
    for o in s.open_orders[:top]:
        lines.append(f"- {o.strategy}: {o.action} {o.side} {(o.quantity or 0):,.0f} @ "
                     f"{fmt_cents(o.price)} on {o.title[:50]} ({o.status_text}, "
                     f"{o.filled:,.0f} filled)")
    if len(s.open_orders) > top:
        lines.append(f"... and {len(s.open_orders) - top} more (see the dashboard).")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# The bot
# --------------------------------------------------------------------------------------


class TelegramCommandBot:
    def __init__(
        self,
        *,
        token: SecretStr,
        chat_id: str,
        data: DashboardData,
        kill: KillFn,
        newmkt: NewMarketFn | None = None,
        http: httpx.AsyncClient | None = None,
        sender: TelegramClient | None = None,
        base_url: str = TELEGRAM_API,
        poll_timeout_s: int = POLL_TIMEOUT_S,
        min_interval_s: float = MIN_REPLY_INTERVAL_S,
        confirm_window_s: float = CONFIRM_WINDOW_S,
        max_age_s: float = 120.0,
        monotonic: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._token = token
        self.chat_id = str(chat_id)
        self.data = data
        self._kill = kill
        self._newmkt = newmkt
        self._http = http
        self._owns_http = http is None
        self._base_url = base_url.rstrip("/")
        self.sender = sender or TelegramClient(token, self.chat_id, http=http,
                                               base_url=base_url, sleep=sleep)
        self.poll_timeout_s = poll_timeout_s
        self.min_interval_s = min_interval_s
        self.confirm_window_s = confirm_window_s
        self.max_age_s = max_age_s
        self._mono = monotonic
        self._wall = wall
        self._sleep = sleep
        self.offset: int | None = None
        self._last_send: float | None = None
        self._kill_pending_until: float | None = None
        self.ignored_chats: int = 0

    def __repr__(self) -> str:
        return f"TelegramCommandBot(chat_id={self.chat_id!r})"

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=self.poll_timeout_s + 10)
        return self._http

    async def aclose(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None
        await self.sender.aclose()

    # ---------------------------------------------------------------- Telegram I/O

    async def get_updates(self, timeout_s: int) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"timeout": timeout_s, "allowed_updates": ["message"]}
        if self.offset is not None:
            payload["offset"] = self.offset
        url = f"{self._base_url}/bot{self._token.get_secret_value()}/getUpdates"
        try:
            r = await self._client().post(url, json=payload, timeout=timeout_s + 10)
        except httpx.HTTPError as exc:
            raise TelegramError(safe_error(exc, self._token.get_secret_value())) from None
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code != 200 or not isinstance(body, dict) or not body.get("ok"):
            desc = str(body.get("description", ""))[:120] if isinstance(body, dict) else ""
            raise TelegramError(f"getUpdates HTTP {r.status_code} {desc}".strip())
        result = body.get("result")
        return [u for u in result if isinstance(u, dict)] if isinstance(result, list) else []

    async def reply(self, text: str) -> None:
        """Send to Nate's chat, at most one message per ``min_interval_s``."""
        if self._last_send is not None:
            wait = self.min_interval_s - (self._mono() - self._last_send)
            if wait > 0:
                await self._sleep(wait)
        try:
            await self.sender.send_message(text)
        except TelegramError as exc:
            log.error("telegram_bot.reply_failed", error=str(exc))
        finally:
            self._last_send = self._mono()

    # ---------------------------------------------------------------- handling

    async def skip_backlog(self) -> int:
        """Mark everything already waiting as read without acting on it."""
        updates = await self.get_updates(0)
        if updates:
            self.offset = max(int(u.get("update_id", 0)) for u in updates) + 1
        if updates:
            log.warning("telegram_bot.skipped_backlog", n=len(updates))
        return len(updates)

    async def handle_update(self, upd: dict[str, Any]) -> None:
        uid = upd.get("update_id")
        if isinstance(uid, int):
            self.offset = max(self.offset or 0, uid + 1)
        msg = upd.get("message")
        if not isinstance(msg, dict):
            return
        chat = msg.get("chat")
        chat_id = str(chat.get("id")) if isinstance(chat, dict) else None
        if chat_id != self.chat_id:
            self.ignored_chats += 1
            log.warning("telegram_bot.ignored_chat", chat_id=chat_id)
            return
        date = msg.get("date")
        if isinstance(date, int | float) and self._wall() - float(date) > self.max_age_s:
            log.warning("telegram_bot.ignored_old_message", age_s=self._wall() - float(date))
            return
        parsed = parse_command(str(msg.get("text") or ""))
        if parsed is None:
            await self.reply("I only understand commands. Send /help for the list.")
            return
        cmd, args = parsed
        log.info("telegram_bot.command", command=cmd)
        await self.handle_command(cmd, args)

    async def handle_command(self, cmd: str, args: list[str]) -> None:
        if cmd in ("help", "start"):
            await self.reply(HELP)
            return
        if cmd == "kill":
            await self._handle_kill(args)
            return
        if cmd in ("status", "positions", "pnl", "orders"):
            try:
                snap = await self.data.snapshot()
            except Exception as exc:
                log.error("telegram_bot.snapshot_failed", error=type(exc).__name__)
                await self.reply(f"Couldn't read the data right now ({type(exc).__name__}). "
                                 "The dashboard may say more.")
                return
            text = {"status": status_text, "positions": positions_text, "pnl": pnl_text,
                    "orders": orders_text}[cmd](snap)
            await self.reply(text)
            return
        if cmd in ("approve", "reject"):
            await self._handle_newmkt(cmd, args)
            return
        if cmd == "enable":
            await self.reply("Re-enabling trading is terminal-only (it increases risk): "
                             "sigcup enable --reason '...'")
            return
        await self.reply(f"Unknown command /{cmd}. Send /help for the list.")

    async def _handle_newmkt(self, cmd: str, args: list[str]) -> None:
        """/approve | /reject <exchange id>...: forwarded to the new-market bot, which
        accepts it only for listings it flagged as awaiting approval."""
        if self._newmkt is None:
            await self.reply("New-market approvals are not set up in this process.")
            return
        ids = [a for a in args if a]
        if not ids:
            await self.reply(f"Usage: /{cmd} <exchange id>, e.g. /{cmd} 1080")
            return
        bad = [a for a in ids if not _EXCHANGE_ID.match(a)]
        if bad:
            await self.reply(f"Not an exchange id: {', '.join(bad)}. "
                             f"Usage: /{cmd} <exchange id>")
            return
        try:
            text = await self._newmkt(cmd, ids)
        except Exception as exc:
            log.error("telegram_bot.newmkt_failed", error=type(exc).__name__)
            text = f"/{cmd} failed ({type(exc).__name__}). Nothing was changed."
        await self.reply(text)

    async def _handle_kill(self, args: list[str]) -> None:
        now = self._mono()
        if args[:1] == ["confirm"]:
            pending = self._kill_pending_until
            if pending is None:
                await self.reply("Send /kill first, then /kill CONFIRM within 60 s.")
                return
            if now > pending:
                self._kill_pending_until = None
                await self.reply("Too late (more than 60 s). Send /kill again if you still "
                                 "want to stop everything.")
                return
            self._kill_pending_until = None
            await self.reply("Stopping everything now...")
            try:
                res = await self._kill("manual kill from Telegram")
            except Exception as exc:
                log.critical("telegram_bot.kill_failed", error=type(exc).__name__)
                await self.reply("KILL FAILED to run. Run `sigcup kill` in a terminal NOW.")
                return
            await self.reply(res.message)
            return
        self._kill_pending_until = now + self.confirm_window_s
        await self.reply("This cancels ALL orders and stops all bots.\n"
                         "Reply /kill CONFIRM within 60 s to do it.")

    # ---------------------------------------------------------------- loop

    async def poll_once(self) -> int:
        updates = await self.get_updates(self.poll_timeout_s)
        for u in updates:
            await self.handle_update(u)
        return len(updates)

    async def run(self) -> None:
        backoff = 1.0
        while True:
            try:
                await self.skip_backlog()
                break
            except TelegramError as exc:
                log.error("telegram_bot.start_failed", error=str(exc))
                await self._sleep(min(backoff, 60.0))
                backoff *= 2
        log.info("telegram_bot.started", chat_id=self.chat_id)
        backoff = 1.0
        while True:
            try:
                await self.poll_once()
                backoff = 1.0
            except TelegramError as exc:
                # 409 = another poller/webhook on this bot: back off longer.
                delay = 30.0 if "409" in str(exc) else min(backoff, 60.0)
                log.error("telegram_bot.poll_failed", error=str(exc), retry_in_s=delay)
                await self._sleep(delay)
                backoff *= 2
            except Exception as exc:  # never let one bad update kill the bot
                log.exception("telegram_bot.unexpected", error=type(exc).__name__)
                await self._sleep(5.0)


__all__ = [
    "HELP",
    "TelegramCommandBot",
    "control_api_newmkt",
    "orders_text",
    "parse_command",
    "pnl_text",
    "positions_text",
    "status_text",
]
