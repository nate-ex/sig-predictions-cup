"""Wiring of the new-market sniper (``--bots newmkt``, key EXTRA5) and the market maker
(``--bots mm``, key EXTRA8) into the app: keys, CLI flags, risk families, live/paper
gating, /status, and the /approve /reject path (Telegram -> control API -> bot)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from sigcup.app import (
    MM_START,
    App,
    AppOptions,
    KeyAssignment,
    mock_settings,
    options_from_args,
    parse_args,
)
from sigcup.bots.new_markets import NewMarketConfig
from sigcup.core.config import Settings
from sigcup.core.models import (
    CORE_KEYS,
    EXTRA_KEYS,
    AlertEvent,
    AlertLevel,
    ExecMode,
    KeyName,
)
from sigcup.ops.control_api import TOKEN_HEADER, create_app
from sigcup.ops.kill_switch import KillSwitch
from sigcup.ops.telegram_bot import control_api_newmkt
from sigcup.risk.limits import DEFAULT_STRATEGIES, RiskConfig
from sigcup.risk.state import RiskState
from tests.risk.fakes import FakeWriteClient, no_sleep

SERVER_ARGS = ["--live-trading", "--live-strategies", "sniper,probe,catcher,recycler",
               "--bots", "sniper,catcher,recycler", "--catcher-deep", "--sniper-until",
               "23:59", "--sniper-interval", "10"]

# ----------------------------------------------------------------------------- keys


def test_settings_read_extra5_to_extra8_from_env_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("SIG_API_KEY_OPS=o\n" + "".join(
        f"SIG_API_KEY_EXTRA{i}=k{i}\n" for i in range(5, 9)))
    s = Settings(_env_file=str(env))
    assert s.available_keys() == [KeyName.OPS, KeyName.EXTRA5, KeyName.EXTRA6,
                                  KeyName.EXTRA7, KeyName.EXTRA8]
    assert s.sig_key(KeyName.EXTRA8).get_secret_value() == "k8"
    assert "k5" not in repr(s)  # SecretStr: never printed


def test_key_assignment_one_key_per_new_bot() -> None:
    ka = KeyAssignment()
    assert ka.newmkt == (KeyName.EXTRA5,) and ka.mm == (KeyName.EXTRA8,)
    assert ka.book_seed == (KeyName.EXTRA3, KeyName.EXTRA6, KeyName.EXTRA7, KeyName.LOGGER)
    others = {*ka.catcher, *ka.recycler, *ka.book_seed, *ka.sniper}
    assert KeyName.EXTRA5 not in others and KeyName.EXTRA8 not in others
    assert MM_START.keys == (KeyName.EXTRA8,) and MM_START.inventory_budget == 20_000
    assert set(CORE_KEYS) | set(EXTRA_KEYS) == set(KeyName)


# ----------------------------------------------------------------------------- CLI / risk


def test_cli_newmkt_and_mm_are_off_by_default() -> None:
    _, o = options_from_args(parse_args(["--mock", *SERVER_ARGS]))
    assert "newmkt" not in o.bots and "mm" not in o.bots
    assert o.live_strategies == frozenset({"sniper", "probe", "catcher", "recycler"})
    assert o.newmkt_auto_verify is True


def test_cli_enables_newmkt_and_mm() -> None:
    args = ["--mock", "--live-trading", "--live-strategies",
            "sniper,probe,catcher,recycler,newmkt,mm", "--bots",
            "sniper,catcher,recycler,newmkt,mm", "--catcher-deep", "--newmkt-no-auto-verify"]
    _, o = options_from_args(parse_args(args))
    assert {"newmkt", "mm"} <= o.bots and {"newmkt", "mm"} <= o.live_strategies
    assert o.mode is ExecMode.LIVE and o.newmkt_auto_verify is False
    with pytest.raises(SystemExit):
        options_from_args(parse_args(["--mock", "--bots", "newmarkets"]))


def test_risk_families_newmkt_and_mm() -> None:
    nm, mm = DEFAULT_STRATEGIES["newmkt"], DEFAULT_STRATEGIES["mm"]
    assert (nm.min_edge, nm.budget, nm.exchange_cap) == (0.07, 30_000, 15_000)
    assert (mm.min_edge, mm.budget, mm.exchange_cap) == (0.01, 20_000, 5_000)
    cfg = RiskConfig(global_mode=ExecMode.LIVE,
                     live_strategies=frozenset({"sniper", "catcher"}))
    # Not listed -> PAPER even though catcher/sniper are live (own family, own flag).
    assert cfg.mode_for("newmkt:ladder") is ExecMode.PAPER
    assert cfg.mode_for("newmkt:snipe") is ExecMode.PAPER
    assert cfg.mode_for("mm") is ExecMode.PAPER
    cfg = cfg.model_copy(update={"live_strategies": frozenset({"newmkt", "mm"})})
    assert cfg.mode_for("newmkt:ladder") is ExecMode.LIVE and cfg.mode_for("mm") is ExecMode.LIVE
    from sigcup.bots.new_markets import LADDER_STRATEGY, SNIPE_STRATEGY

    assert {LADDER_STRATEGY.split(":")[0], SNIPE_STRATEGY.split(":")[0]} == {"newmkt"}


# ----------------------------------------------------------------------------- app


class NoContracts:
    async def contracts_for(self, race: Any) -> tuple[list[Any], list[Any]]:
        return [], []


class NoQuotes:
    async def fetch(self, kalshi: Any, poly: Any) -> list[Any]:
        return []


def _app(tmp_path: Path, settings: Settings | None = None, *,
         bots: frozenset[str] = frozenset({"catcher", "newmkt", "mm"}),
         mode: ExecMode = ExecMode.PAPER, live: frozenset[str] = frozenset(),
         **kw: Any) -> App:
    from sigcup.mock.scenario import build_scenario, mock_state_for
    from sigcup.mock.server import create_app as mock_app

    sc = build_scenario(open_in_s=-60.0, plan=((0.50, 0.50),))
    settings = settings or mock_settings("http://mock/api/v1",
                                         state_file=str(tmp_path / "kill_switch.json"))
    opts = AppOptions(
        target="mock", mode=mode, live_strategies=live, bots=bots, storage="memory",
        transport=httpx.ASGITransport(app=mock_app(mock_state_for(sc))),
        control_api=False, telegram=False, heartbeat=False, leaderboard=False,
        reads_per_min=6_000, seed_reads_per_min=6_000, install_signal_handlers=False,
        mapping=sc.mapping, open_at=sc.open_at, sniper_report_path=None,
        rest_fill_poll_s=0, quote_refresh_s=0, force_bots=True,
        newmkt_contract_source=NoContracts(), newmkt_quote_source=NoQuotes(), **kw)
    return App(settings=settings, options=opts)


def _alerts(sub: Any) -> list[AlertEvent]:
    out: list[AlertEvent] = []
    while (ev := sub.get_nowait()) is not None:
        if isinstance(ev, AlertEvent):
            out.append(ev)
    return out


async def test_app_wires_newmkt_and_mm_on_their_own_keys(tmp_path: Path) -> None:
    app = _app(tmp_path)
    try:
        await app.start()
        nm, mm = app.new_markets, app.market_maker
        assert nm is not None and mm is not None
        assert nm.write_key is KeyName.EXTRA5 and nm.gateway is app.gateways[KeyName.EXTRA5]
        assert nm.http is app.https[KeyName.EXTRA5]  # listing reads on its own key
        assert nm.cfg.fallback_write_keys == () and nm.cfg.read_key == "extra5"
        assert nm.cfg.tournament_id == app.ctx.tournament_id  # type: ignore[union-attr]
        assert nm.cfg.auto_verify is False  # newmkt is PAPER -> every listing needs /approve
        assert nm.cfg.mapping_path is None and nm.cfg.inbox_path is None  # mock: no files
        assert nm.catcher is app.catcher and nm.books is app.books
        assert mm.key_values == ("extra8",)
        assert [ln.gateway for ln in mm.lanes] == [app.gateways[KeyName.EXTRA8]]
        assert mm.cfg.inventory_budget == 20_000
        roles = app.key_roles
        assert roles["newmkt"] == ["extra5"] and roles["mm"] == ["extra8"]
        assert "extra5" not in roles["catcher"] and "extra8" not in roles["catcher"]
        st = app.status()
        assert st["new_markets"]["status"].startswith("new-markets:")
        assert "live_orders" in st["market_maker"] and st["market_maker"]["status"]
        assert st["book_seed"]["keys"] == ["extra3", "extra6", "extra7", "logger"]
        assert app.effective_modes()["newmkt"] == "paper"
        assert app.effective_modes()["mm"] == "paper"
        assert "new_markets" in app.supervisor.tasks  # type: ignore[union-attr]
        assert "market_maker" in app.supervisor.tasks  # type: ignore[union-attr]
    finally:
        await app.shutdown()


async def test_app_never_borrows_a_key_for_newmkt_or_mm(tmp_path: Path) -> None:
    s = mock_settings("http://mock/api/v1", state_file=str(tmp_path / "kill_switch.json"))
    s = s.model_copy(update={"sig_api_key_extra5": None, "sig_api_key_extra8": None})
    app = _app(tmp_path, s)
    sub = app.bus.subscribe(AlertEvent)
    try:
        await app.start()
        assert app.new_markets is None and app.market_maker is None
        crit = {a.title for a in _alerts(sub) if a.level is AlertLevel.CRITICAL}
        assert {"New-market sniper NOT started", "Market maker NOT started"} <= crit
        assert "newmkt" not in app.key_roles and "mm" not in app.key_roles
        assert app.status()["new_markets"] is None
    finally:
        await app.shutdown()


@pytest.mark.parametrize(("live", "auto", "use_catcher"), [
    (frozenset({"newmkt"}), True, False),  # catcher paper, newmkt live: own ladder
    (frozenset({"newmkt", "catcher"}), True, True),  # same mode: catcher rests it
    (frozenset({"catcher"}), False, False),  # newmkt paper: no auto-verify, own ladder
])
async def test_newmkt_live_gating(tmp_path: Path, live: frozenset[str], auto: bool,
                                  use_catcher: bool) -> None:
    app = _app(tmp_path, bots=frozenset({"catcher", "newmkt"}), mode=ExecMode.LIVE,
               live=live)
    try:
        await app.start()
        nm = app.new_markets
        assert nm is not None
        assert nm.cfg.auto_verify is auto and nm.cfg.use_catcher is use_catcher
        assert app.effective_modes()["newmkt"] == ("live" if "newmkt" in live else "paper")
    finally:
        await app.shutdown()


async def test_newmkt_auto_verify_cli_override(tmp_path: Path) -> None:
    app = _app(tmp_path, bots=frozenset({"newmkt"}), mode=ExecMode.LIVE,
               live=frozenset({"newmkt"}), newmkt_auto_verify=False)
    try:
        await app.start()
        assert app.new_markets is not None and app.new_markets.cfg.auto_verify is False
    finally:
        await app.shutdown()


async def test_newmkt_command_paths(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.jsonl"
    app = _app(tmp_path, bots=frozenset({"newmkt"}),
               newmkt_config=NewMarketConfig(mapping_path=None, inbox_path=inbox,
                                             poll_interval_s=3_600))
    try:
        res = await App.newmkt_command(app, "approve", ["1080"])  # before start
        assert res["ok"] is False and "not running" in res["message"]
        await app.start()
        nm = app.new_markets
        assert nm is not None
        res = await app.newmkt_command("approve", ["1080"], "nate:telegram")
        assert res["ok"] is True and res["message"].startswith("Queued /approve 1080")
        assert "not awaiting approval" in res["message"]  # 1080 is not pending
        line = json.loads(inbox.read_text().splitlines()[-1])
        assert line["cmd"] == "approve" and line["exchange_id"] == "1080"
        assert line["actor"] == "nate:telegram"
        res = await app.newmkt_command("approve", ["abc"])
        assert res["ok"] is False and "Not an exchange id" in res["message"]
        # The bot applies the inbox in its own loop; a non-pending id changes nothing.
        assert await nm.process_inbox() == 0
        assert app.mapping is not None and app.mapping.get("1080") is None
    finally:
        await app.shutdown()


async def test_newmkt_command_without_inbox_applies_in_process(tmp_path: Path) -> None:
    app = _app(tmp_path, bots=frozenset({"newmkt"}))
    try:
        await app.start()
        res = await app.newmkt_command("reject", ["1080"])
        assert res["ok"] is True and "not awaiting" in res["message"]
    finally:
        await app.shutdown()


async def test_seed_order_priority_tiers(tmp_path: Path) -> None:
    app = _app(tmp_path, bots=frozenset())
    try:
        await app.start()
        assert app.universe is not None and app.mapping is not None
        ums = app.universe.markets
        mid = [m.market.market_id for m in ums]
        exid = [m.market.exchanges[0].exchange_id for m in ums]
        verified = {r.sig_market_id for r in app.mapping.rows()}
        rest = [m for m in mid if m not in verified]
        held, ordered, cand, deep = rest[50], rest[40], rest[30], rest[20]
        ex_of = dict(zip(mid, exid, strict=True))
        app.exposure = SimpleNamespace(  # type: ignore[assignment]
            expected_positions=lambda: {ex_of[held]: 100.0},
            open_entries=lambda: [SimpleNamespace(exchange_id=ex_of[ordered])])
        app.sniper = SimpleNamespace(last_candidates=[  # type: ignore[assignment]
            SimpleNamespace(market_id=cand, edge=0.05),
            SimpleNamespace(market_id=rest[10], edge=None)])  # no edge: not prioritised
        app.catcher = SimpleNamespace(  # type: ignore[assignment]
            cfg=SimpleNamespace(deep_exchanges=(ex_of[deep], "no-such-exchange")))
        order = app.seed_order()
        assert sorted(order) == sorted(mid) and len(order) == len(mid)
        assert order[:2] == [m for m in mid if m in {held, ordered}]  # universe order
        assert order[2:4] == [m for m in mid if m in {cand, deep}]
        assert set(order[4:4 + len(verified)]) == verified
        assert order.index(rest[10]) > 4 + len(verified) - 1
        # A failing source never blocks a seed: falls back to verified-first.
        app.exposure = SimpleNamespace(expected_positions=lambda: 1 / 0)  # type: ignore[assignment]
        assert set(app.seed_order()[:len(verified)]) == verified
    finally:
        await app.shutdown()


# ----------------------------------------------------------------------------- control API


def _control(tmp_path: Path, token: str | None,
             cmd_fn: Any = "default") -> tuple[TestClient, list[tuple[str, list[str], str]]]:
    calls: list[tuple[str, list[str], str]] = []

    async def fn(cmd: str, ids: Any, actor: str) -> dict[str, Any]:
        calls.append((cmd, list(ids), actor))
        return {"ok": True, "message": f"Queued /{cmd} {' '.join(ids)}."}

    ks = KillSwitch(state=RiskState(tmp_path / "k.json"), clients={"ops": FakeWriteClient()},
                    tournament_id="t-1", sleep=no_sleep)
    api = create_app(kill_switch=ks, token=token,
                     newmkt_command=fn if cmd_fn == "default" else cmd_fn)
    return TestClient(api), calls


def test_control_api_newmkt_token_required_when_configured(tmp_path: Path) -> None:
    c, calls = _control(tmp_path, "s3cret")
    body = {"cmd": "approve", "exchange_ids": ["1080"]}
    assert c.post("/newmkt", json=body).status_code == 401
    assert c.post("/newmkt", json=body, headers={TOKEN_HEADER: "nope"}).status_code == 401
    r = c.post("/newmkt", json=body, headers={TOKEN_HEADER: "s3cret"})
    assert r.status_code == 200 and r.json()["message"] == "Queued /approve 1080."
    assert calls == [("approve", ["1080"], "nate:telegram")]


def test_control_api_newmkt_validation_and_no_token(tmp_path: Path) -> None:
    c, calls = _control(tmp_path, None)
    assert c.post("/newmkt", json={"cmd": "/reject", "exchange_ids": ["7"]}).status_code == 200
    assert calls == [("reject", ["7"], "nate:telegram")]
    assert c.post("/newmkt", json={"cmd": "enable", "exchange_ids": ["7"]}).status_code == 422
    assert c.post("/newmkt", json={"cmd": "approve", "exchange_ids": []}).status_code == 422
    c2, _ = _control(tmp_path, None, cmd_fn=None)
    assert c2.post("/newmkt", json={"cmd": "approve",
                                    "exchange_ids": ["7"]}).status_code == 404


# ----------------------------------------------------------------------------- Telegram


@respx.mock
async def test_control_api_newmkt_client_sends_token_and_returns_message() -> None:
    route = respx.post("http://127.0.0.1:8787/newmkt").mock(return_value=httpx.Response(
        200, json={"ok": True, "message": "Queued /approve 1080."}))
    send = control_api_newmkt("http://127.0.0.1:8787", "tok")
    assert await send("approve", ["1080"]) == "Queued /approve 1080."
    req = route.calls[0].request
    assert req.headers[TOKEN_HEADER] == "tok"
    assert json.loads(req.content) == {"cmd": "approve", "exchange_ids": ["1080"],
                                       "actor": "nate:telegram"}
    respx.post("http://127.0.0.1:8787/newmkt").mock(return_value=httpx.Response(
        401, json={"detail": "bad or missing control token"}))
    assert "refused /approve (HTTP 401" in await send("approve", ["1080"])


@respx.mock
async def test_control_api_newmkt_client_falls_back_to_inbox(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import sigcup.bots.new_markets as nmod

    queued: list[tuple[str, list[str]]] = []

    def fake_cmd(cmd: str, ids: list[str], **_: Any) -> str:
        queued.append((cmd, ids))
        return f"Queued /{cmd} {' '.join(ids)}."

    monkeypatch.setattr(nmod, "telegram_command", fake_cmd)
    respx.post("http://127.0.0.1:8787/newmkt").mock(side_effect=httpx.ConnectError("down"))
    out = await control_api_newmkt("http://127.0.0.1:8787")("reject", ["1081"])
    assert queued == [("reject", ["1081"])] and "queued in file" in out

    def read_only(cmd: str, ids: list[str], **_: Any) -> str:
        raise PermissionError("read-only file system")

    monkeypatch.setattr(nmod, "telegram_command", read_only)
    out = await control_api_newmkt("http://127.0.0.1:8787")("reject", ["1081"])
    assert "could not queue /reject" in out


class _TgHarness:
    def __init__(self, tmp_path: Path, newmkt: Any) -> None:
        from tests.ops.test_telegram_bot import Harness

        self.h = Harness(tmp_path)
        self.h.bot._newmkt = newmkt


@respx.mock
async def test_telegram_approve_reject(tmp_path: Path) -> None:
    from tests.ops.test_telegram_bot import BASE, ok, sent_texts

    send = respx.post(f"{BASE}/sendMessage").mock(return_value=ok())
    calls: list[tuple[str, list[str]]] = []

    async def newmkt(cmd: str, ids: list[str]) -> str:
        calls.append((cmd, ids))
        return f"Queued /{cmd} {' '.join(ids)}."

    t = _TgHarness(tmp_path, newmkt)
    h = t.h
    await h.bot.handle_update(h.msg("/approve 1080", uid=1))
    await h.bot.handle_update(h.msg("/reject 1081 1082", uid=2))
    await h.bot.handle_update(h.msg("/approve", uid=3))
    await h.bot.handle_update(h.msg("/approve abc", uid=4))
    await h.bot.handle_update(h.msg("/approve 1080", chat="999", uid=5))  # not Nate
    await h.bot.handle_update(h.msg("/approve 1080", uid=6, age_s=3_600))  # stale
    assert calls == [("approve", ["1080"]), ("reject", ["1081", "1082"])]
    texts = sent_texts(send)
    assert texts[0] == "Queued /approve 1080." and texts[1] == "Queued /reject 1081 1082."
    assert texts[2].startswith("Usage: /approve") and "Not an exchange id: abc" in texts[3]
    assert len(texts) == 4
    assert h.kills == []  # an approval never touches the kill path


@respx.mock
async def test_telegram_approve_without_hook_and_failing_hook(tmp_path: Path) -> None:
    from tests.ops.test_telegram_bot import BASE, ok, sent_texts

    send = respx.post(f"{BASE}/sendMessage").mock(return_value=ok())
    t = _TgHarness(tmp_path, None)
    await t.h.bot.handle_update(t.h.msg("/approve 1080", uid=1))

    async def boom(cmd: str, ids: list[str]) -> str:
        raise RuntimeError("x")

    t.h.bot._newmkt = boom
    await t.h.bot.handle_update(t.h.msg("/approve 1080", uid=2))
    texts = sent_texts(send)
    assert "not set up" in texts[0] and "failed (RuntimeError)" in texts[1]


def test_help_lists_approve() -> None:
    from sigcup.ops.telegram_bot import HELP

    assert "/approve" in HELP and "/reject" in HELP


def test_mock_server_accepts_all_extra_keys() -> None:
    from sigcup.mock.server import DEFAULT_KEYS

    assert {f"mock-extra{i}" for i in range(1, 9)} <= set(DEFAULT_KEYS)
    assert SecretStr  # imported for settings type parity
