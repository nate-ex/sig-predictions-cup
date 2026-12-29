"""Extra SIG API keys (Nate ~14:40 ET): config, app key assignment with fallback, catcher
writes spread across its keys, kill switch on every key (and robust to a bad extra key)."""

from __future__ import annotations

import itertools
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from sigcup.app import App, AppOptions, KeyAssignment, mock_settings
from sigcup.bots.catcher import Catcher
from sigcup.clients.sig_errors import SigApiError
from sigcup.core.clock import FakeClock
from sigcup.core.config import Settings
from sigcup.core.models import (
    CORE_KEYS,
    EXTRA_KEYS,
    AlertEvent,
    ExecMode,
    KeyName,
    PauseEvent,
)
from sigcup.ops.kill_switch import KillSwitch, build_cli_kill, build_kill_clients
from sigcup.risk.state import RiskState
from tests.bots.test_catcher import (
    T0,
    FakeBooks,
    FakeFV,
    FakeGateway,
    FakeMappings,
    _base_cfg,
    ex_id,
)
from tests.risk.fakes import FakeWriteClient, no_sleep

# ----------------------------------------------------------------------------- config


def test_keyname_has_extras_and_groups() -> None:
    assert [k.value for k in EXTRA_KEYS] == [f"extra{i}" for i in range(1, 9)]
    assert set(CORE_KEYS) | set(EXTRA_KEYS) == set(KeyName)


def test_settings_without_extra_keys() -> None:
    s = Settings(_env_file=None, sig_api_key_sniper=SecretStr("a"),
                 sig_api_key_ops=SecretStr("b"))
    assert s.available_keys() == [KeyName.SNIPER, KeyName.OPS]
    with pytest.raises(RuntimeError):
        s.sig_key(KeyName.EXTRA1)


def test_settings_with_extra_keys_and_empty_value_is_unset() -> None:
    s = Settings(_env_file=None, sig_api_key_ops=SecretStr("b"),
                 sig_api_key_extra1=SecretStr("x1"), sig_api_key_extra3=SecretStr("x3"),
                 sig_api_key_extra4=SecretStr("  "))
    assert s.available_keys() == [KeyName.OPS, KeyName.EXTRA1, KeyName.EXTRA3]
    assert s.sig_key(KeyName.EXTRA3).get_secret_value() == "x3"


def test_settings_reads_extra_keys_from_env_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("SIG_API_KEY_OPS=o\nSIG_API_KEY_EXTRA2=e2\n")
    s = Settings(_env_file=str(env))
    assert KeyName.EXTRA2 in s.available_keys()
    assert "e2" not in repr(s)  # never printed


# ----------------------------------------------------------------------------- catcher


class KeyedGateway(FakeGateway):
    def __init__(self, clock: FakeClock, key: KeyName) -> None:
        super().__init__(clock)
        self.bot = key


def two_lane_catcher(**cfg: Any) -> tuple[Catcher, FakeClock, FakeFV, FakeMappings,
                                          FakeBooks, KeyedGateway, KeyedGateway]:
    clock = FakeClock(T0)
    fv, maps, books = FakeFV(clock), FakeMappings(), FakeBooks()
    g1, g2 = KeyedGateway(clock, KeyName.PROBES), KeyedGateway(clock, KeyName.EXTRA1)
    cat = Catcher(gateway=g1, fair_values=fv, mappings=maps, books=books, clock=clock,
                  config=_base_cfg(**cfg), extra_gateways={KeyName.EXTRA1: g2})
    return cat, clock, fv, maps, books, g1, g2


def _add(fv: FakeFV, maps: FakeMappings, books: FakeBooks, ex: str, fair: float) -> None:
    maps.add(ex)
    fv.set(ex, fair)
    books.mm(ex, fair)


async def _run(cat: Catcher, clock: FakeClock, seconds: float, tick: float = 0.5) -> None:
    end = clock.now() + timedelta(seconds=seconds)
    while clock.now() < end and not cat.stopped:
        await cat.step()
        clock.advance(tick)


def _max_in_window(times: list[Any]) -> int:
    return max((sum(1 for u in times if t <= u < t + timedelta(seconds=60)) for t in times),
               default=0)


async def test_catcher_spreads_batches_across_keys_within_per_key_pacing() -> None:
    cat, clock, fv, maps, books, g1, g2 = two_lane_catcher(batch_size=10)
    for i in range(90):  # 180 orders in batches of 10 -> 18 batches
        _add(fv, maps, books, ex_id(i), 0.5)
    await _run(cat, clock, 30)
    assert g1.batches and g2.batches
    assert sum(len(b) for _, b in g1.batches + g2.batches) == 180
    # every intent carries the key of the gateway it was sent through
    assert all(i.bot is KeyName.PROBES for i in g1.intents)
    assert all(i.bot is KeyName.EXTRA1 for i in g2.intents)
    # no slot placed twice
    slots = [(i.exchange_id, i.side) for i in g1.intents + g2.intents]
    assert len(slots) == len(set(slots))
    for g in (g1, g2):  # each key: >= 2.6 s apart and <= 20 writes in any 60 s
        times = [t for t, _ in g.batches]
        gaps = [(b - a).total_seconds() for a, b in itertools.pairwise(times)]
        assert not gaps or min(gaps) >= 2.6 - 1e-9
        assert _max_in_window(times) <= 20
    # roughly twice the single-key throughput: both lanes write in the same ticks
    assert abs(len(g1.batches) - len(g2.batches)) <= 1
    assert cat.summary()["writes_by_key"] == {"probes": len(g1.batches),
                                              "extra1": len(g2.batches)}


async def test_catcher_cancels_spread_across_keys_and_per_key_pacing_holds() -> None:
    cat, clock, fv, maps, books, g1, g2 = two_lane_catcher(batch_size=50)
    for i in range(20):
        _add(fv, maps, books, ex_id(i), 0.5)
    await _run(cat, clock, 3)
    placed = len(cat.orders)
    assert placed == 40
    for i in range(20):  # FV moves everywhere -> 40 cancels
        fv.set(ex_id(i), 0.45)
    await _run(cat, clock, 120)
    cancels = g1.cancels + g2.cancels
    assert len({oid for _, oid in cancels}) == len(cancels) >= 40
    assert g1.cancels and g2.cancels
    for g in (g1, g2):
        writes = sorted([t for t, _ in g.cancels] + [t for t, _ in g.batches])
        gaps = [(b - a).total_seconds() for a, b in itertools.pairwise(writes)]
        assert min(gaps) >= 2.6 - 1e-9
        assert _max_in_window(writes) <= 20
    assert g1.cancel_all_calls == 0 and g2.cancel_all_calls == 0


async def test_catcher_rate_limit_blocks_only_that_key() -> None:
    from sigcup.core.models import RejectReason
    from tests.bots.test_catcher import reject

    cat, clock, fv, maps, books, g1, g2 = two_lane_catcher(batch_size=2)
    for i in range(10):
        _add(fv, maps, books, ex_id(i), 0.5)
    g1.responder = reject(RejectReason.RATE_LIMIT)
    await cat.step()
    assert len(g1.batches) == 1 and len(g2.batches) == 1
    assert not cat.lanes[0].pacer.ready(clock.now() + timedelta(seconds=3))
    assert cat.lanes[1].pacer.ready(clock.now() + timedelta(seconds=3))


async def test_catcher_pause_of_extra_key_scope_stops() -> None:
    from sigcup.core.bus import EventBus

    clock = FakeClock(T0)
    bus = EventBus()
    g1, g2 = KeyedGateway(clock, KeyName.PROBES), KeyedGateway(clock, KeyName.EXTRA1)
    cat = Catcher(gateway=g1, fair_values=FakeFV(clock), mappings=FakeMappings(),
                  books=FakeBooks(), clock=clock, config=_base_cfg(), bus=bus,
                  extra_gateways={KeyName.EXTRA1: g2})
    cat.handle_event(PauseEvent(active=True, scope="extra1", reason="t"))
    assert cat.stopped


def test_catcher_extra_gateway_bound_to_wrong_key_rejected() -> None:
    clock = FakeClock(T0)
    g1, bad = KeyedGateway(clock, KeyName.PROBES), KeyedGateway(clock, KeyName.SNIPER)
    with pytest.raises(ValueError):
        Catcher(gateway=g1, fair_values=FakeFV(clock), mappings=FakeMappings(),
                books=FakeBooks(), clock=clock, extra_gateways={KeyName.EXTRA1: bad})


async def test_catcher_single_key_unchanged() -> None:
    clock = FakeClock(T0)
    fv, maps, books = FakeFV(clock), FakeMappings(), FakeBooks()
    g1 = KeyedGateway(clock, KeyName.PROBES)
    cat = Catcher(gateway=g1, fair_values=fv, mappings=maps, books=books, clock=clock,
                  config=_base_cfg())
    assert [ln.key for ln in cat.lanes] == [KeyName.PROBES]
    for i in range(30):
        _add(fv, maps, books, ex_id(i), 0.5)
    await _run(cat, clock, 10)
    assert sum(len(b) for _, b in g1.batches) == 60


# ----------------------------------------------------------------------------- app wiring


def _app(tmp_path: Path, settings: Settings | None = None, *, state: Any = None,
         **kw: Any) -> tuple[App, Any]:
    from sigcup.mock.scenario import build_scenario, mock_state_for
    from sigcup.mock.server import create_app

    sc = build_scenario(open_in_s=-60.0, plan=((0.50, 0.50),))
    state = state or mock_state_for(sc)
    settings = settings or mock_settings("http://mock/api/v1",
                                         state_file=str(tmp_path / "kill_switch.json"))
    opts = AppOptions(
        target="mock", mode=ExecMode.PAPER, bots=frozenset({"catcher", "recycler", "sniper"}),
        storage="memory", transport=httpx.ASGITransport(app=create_app(state)),
        control_api=False, telegram=False, heartbeat=False, leaderboard=False,
        reads_per_min=6_000, seed_reads_per_min=6_000, install_signal_handlers=False,
        mapping=sc.mapping, open_at=sc.open_at, sniper_report_path=None,
        rest_fill_poll_s=0, quote_refresh_s=0, force_bots=True, **kw)
    return App(settings=settings, options=opts), state


def _alert_titles(app: App, sub: Any) -> list[str]:
    out: list[str] = []
    while (ev := sub.get_nowait()) is not None:
        if isinstance(ev, AlertEvent):
            out.append(ev.title)
    return out


async def test_app_assigns_extra_keys_per_role(tmp_path: Path) -> None:
    app, _ = _app(tmp_path)
    try:
        await app.start()
        assert set(app.https) == set(KeyName)
        assert not app.dropped_keys
        assert app.catcher is not None and app.recycler is not None and app.sniper is not None
        assert [ln.key for ln in app.catcher.lanes] == [KeyName.PROBES, KeyName.EXTRA1]
        assert app.recycler.cfg.key is KeyName.EXTRA2
        assert app.sniper.cfg.keys == (KeyName.SNIPER, KeyName.OPS, KeyName.EXTRA4)
        assert set(app.sniper.gateways) == {KeyName.SNIPER, KeyName.OPS, KeyName.EXTRA4}
        assert app.seeder is not None and app.resync_seeder is not None
        # book seeding: one pool over the read keys, used for resyncs too
        assert app.resync_seeder is app.seeder
        assert app.seeder.keys == ["extra3", "extra6", "extra7", "logger"]
        assert [s._client.http.key_name for s in app.seeder.seeders] == [
            KeyName.EXTRA3, KeyName.EXTRA6, KeyName.EXTRA7, KeyName.LOGGER]
        # each key: own limiter, own write-path gateway bound to it, one shared manager
        assert len({id(lim) for lim in app.limiters.values()}) == len(KeyName)
        assert {k: g.bot for k, g in app.gateways.items()} == {k: k for k in KeyName}
        assert len({id(g._manager) for g in app.gateways.values()}) == 1
        # the kill switch cancels on every key
        assert set(app.kill_switch._clients) == {k.value for k in KeyName}  # type: ignore[union-attr]
        roles = app.status()["keys"]["roles"]
        assert roles["catcher"] == ["probes", "extra1"] and roles["recycler"] == ["extra2"]
        assert roles["book_seed"] == ["extra3", "extra6", "extra7", "logger"]
        assert roles["realtime"] == ["logger"]
        # newmkt / mm are not in --bots: no role, EXTRA5 and EXTRA8 unused
        assert "newmkt" not in roles and "mm" not in roles
        assert app.new_markets is None and app.market_maker is None
    finally:
        await app.shutdown()


async def test_app_falls_back_when_extra_keys_missing(tmp_path: Path) -> None:
    s = mock_settings("http://mock/api/v1", state_file=str(tmp_path / "kill_switch.json"))
    s = s.model_copy(update={f"sig_api_key_{k.value}": None for k in EXTRA_KEYS})
    app, _ = _app(tmp_path, s)
    try:
        await app.start()
        assert set(app.https) == set(CORE_KEYS)
        assert app.catcher is not None and app.recycler is not None and app.sniper is not None
        assert [ln.key for ln in app.catcher.lanes] == [KeyName.PROBES]
        assert app.recycler.cfg.key is KeyName.SNIPER
        assert app.sniper.cfg.keys == (KeyName.SNIPER, KeyName.OPS)
        assert app.seeder is app.resync_seeder
        assert app.seeder is not None and app.seeder.keys == ["logger"]
        assert set(app.kill_switch._clients) == {k.value for k in CORE_KEYS}  # type: ignore[union-attr]
    finally:
        await app.shutdown()


async def test_app_drops_invalid_and_foreign_extra_keys(tmp_path: Path) -> None:
    from sigcup.mock.scenario import build_scenario, mock_state_for

    state = mock_state_for(build_scenario(open_in_s=-60.0, plan=((0.50, 0.50),)))
    state.config.api_keys["mock-extra4"] = "someone-else"  # a different account
    s = mock_settings("http://mock/api/v1", state_file=str(tmp_path / "kill_switch.json"))
    s = s.model_copy(update={"sig_api_key_extra2": SecretStr("revoked-key")})
    app, _ = _app(tmp_path, s, state=state)
    sub = app.bus.subscribe(AlertEvent)
    try:
        await app.start()
        assert set(app.dropped_keys) == {"extra2", "extra4"}
        assert "401" in app.dropped_keys["extra2"] or "403" in app.dropped_keys["extra2"]
        assert "DIFFERENT account" in app.dropped_keys["extra4"]
        assert KeyName.EXTRA2 not in app.https and KeyName.EXTRA2 not in app.gateways
        assert app.recycler is not None and app.recycler.cfg.key is KeyName.SNIPER
        assert app.sniper is not None
        assert app.sniper.cfg.keys == (KeyName.SNIPER, KeyName.OPS)
        assert app.catcher is not None
        assert [ln.key for ln in app.catcher.lanes] == [KeyName.PROBES, KeyName.EXTRA1]
        kill_keys = set(app.kill_switch._clients)  # type: ignore[union-attr]
        assert "extra2" not in kill_keys and "extra4" not in kill_keys
        titles = _alert_titles(app, sub)
        assert "Extra SIG key 'extra2' not used" in titles
        assert "Extra SIG key 'extra4' not used" in titles
        assert "revoked-key" not in json.dumps(app.status(), default=str)
    finally:
        await app.shutdown()


class _FlakyAccount:
    """Stands in for one extra key's client: raises the queued errors, then answers."""

    def __init__(self, real: Any, errors: list[Exception]) -> None:
        self.real, self.errors, self.calls = real, errors, 0

    async def get_account(self) -> Any:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return await self.real.get_account()


async def test_extra_key_transient_failure_is_retried_not_dropped(tmp_path: Path) -> None:
    """SIG slow at startup: a key whose check times out is re-checked and kept; a key
    that keeps timing out is dropped after the retries; a 401 is never retried."""
    from sigcup.clients.sig_errors import SigNetworkError, Unauthorized

    app, _ = _app(tmp_path, verify_extra_keys=False, extra_key_retry_delays_s=(0.0, 0.0))
    try:
        await app.start()
        assert not app.dropped_keys
        slow = _FlakyAccount(app.clients[KeyName.EXTRA2], [SigNetworkError("ReadTimeout")])
        dead = _FlakyAccount(app.clients[KeyName.EXTRA3], [SigNetworkError("t")] * 9)
        bad = _FlakyAccount(app.clients[KeyName.EXTRA4],
                            [Unauthorized(401, "INVALID_API_KEY")] * 9)
        app.clients[KeyName.EXTRA2] = slow  # type: ignore[assignment]
        app.clients[KeyName.EXTRA3] = dead  # type: ignore[assignment]
        app.clients[KeyName.EXTRA4] = bad  # type: ignore[assignment]
        await app._verify_extra_keys()
        assert set(app.dropped_keys) == {"extra3", "extra4"}
        assert slow.calls == 2  # failed once, passed on the retry: kept
        assert dead.calls == 3  # first check + both retries, then dropped
        assert bad.calls == 1  # auth failure: no retry
        assert "SigNetworkError" in app.dropped_keys["extra3"]
        assert "401" in app.dropped_keys["extra4"]
        assert KeyName.EXTRA2 in app.clients and KeyName.EXTRA1 in app.clients
    finally:
        await app.shutdown()


async def test_extra_key_retries_stop_at_the_time_budget(tmp_path: Path) -> None:
    from sigcup.clients.sig_errors import SigNetworkError

    app, _ = _app(tmp_path, verify_extra_keys=False, extra_key_retry_delays_s=(0.0, 0.0),
                  extra_key_retry_budget_s=0.0)
    try:
        await app.start()
        dead = _FlakyAccount(app.clients[KeyName.EXTRA3], [SigNetworkError("t")] * 9)
        app.clients[KeyName.EXTRA3] = dead  # type: ignore[assignment]
        await app._verify_extra_keys()
        assert dead.calls == 1 and set(app.dropped_keys) == {"extra3"}
    finally:
        await app.shutdown()


async def test_app_key_assignment_is_configurable(tmp_path: Path) -> None:
    ka = KeyAssignment(catcher=(KeyName.EXTRA1, KeyName.EXTRA4), recycler=(KeyName.OPS,),
                       book_seed=(KeyName.LOGGER,), sniper=(KeyName.SNIPER,))
    app, _ = _app(tmp_path, keys=ka)
    try:
        await app.start()
        assert app.catcher is not None and app.recycler is not None and app.sniper is not None
        assert [ln.key for ln in app.catcher.lanes] == [KeyName.EXTRA1, KeyName.EXTRA4]
        assert app.catcher.cfg.key is KeyName.EXTRA1
        assert app.recycler.cfg.key is KeyName.OPS
        assert app.sniper.cfg.keys == (KeyName.SNIPER,)
        assert app.seeder is app.resync_seeder
    finally:
        await app.shutdown()


# ----------------------------------------------------------------------------- kill switch


async def test_kill_switch_cancels_on_every_key_including_extras(tmp_path: Path) -> None:
    clients = {k.value: FakeWriteClient(name=k.value) for k in KeyName}
    for c in clients.values():
        c.script("cancel_all", 1)
    ks = KillSwitch(state=RiskState(tmp_path / "k.json"), clients=clients,
                    tournament_id="t-1", sleep=no_sleep)
    rep = await ks.engage("x", "t")
    assert rep.confirmed and rep.cancelled == {k.value: 1 for k in KeyName}


async def test_kill_switch_gives_up_on_rejected_extra_key_only(tmp_path: Path) -> None:
    ok, bad = FakeWriteClient(name="ops"), FakeWriteClient(name="extra3")
    ok.script("cancel_all", 2)
    bad.script("cancel_all", SigApiError(401, "UNAUTHORIZED"))
    ks = KillSwitch(state=RiskState(tmp_path / "k.json"), clients={"ops": ok, "extra3": bad},
                    tournament_id="t-1", sleep=no_sleep)
    rep = await ks.engage("x", "t")
    assert rep.confirmed and rep.cancelled == {"ops": 2, "extra3": 0}
    assert len(bad.calls["cancel_all"]) == 1


async def test_kill_switch_core_key_401_still_retried(tmp_path: Path) -> None:
    c = FakeWriteClient(name="ops")
    c.script("cancel_all", SigApiError(401, "UNAUTHORIZED"), 3)
    ks = KillSwitch(state=RiskState(tmp_path / "k.json"), clients={"ops": c},
                    tournament_id="t-1", sleep=no_sleep)
    rep = await ks.engage("x", "t")
    assert rep.confirmed and rep.cancelled == {"ops": 3}
    assert len(c.calls["cancel_all"]) == 2


async def test_build_kill_clients_includes_extras_and_honours_filter(tmp_path: Path) -> None:
    s = Settings(_env_file=None, sig_api_key_ops=SecretStr("k-ops"),
                 sig_api_key_extra1=SecretStr("k-x1"), sig_api_key_extra2=SecretStr("k-x2"),
                 sig_base_url="https://mock.invalid/api/v1")
    t = httpx.MockTransport(lambda r: httpx.Response(200, json={"cancelled": 0}))
    clients, https = build_kill_clients(s, tournament_id="t", transport=t)
    assert set(clients) == {"ops", "extra1", "extra2"}
    for h in https:
        await h.aclose()
    clients, https = build_kill_clients(s, tournament_id="t", transport=t,
                                        keys=[KeyName.OPS, KeyName.EXTRA2])
    assert set(clients) == {"ops", "extra2"}
    for h in https:
        await h.aclose()


async def test_cli_kill_confirms_despite_revoked_extra_key(tmp_path: Path) -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        auth = req.headers["authorization"]
        seen.append(auth)
        if auth == "Bearer k-x1":
            return httpx.Response(401, json={"error": {"code": "UNAUTHORIZED",
                                                       "message": "bad key"}})
        return httpx.Response(200, json={"cancelled": 1})

    s = Settings(_env_file=None, sig_api_key_ops=SecretStr("k-ops"),
                 sig_api_key_extra1=SecretStr("k-x1"), sig_tournament_id="t-9",
                 sig_base_url="https://mock.invalid/api/v1",
                 kill_switch_state_file=str(tmp_path / "k.json"))
    cli = await build_cli_kill(s, transport=httpx.MockTransport(handler), sleep=no_sleep)
    try:
        rep = await cli.kill_switch.engage("cli", "manual:cli")
    finally:
        await cli.aclose()
    assert rep.confirmed and rep.cancelled["ops"] == 1
    assert seen.count("Bearer k-x1") == 1
