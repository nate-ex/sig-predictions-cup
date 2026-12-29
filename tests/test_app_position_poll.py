"""App wiring of the fast position poll and the silent-feed fill poll (2026-10-03)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from sigcup.app import App, AppOptions, mock_settings
from sigcup.core.models import Fill
from sigcup.core.ratelimit import Priority
from sigcup.ops.position_poll import PositionPollConfig


def _app(**opts: Any) -> tuple[App, list[str]]:
    app = App(settings=mock_settings(), options=AppOptions(target="mock", **opts))
    spawned: list[str] = []
    app.supervisor = SimpleNamespace(  # type: ignore[assignment]
        spawn=lambda name, fn, **kw: spawned.append(name), summary=lambda: {})
    app.exposure = SimpleNamespace(expected_positions=dict)  # type: ignore[assignment]
    return app, spawned


def test_off_by_default_outside_live() -> None:
    app, spawned = _app()
    app._start_position_poll(SimpleNamespace(get_positions=None))  # type: ignore[arg-type]
    app._ops_client = SimpleNamespace()  # type: ignore[assignment]
    app._start_silent_fill_poll()
    assert app.position_poller is None and app.silent_fill_poller is None and spawned == []
    live = AppOptions(target="live")
    assert live.flag(live.position_poll) is True
    assert AppOptions(target="live", reconcile=False).reconcile is False


def test_position_poll_wired_with_high_priority_and_status() -> None:
    app, spawned = _app(position_poll=True,
                        position_poll_config=PositionPollConfig(interval_s=20.0))

    async def get_positions() -> list[Any]:
        return []

    app._start_position_poll(SimpleNamespace(get_positions=get_positions))  # type: ignore[arg-type]
    pp = app.position_poller
    assert pp is not None and spawned == ["position_poll"]
    assert pp.cfg.interval_s == 20.0 and pp.cfg.priority is Priority.HIGH
    app.exposure = None  # status() reads the real book otherwise
    assert app.status()["position_poll"]["enabled"] is True
    # Needs reconciliation (it is what acts on a mismatch).
    off, spawned_off = _app(position_poll=True, reconcile=False)
    off._start_position_poll(SimpleNamespace(get_positions=get_positions))  # type: ignore[arg-type]
    assert off.position_poller is None and spawned_off == []


async def test_silent_feed_starts_the_rest_fill_fallback() -> None:
    """Connected-but-silent feed: the fill poller turns active (before 2026-10-03 the
    REST fill poller only ran when realtime failed to CONNECT)."""
    app, spawned = _app(position_poll=True, realtime=True)
    calls: list[dict[str, Any]] = []

    async def get_fills(**kw: Any) -> list[Fill]:
        calls.append(kw)
        return []

    app._ops_client = SimpleNamespace(get_fills=get_fills)  # type: ignore[assignment]
    app._start_silent_fill_poll()
    fp = app.silent_fill_poller
    assert fp is not None and spawned == ["silent_fill_poll"]
    feed = {"healthy": True}
    app.realtime = SimpleNamespace(feed_health=lambda: feed)  # type: ignore[assignment]
    assert fp.is_active() is False  # healthy feed: idle
    feed = {"healthy": False, "sockets_connected": True, "delivering": False}
    assert fp.is_active() is True  # connected but silent: reads fills over REST
    await fp.poll_once()
    assert calls == [{"max_pages": 1, "limit": 200}]  # one page, not the whole history
    # The realtime-failed fallback poller already reads fills: do not double up.
    app._fallback_poll = SimpleNamespace(task=SimpleNamespace(done=lambda: False))  # type: ignore[assignment]
    assert fp.is_active() is False
    app._fallback_poll = None
    app.realtime = None  # realtime never started: the fallback poller's job
    assert fp.is_active() is False
    app.exposure = None
    assert app.status()["silent_fill_poll"]["interval_s"] == 30.0
