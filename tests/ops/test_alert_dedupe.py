"""Telegram de-dupe (Nate 2026-10-02): identical alerts within 10 min are sent once."""

from __future__ import annotations

from sigcup.core.models import AlertLevel
from sigcup.ops.alerts import AlertDispatcher, _dedupe_key


class _TG:
    configured = True


def test_dedupe_key_collapses_cancel_all_and_heartbeat() -> None:
    a = _dedupe_key("Kill: cancel-all on 'probes' failing\nretrying")
    b = _dedupe_key("Kill: cancel-all on 'extra4' failing\nretrying")
    assert a == b
    assert _dedupe_key("Heartbeat 01:23 ET\nx") == _dedupe_key("Heartbeat 01:53 ET\ny")
    k1 = _dedupe_key("KILL SWITCH ENGAGED\nWhy: drift 1062\nmore")
    k2 = _dedupe_key("KILL SWITCH ENGAGED\nWhy: unknown order 5\nmore")
    assert k1 != k2  # a new reason is never muted


def test_duplicates_within_window_not_queued() -> None:
    t = [0.0]
    d = AlertDispatcher(_TG(), monotonic=lambda: t[0], dedupe_window_s=600)  # type: ignore[arg-type]
    d.submit(AlertLevel.CRITICAL, "KILL SWITCH ENGAGED\nWhy: x")
    d.submit(AlertLevel.CRITICAL, "KILL SWITCH ENGAGED\nWhy: x")
    assert d.pending == 1 and d.stats.deduped == 1
    t[0] = 601.0
    d.submit(AlertLevel.CRITICAL, "KILL SWITCH ENGAGED\nWhy: x")
    assert d.pending == 2
