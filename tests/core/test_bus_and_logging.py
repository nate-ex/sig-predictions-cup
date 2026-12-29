from sigcup.core.bus import EventBus
from sigcup.core.logging import REDACTED, redact_value
from sigcup.core.models import AlertEvent, AlertLevel, KillEvent


async def test_bus_filters_by_type_and_fans_out() -> None:
    bus = EventBus()
    kills = bus.subscribe(KillEvent, name="kills")
    everything = bus.subscribe(name="all")
    await bus.publish(AlertEvent(level=AlertLevel.INFO, title="hi"))
    await bus.publish(KillEvent(active=True, reason="test", actor="manual:cli"))
    assert isinstance(await kills.get(), KillEvent)
    assert kills.get_nowait() is None
    assert isinstance(await everything.get(), AlertEvent)
    assert isinstance(await everything.get(), KillEvent)
    kills.close()
    await bus.publish(KillEvent(active=False, reason="x", actor="manual:cli"))
    assert kills.get_nowait() is None


def test_redaction() -> None:
    row = {
        "headers": {"Authorization": "Bearer sk_live_abc123", "Accept": "json"},
        "msg": "calling with Bearer abc.def-ghi",
        "url": "https://api.telegram.org/bot123:ABC/sendMessage",
        "nested": [{"api_key": "x"}, "-----BEGIN PRIVATE KEY-----\nAAA\n-----END PRIVATE KEY-----"],
    }
    out = redact_value(row)
    assert out["headers"]["Authorization"] == REDACTED
    assert out["headers"]["Accept"] == "json"
    assert "abc.def" not in out["msg"]
    assert "123:ABC" not in out["url"]
    assert out["nested"][0]["api_key"] == REDACTED
    assert "AAA" not in out["nested"][1]


def test_stdlib_url_logs_are_silenced_and_redacted(capsys: object) -> None:
    import logging

    from sigcup.core.logging import configure_logging

    configure_logging()
    logging.getLogger("httpx").info("POST https://api.telegram.org/bot123:SECRET/sendMessage")
    logging.getLogger("other").warning("GET https://api.telegram.org/bot123:SECRET/getMe")
    out = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "SECRET" not in out
