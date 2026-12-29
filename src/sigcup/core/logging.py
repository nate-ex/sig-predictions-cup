"""structlog setup with secret redaction. Never log API keys, tokens, or private keys."""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

_SENSITIVE_KEYS = re.compile(
    r"(authorization|api[_-]?key|x-api-key|token|secret|password|private[_-]?key|anonkey)",
    re.IGNORECASE,
)
_BEARER = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_TELEGRAM_URL = re.compile(r"(api\.telegram\.org/bot)[^/\s]+")
_PEM = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)

REDACTED = "***REDACTED***"


def redact_value(value: Any) -> Any:
    if isinstance(value, str):
        value = _BEARER.sub(r"\1" + REDACTED, value)
        value = _TELEGRAM_URL.sub(r"\1" + REDACTED, value)
        return _PEM.sub(REDACTED, value)
    if isinstance(value, dict):
        return {
            k: (REDACTED if isinstance(k, str) and _SENSITIVE_KEYS.search(k) else redact_value(v))
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return type(value)(redact_value(v) for v in value)
    return value


def _redact_processor(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    for k in list(event_dict.keys()):
        if _SENSITIVE_KEYS.search(k):
            event_dict[k] = REDACTED
        else:
            event_dict[k] = redact_value(event_dict[k])
    return event_dict


# Third-party loggers that print full request URLs. Telegram URLs embed the bot token,
# so these must never log at INFO (they bypass our structlog redaction).
_URL_LOGGERS = ("httpx", "httpcore", "urllib3", "websockets")


def silence_url_loggers() -> None:
    for name in _URL_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


class _RedactFilter(logging.Filter):
    """Defense in depth for stdlib log records (third-party libraries)."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_value(record.getMessage())
        record.args = None
        return True


def configure_logging(level: str = "INFO", json: bool = True) -> None:
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=level)
    silence_url_loggers()
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, _RedactFilter) for f in handler.filters):
            handler.addFilter(_RedactFilter())
    renderer: Any = (
        structlog.processors.JSONRenderer() if json else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _redact_processor,
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level)),
        cache_logger_on_first_use=True,
    )
