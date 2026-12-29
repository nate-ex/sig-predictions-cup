"""Thin Claude client for structured agent outputs.

``LLMClient`` is the seam tests replace with a fake. ``AnthropicLLM`` uses the official
SDK's ``messages.parse`` with a pydantic ``output_format`` (structured outputs), prompt
caching on the static system block (1-hour TTL, shared by every agent on the same model),
adaptive thinking controlled by ``effort``, and the server-side refusal fallback (beta).
The API key comes from the environment / .env via Settings and is never logged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from sigcup.agents.budget import Usage

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    """The model call failed or returned no valid structured output. The message never
    contains credentials."""


@dataclass(frozen=True)
class LLMRequest:
    model: str
    static_system: str  # identical across agents -> cached
    agent_system: str  # per-agent instructions (after the cache breakpoint)
    user: str  # the data snapshot
    output_type: type[BaseModel]
    max_tokens: int
    effort: str


@dataclass(frozen=True)
class LLMResult:
    parsed: BaseModel
    usage: Usage
    model: str  # model that actually served the request
    stop_reason: str | None
    request_id: str | None = None


class LLMClient(Protocol):
    async def complete(self, req: LLMRequest) -> LLMResult: ...


def _usage(u: Any) -> Usage:
    def g(name: str) -> int:
        v = getattr(u, name, 0)
        return int(v) if isinstance(v, int | float) else 0

    return Usage(input_tokens=g("input_tokens"), output_tokens=g("output_tokens"),
                 cache_creation_input_tokens=g("cache_creation_input_tokens"),
                 cache_read_input_tokens=g("cache_read_input_tokens"))


class AnthropicLLM:
    def __init__(self, api_key: str | None = None, *, use_fallbacks: bool = True,
                 timeout_s: float = 300.0, client: Any = None) -> None:
        if client is None:
            import anthropic

            client = anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_s,
                                              max_retries=2)
        self._client = client
        self._use_fallbacks = use_fallbacks

    def __repr__(self) -> str:
        return f"AnthropicLLM(fallbacks={self._use_fallbacks})"

    async def complete(self, req: LLMRequest) -> LLMResult:
        import anthropic

        system: list[dict[str, Any]] = [
            {"type": "text", "text": req.static_system,
             "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            {"type": "text", "text": req.agent_system},
        ]
        kwargs: dict[str, Any] = {
            "model": req.model,
            "max_tokens": req.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": req.user}],
            "output_format": req.output_type,
            "output_config": {"effort": req.effort},
            "thinking": {"type": "adaptive"},
        }
        if self._use_fallbacks:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        try:
            resp = await self._client.beta.messages.parse(**kwargs)
        except anthropic.RateLimitError as exc:
            raise LLMError(f"rate limited by the Claude API (status {exc.status_code})") from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(f"bad request to the Claude API: {exc.message[:300]}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error status {exc.status_code}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("could not reach the Claude API") from exc
        except ValidationError as exc:
            raise LLMError(f"structured output failed validation: {exc.error_count()} errors"
                           ) from exc
        usage = _usage(getattr(resp, "usage", None))
        model = str(getattr(resp, "model", req.model))
        stop = getattr(resp, "stop_reason", None)
        rid = getattr(resp, "_request_id", None)
        if stop == "refusal":
            raise LLMRefusal(usage, model, "the model declined this request (refusal)")
        parsed = getattr(resp, "parsed_output", None)
        if not isinstance(parsed, req.output_type):
            raise LLMNoOutput(usage, model, f"no structured output (stop_reason={stop})")
        return LLMResult(parsed=parsed, usage=usage, model=model, stop_reason=stop,
                         request_id=rid if isinstance(rid, str) else None)


class LLMBilledError(LLMError):
    """The call reached the API and was billed, but produced nothing usable."""

    def __init__(self, usage: Usage, model: str, message: str) -> None:
        super().__init__(message)
        self.usage = usage
        self.model = model


class LLMRefusal(LLMBilledError):
    pass


class LLMNoOutput(LLMBilledError):
    pass
