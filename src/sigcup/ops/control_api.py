"""Local control API for the dashboard (bind 127.0.0.1 only).

- ``GET  /status``  -> kill/pause state (with ``killed_at`` / ``paused_at`` /
                       ``halted_s``), whatever the injected status function reports, and
                       ``alerts``: Telegram delivery health (sent, failed, consecutive
                       failures, last error, ``degraded``).
- ``POST /kill``    -> engage the kill switch (no token: killing is risk-reducing, and the
                       API is reachable only from the box / an SSH tunnel).
- ``POST /enable``  -> re-enable trading. Nate only: requires header
                       ``X-Control-Token`` equal to ``CONTROL_API_TOKEN`` from ``.env``.
                       If no token is configured, enabling over HTTP is impossible
                       (fail closed; use the CLI).
- ``POST /newmkt``  -> new-market sniper ``/approve`` / ``/reject`` (from the Telegram
                       bot, which runs in the dashboard process). Only GATES a listing the
                       bot marked pending; never places an order. If ``CONTROL_API_TOKEN``
                       is configured the header is required; otherwise localhost-only
                       (like ``/kill``) since the API binds 127.0.0.1.
- ``POST /sweep_forecast`` -> one sweep forecast (JSON object) for the bucket bot
                       (bots/sweep_buckets.py). DATA only: validated strictly by the bot,
                       changes where buckets rest, never places an order. Same protection
                       as ``/newmkt``. 422 with the reason if rejected.
- ``GET  /thinness`` -> full thinness table (ops/thinness.py): per exchange, how far a
                       market buy/sell of a given dollar size pushes the price from fair
                       value. READ-ONLY analytics computed from in-memory books; no SIG
                       calls, never places an order. ``/status`` carries a compact summary.
- ``GET  /tune``    -> every live-tunable setting with its current value (bucket bot,
                       recycler, risk limits), the restart-only ones, the saved overrides.
- ``POST /tune``    -> ``{"target": "bucket"|"recycler"|"limits", "set": {field: value},
                       "reason": "..."}``: validated against the target's pydantic model
                       and applied to the RUNNING bot / risk manager (no restart), saved to
                       ``data/runtime_overrides.json`` and re-applied at startup. 422 with
                       the reason for an unknown / invalid / restart-only field. Can RAISE
                       risk: same protection as ``/newmkt`` (token header if configured).
- ``POST /bucket/manual`` -> add one manual deep bucket (JSON object) or several (a JSON
                       list). ``price`` is the price of the side WE BUY (``catch_side``).
                       Example, someone market-buys YES on a longshot with fair 0.01 up to
                       0.60 -> we buy NO at 0.40:
                       ``{"exchange_id": "1077", "catch_side": "no", "price": 0.40,
                       "cost": 5000, "ttl_h": 12, "note": "thin book"}`` (optional
                       ``"refill": false``). DATA for the bucket bot: the order itself goes
                       through the risk manager from the bot's next tick.
- ``GET  /bucket/manual`` -> the manual buckets with live status (resting, fills, gift).
- ``DELETE /bucket/manual/{id}`` -> remove one; its resting orders are cancelled.
"""

from __future__ import annotations

import contextlib
import hmac
from collections.abc import Awaitable, Callable, Generator, Sequence
from datetime import UTC, datetime
from typing import Any

import uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from sigcup.core.config import PROJECT_ROOT
from sigcup.ops.alerts import halt_info
from sigcup.ops.kill_switch import KillSwitch
from sigcup.ops.runtime_tuning import RuntimeTuner, TuneError

HOST = "127.0.0.1"
TOKEN_HEADER = "X-Control-Token"


class _ControlSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"), env_file_encoding="utf-8", extra="ignore"
    )
    control_api_token: SecretStr | None = None


def control_token_from_env() -> str | None:
    tok = _ControlSettings().control_api_token
    value = tok.get_secret_value() if tok is not None else ""
    return value or None


class KillBody(BaseModel):
    reason: str = "manual kill from dashboard"


class EnableBody(BaseModel):
    reason: str = Field(min_length=3)


class NewMarketBody(BaseModel):
    cmd: str = Field(pattern=r"^/?(approve|reject)$")
    exchange_ids: list[str] = Field(min_length=1, max_length=20)
    actor: str = Field(default="nate:telegram", max_length=64)


NewMarketCommand = Callable[[str, Sequence[str], str], Awaitable[dict[str, Any]]]
SweepForecastCommand = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


def halt_fields(state: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
    """Since-when facts for ``/status`` (dashboard banner, halt_watch.py): ``killed_at``,
    ``paused_at`` (ISO or None), ``kill_actor``, ``halted_s`` (seconds since the earliest
    of the two, None when not halted)."""
    info = halt_info(state)
    since = info["since"]
    now = now or datetime.now(UTC)
    return {
        "kill_actor": state.get("kill_actor") or "",
        "killed_at": info["killed_at"].isoformat() if info["killed_at"] else None,
        "paused_at": info["paused_at"].isoformat() if info["paused_at"] else None,
        "halted_s": round((now - since).total_seconds(), 1) if since is not None else None,
    }


def _token_ok(token: str, given: str | None) -> bool:
    return given is not None and hmac.compare_digest(given.encode(), token.encode())


def create_app(
    *,
    kill_switch: KillSwitch,
    token: str | None,
    status: Callable[[], dict[str, Any]] | None = None,
    newmkt_command: NewMarketCommand | None = None,
    sweep_forecast: SweepForecastCommand | None = None,
    thinness: Callable[[], dict[str, Any] | None] | None = None,
    tuner: RuntimeTuner | None = None,
    manual_buckets: Callable[[], Any | None] | None = None,
    alerts: Callable[[], dict[str, Any]] | None = None,
) -> FastAPI:
    app = FastAPI(title="sigcup control", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/status")
    async def get_status() -> dict[str, Any]:
        ks = kill_switch
        ks.state.refresh()
        out: dict[str, Any] = {
            "killed": ks.state.killed,
            "kill_reason": ks.state.kill_reason,
            "paused": ks.state.paused,
            "pause_reason": ks.state.pause_reason,
            **halt_fields(ks.state.as_dict()),
        }
        if status is not None:
            out.update(status())
        if alerts is not None:
            try:
                out["alerts"] = alerts()
            except Exception as exc:  # /status must answer even if this breaks
                out["alerts"] = {"error": type(exc).__name__}
        return out

    @app.get("/thinness")
    async def get_thinness() -> dict[str, Any]:
        table = thinness() if thinness is not None else None
        if table is None:
            raise HTTPException(status_code=404, detail="thinness tracker not wired")
        return table

    @app.post("/kill")
    async def post_kill(body: KillBody | None = None) -> dict[str, Any]:
        reason = body.reason if body is not None else KillBody().reason
        report = await kill_switch.engage(reason, "manual:dashboard")
        return {"killed": True, "confirmed": report.confirmed, "cancelled": report.cancelled,
                "state_persisted": report.state_persisted}

    @app.post("/enable")
    async def post_enable(
        body: EnableBody,
        x_control_token: str | None = Header(default=None, alias=TOKEN_HEADER),
    ) -> dict[str, Any]:
        if token is None:
            raise HTTPException(status_code=403, detail="CONTROL_API_TOKEN not configured")
        if not _token_ok(token, x_control_token):
            raise HTTPException(status_code=401, detail="bad or missing control token")
        await kill_switch.enable(body.reason, "manual:dashboard")
        return {"killed": False, "reason": body.reason}

    @app.post("/newmkt")
    async def post_newmkt(
        body: NewMarketBody,
        x_control_token: str | None = Header(default=None, alias=TOKEN_HEADER),
    ) -> dict[str, Any]:
        if token is not None and not _token_ok(token, x_control_token):
            raise HTTPException(status_code=401, detail="bad or missing control token")
        if newmkt_command is None:
            raise HTTPException(status_code=404, detail="new-market bot not wired")
        return await newmkt_command(body.cmd.lstrip("/"), body.exchange_ids, body.actor)

    @app.post("/sweep_forecast")
    async def post_sweep_forecast(
        body: dict[str, Any],
        x_control_token: str | None = Header(default=None, alias=TOKEN_HEADER),
    ) -> dict[str, Any]:
        if token is not None and not _token_ok(token, x_control_token):
            raise HTTPException(status_code=401, detail="bad or missing control token")
        if sweep_forecast is None:
            raise HTTPException(status_code=404, detail="sweep-bucket bot not wired")
        res = await sweep_forecast(body)
        if not res.get("ok"):
            raise HTTPException(status_code=422, detail=str(res.get("error", "rejected")))
        return res

    def _guard(given: str | None) -> None:
        if token is not None and not _token_ok(token, given):
            raise HTTPException(status_code=401, detail="bad or missing control token")

    @app.get("/tune")
    async def get_tune() -> dict[str, Any]:
        if tuner is None:
            raise HTTPException(status_code=404, detail="runtime tuning not wired")
        return tuner.values()

    @app.post("/tune")
    async def post_tune(
        body: dict[str, Any],
        x_control_token: str | None = Header(default=None, alias=TOKEN_HEADER),
    ) -> dict[str, Any]:
        _guard(x_control_token)
        if tuner is None:
            raise HTTPException(status_code=404, detail="runtime tuning not wired")
        extra = sorted(set(body) - {"target", "set", "reason", "actor"})
        reason = str(body.get("reason", "")).strip()
        try:
            if extra:
                raise TuneError(f"unknown key(s) in the request: {', '.join(extra)}")
            if len(reason) < 3:
                raise TuneError("'reason' is required (it goes into the log and the alert)")
            changes = body.get("set")
            if not isinstance(changes, dict):
                raise TuneError("'set' must be an object {field: value}")
            return tuner.tune(str(body.get("target", "")), changes, reason=reason,
                              actor=str(body.get("actor", "nate:api"))[:64])
        except TuneError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    def _bucket_bot() -> Any:
        bot = manual_buckets() if manual_buckets is not None else None
        if bot is None:
            raise HTTPException(status_code=404, detail="sweep-bucket bot not running")
        return bot

    @app.get("/bucket/manual")
    async def get_manual() -> dict[str, Any]:
        rows = _bucket_bot().list_manual()
        return {"count": len(rows), "buckets": rows}

    @app.post("/bucket/manual")
    async def post_manual(
        body: dict[str, Any] | list[dict[str, Any]],
        x_control_token: str | None = Header(default=None, alias=TOKEN_HEADER),
    ) -> dict[str, Any]:
        """Add manual deep bucket(s). ``price`` = price of the side WE BUY: someone
        market-buys YES on a longshot with fair 0.01 up to 0.60 -> we buy NO at 0.40
        (``{"exchange_id": "...", "catch_side": "no", "price": 0.40, "cost": 5000}``).
        A list is all-or-nothing per item: each item is accepted or rejected alone."""
        _guard(x_control_token)
        bot = _bucket_bot()
        items = body if isinstance(body, list) else [body]
        if not items:
            raise HTTPException(status_code=422, detail="empty list")
        results = [bot.add_manual(item, origin="api") for item in items]
        added = [r["bucket"] for r in results if r.get("ok")]
        errors = [{"index": i, "error": r.get("error")}
                  for i, r in enumerate(results) if not r.get("ok")]
        if not added:
            raise HTTPException(status_code=422, detail=errors if len(items) > 1
                                else str(errors[0]["error"]))
        return {"ok": not errors, "added": added, "rejected": errors}

    @app.delete("/bucket/manual/{manual_id}")
    async def delete_manual(
        manual_id: str,
        x_control_token: str | None = Header(default=None, alias=TOKEN_HEADER),
    ) -> dict[str, Any]:
        _guard(x_control_token)
        res: dict[str, Any] = _bucket_bot().remove_manual(manual_id, origin="api")
        if not res.get("ok"):
            raise HTTPException(status_code=404, detail=str(res.get("error")))
        return res

    return app



class _EmbeddedServer(uvicorn.Server):
    """uvicorn inside the app: the app owns SIGINT/SIGTERM. Without this, uvicorn
    captures Ctrl-C, returns early, and the supervisor reports a false crash."""

    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        yield

async def serve(app: FastAPI, port: int) -> None:  # pragma: no cover - thin wrapper
    config = uvicorn.Config(app, host=HOST, port=port, log_level="warning", lifespan="off")
    await _EmbeddedServer(config).serve()
