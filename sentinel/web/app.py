"""Read-only FastAPI dashboard for the Sentinel paper-trading engine.

**What this app can do:** show stored rows. **What it cannot do:** anything else.

* Every route is a ``GET``. There is no route that creates, modifies, cancels or
  approves an order; no route that flips the kill switch, starts or stops a
  cycle, or writes a row. A middleware rejects any other HTTP method with
  ``405`` before it reaches a handler, and
  ``tests/test_web_dashboard.py::test_no_route_can_change_trading_state`` walks
  the router table to prove that only ``GET``/``HEAD``/``OPTIONS`` exist.
* The store is opened read-only (see :mod:`sentinel.web.store`) and the whole
  package contains no write statement.
* Control actions stay in the CLI: ``python -m sentinel.cli kill-switch on``,
  ``... paper``, ``... tick``.
* The language model is consulted only for prose about decisions that already
  exist, only when explicitly asked (``?explain=true``), and its text is served
  with a "machine-generated commentary, not advice" label.

Default bind is ``127.0.0.1:8010`` — deliberately not 8080, 8090, 3000, 5678 or
5432, so it cannot collide with the owner's existing Open WebUI, n8n or Postgres.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.exc import SQLAlchemyError

from ..config import load_fill_config, load_risk_config, load_settings
from ..llm.explain import DISCLAIMER, ExplanationRequest, build_explainer, describe_decision
from ..alerts.telegram import build_alerter
from .store import ReadOnlyStore, redact_url

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8010
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

READ_ONLY_MESSAGE = (
    "This dashboard is strictly read-only: it has no route that can place, "
    "modify or cancel an order, or change any trading state. Use the CLI."
)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_store(settings: Any | None = None) -> ReadOnlyStore:
    """Default store: the configured database, the configured log file."""
    if settings is None:
        try:
            settings = load_settings()
        except Exception:  # noqa: BLE001 - the dashboard must still start
            settings = None
    database_url = os.environ.get("DATABASE_URL") or getattr(settings, "database_url", None)
    log_file = getattr(settings, "log_file", None)
    if log_file and not Path(log_file).is_absolute():
        log_file = str(Path("/srv/sentinel-trading") / log_file)
    limits: dict[str, Any] = {}
    try:
        limits = load_risk_config().as_dict()
    except Exception:  # noqa: BLE001 - limits are display-only here
        limits = {}
    return ReadOnlyStore(database_url=database_url, log_file=log_file, risk_limits=limits)


def build_fees() -> dict[str, Any]:
    try:
        fees = load_fill_config()
        return {"taker_fee_bps": fees.taker_fee_bps, "slippage_bps": fees.slippage_bps}
    except Exception:  # noqa: BLE001
        return {}


def llm_status(explainer: Any) -> dict[str, Any]:
    """State of the explain-only adapter. Calls nothing — no HTTP, no model."""
    health: dict[str, Any] = {}
    try:
        health = dict(explainer.health())
    except Exception:  # noqa: BLE001
        health = {"name": "unknown", "available": False}
    return {
        **health,
        "explain_only": True,
        "gates_trades": False,
        "disclaimer": DISCLAIMER,
        "model_call_on_health": False,
    }


def create_app(
    store: ReadOnlyStore | None = None,
    settings: Any | None = None,
    explainer: Any | None = None,
    alerter: Any | None = None,
) -> FastAPI:
    """Build the dashboard app. Read-only by construction."""
    app = FastAPI(
        title="Sentinel Trading Systems — read-only dashboard",
        description=(
            "Paper-trading research dashboard. Read-only: no endpoint can place, "
            "modify or cancel an order, and trading controls live in the CLI."
        ),
        version="0.2.0",
    )
    app.state.store = store or build_store(settings)
    app.state.explainer = explainer if explainer is not None else build_explainer()
    app.state.alerter = alerter if alerter is not None else build_alerter()
    templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

    # ------------------------------------------------------- read-only guard
    @app.middleware("http")
    async def reject_write_methods(request: Request, call_next):  # type: ignore[no-untyped-def]
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            return JSONResponse(
                status_code=405,
                content={
                    "error": "method_not_allowed",
                    "method": request.method,
                    "detail": READ_ONLY_MESSAGE,
                },
                headers={"Allow": "GET, HEAD, OPTIONS"},
            )
        return await call_next(request)

    def data() -> ReadOnlyStore:
        return app.state.store

    # ------------------------------------------------- unreachable DB is a state
    @app.exception_handler(SQLAlchemyError)
    async def database_unavailable(request: Request, exc: SQLAlchemyError):  # type: ignore[no-untyped-def]
        """A dead database is reported, not concealed and not turned into a 500."""
        return JSONResponse(
            status_code=503,
            content={
                "error": "database_unavailable",
                "detail": f"{type(exc).__name__}: {exc}"[:400],
                "hint": "check DATABASE_URL and that the database is running; /health reports the same state",
                "read_only": True,
            },
        )

    # ------------------------------------------------------------------ health
    @app.get("/health", tags=["health"])
    def health() -> dict[str, Any]:
        """DB reachable, mode is paper, kill switch, candle age, last run id."""
        payload = data().health()
        payload["time"] = _iso_now()
        payload["host"] = DEFAULT_HOST
        payload["port"] = DEFAULT_PORT
        payload["read_only"] = True
        payload["writes_possible"] = False
        payload["llm"] = llm_status(app.state.explainer)
        payload["alerts"] = app.state.alerter.health()
        return payload

    @app.get("/api/health", include_in_schema=False)
    def api_health() -> dict[str, Any]:
        return health()

    @app.get("/api/meta", tags=["health"])
    def meta() -> dict[str, Any]:
        """What this service is, and what it refuses to do."""
        return {
            "service": "sentinel-dashboard",
            "version": "0.2.0",
            "trading_mode": "paper",
            "read_only": True,
            "writes_possible": False,
            "controls_in_cli": [
                "python -m sentinel.cli kill-switch on|off",
                "python -m sentinel.cli tick",
                "python -m sentinel.cli paper --cycles N",
                "python -m sentinel.cli backtest",
            ],
            "endpoints": sorted(
                route.path for route in app.routes if getattr(route, "methods", None)
            ),
            "database_url": redact_url(data().database_url),
            "fees": build_fees(),
            "disclaimer": DISCLAIMER,
            "time": _iso_now(),
        }

    # ------------------------------------------------------------------ tables
    @app.get("/api/signals", tags=["data"])
    def signals(
        limit: int = Query(50, ge=1),
        symbol: str | None = Query(None),
    ) -> dict[str, Any]:
        return data().signals(limit=limit, symbol=symbol)

    @app.get("/api/decisions", tags=["data"])
    def decisions(
        limit: int = Query(50, ge=1),
        approved: bool | None = Query(None, description="filter to approved (true) or rejected (false)"),
    ) -> dict[str, Any]:
        return data().decisions(limit=limit, approved=approved)

    @app.get("/api/positions", tags=["data"])
    def positions() -> dict[str, Any]:
        return data().positions()

    @app.get("/api/fills", tags=["data"])
    def fills(
        limit: int = Query(50, ge=1),
        run_id: str | None = Query(None),
    ) -> dict[str, Any]:
        return data().fills(limit=limit, run_id=run_id)

    @app.get("/api/equity", tags=["pnl"])
    def equity(
        limit: int = Query(500, ge=1),
        run_id: str | None = Query(None),
    ) -> dict[str, Any]:
        return data().equity_curve(limit=limit, run_id=run_id)

    @app.get("/api/pnl", tags=["pnl"])
    def pnl(
        limit: int = Query(500, ge=1),
        run_id: str | None = Query(None),
    ) -> dict[str, Any]:
        return data().pnl(limit=limit, run_id=run_id)

    @app.get("/api/risk", tags=["risk"])
    def risk() -> dict[str, Any]:
        return data().risk_state()

    @app.get("/api/backtests", tags=["data"])
    def backtests(
        limit: int = Query(100, ge=1),
        run_id: str | None = Query(None),
    ) -> dict[str, Any]:
        return data().backtests(limit=limit, run_id=run_id)

    @app.get("/api/runs", tags=["data"])
    def runs(limit: int = Query(50, ge=1)) -> dict[str, Any]:
        return data().runs(limit=limit)

    @app.get("/api/logs", tags=["logs"])
    def logs(lines: int = Query(100, ge=1)) -> dict[str, Any]:
        return data().log_tail(lines=lines)

    @app.get("/api/overview", tags=["data"])
    def overview() -> dict[str, Any]:
        return data().overview()

    # ------------------------------------------------------ display-only prose
    @app.get("/api/llm", tags=["llm"])
    def llm() -> dict[str, Any]:
        """LLM status. Calls nothing: a GET must never block on a model."""
        return llm_status(app.state.explainer)

    @app.get("/api/explanations", tags=["llm"])
    def explanations(
        limit: int = Query(1, ge=1),
        explain: bool = Query(False, description="actually ask the model (off by default)"),
    ) -> dict[str, Any]:
        """Machine-generated commentary on recent decisions.

        Off unless ``explain=true``: the model is only ever asked about verdicts
        that are already stored, and its answer is labelled commentary, not
        advice. When the model is unreachable or returns junk the response says
        so and nothing else changes.
        """
        recent = data().decisions(limit=limit)
        out = []
        for decision in recent["decisions"]:
            request = ExplanationRequest(
                symbol=decision["symbol"],
                side=decision["side"],
                rationale=decision.get("message") or "risk gate verdict",
                reason_code=decision["reason_code"],
                indicators=None,
                equity=None,
                extra={"approved": decision["approved"], "run_id": decision["run_id"]},
            )
            if not explain:
                payload = {
                    "available": False,
                    "text": None,
                    "backend": getattr(app.state.explainer, "name", "unknown"),
                    "unavailable_reason": "not requested (pass explain=true to ask the model)",
                    "disclaimer": DISCLAIMER,
                }
            else:
                payload = describe_decision(app.state.explainer, request)
            out.append(
                {
                    "decision_id": decision["id"],
                    "run_id": decision["run_id"],
                    "symbol": decision["symbol"],
                    "side": decision["side"],
                    "reason_code": decision["reason_code"],
                    "approved": decision["approved"],
                    "explanation": payload,
                }
            )
        return {
            "count": len(out),
            "asked_model": bool(explain),
            "llm": llm_status(app.state.explainer),
            "explanations": out,
            "disclaimer": DISCLAIMER,
        }

    @app.get("/api/alerts", tags=["alerts"])
    def alerts() -> dict[str, Any]:
        """Alert configuration state. The token is never echoed."""
        return {
            "telegram": app.state.alerter.health(),
            "note": (
                "Alerts are outbound notifications only. They are disabled by "
                "default and the bot token is read from the environment, never "
                "stored, never logged and never returned here."
            ),
        }

    # ------------------------------------------------------------------- HTML
    @app.get("/", tags=["html"])
    def index(request: Request):  # type: ignore[no-untyped-def]
        try:
            context = data().overview()
        except HTTPException:  # pragma: no cover - defensive
            raise
        except Exception as exc:  # noqa: BLE001 - an empty/absent DB still renders
            context = {
                "health": {
                    "status": "degraded",
                    "database": {"reachable": False, "error": f"{type(exc).__name__}: {exc}"},
                    "counts": {},
                },
                "risk": {"state": {}, "blocks": {}},
                "pnl": {},
                "signals": {"signals": []},
                "decisions": {"decisions": []},
                "positions": {"positions": []},
                "backtests": {"results": []},
                "runs": {"runs": []},
                "logs": {"entries": []},
            }
        context["request"] = request
        context["disclaimer"] = DISCLAIMER
        context["llm"] = llm_status(app.state.explainer)
        context["alerts"] = app.state.alerter.health()
        context["generated_at"] = _iso_now()
        context["read_only_message"] = READ_ONLY_MESSAGE
        context["fees"] = build_fees()
        return templates.TemplateResponse(request=request, name="index.html", context=context)

    return app


app = create_app()


__all__ = ["create_app", "app", "build_store", "DEFAULT_HOST", "DEFAULT_PORT", "READ_ONLY_MESSAGE"]
