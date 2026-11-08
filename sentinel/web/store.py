"""Read-only query layer for the dashboard.

**This module is the dashboard's only door to the database, and it opens it
read-only.** Every statement below is a ``SELECT``; there is no ``add``,
``flush``, ``commit``, ``update``, ``delete``, ``drop`` or DDL anywhere in
``sentinel/web/``. That is not a convention, it is asserted by
``tests/test_web_dashboard.py::test_web_layer_contains_no_write_paths``.

The datastore also never imports the risk gate, the strategy or the engine: it
can only *observe* rows that the engine already wrote. Control actions (the kill
switch, running a cycle) stay in the CLI.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import desc, func, select

from ..db.models import (
    BacktestResultRow,
    Candle as CandleRow,
    Decision,
    EquitySnapshot,
    FillRow,
    OrderRow,
    PositionRow,
    Run,
    SignalRow,
    SystemState,
)
from ..db.session import KILL_SWITCH_KEY, make_engine, make_session_factory, resolve_database_url

UTC = timezone.utc

#: Never more than this many rows per response, whatever the caller asks for.
MAX_LIMIT = 500
DEFAULT_LIMIT = 50
#: Longest log tail we will serve.
MAX_LOG_LINES = 500


def redact_url(url: str) -> str:
    """Hide the password in a database URL — the dashboard may be screenshotted."""
    try:
        from sqlalchemy.engine import make_url

        return make_url(url).render_as_string(hide_password=True)
    except Exception:  # noqa: BLE001 - never fail a health check over cosmetics
        return "<unparseable database url>"


def _clamp(value: int | None, default: int = DEFAULT_LIMIT, maximum: int = MAX_LIMIT) -> int:
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if number <= 0:
        return default
    return min(number, maximum)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _age_seconds(value: datetime | None, now: datetime | None = None) -> float | None:
    if value is None:
        return None
    reference = now or datetime.now(UTC)
    moment = value if value.tzinfo else value.replace(tzinfo=UTC)
    return round((reference - moment).total_seconds(), 1)


def build_read_only_engine(url: str):
    """An engine that physically cannot write.

    For SQLite the file is opened with ``mode=ro`` (a URI), so the dashboard
    cannot create, truncate or modify the database even by accident — a missing
    file reports as unreachable instead of being created empty. For PostgreSQL
    the connection is opened normally but nothing in this package issues a
    statement that is not a ``SELECT``.
    """
    if url.startswith("sqlite"):
        from sqlalchemy import create_engine

        path = url.split("sqlite:///")[-1]
        if path and path != ":memory:":
            return create_engine(
                f"sqlite:///file:{path}?mode=ro&uri=true",
                future=True,
                connect_args={"check_same_thread": False, "uri": True},
            )
    return make_engine(url)


class ReadOnlyStore:
    """SELECT-only access to the audit database."""

    def __init__(
        self,
        database_url: str | None = None,
        log_file: str | None = None,
        risk_limits: dict[str, Any] | None = None,
    ) -> None:
        self.database_url = resolve_database_url(database_url)
        self.log_file = log_file
        self.risk_limits = dict(risk_limits or {})
        self._engine = None
        self._factory = None
        self._error: str | None = None

    # ------------------------------------------------------------------ wiring
    @property
    def engine(self):
        if self._engine is None:
            self._engine = build_read_only_engine(self.database_url)
        return self._engine

    @property
    def factory(self):
        if self._factory is None:
            self._factory = make_session_factory(self.engine)
        return self._factory

    def _session(self):
        return self.factory()

    # ------------------------------------------------------------------ health
    def health(self) -> dict[str, Any]:
        """Is the database reachable, is it paper mode, is the data fresh?"""
        payload: dict[str, Any] = {
            "service": "sentinel-dashboard",
            "read_only": True,
            "trading_mode": "paper",
            "database": {
                "reachable": False,
                "dialect": None,
                "url": redact_url(self.database_url),
                "error": None,
            },
            "kill_switch": {"engaged": None, "note": None, "updated_at": None},
            "newest_candle": None,
            "last_run_id": None,
            "counts": {},
        }
        try:
            with self._session() as session:
                session.execute(select(1))
                payload["database"]["reachable"] = True
                payload["database"]["dialect"] = self.engine.dialect.name
                self._error = None

                kill_switch = session.get(SystemState, KILL_SWITCH_KEY)
                note = session.get(SystemState, f"{KILL_SWITCH_KEY}_note")
                payload["kill_switch"] = {
                    "engaged": bool(kill_switch.value) if kill_switch else False,
                    "note": (note.value if note else None),
                    "updated_at": _iso(kill_switch.updated_at) if kill_switch else None,
                }

                newest = session.execute(
                    select(CandleRow).order_by(desc(CandleRow.time)).limit(1)
                ).scalar_one_or_none()
                if newest is not None:
                    payload["newest_candle"] = {
                        "symbol": newest.symbol,
                        "granularity": newest.granularity,
                        "time": _iso(newest.time),
                        "age_seconds": _age_seconds(newest.time),
                        "close": newest.close,
                    }

                latest_run = session.execute(
                    select(Run).order_by(desc(Run.started_at)).limit(1)
                ).scalar_one_or_none()
                payload["last_run_id"] = latest_run.run_id if latest_run else None

                for name, model in (
                    ("runs", Run),
                    ("candles", CandleRow),
                    ("signals", SignalRow),
                    ("decisions", Decision),
                    ("orders", OrderRow),
                    ("fills", FillRow),
                    ("positions", PositionRow),
                    ("equity_snapshots", EquitySnapshot),
                    ("backtest_results", BacktestResultRow),
                ):
                    payload["counts"][name] = int(
                        session.execute(select(func.count(model.id))).scalar_one()
                    )
        except Exception as exc:  # noqa: BLE001 - an unreachable DB is a reportable state
            self._error = f"{type(exc).__name__}: {exc}"
            payload["database"]["error"] = self._error[:400]
            payload["status"] = "degraded"
            return payload
        payload["status"] = "ok"
        return payload

    # ------------------------------------------------------------------ tables
    def signals(self, limit: int | None = None, symbol: str | None = None) -> dict[str, Any]:
        limit = _clamp(limit)
        with self._session() as session:
            stmt = select(SignalRow).order_by(desc(SignalRow.ts), desc(SignalRow.id)).limit(limit)
            if symbol:
                stmt = stmt.where(SignalRow.symbol == symbol)
            rows = session.execute(stmt).scalars().all()
            return {
                "count": len(rows),
                "limit": limit,
                "signals": [
                    {
                        "id": r.id,
                        "run_id": r.run_id,
                        "ts": _iso(r.ts),
                        "bar_time": _iso(r.bar_time),
                        "symbol": r.symbol,
                        "strategy": r.strategy,
                        "side": r.side,
                        "confidence": r.confidence,
                        "entry_reference": r.entry_reference,
                        "stop": r.stop,
                        "take_profit": r.take_profit,
                        "acted_on": bool(r.acted_on),
                        "rationale": r.rationale,
                        "indicators": r.indicators or {},
                    }
                    for r in rows
                ],
            }

    def decisions(
        self,
        limit: int | None = None,
        approved: bool | None = None,
        include_checks: bool = True,
    ) -> dict[str, Any]:
        """Recent risk verdicts, each with the reason it was approved/rejected."""
        limit = _clamp(limit)
        with self._session() as session:
            stmt = select(Decision).order_by(desc(Decision.id)).limit(limit)
            if approved is not None:
                stmt = stmt.where(Decision.approved.is_(bool(approved)))
            rows = session.execute(stmt).scalars().all()
            return {
                "count": len(rows),
                "limit": limit,
                "decisions": [
                    {
                        "id": r.id,
                        "run_id": r.run_id,
                        "ts": _iso(r.ts),
                        "symbol": r.symbol,
                        "side": r.side,
                        "approved": bool(r.approved),
                        "reason_code": r.reason_code,
                        "message": r.message,
                        "requested_qty": r.requested_qty,
                        "approved_qty": r.approved_qty,
                        "price": r.price,
                        "signal_id": r.signal_id,
                        "failed_checks": [
                            {
                                "name": c.get("name"),
                                "reason": c.get("reason"),
                                "detail": str(c.get("detail") or "")[:240],
                            }
                            for c in (r.checks or [])
                            if isinstance(c, dict) and not c.get("passed", True)
                        ]
                        if include_checks
                        else [],
                    }
                    for r in rows
                ],
            }

    def positions(self) -> dict[str, Any]:
        """Newest snapshot per symbol, plus which of them are still open."""
        with self._session() as session:
            rows = session.execute(
                select(PositionRow).order_by(desc(PositionRow.ts), desc(PositionRow.id))
            ).scalars().all()
        latest: dict[str, dict[str, Any]] = {}
        for row in rows:
            if row.symbol in latest:
                continue
            latest[row.symbol] = {
                "symbol": row.symbol,
                "run_id": row.run_id,
                "ts": _iso(row.ts),
                "qty": row.qty,
                "avg_entry": row.avg_entry,
                "mark_price": row.mark_price,
                "market_value": row.market_value,
                "unrealized_pnl": row.unrealized_pnl,
                "realized_pnl": row.realized_pnl,
                "fees_paid": row.fees_paid,
                "is_open": bool(row.is_open),
            }
        return {
            "count": len(latest),
            "positions": list(latest.values()),
            "open_positions": [p for p in latest.values() if p["is_open"]],
        }

    def equity_curve(self, limit: int | None = None, run_id: str | None = None) -> dict[str, Any]:
        limit = _clamp(limit, default=500, maximum=MAX_LIMIT)
        with self._session() as session:
            stmt = select(EquitySnapshot).order_by(desc(EquitySnapshot.ts), desc(EquitySnapshot.id)).limit(limit)
            if run_id:
                stmt = stmt.where(EquitySnapshot.run_id == run_id)
            rows = session.execute(stmt).scalars().all()
        points = [
            {
                "ts": _iso(r.ts),
                "label": r.label,
                "run_id": r.run_id,
                "equity": r.equity,
                "cash": r.cash,
                "positions_value": r.positions_value,
                "realized_pnl": r.realized_pnl,
                "unrealized_pnl": r.unrealized_pnl,
                "peak_equity": r.peak_equity,
                "drawdown_pct": r.drawdown_pct,
            }
            for r in reversed(rows)
        ]
        return {"count": len(points), "limit": limit, "points": points}

    def pnl(self, limit: int | None = None, run_id: str | None = None) -> dict[str, Any]:
        """Paper P&L: latest state, the curve behind it, and the fee drag."""
        curve = self.equity_curve(limit=limit, run_id=run_id)
        points = curve["points"]
        latest = points[-1] if points else None
        with self._session() as session:
            fill_stmt = select(FillRow).order_by(desc(FillRow.ts), desc(FillRow.id))
            if run_id:
                fill_stmt = fill_stmt.where(FillRow.run_id == run_id)
            fills = session.execute(fill_stmt.limit(MAX_LIMIT)).scalars().all()
        fees_paid = round(sum(f.fee for f in fills), 8)
        slippage = round(sum(f.slippage_cost for f in fills), 8)
        starting = points[0]["equity"] if points else None
        return {
            "run_id": run_id,
            "latest": latest,
            "starting_equity": starting,
            "total_return_pct": (
                round((latest["equity"] - starting) / starting * 100.0, 6)
                if latest and starting
                else None
            ),
            "peak_equity": latest["peak_equity"] if latest else None,
            "current_drawdown_pct": latest["drawdown_pct"] if latest else None,
            "fees_paid": fees_paid,
            "slippage_cost": slippage,
            "fill_count": len(fills),
            "curve_points": curve["count"],
            "equity_curve": points,
            "note": (
                "Simulated paper P&L from stored fills and equity snapshots. "
                "No real money has ever moved through this system."
            ),
        }

    def risk_state(self) -> dict[str, Any]:
        """Current risk posture: limits in force, live exposure, blocked state."""
        health = self.health()
        positions = self.positions()
        open_positions = positions["open_positions"]
        gross_exposure = round(sum(p["market_value"] for p in open_positions), 8)
        by_symbol = {p["symbol"]: round(p["market_value"], 8) for p in open_positions}

        with self._session() as session:
            latest_equity = session.execute(
                select(EquitySnapshot).order_by(desc(EquitySnapshot.ts), desc(EquitySnapshot.id)).limit(1)
            ).scalar_one_or_none()
            equity = latest_equity.equity if latest_equity else None
            peak = latest_equity.peak_equity if latest_equity else None
            drawdown = latest_equity.drawdown_pct if latest_equity else None

            midnight = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
            day_start = session.execute(
                select(EquitySnapshot)
                .where(EquitySnapshot.ts <= midnight)
                .order_by(desc(EquitySnapshot.ts))
                .limit(1)
            ).scalar_one_or_none()
            day_baseline = day_start.equity if day_start else (latest_equity.equity if latest_equity else None)
            daily_pnl = (
                round(equity - day_baseline, 8) if equity is not None and day_baseline else None
            )
            daily_pnl_pct = (
                round(daily_pnl / day_baseline * 100.0, 6) if daily_pnl is not None and day_baseline else None
            )

            rejections = dict(
                session.execute(
                    select(Decision.reason_code, func.count(Decision.id))
                    .where(Decision.approved.is_(False))
                    .group_by(Decision.reason_code)
                ).all()
            )
            since = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=24)
            rejections_24h = dict(
                session.execute(
                    select(Decision.reason_code, func.count(Decision.id))
                    .where(Decision.approved.is_(False), Decision.ts >= since)
                    .group_by(Decision.reason_code)
                ).all()
            )
            vetoes = dict(
                session.execute(
                    select(OrderRow.status, func.count(OrderRow.id)).group_by(OrderRow.status)
                ).all()
            )

        limits = self.risk_limits
        limit_for = lambda key: limits.get(key)  # noqa: E731 - tiny local helper
        daily_limit = limit_for("daily_loss_limit_pct")
        drawdown_limit = limit_for("max_drawdown_pct")
        return {
            "kill_switch": health.get("kill_switch", {}),
            "trading_mode": "paper",
            "limits": limits,
            "state": {
                "equity": equity,
                "peak_equity": peak,
                "drawdown_pct": drawdown,
                "daily_pnl": daily_pnl,
                "daily_pnl_pct": daily_pnl_pct,
                "open_positions": len(open_positions),
                "gross_exposure": gross_exposure,
                "gross_exposure_pct_of_equity": (
                    round(gross_exposure / equity * 100.0, 6) if equity else None
                ),
                "exposure_by_symbol": by_symbol,
                "daily_loss_limit_pct": daily_limit,
                "max_drawdown_pct": drawdown_limit,
            },
            "blocks": {
                "kill_switch_engaged": bool(health.get("kill_switch", {}).get("engaged")),
                "daily_loss_limit_hit": (
                    daily_pnl_pct is not None
                    and daily_limit is not None
                    and daily_pnl_pct <= -abs(float(daily_limit))
                ),
                "drawdown_limit_hit": (
                    drawdown is not None
                    and drawdown_limit is not None
                    and abs(drawdown) >= abs(float(drawdown_limit))
                ),
                "max_open_positions_reached": (
                    limit_for("max_open_positions") is not None
                    and len(open_positions) >= int(limit_for("max_open_positions"))
                ),
            },
            "rejections_by_reason": rejections,
            "rejections_by_reason_24h": rejections_24h,
            "order_status_counts": vetoes,
            "note": (
                "Posture only. The dashboard cannot change any of it: the kill "
                "switch and every other control live in the CLI."
            ),
        }

    def backtests(self, limit: int | None = None, run_id: str | None = None) -> dict[str, Any]:
        limit = _clamp(limit, default=100)
        with self._session() as session:
            stmt = select(BacktestResultRow).order_by(desc(BacktestResultRow.id)).limit(limit)
            if run_id:
                stmt = stmt.where(BacktestResultRow.run_id == run_id)
            rows = session.execute(stmt).scalars().all()
        return {
            "count": len(rows),
            "limit": limit,
            "results": [
                {
                    "id": r.id,
                    "run_id": r.run_id,
                    "ts": _iso(r.ts),
                    "symbol": r.symbol,
                    "granularity": r.granularity,
                    "label": r.label,
                    "start_time": _iso(r.start_time),
                    "end_time": _iso(r.end_time),
                    "total_return_pct": r.total_return_pct,
                    "max_drawdown_pct": r.max_drawdown_pct,
                    "win_rate": r.win_rate,
                    "trade_count": r.trade_count,
                    "fees_paid": r.fees_paid,
                    "final_equity": r.final_equity,
                    "initial_equity": r.initial_equity,
                    "metrics": r.metrics or {},
                }
                for r in rows
            ],
        }

    def fills(self, limit: int | None = None, run_id: str | None = None) -> dict[str, Any]:
        limit = _clamp(limit)
        with self._session() as session:
            stmt = select(FillRow).order_by(desc(FillRow.ts), desc(FillRow.id)).limit(limit)
            if run_id:
                stmt = stmt.where(FillRow.run_id == run_id)
            rows = session.execute(stmt).scalars().all()
        return {
            "count": len(rows),
            "limit": limit,
            "fills": [
                {
                    "id": r.id,
                    "run_id": r.run_id,
                    "order_id": r.order_id,
                    "ts": _iso(r.ts),
                    "symbol": r.symbol,
                    "side": r.side,
                    "qty": r.qty,
                    "price": r.price,
                    "reference_price": r.reference_price,
                    "notional": r.notional,
                    "fee": r.fee,
                    "slippage_cost": r.slippage_cost,
                    "realized_pnl": r.realized_pnl,
                }
                for r in rows
            ],
        }

    def runs(self, limit: int | None = None) -> dict[str, Any]:
        limit = _clamp(limit)
        with self._session() as session:
            rows = session.execute(
                select(Run).order_by(desc(Run.started_at)).limit(limit)
            ).scalars().all()
        return {
            "count": len(rows),
            "runs": [
                {
                    "run_id": r.run_id,
                    "kind": r.kind,
                    "mode": r.mode,
                    "symbols": r.symbols,
                    "strategy": r.strategy,
                    "started_at": _iso(r.started_at),
                    "ended_at": _iso(r.ended_at),
                    "note": r.note,
                }
                for r in rows
            ],
        }

    # ---------------------------------------------------------------- log tail
    def log_tail(self, lines: int | None = None) -> dict[str, Any]:
        """Tail of the structured JSON log. Read-only; never creates the file."""
        wanted = _clamp(lines, default=100, maximum=MAX_LOG_LINES)
        path = Path(self.log_file) if self.log_file else None
        exists = bool(path and path.exists())
        entries: list[dict[str, Any]] = []
        raw: list[str] = []
        if exists and path is not None:
            raw = _tail_lines(path, wanted)
            for line in raw:
                try:
                    parsed = json.loads(line)
                except (json.JSONDecodeError, TypeError):
                    entries.append({"unparsed": line[:500]})
                else:
                    entries.append(parsed if isinstance(parsed, dict) else {"value": parsed})
        return {
            "path": str(path) if path else None,
            "exists": exists,
            "lines": len(entries),
            "requested": wanted,
            "entries": entries,
            "raw_tail": raw[-20:],
        }

    # ----------------------------------------------------------------- summary
    def overview(self) -> dict[str, Any]:
        """Everything the HTML page shows, in one read-only pass."""
        return {
            "health": self.health(),
            "risk": self.risk_state(),
            "pnl": self.pnl(limit=200),
            "signals": self.signals(limit=10),
            "decisions": self.decisions(limit=10),
            "positions": self.positions(),
            "backtests": self.backtests(limit=6),
            "runs": self.runs(limit=5),
            "logs": self.log_tail(lines=40),
        }


def _tail_lines(path: Path, wanted: int) -> list[str]:
    """Last ``wanted`` non-empty lines of a text file, without reading it whole."""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            block = min(size, max(4096, wanted * 1024))
            handle.seek(size - block)
            data = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = [line for line in data.splitlines() if line.strip()]
    return lines[-wanted:]


__all__ = ["ReadOnlyStore", "redact_url", "MAX_LIMIT", "MAX_LOG_LINES", "DEFAULT_LIMIT"]
