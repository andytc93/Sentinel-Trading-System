"""Persistence repository.

The engine and backtester talk to this interface, never to SQLAlchemy directly,
so both can run with :class:`NullRepository` (no database at all, used by unit
tests) or with real storage.

Duplicate prevention is belt-and-braces: the risk gate rejects repeats inside the
cooldown window, ``Repository.recent_orders`` feeds that check, and the
``orders.client_order_id`` unique constraint stops the same order twice.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

from sqlalchemy import desc, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from ..data.base import OHLCV, Candle
from ..risk import RecentOrder
from .models import (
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
    to_naive_utc,
    utcnow_naive,
)
from .session import KILL_SWITCH_KEY, get_kill_switch, session_scope, set_kill_switch


@dataclass
class SaveResult:
    id: int | None
    skipped: bool = False
    detail: str = ""


class NullRepository:
    """No-op persistence, for unit tests and pure backtests."""

    enabled = False

    def ensure_run(self, *args: Any, **kwargs: Any) -> SaveResult:
        return SaveResult(None, skipped=True, detail="null repository")

    def finish_run(self, *args: Any, **kwargs: Any) -> None:
        return None

    def save_signal(self, *args: Any, **kwargs: Any) -> SaveResult:
        return SaveResult(None, skipped=True, detail="null repository")

    def save_decision(self, *args: Any, **kwargs: Any) -> SaveResult:
        return SaveResult(None, skipped=True, detail="null repository")

    def save_order(self, *args: Any, **kwargs: Any) -> SaveResult:
        return SaveResult(None, skipped=True, detail="null repository")

    def save_fill(self, *args: Any, **kwargs: Any) -> SaveResult:
        return SaveResult(None, skipped=True, detail="null repository")

    def save_position(self, *args: Any, **kwargs: Any) -> SaveResult:
        return SaveResult(None, skipped=True, detail="null repository")

    def save_equity(self, *args: Any, **kwargs: Any) -> SaveResult:
        return SaveResult(None, skipped=True, detail="null repository")

    def save_backtest_metrics(self, *args: Any, **kwargs: Any) -> SaveResult:
        return SaveResult(None, skipped=True, detail="null repository")

    def recent_orders(self, *args: Any, **kwargs: Any) -> list[RecentOrder]:
        return []

    def known_client_order_ids(self, *args: Any, **kwargs: Any) -> set[str]:
        return set()

    def upsert_candles(self, *args: Any, **kwargs: Any) -> int:
        return 0

    def load_candles(self, *args: Any, **kwargs: Any) -> OHLCV | None:
        return None

    def kill_switch(self) -> bool:
        return False

    def set_kill_switch(self, engaged: bool, note: str = "") -> dict:
        return {"engaged": bool(engaged), "note": note, "updated_at": None}

    def status(self) -> dict[str, Any]:
        return {"database": "disabled"}

    def log_event(self, *args: Any, **kwargs: Any) -> None:
        return None


class Repository:
    def __init__(self, session_factory: sessionmaker, logger: Any | None = None) -> None:
        self.factory = session_factory
        self.logger = logger
        self.enabled = True

    # ------------------------------------------------------------------ runs
    def ensure_run(
        self,
        run_id: str,
        kind: str = "paper",
        mode: str = "paper",
        symbols: Sequence[str] = (),
        strategy: str | None = None,
        config: dict | None = None,
        note: str | None = None,
    ) -> SaveResult:
        with session_scope(self.factory) as session:
            existing = session.execute(select(Run).where(Run.run_id == run_id)).scalar_one_or_none()
            if existing:
                return SaveResult(existing.id, skipped=True, detail="run already present")
            row = Run(
                run_id=run_id,
                kind=kind,
                mode=mode,
                symbols=list(symbols),
                strategy=strategy,
                config=config or {},
                note=note,
            )
            session.add(row)
            session.flush()
            return SaveResult(row.id)

    def finish_run(self, run_id: str, note: str | None = None) -> None:
        with session_scope(self.factory) as session:
            row = session.execute(select(Run).where(Run.run_id == run_id)).scalar_one_or_none()
            if row:
                row.ended_at = utcnow_naive()
                if note:
                    row.note = note

    # ----------------------------------------------------------------- rows
    def save_signal(self, run_id: str, signal: Any, acted_on: bool = False) -> SaveResult:
        with session_scope(self.factory) as session:
            row = SignalRow(
                run_id=run_id,
                ts=to_naive_utc(signal.timestamp) or utcnow_naive(),
                bar_time=to_naive_utc(signal.bar_time),
                symbol=signal.symbol,
                strategy=signal.strategy,
                side=signal.side.value if hasattr(signal.side, "value") else str(signal.side),
                confidence=float(signal.confidence),
                entry_reference=float(signal.entry_reference),
                stop=signal.stop,
                take_profit=signal.take_profit,
                indicators=_jsonable(signal.indicators),
                rationale=(signal.rationale or "")[:2000],
                acted_on=acted_on,
            )
            session.add(row)
            session.flush()
            return SaveResult(row.id)

    def save_decision(
        self,
        run_id: str,
        verdict: Any,
        symbol: str,
        side: str,
        requested_qty: float | None = None,
        price: float | None = None,
        signal_id: int | None = None,
        ts: datetime | None = None,
    ) -> SaveResult:
        with session_scope(self.factory) as session:
            row = Decision(
                run_id=run_id,
                ts=to_naive_utc(ts) or utcnow_naive(),
                symbol=symbol,
                side=str(side),
                approved=bool(verdict.approved),
                reason_code=verdict.reason.value,
                message=(verdict.message or "")[:1000],
                requested_qty=requested_qty,
                approved_qty=float(verdict.approved_qty),
                price=price,
                signal_id=signal_id,
                checks=_jsonable(verdict.as_dict().get("checks", [])),
            )
            session.add(row)
            session.flush()
            return SaveResult(row.id)

    def save_order(
        self,
        run_id: str,
        client_order_id: str,
        symbol: str,
        side: str,
        qty: float,
        requested_price: float | None = None,
        order_type: str = "market",
        stop_price: float | None = None,
        take_profit: float | None = None,
        status: str = "new",
        detail: str | None = None,
        decision_id: int | None = None,
        ts: datetime | None = None,
    ) -> SaveResult:
        with session_scope(self.factory) as session:
            row = OrderRow(
                run_id=run_id,
                client_order_id=client_order_id,
                decision_id=decision_id,
                ts=to_naive_utc(ts) or utcnow_naive(),
                symbol=symbol,
                side=side,
                order_type=order_type,
                qty=qty,
                requested_price=requested_price,
                stop_price=stop_price,
                take_profit=take_profit,
                status=status,
                detail=detail,
            )
            session.add(row)
            try:
                session.flush()
            except IntegrityError:
                session.rollback()
                return SaveResult(None, skipped=True, detail=f"duplicate client_order_id {client_order_id}")
            return SaveResult(row.id)

    def save_fill(self, run_id: str, fill: Any, order_id: int | None = None, realized_pnl: float = 0.0) -> SaveResult:
        with session_scope(self.factory) as session:
            row = FillRow(
                run_id=run_id,
                order_id=order_id,
                ts=to_naive_utc(fill.ts) or utcnow_naive(),
                symbol=fill.symbol,
                side=fill.side,
                qty=fill.qty,
                price=fill.price,
                reference_price=fill.reference_price,
                notional=fill.notional,
                fee=fill.fee,
                slippage_cost=fill.slippage_cost,
                realized_pnl=realized_pnl,
            )
            session.add(row)
            session.flush()
            return SaveResult(row.id)

    def save_position(self, run_id: str, position: Any, mark_price: float, ts: datetime | None = None) -> SaveResult:
        is_open = position.qty > 1e-12
        with session_scope(self.factory) as session:
            row = PositionRow(
                run_id=run_id,
                ts=to_naive_utc(ts) or utcnow_naive(),
                symbol=position.symbol,
                qty=position.qty,
                avg_entry=position.avg_entry,
                mark_price=mark_price,
                market_value=position.qty * mark_price,
                unrealized_pnl=(mark_price - position.avg_entry) * position.qty,
                realized_pnl=position.realized_pnl,
                fees_paid=position.fees_paid,
                is_open=is_open,
            )
            session.add(row)
            session.flush()
            return SaveResult(row.id)

    def save_equity(self, run_id: str, point: Any, label: str | None = None) -> SaveResult:
        with session_scope(self.factory) as session:
            row = EquitySnapshot(
                run_id=run_id,
                ts=to_naive_utc(point.ts) or utcnow_naive(),
                equity=point.equity,
                cash=point.cash,
                positions_value=point.positions_value,
                realized_pnl=point.realized_pnl,
                unrealized_pnl=point.unrealized_pnl,
                peak_equity=point.peak_equity,
                drawdown_pct=point.drawdown_pct,
                label=label,
            )
            session.add(row)
            session.flush()
            return SaveResult(row.id)

    def save_backtest_metrics(self, run_id: str, metrics: Any, symbol: str, granularity: int) -> SaveResult:
        with session_scope(self.factory) as session:
            row = BacktestResultRow(
                run_id=run_id,
                symbol=symbol,
                granularity=granularity,
                label=metrics.label,
                start_time=to_naive_utc(metrics.start_time),
                end_time=to_naive_utc(metrics.end_time),
                total_return_pct=metrics.total_return_pct,
                max_drawdown_pct=metrics.max_drawdown_pct,
                win_rate=metrics.win_rate,
                trade_count=metrics.trade_count,
                fees_paid=metrics.fees_paid,
                final_equity=metrics.final_equity,
                initial_equity=metrics.initial_equity,
                metrics=_jsonable(metrics.as_dict()),
            )
            session.add(row)
            session.flush()
            return SaveResult(row.id)

    # -------------------------------------------------------------- queries
    def recent_orders(self, run_id: str | None, seconds: int, now: datetime | None = None) -> list[RecentOrder]:
        now_dt = to_naive_utc(now) or utcnow_naive()
        cutoff = now_dt - timedelta(seconds=seconds)
        with self.factory() as session:
            stmt = select(OrderRow).where(OrderRow.ts >= cutoff).order_by(desc(OrderRow.ts)).limit(200)
            if run_id:
                stmt = stmt.where(OrderRow.run_id == run_id)
            rows = session.execute(stmt).scalars().all()
            return [
                RecentOrder(
                    symbol=r.symbol,
                    side=r.side,
                    ts=r.ts.replace(tzinfo=timezone.utc),
                    client_order_id=r.client_order_id,
                )
                for r in rows
            ]

    def known_client_order_ids(self, run_id: str | None = None) -> set[str]:
        with self.factory() as session:
            stmt = select(OrderRow.client_order_id)
            if run_id:
                stmt = stmt.where(OrderRow.run_id == run_id)
            return set(session.execute(stmt).scalars().all())

    def upsert_candles(self, ohlcv: OHLCV) -> int:
        """Insert candles, ignoring ones already stored (additive, never overwrite)."""
        inserted = 0
        with session_scope(self.factory) as session:
            existing: set[datetime] = set()
            if ohlcv.candles:
                stmt = select(CandleRow.time).where(
                    CandleRow.symbol == ohlcv.symbol,
                    CandleRow.granularity == ohlcv.granularity,
                    CandleRow.time >= to_naive_utc(ohlcv.first.time),
                )
                existing = set(session.execute(stmt).scalars().all())
            for candle in ohlcv.candles:
                naive = to_naive_utc(candle.time)
                if naive in existing:
                    continue
                session.add(
                    CandleRow(
                        symbol=ohlcv.symbol,
                        granularity=ohlcv.granularity,
                        time=naive,
                        open=candle.open,
                        high=candle.high,
                        low=candle.low,
                        close=candle.close,
                        volume=candle.volume,
                        source=ohlcv.source,
                    )
                )
                inserted += 1
            try:
                session.flush()
            except IntegrityError:
                session.rollback()
                return 0
        return inserted

    def load_candles(
        self,
        symbol: str,
        granularity: int,
        limit: int | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> OHLCV:
        with self.factory() as session:
            stmt = select(CandleRow).where(
                CandleRow.symbol == symbol, CandleRow.granularity == granularity
            )
            if start:
                stmt = stmt.where(CandleRow.time >= to_naive_utc(start))
            if end:
                stmt = stmt.where(CandleRow.time <= to_naive_utc(end))
            if limit:
                stmt = stmt.order_by(desc(CandleRow.time)).limit(limit)
            else:
                stmt = stmt.order_by(CandleRow.time)
            rows = session.execute(stmt).scalars().all()
            rows = sorted(rows, key=lambda r: r.time)
            candles = [
                Candle(
                    time=r.time.replace(tzinfo=timezone.utc),
                    open=r.open,
                    high=r.high,
                    low=r.low,
                    close=r.close,
                    volume=r.volume,
                )
                for r in rows
            ]
            return OHLCV(symbol=symbol, granularity=granularity, candles=candles, source="database")

    def candle_count(self, symbol: str | None = None, granularity: int | None = None) -> int:
        with self.factory() as session:
            stmt = select(func.count(CandleRow.id))
            if symbol:
                stmt = stmt.where(CandleRow.symbol == symbol)
            if granularity:
                stmt = stmt.where(CandleRow.granularity == granularity)
            return int(session.execute(stmt).scalar_one())

    # --------------------------------------------------------- control plane
    def kill_switch(self) -> bool:
        return get_kill_switch(self.factory)

    def set_kill_switch(self, engaged: bool, note: str = "") -> dict:
        return set_kill_switch(self.factory, engaged, note)

    def status(self, run_id: str | None = None) -> dict[str, Any]:
        with self.factory() as session:
            def count(model: Any) -> int:
                return int(session.execute(select(func.count(model.id))).scalar_one())

            latest_run = session.execute(select(Run).order_by(desc(Run.started_at)).limit(1)).scalar_one_or_none()
            latest_equity = None
            equity_stmt = select(EquitySnapshot)
            if run_id:
                equity_stmt = equity_stmt.where(EquitySnapshot.run_id == run_id)
            row = session.execute(
                equity_stmt.order_by(desc(EquitySnapshot.ts), desc(EquitySnapshot.id)).limit(1)
            ).scalar_one_or_none()
            if row:
                latest_equity = {
                    "run_id": row.run_id,
                    "ts": row.ts.isoformat(),
                    "label": row.label,
                    "equity": row.equity,
                    "cash": row.cash,
                    "positions_value": row.positions_value,
                    "realized_pnl": row.realized_pnl,
                    "unrealized_pnl": row.unrealized_pnl,
                    "peak_equity": row.peak_equity,
                    "drawdown_pct": row.drawdown_pct,
                }
            open_positions = [
                {
                    "symbol": r.symbol,
                    "qty": r.qty,
                    "avg_entry": r.avg_entry,
                    "mark_price": r.mark_price,
                    "market_value": r.market_value,
                    "unrealized_pnl": r.unrealized_pnl,
                    "run_id": r.run_id,
                }
                for r in session.execute(
                    select(PositionRow).where(PositionRow.is_open.is_(True)).order_by(desc(PositionRow.ts))
                ).scalars().all()
            ]
            # keep only the newest snapshot per symbol
            seen: set[str] = set()
            deduped = []
            for position in open_positions:
                if position["symbol"] in seen:
                    continue
                seen.add(position["symbol"])
                deduped.append(position)

            by_reason = dict(
                session.execute(
                    select(Decision.reason_code, func.count(Decision.id))
                    .where(Decision.approved.is_(False))
                    .group_by(Decision.reason_code)
                ).all()
            )
            latest_signals = [
                {
                    "ts": r.ts.isoformat(),
                    "symbol": r.symbol,
                    "side": r.side,
                    "confidence": r.confidence,
                    "rationale": (r.rationale or "")[:200],
                }
                for r in session.execute(
                    select(SignalRow).order_by(desc(SignalRow.ts)).limit(5)
                ).scalars().all()
            ]
            return {
                "database": "connected",
                "kill_switch": get_kill_switch(self.factory),
                "counts": {
                    "runs": count(Run),
                    "candles": count(CandleRow),
                    "signals": count(SignalRow),
                    "decisions": count(Decision),
                    "orders": count(OrderRow),
                    "fills": count(FillRow),
                    "positions": count(PositionRow),
                    "equity_snapshots": count(EquitySnapshot),
                    "backtest_results": count(BacktestResultRow),
                },
                "latest_run": (
                    {
                        "run_id": latest_run.run_id,
                        "kind": latest_run.kind,
                        "mode": latest_run.mode,
                        "started_at": latest_run.started_at.isoformat(),
                        "ended_at": latest_run.ended_at.isoformat() if latest_run.ended_at else None,
                        "symbols": latest_run.symbols,
                        "strategy": latest_run.strategy,
                    }
                    if latest_run
                    else None
                ),
                "latest_equity": latest_equity,
                "open_positions": deduped,
                "rejections_by_reason": by_reason,
                "latest_signals": latest_signals,
                "system_state": [
                    {"key": r.key, "value": r.value, "updated_at": r.updated_at.isoformat() if r.updated_at else None}
                    for r in session.execute(select(SystemState)).scalars().all()
                ],
            }


def _jsonable(value: Any) -> Any:
    """Make a structure safe for a generic JSON column."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float):
        return value
    return str(value)


def build_repository(session_factory: sessionmaker | None, logger: Any | None = None) -> Repository | NullRepository:
    if session_factory is None:
        return NullRepository()
    return Repository(session_factory, logger=logger)


__all__ = [
    "Repository",
    "NullRepository",
    "SaveResult",
    "build_repository",
    "Iterable",
]
