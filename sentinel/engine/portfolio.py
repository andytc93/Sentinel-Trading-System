"""Position tracking, P&L and the equity curve.

Long-only spot semantics: a BUY increases the position (weighted average entry)
and spends cash plus fee; a SELL reduces it, realises ``(price - avg_entry) *
qty - fee`` and credits cash minus fee.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from ..errors import OrderError
from .fills import Fill

EPS = 1e-12


@dataclass
class Position:
    symbol: str
    qty: float = 0.0
    avg_entry: float = 0.0
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    opened_at: datetime | None = None
    updated_at: datetime | None = None

    @property
    def is_open(self) -> bool:
        return self.qty > EPS

    def market_value(self, mark_price: float) -> float:
        return self.qty * mark_price

    def unrealized_pnl(self, mark_price: float) -> float:
        return (mark_price - self.avg_entry) * self.qty

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "qty": self.qty,
            "avg_entry": self.avg_entry,
            "realized_pnl": self.realized_pnl,
            "fees_paid": self.fees_paid,
            "opened_at": self.opened_at.isoformat() if self.opened_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


@dataclass
class TradeRecord:
    symbol: str
    side: str
    qty: float
    price: float
    fee: float
    ts: datetime
    realized_pnl: float
    cash_after: float
    order_id: str | None = None
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "side": self.side,
            "qty": self.qty,
            "price": self.price,
            "fee": self.fee,
            "ts": self.ts.isoformat(),
            "realized_pnl": self.realized_pnl,
            "cash_after": self.cash_after,
            "order_id": self.order_id,
            "note": self.note,
        }


@dataclass
class EquityPoint:
    ts: datetime
    equity: float
    cash: float
    positions_value: float
    realized_pnl: float
    unrealized_pnl: float
    peak_equity: float
    drawdown_pct: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts.isoformat(),
            "equity": self.equity,
            "cash": self.cash,
            "positions_value": self.positions_value,
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": self.unrealized_pnl,
            "peak_equity": self.peak_equity,
            "drawdown_pct": self.drawdown_pct,
        }


@dataclass
class Portfolio:
    cash: float
    starting_equity: float
    positions: dict[str, Position] = field(default_factory=dict)
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    trades: list[TradeRecord] = field(default_factory=list)
    equity_curve: list[EquityPoint] = field(default_factory=list)
    peak_equity: float = 0.0
    day_start_equity: float = 0.0

    def __post_init__(self) -> None:
        if self.peak_equity <= 0:
            self.peak_equity = self.starting_equity
        if self.day_start_equity <= 0:
            self.day_start_equity = self.starting_equity

    # ----------------------------------------------------------- accounting
    def apply_fill(self, fill: Fill, note: str = "") -> TradeRecord:
        """Book a fill. Raises ``OrderError`` on an impossible fill (e.g. oversell)."""
        symbol = fill.symbol
        position = self.positions.get(symbol) or Position(symbol=symbol)
        if fill.side.upper() == "BUY":
            cost = fill.qty * fill.price + fill.fee
            if cost > self.cash + 1e-6:
                raise OrderError(
                    f"insufficient cash for simulated buy: need {cost:.2f}, have {self.cash:.2f}"
                )
            new_qty = position.qty + fill.qty
            if new_qty > EPS:
                position.avg_entry = (position.avg_entry * position.qty + fill.price * fill.qty) / new_qty
            position.qty = new_qty
            if position.opened_at is None:
                position.opened_at = fill.ts
            self.cash -= cost
            realized = 0.0
        elif fill.side.upper() == "SELL":
            if fill.qty > position.qty + 1e-9:
                raise OrderError(
                    f"cannot sell {fill.qty} {symbol}: only {position.qty} held"
                )
            proceeds = fill.qty * fill.price - fill.fee
            realized = (fill.price - position.avg_entry) * fill.qty - fill.fee
            self.cash += proceeds
            position.qty -= fill.qty
            if position.qty <= EPS:
                position.qty = 0.0
                position.avg_entry = 0.0
            self.realized_pnl += realized
            position.realized_pnl += realized
        else:  # pragma: no cover - guarded upstream
            raise OrderError(f"unsupported fill side {fill.side!r}")

        self.fees_paid += fill.fee
        position.fees_paid += fill.fee
        position.updated_at = fill.ts
        self.positions[symbol] = position

        record = TradeRecord(
            symbol=symbol,
            side=fill.side.upper(),
            qty=fill.qty,
            price=fill.price,
            fee=fill.fee,
            ts=fill.ts,
            realized_pnl=realized,
            cash_after=self.cash,
            order_id=fill.order_id,
            note=note,
        )
        self.trades.append(record)
        return record

    # ------------------------------------------------------------- valuation
    def unrealized_pnl(self, marks: Mapping[str, float]) -> float:
        total = 0.0
        for symbol, position in self.positions.items():
            if position.qty > EPS:
                total += position.unrealized_pnl(marks.get(symbol, position.avg_entry))
        return total

    def positions_value(self, marks: Mapping[str, float]) -> float:
        return sum(
            position.market_value(marks.get(symbol, position.avg_entry))
            for symbol, position in self.positions.items()
            if position.qty > EPS
        )

    def equity(self, marks: Mapping[str, float]) -> float:
        return self.cash + self.positions_value(marks)

    def open_qty(self, symbol: str) -> float:
        position = self.positions.get(symbol)
        return position.qty if position else 0.0

    def mark_prices(self, marks: Mapping[str, float]) -> dict[str, float]:
        return {symbol: float(marks.get(symbol, p.avg_entry)) for symbol, p in self.positions.items()}

    def snapshot(self, ts: datetime, marks: Mapping[str, float]) -> EquityPoint:
        equity = self.equity(marks)
        self.peak_equity = max(self.peak_equity, equity)
        drawdown = 0.0 if self.peak_equity <= 0 else max((self.peak_equity - equity) / self.peak_equity * 100.0, 0.0)
        point = EquityPoint(
            ts=ts,
            equity=equity,
            cash=self.cash,
            positions_value=self.positions_value(marks),
            realized_pnl=self.realized_pnl,
            unrealized_pnl=self.unrealized_pnl(marks),
            peak_equity=self.peak_equity,
            drawdown_pct=drawdown,
        )
        self.equity_curve.append(point)
        return point

    # --------------------------------------------------------------- reports
    def open_positions(self) -> list[Position]:
        return [p for p in self.positions.values() if p.qty > EPS]

    def summary(self, marks: Mapping[str, float] | None = None) -> dict[str, Any]:
        marks = marks or {}
        equity = self.equity(marks)
        return {
            "cash": round(self.cash, 8),
            "starting_equity": round(self.starting_equity, 8),
            "equity": round(equity, 8),
            "positions_value": round(self.positions_value(marks), 8),
            "realized_pnl": round(self.realized_pnl, 8),
            "unrealized_pnl": round(self.unrealized_pnl(marks), 8),
            "fees_paid": round(self.fees_paid, 8),
            "trade_count": len(self.trades),
            "open_positions": [p.as_dict() for p in self.open_positions()],
            "peak_equity": round(self.peak_equity, 8),
            "drawdown_pct": round(
                0.0
                if self.peak_equity <= 0
                else max((self.peak_equity - equity) / self.peak_equity * 100.0, 0.0),
                6,
            ),
        }


__all__ = ["Position", "TradeRecord", "EquityPoint", "Portfolio", "EPS"]
