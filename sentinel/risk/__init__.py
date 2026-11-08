"""The risk gate — the most important module in Sentinel.

**Every** order intention passes through :class:`RiskGate` before an order can
exist. The gate is pure, deterministic Python over numbers supplied by the
caller. It never calls out to a model, never consults an LLM, never "interprets"
a signal — it evaluates ordered, named rules and returns a verdict with a
machine-readable reason code.

Rejection reasons (all unit-tested):

============================  ==========================================
``INVALID_ORDER``             nonsensical quantity/price/stop geometry
``KILL_SWITCH_ENGAGED``       operator flipped the global stop
``STALE_DATA``                market data older than the limit
``SUSPICIOUS_DATA``           validator flagged an implausible move
``DAILY_LOSS_LIMIT_HIT``      equity drawdown from today's open
``MAX_DRAWDOWN_EXCEEDED``     equity drawdown from the peak
``DUPLICATE_ORDER``           same symbol+side inside the cooldown window
``INSUFFICIENT_EQUITY``       not enough cash to pay for the order
``POSITION_SIZE_CAP_EXCEEDED`` single-trade notional over the % cap
``SYMBOL_CONCENTRATION_EXCEEDED`` per-symbol exposure over its cap
``MAX_EXPOSURE_EXCEEDED``     gross exposure over the cap
``MAX_OPEN_POSITIONS_EXCEEDED`` too many concurrent positions
============================  ==========================================

Exit (reduce-only) orders intentionally bypass the portfolio-health and sizing
rules — otherwise a kill switch or a drawdown breach would trap the position.
They never bypass staleness, sanity or the duplicate guard.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable, Mapping

from ..errors import ConfigError


class RejectReason(str, Enum):
    APPROVED = "APPROVED"
    INVALID_ORDER = "INVALID_ORDER"
    KILL_SWITCH_ENGAGED = "KILL_SWITCH_ENGAGED"
    STALE_DATA = "STALE_DATA"
    SUSPICIOUS_DATA = "SUSPICIOUS_DATA"
    DAILY_LOSS_LIMIT_HIT = "DAILY_LOSS_LIMIT_HIT"
    MAX_DRAWDOWN_EXCEEDED = "MAX_DRAWDOWN_EXCEEDED"
    DUPLICATE_ORDER = "DUPLICATE_ORDER"
    INSUFFICIENT_EQUITY = "INSUFFICIENT_EQUITY"
    POSITION_SIZE_CAP_EXCEEDED = "POSITION_SIZE_CAP_EXCEEDED"
    SYMBOL_CONCENTRATION_EXCEEDED = "SYMBOL_CONCENTRATION_EXCEEDED"
    MAX_EXPOSURE_EXCEEDED = "MAX_EXPOSURE_EXCEEDED"
    MAX_OPEN_POSITIONS_EXCEEDED = "MAX_OPEN_POSITIONS_EXCEEDED"


@dataclass(frozen=True)
class RiskConfig:
    max_position_pct_of_equity: float = 10.0
    max_risk_per_trade_pct: float = 1.0
    max_gross_exposure_pct: float = 50.0
    max_open_positions: int = 3
    max_symbol_concentration_pct: float = 20.0
    daily_loss_limit_pct: float = 5.0
    max_drawdown_pct: float = 20.0
    duplicate_order_cooldown_seconds: int = 300
    max_data_age_seconds: int = 7200
    min_order_notional: float = 1.0
    kill_switch_blocks_exits: bool = False

    def __post_init__(self) -> None:
        positive = {
            "max_position_pct_of_equity": self.max_position_pct_of_equity,
            "max_risk_per_trade_pct": self.max_risk_per_trade_pct,
            "max_gross_exposure_pct": self.max_gross_exposure_pct,
            "max_symbol_concentration_pct": self.max_symbol_concentration_pct,
            "daily_loss_limit_pct": self.daily_loss_limit_pct,
            "max_drawdown_pct": self.max_drawdown_pct,
        }
        for name, value in positive.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ConfigError(f"risk.{name} must be a positive number, got {value!r}")
        if self.max_open_positions < 0:
            raise ConfigError("risk.max_open_positions must be >= 0")
        if self.duplicate_order_cooldown_seconds < 0:
            raise ConfigError("risk.duplicate_order_cooldown_seconds must be >= 0")
        if not 0 < self.max_position_pct_of_equity <= 100:
            raise ConfigError("risk.max_position_pct_of_equity must be within (0, 100]")
        if not 0 < self.max_gross_exposure_pct <= 100:
            raise ConfigError("risk.max_gross_exposure_pct must be within (0, 100]")
        if not 0 < self.max_symbol_concentration_pct <= 100:
            raise ConfigError("risk.max_symbol_concentration_pct must be within (0, 100]")
        if not 0 < self.max_drawdown_pct <= 100:
            raise ConfigError("risk.max_drawdown_pct must be within (0, 100]")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RiskConfig":
        payload = dict(data.get("risk", data))
        allowed = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        unknown = set(payload) - allowed
        if unknown:
            raise ConfigError(f"unknown risk settings: {sorted(unknown)}")
        return cls(**payload)

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}  # type: ignore[attr-defined]


@dataclass(frozen=True)
class OrderIntent:
    """What the caller *wants* to do. The gate may shrink or reject it."""

    symbol: str
    side: str  # "LONG" (buy) or "FLAT" (sell/exit)
    qty: float
    price: float
    stop: float | None = None
    take_profit: float | None = None
    client_order_id: str | None = None
    order_type: str = "market"
    reduce_only: bool = False

    @property
    def is_exit(self) -> bool:
        return self.side.upper() in ("FLAT", "SELL") or self.reduce_only

    @property
    def notional(self) -> float:
        return abs(self.qty * self.price)

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "side": self.side,
            "qty": self.qty,
            "price": self.price,
            "stop": self.stop,
            "take_profit": self.take_profit,
            "client_order_id": self.client_order_id,
            "order_type": self.order_type,
            "reduce_only": self.reduce_only,
        }


@dataclass(frozen=True)
class RecentOrder:
    symbol: str
    side: str
    ts: datetime
    client_order_id: str | None = None


@dataclass
class PortfolioState:
    """A snapshot the gate reasons over. Built by the engine, never by a model."""

    equity: float
    cash: float
    positions: dict[str, float] = field(default_factory=dict)  # symbol -> qty
    marks: dict[str, float] = field(default_factory=dict)  # symbol -> mark price
    day_start_equity: float | None = None
    peak_equity: float | None = None

    def notional(self, symbol: str) -> float:
        qty = self.positions.get(symbol, 0.0)
        return abs(qty) * self.marks.get(symbol, 0.0)

    @property
    def open_positions(self) -> int:
        return sum(1 for qty in self.positions.values() if abs(qty) > 1e-12)

    @property
    def gross_exposure(self) -> float:
        return sum(self.notional(symbol) for symbol in self.positions)

    @property
    def drawdown_pct(self) -> float:
        peak = self.peak_equity if self.peak_equity is not None else self.equity
        if not peak or peak <= 0:
            return 0.0
        return max((peak - self.equity) / peak * 100.0, 0.0)

    @property
    def daily_pnl_pct(self) -> float:
        start = self.day_start_equity if self.day_start_equity is not None else self.equity
        if not start or start <= 0:
            return 0.0
        return (self.equity - start) / start * 100.0


@dataclass(frozen=True)
class MarketDataState:
    age_seconds: float
    suspicious: bool = False
    detail: str | None = None


@dataclass
class RiskContext:
    intent: OrderIntent
    portfolio: PortfolioState
    market_data: MarketDataState
    kill_switch: bool = False
    recent_orders: list[RecentOrder] = field(default_factory=list)
    now: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class RiskCheck:
    name: str
    passed: bool
    reason: RejectReason
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "reason": self.reason.value, "detail": self.detail}


@dataclass
class RiskVerdict:
    approved: bool
    reason: RejectReason
    message: str
    checks: list[RiskCheck] = field(default_factory=list)
    approved_qty: float = 0.0

    @property
    def reason_code(self) -> str:
        return self.reason.value

    def as_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "reason_code": self.reason.value,
            "message": self.message,
            "approved_qty": self.approved_qty,
            "checks": [c.as_dict() for c in self.checks],
        }


class RiskGate:
    """Deterministic pre-trade gate. No I/O, no clock beyond what is passed in."""

    def __init__(self, config: RiskConfig) -> None:
        self.config = config

    # ---------------------------------------------------------------- sizing
    def size_position(self, equity: float, price: float, stop: float | None) -> float:
        """Risk-based sizing: min(notional cap, risk-budget/distance-to-stop).

        Returns a quantity floored to 8 decimals, or 0.0 if below the minimum
        notional. Deterministic — same inputs, always the same number.
        """
        cfg = self.config
        if equity <= 0 or price <= 0 or not math.isfinite(equity) or not math.isfinite(price):
            return 0.0
        notional_cap = equity * cfg.max_position_pct_of_equity / 100.0
        qty = notional_cap / price
        if stop is not None and stop > 0 and stop < price:
            risk_per_unit = price - stop
            risk_budget = equity * cfg.max_risk_per_trade_pct / 100.0
            qty = min(qty, risk_budget / risk_per_unit)
        qty = math.floor(qty * 1e8) / 1e8
        if qty * price < cfg.min_order_notional:
            return 0.0
        return qty

    # ------------------------------------------------------------- evaluation
    def evaluate(self, context: RiskContext, apply_sizing: bool = False) -> RiskVerdict:
        """Run every rule in a fixed order and return the first failure.

        ``apply_sizing=True`` (or ``intent.qty == 0``) lets the gate compute the
        quantity; otherwise the gate validates the quantity it was handed, so an
        over-sized request is *rejected* rather than silently shrunk.
        """
        intent = context.intent
        cfg = self.config
        portfolio = context.portfolio
        checks: list[RiskCheck] = []

        def verdict(ok: bool, reason: RejectReason, message: str, qty: float = 0.0) -> RiskVerdict:
            return RiskVerdict(
                approved=ok,
                reason=reason,
                message=message,
                checks=checks,
                approved_qty=qty if ok else 0.0,
            )

        def record(name: str, passed: bool, reason: RejectReason, detail: str) -> None:
            checks.append(RiskCheck(name=name, passed=passed, reason=reason, detail=detail))

        is_exit = intent.is_exit

        # 1. order geometry ---------------------------------------------------
        problem = self._geometry_problem(intent)
        if problem:
            record("order_geometry", False, RejectReason.INVALID_ORDER, problem)
            return verdict(False, RejectReason.INVALID_ORDER, problem)
        record("order_geometry", True, RejectReason.APPROVED, "order geometry is coherent")

        # 2. kill switch ------------------------------------------------------
        if context.kill_switch and not (is_exit and not cfg.kill_switch_blocks_exits):
            detail = "global kill switch is engaged; no new orders are accepted"
            record("kill_switch", False, RejectReason.KILL_SWITCH_ENGAGED, detail)
            return verdict(False, RejectReason.KILL_SWITCH_ENGAGED, detail)
        record("kill_switch", True, RejectReason.APPROVED, "kill switch is off")

        # 3. data freshness ---------------------------------------------------
        if context.market_data.age_seconds > cfg.max_data_age_seconds:
            detail = (
                f"market data is {context.market_data.age_seconds:.0f}s old, limit is "
                f"{cfg.max_data_age_seconds}s"
            )
            record("data_freshness", False, RejectReason.STALE_DATA, detail)
            return verdict(False, RejectReason.STALE_DATA, detail)
        record(
            "data_freshness", True, RejectReason.APPROVED,
            f"market data age {context.market_data.age_seconds:.0f}s within {cfg.max_data_age_seconds}s",
        )

        # 4. data sanity ------------------------------------------------------
        if context.market_data.suspicious:
            detail = "market data flagged as suspicious" + (
                f": {context.market_data.detail}" if context.market_data.detail else ""
            )
            record("data_sanity", False, RejectReason.SUSPICIOUS_DATA, detail)
            return verdict(False, RejectReason.SUSPICIOUS_DATA, detail)
        record("data_sanity", True, RejectReason.APPROVED, "market data passed sanity checks")

        # 5. portfolio health (entries only) ----------------------------------
        if not is_exit:
            if portfolio.daily_pnl_pct <= -cfg.daily_loss_limit_pct:
                detail = (
                    f"daily loss {portfolio.daily_pnl_pct:.2f}% breaches limit "
                    f"-{cfg.daily_loss_limit_pct:.2f}% (day start equity "
                    f"{portfolio.day_start_equity}, now {portfolio.equity})"
                )
                record("daily_loss_limit", False, RejectReason.DAILY_LOSS_LIMIT_HIT, detail)
                return verdict(False, RejectReason.DAILY_LOSS_LIMIT_HIT, detail)
            record(
                "daily_loss_limit", True, RejectReason.APPROVED,
                f"daily P&L {portfolio.daily_pnl_pct:.2f}% vs limit -{cfg.daily_loss_limit_pct:.2f}%",
            )

            if portfolio.drawdown_pct >= cfg.max_drawdown_pct:
                detail = (
                    f"drawdown {portfolio.drawdown_pct:.2f}% breaches limit "
                    f"{cfg.max_drawdown_pct:.2f}% (peak {portfolio.peak_equity}, now {portfolio.equity})"
                )
                record("max_drawdown", False, RejectReason.MAX_DRAWDOWN_EXCEEDED, detail)
                return verdict(False, RejectReason.MAX_DRAWDOWN_EXCEEDED, detail)
            record(
                "max_drawdown", True, RejectReason.APPROVED,
                f"drawdown {portfolio.drawdown_pct:.2f}% within limit {cfg.max_drawdown_pct:.2f}%",
            )

        # 6. duplicate-order guard -------------------------------------------
        duplicate = self._duplicate_reason(context)
        if duplicate:
            record("duplicate_order", False, RejectReason.DUPLICATE_ORDER, duplicate)
            return verdict(False, RejectReason.DUPLICATE_ORDER, duplicate)
        record(
            "duplicate_order", True, RejectReason.APPROVED,
            f"no {intent.symbol}/{intent.side} order within {cfg.duplicate_order_cooldown_seconds}s",
        )

        # 7. sizing -----------------------------------------------------------
        # An explicit positive quantity is validated as-is; qty == 0 (or
        # apply_sizing=True) asks the gate to size the order itself. Exits always
        # take the caller's quantity (the engine closes what it actually holds).
        if is_exit or (not apply_sizing and intent.qty and intent.qty > 0):
            qty = intent.qty
        else:
            qty = self.size_position(portfolio.equity, intent.price, intent.stop)
        if qty <= 0:
            detail = (
                f"size resolves to zero for equity {portfolio.equity:.2f} at price {intent.price:.8f} "
                f"(caps: {cfg.max_position_pct_of_equity}% notional, {cfg.max_risk_per_trade_pct}% risk)"
            )
            record("position_size", False, RejectReason.POSITION_SIZE_CAP_EXCEEDED, detail)
            return verdict(False, RejectReason.POSITION_SIZE_CAP_EXCEEDED, detail)

        if is_exit:
            record("position_size", True, RejectReason.APPROVED, f"exit order for {intent.qty} {intent.symbol}")
            record("cash_check", True, RejectReason.APPROVED, "not applicable to exits")
            record("symbol_concentration", True, RejectReason.APPROVED, "not applicable to exits")
            record("gross_exposure", True, RejectReason.APPROVED, "not applicable to exits")
            record("open_positions", True, RejectReason.APPROVED, "not applicable to exits")
            return verdict(True, RejectReason.APPROVED, f"exit permitted: {qty} {intent.symbol} @ {intent.price}", qty)

        # 7a. cash ------------------------------------------------------------
        if qty * intent.price > portfolio.cash + 1e-9:
            detail = (
                f"order notional {qty * intent.price:.2f} exceeds available cash "
                f"{portfolio.cash:.2f}"
            )
            record("cash_check", False, RejectReason.INSUFFICIENT_EQUITY, detail)
            return verdict(False, RejectReason.INSUFFICIENT_EQUITY, detail)
        record("cash_check", True, RejectReason.APPROVED, f"notional {qty * intent.price:.2f} within cash {portfolio.cash:.2f}")

        # 7b. per-trade position-size cap -------------------------------------
        max_notional = portfolio.equity * cfg.max_position_pct_of_equity / 100.0
        requested_notional = intent.qty * intent.price
        if requested_notional > max_notional + 1e-9:
            detail = (
                f"requested notional {requested_notional:.2f} exceeds the "
                f"{cfg.max_position_pct_of_equity:.2f}% per-trade cap of {max_notional:.2f} "
                f"(equity {portfolio.equity:.2f})"
            )
            record("position_size", False, RejectReason.POSITION_SIZE_CAP_EXCEEDED, detail)
            return verdict(False, RejectReason.POSITION_SIZE_CAP_EXCEEDED, detail)
        record("position_size", True, RejectReason.APPROVED, f"notional {requested_notional:.2f} within cap {max_notional:.2f}")

        # 7c. per-symbol concentration ----------------------------------------
        symbol_notional = portfolio.notional(intent.symbol) + qty * intent.price
        max_symbol = portfolio.equity * cfg.max_symbol_concentration_pct / 100.0
        if symbol_notional > max_symbol + 1e-9:
            detail = (
                f"{intent.symbol} exposure would reach {symbol_notional:.2f}, above the "
                f"{cfg.max_symbol_concentration_pct:.2f}% concentration cap of {max_symbol:.2f}"
            )
            record("symbol_concentration", False, RejectReason.SYMBOL_CONCENTRATION_EXCEEDED, detail)
            return verdict(False, RejectReason.SYMBOL_CONCENTRATION_EXCEEDED, detail)
        record("symbol_concentration", True, RejectReason.APPROVED, f"{intent.symbol} exposure {symbol_notional:.2f} within {max_symbol:.2f}")

        # 7d. gross exposure --------------------------------------------------
        gross = portfolio.gross_exposure + qty * intent.price
        max_gross = portfolio.equity * cfg.max_gross_exposure_pct / 100.0
        if gross > max_gross + 1e-9:
            detail = (
                f"gross exposure would reach {gross:.2f}, above the "
                f"{cfg.max_gross_exposure_pct:.2f}% cap of {max_gross:.2f}"
            )
            record("gross_exposure", False, RejectReason.MAX_EXPOSURE_EXCEEDED, detail)
            return verdict(False, RejectReason.MAX_EXPOSURE_EXCEEDED, detail)
        record("gross_exposure", True, RejectReason.APPROVED, f"gross exposure {gross:.2f} within {max_gross:.2f}")

        # 7e. open position count --------------------------------------------
        opening_new_symbol = portfolio.positions.get(intent.symbol, 0.0) <= 1e-12
        if opening_new_symbol and portfolio.open_positions >= cfg.max_open_positions:
            detail = (
                f"already holding {portfolio.open_positions} position(s); limit is "
                f"{cfg.max_open_positions}"
            )
            record("open_positions", False, RejectReason.MAX_OPEN_POSITIONS_EXCEEDED, detail)
            return verdict(False, RejectReason.MAX_OPEN_POSITIONS_EXCEEDED, detail)
        record(
            "open_positions", True, RejectReason.APPROVED,
            f"{portfolio.open_positions} open position(s), limit {cfg.max_open_positions}",
        )

        return verdict(
            True, RejectReason.APPROVED,
            f"approved {qty} {intent.symbol} @ {intent.price} "
            f"(notional {qty * intent.price:.2f}, equity {portfolio.equity:.2f})",
            qty,
        )

    # ---------------------------------------------------------------- helpers
    def _geometry_problem(self, intent: OrderIntent) -> str | None:
        if not intent.symbol:
            return "order has no symbol"
        if intent.side.upper() not in ("LONG", "BUY", "FLAT", "SELL"):
            return f"unsupported side {intent.side!r}"
        if not isinstance(intent.qty, (int, float)) or not math.isfinite(intent.qty) or intent.qty < 0:
            return f"quantity must be zero (auto-size) or a positive number, got {intent.qty!r}"
        if not isinstance(intent.price, (int, float)) or not math.isfinite(intent.price) or intent.price <= 0:
            return f"price must be a positive number, got {intent.price!r}"
        if intent.order_type not in ("market", "limit", "stop", "stop_limit"):
            return f"unsupported order_type {intent.order_type!r}"
        if intent.stop is not None:
            if not math.isfinite(intent.stop) or intent.stop <= 0:
                return f"stop must be a positive number, got {intent.stop!r}"
            if intent.side.upper() in ("LONG", "BUY") and intent.stop >= intent.price:
                return f"long stop {intent.stop} must sit below entry {intent.price}"
        if intent.take_profit is not None:
            if not math.isfinite(intent.take_profit) or intent.take_profit <= 0:
                return f"take_profit must be a positive number, got {intent.take_profit!r}"
            if intent.side.upper() in ("LONG", "BUY") and intent.take_profit <= intent.price:
                return f"long take_profit {intent.take_profit} must sit above entry {intent.price}"
        return None

    def _duplicate_reason(self, context: RiskContext) -> str | None:
        cfg = self.config
        if cfg.duplicate_order_cooldown_seconds <= 0:
            return None
        symbol = context.intent.symbol
        side = context.intent.side.upper()
        for order in context.recent_orders:
            if order.symbol != symbol or order.side.upper() != side:
                continue
            age = (context.now - order.ts).total_seconds()
            if 0 <= age < cfg.duplicate_order_cooldown_seconds:
                return (
                    f"duplicate {symbol}/{side} order: a matching order was submitted "
                    f"{age:.0f}s ago, cooldown is {cfg.duplicate_order_cooldown_seconds}s"
                )
        return None


def build_risk_context(
    intent: OrderIntent,
    positions: Mapping[str, float],
    marks: Mapping[str, float],
    cash: float,
    equity: float,
    age_seconds: float,
    kill_switch: bool = False,
    suspicious: bool = False,
    day_start_equity: float | None = None,
    peak_equity: float | None = None,
    recent_orders: Iterable[RecentOrder] = (),
    now: datetime | None = None,
    detail: str | None = None,
) -> RiskContext:
    """Convenience constructor used by the engine, backtester and tests."""
    return RiskContext(
        intent=intent,
        portfolio=PortfolioState(
            equity=equity,
            cash=cash,
            positions=dict(positions),
            marks=dict(marks),
            day_start_equity=day_start_equity if day_start_equity is not None else equity,
            peak_equity=peak_equity if peak_equity is not None else equity,
        ),
        market_data=MarketDataState(age_seconds=age_seconds, suspicious=suspicious, detail=detail),
        kill_switch=kill_switch,
        recent_orders=list(recent_orders),
        now=now or datetime.now(timezone.utc),
    )


__all__ = [
    "RejectReason",
    "RiskConfig",
    "RiskGate",
    "RiskContext",
    "RiskVerdict",
    "RiskCheck",
    "OrderIntent",
    "PortfolioState",
    "MarketDataState",
    "RecentOrder",
    "build_risk_context",
]
