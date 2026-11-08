"""Strategy interface: deterministic signal generation from a market context."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import pandas as pd

from ..errors import ReasoningError


class Side(str, Enum):
    """Signal sides.

    ``HOLD`` is *not* an order side — it means "keep whatever you have and do
    nothing". It exists because expressing "stay long" as ``FLAT`` was a real
    defect: both engines read ``FLAT`` as "exit now", so a strategy that wanted
    to sit still bought and sold on every bar and its results were pure trading
    cost. ``HOLD`` never produces an ``OrderIntent`` in either engine.

    Short selling is intentionally absent: this build has no leverage and no
    margin, and ``MAX_SHORTS`` in the risk gate only ever sees LONG/FLAT.
    """

    LONG = "LONG"
    FLAT = "FLAT"
    HOLD = "HOLD"


@dataclass(frozen=True)
class Signal:
    """A trading intention. Never an order, and never authoritative on its own."""

    symbol: str
    side: Side
    confidence: float
    entry_reference: float
    stop: float | None
    take_profit: float | None
    indicators: dict[str, float]
    rationale: str
    timestamp: datetime
    strategy: str
    bar_time: datetime | None = None

    @property
    def hold(self) -> bool:
        """True when this signal asks for no action at all (keep the position)."""
        return self.side is Side.HOLD

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "side": self.side.value,
            "hold": self.hold,
            "confidence": round(self.confidence, 6),
            "entry_reference": self.entry_reference,
            "stop": self.stop,
            "take_profit": self.take_profit,
            "indicators": {k: (None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 8)) for k, v in self.indicators.items()},
            "rationale": self.rationale,
            "timestamp": self.timestamp.isoformat(),
            "bar_time": self.bar_time.isoformat() if self.bar_time else None,
            "strategy": self.strategy,
        }


@dataclass
class StrategyContext:
    """Everything a strategy may look at. Note what is missing: no equity, no
    positions, no risk limits. Sizing and gating are not the strategy's job."""

    symbol: str
    frame: pd.DataFrame
    index: int
    position_qty: float = 0.0
    now: datetime | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def row(self) -> pd.Series:
        return self.frame.iloc[self.index]

    def value(self, column: str) -> float:
        try:
            raw = self.row[column]
        except KeyError as exc:
            raise ReasoningError(f"strategy needs column {column!r}; got {list(self.frame.columns)}") from exc
        return float(raw)


class Strategy(ABC):
    """Deterministic signal generator."""

    name: str = "abstract"

    @abstractmethod
    def generate_signal(self, context: StrategyContext) -> Signal:
        """Return a signal for the bar at ``context.index``."""

    # ------------------------------------------------------------------ hooks
    def reset(self) -> None:
        """Clear any per-run state. Called once at the start of every backtest.

        Stateless strategies do nothing here. Stateful ones (cooldowns, holding
        clocks) **must** implement it: one strategy instance is reused across
        many backtests in a sweep, and a cooldown carried over from a previous
        run would make the next result depend on run order rather than on data.
        """
        return None

    @property
    def required_columns(self) -> tuple[str, ...]:
        """Indicator columns that must be non-NaN before a bar can be evaluated.

        The engine drops warm-up rows using *this* tuple, so every strategy's
        out-of-sample window starts after its own warm-up and not after the
        reference strategy's. The default is the reference strategy's set, which
        keeps its behaviour unchanged; a strategy with no indicators (buy-and-
        hold) returns ``()`` and keeps every bar.

        Callers must treat ``()`` as a real value — an ``or``-style default
        silently replaces it with the fallback and trims a benchmark that needs
        no warm-up at all.
        """
        return ("ema_fast", "ema_slow", "rsi", "atr")

    @staticmethod
    def prepare(frame: pd.DataFrame, granularity_seconds: int = 3600) -> pd.DataFrame:
        """Return a frame augmented with the indicator columns the strategy uses.

        Must remain causal: only backward-looking windows.
        """
        return frame.copy()

    @property
    @abstractmethod
    def warmup_bars(self) -> int:
        """Bars that must elapse before the strategy can be evaluated."""

    def to_config(self) -> dict[str, Any]:
        return {"name": self.name}
