"""Reference strategy: EMA crossover + RSI filter + ATR-based stop distance.

Every numeric parameter is injected from ``config/strategy.yaml`` — there are no
magic numbers in this file other than the confidence normalisation constants,
which are declared in :data:`CONFIDENCE_SPREAD_REFERENCE` and
:data:`CONFIDENCE_RSI_REFERENCE` so they can be reviewed.

Entry (LONG) requires all three of: fast EMA above slow EMA (trend), RSI at or
above ``rsi_long_min`` (momentum, not exhaustion), and close above VWAP
(price is accepted by the market, not just drifting up). Exit (FLAT) fires when
the trend flips or RSI falls to ``rsi_exit_max``.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from ..errors import ReasoningError
from ..indicators import indicator_frame
from .base import Side, Signal, Strategy, StrategyContext

#: EMA spread (as a fraction of price) that maps to full confidence.
CONFIDENCE_SPREAD_REFERENCE = 0.01
#: RSI distance above the entry threshold (points) that maps to full confidence.
CONFIDENCE_RSI_REFERENCE = 15.0


class TrendMomentumStrategy(Strategy):
    name = "trend_momentum"

    def __init__(
        self,
        ema_fast: int = 12,
        ema_slow: int = 26,
        rsi_period: int = 14,
        rsi_long_min: float = 55.0,
        rsi_exit_max: float = 45.0,
        atr_period: int = 14,
        atr_stop_mult: float = 2.0,
        atr_take_profit_mult: float = 3.0,
        vwap_window: int | None = 24,
        realized_vol_period: int = 24,
        min_confidence: float = 0.0,
    ) -> None:
        if ema_fast >= ema_slow:
            raise ReasoningError(
                f"ema_fast ({ema_fast}) must be below ema_slow ({ema_slow}) for a crossover strategy"
            )
        for label, value in (("ema_fast", ema_fast), ("ema_slow", ema_slow), ("rsi_period", rsi_period), ("atr_period", atr_period)):
            if int(value) < 1:
                raise ReasoningError(f"{label} must be >= 1, got {value}")
        if atr_stop_mult <= 0 or atr_take_profit_mult <= 0:
            raise ReasoningError("ATR stop/take-profit multipliers must be positive")
        self.ema_fast = int(ema_fast)
        self.ema_slow = int(ema_slow)
        self.rsi_period = int(rsi_period)
        self.rsi_long_min = float(rsi_long_min)
        self.rsi_exit_max = float(rsi_exit_max)
        self.atr_period = int(atr_period)
        self.atr_stop_mult = float(atr_stop_mult)
        self.atr_take_profit_mult = float(atr_take_profit_mult)
        self.vwap_window = None if vwap_window in (None, 0) else int(vwap_window)
        self.realized_vol_period = int(realized_vol_period)
        self.min_confidence = float(min_confidence)

    # ------------------------------------------------------------- interface
    @property
    def warmup_bars(self) -> int:
        """One extra bar so the first EMA cross has a prior value to compare to."""
        return max(self.ema_slow, self.rsi_period + 1, self.atr_period, self.realized_vol_period) + 1

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "TrendMomentumStrategy":
        params = dict(config.get("strategy", config))
        params.pop("name", None)
        allowed = {
            "ema_fast", "ema_slow", "rsi_period", "rsi_long_min", "rsi_exit_max", "atr_period",
            "atr_stop_mult", "atr_take_profit_mult", "vwap_window", "realized_vol_period",
            "min_confidence",
        }
        unknown = set(params) - allowed
        if unknown:
            raise ReasoningError(f"unknown strategy parameters: {sorted(unknown)}")
        return cls(**params)

    @property
    def params(self) -> dict[str, Any]:
        return {
            "ema_fast": self.ema_fast,
            "ema_slow": self.ema_slow,
            "rsi_period": self.rsi_period,
            "rsi_long_min": self.rsi_long_min,
            "rsi_exit_max": self.rsi_exit_max,
            "atr_period": self.atr_period,
            "atr_stop_mult": self.atr_stop_mult,
            "atr_take_profit_mult": self.atr_take_profit_mult,
            "vwap_window": self.vwap_window,
            "realized_vol_period": self.realized_vol_period,
            "min_confidence": self.min_confidence,
        }

    def to_config(self) -> dict[str, Any]:
        return {"name": self.name, **self.params}

    @staticmethod
    def prepare(frame: pd.DataFrame, granularity_seconds: int = 3600) -> pd.DataFrame:
        return indicator_frame(
            frame,
            ema_fast=12,
            ema_slow=26,
            rsi_period=14,
            atr_period=14,
            vwap_window=24,
            realized_vol_period=24,
            granularity_seconds=granularity_seconds,
        )

    def prepare_with_params(self, frame: pd.DataFrame, granularity_seconds: int = 3600) -> pd.DataFrame:
        """Causal indicator frame using *this instance's* parameters."""
        return indicator_frame(
            frame,
            ema_fast=self.ema_fast,
            ema_slow=self.ema_slow,
            rsi_period=self.rsi_period,
            atr_period=self.atr_period,
            vwap_window=self.vwap_window,
            realized_vol_period=self.realized_vol_period,
            granularity_seconds=granularity_seconds,
        )

    # ---------------------------------------------------------------- signal
    def generate_signal(self, context: StrategyContext) -> Signal:
        if self._needs_prepare(context.frame):
            raise ReasoningError(
                "strategy context frame is missing indicator columns; call prepare_with_params() first"
            )

        row = context.row
        close = float(row["close"])
        ema_fast = float(row["ema_fast"])
        ema_slow = float(row["ema_slow"])
        rsi_value = float(row["rsi"])
        atr_value = float(row["atr"])
        vwap_value = float(row["vwap"])
        realized_vol = float(row["realized_vol"])

        for label, value in (("ema_fast", ema_fast), ("ema_slow", ema_slow), ("rsi", rsi_value), ("atr", atr_value)):
            if math.isnan(value):
                return self._signal(
                    context, Side.FLAT, 0.0, close, None, None,
                    self._indicator_snapshot(row),
                    f"indicator warm-up incomplete at bar {context.index} ({label} is NaN): no trade",
                )

        in_position = context.position_qty > 1e-12
        spread = ema_fast - ema_slow
        trend_up = spread > 0
        trend_down = spread < 0
        momentum_ok = rsi_value >= self.rsi_long_min
        momentum_lost = rsi_value <= self.rsi_exit_max
        above_vwap = (not math.isnan(vwap_value)) and close > vwap_value

        indicators = self._indicator_snapshot(row)

        if not in_position:
            if trend_up and momentum_ok and above_vwap:
                stop = close - self.atr_stop_mult * atr_value
                take_profit = close + self.atr_take_profit_mult * atr_value
                confidence = self._confidence(spread, close, rsi_value)
                rationale = (
                    f"EMA{self.ema_fast} ({ema_fast:.2f}) is above EMA{self.ema_slow} ({ema_slow:.2f}) "
                    f"(spread {spread:.2f}), RSI{self.rsi_period} {rsi_value:.1f} >= {self.rsi_long_min:.0f} "
                    f"confirms momentum, close {close:.2f} above VWAP {vwap_value:.2f}. "
                    f"ATR{self.atr_period} {atr_value:.2f} sets stop {stop:.2f} "
                    f"({self.atr_stop_mult:g}x ATR) and take-profit {take_profit:.2f} "
                    f"({self.atr_take_profit_mult:g}x ATR). Confidence {confidence:.2f}."
                )
                if confidence < self.min_confidence:
                    rationale = f"Setup qualified but confidence {confidence:.2f} < min_confidence {self.min_confidence:.2f}; standing down."
                    return self._signal(context, Side.FLAT, confidence, close, None, None, indicators, rationale)
                return self._signal(context, Side.LONG, confidence, close, stop, take_profit, indicators, rationale)

            blocking = []
            if not trend_up:
                blocking.append(f"EMA{self.ema_fast} {ema_fast:.2f} is not above EMA{self.ema_slow} {ema_slow:.2f}")
            if not momentum_ok:
                blocking.append(f"RSI{self.rsi_period} {rsi_value:.1f} below entry threshold {self.rsi_long_min:.0f}")
            if not above_vwap:
                blocking.append(f"close {close:.2f} not above VWAP {vwap_value:.2f}")
            return self._signal(
                context, Side.FLAT, 0.0, close, None, None, indicators,
                "No entry: " + "; ".join(blocking) + ".",
            )

        # already long: look for an exit
        if trend_down or momentum_lost:
            reasons = []
            if trend_down:
                reasons.append(f"EMA{self.ema_fast} {ema_fast:.2f} crossed below EMA{self.ema_slow} {ema_slow:.2f}")
            if momentum_lost:
                reasons.append(f"RSI{self.rsi_period} {rsi_value:.1f} at or below exit threshold {self.rsi_exit_max:.0f}")
            confidence = self._confidence(spread, close, rsi_value)
            return self._signal(
                context, Side.FLAT, confidence, close, None, None, indicators,
                "Exit long: " + "; ".join(reasons) + f". ATR{self.atr_period} {atr_value:.2f} for reference.",
            )

        return self._signal(
            context, Side.HOLD, 0.0, close, None, None, indicators,
            (
                f"Holding long: EMA{self.ema_fast} still above EMA{self.ema_slow} "
                f"and RSI{self.rsi_period} {rsi_value:.1f} above exit threshold {self.rsi_exit_max:.0f}. "
                "No new entry while a position is open."
            ),
            is_hold=True,
        )

    # --------------------------------------------------------------- helpers
    def _needs_prepare(self, frame: pd.DataFrame) -> bool:
        required = {"ema_fast", "ema_slow", "rsi", "atr", "close"}
        return not required.issubset(set(frame.columns))

    def _indicator_snapshot(self, row: pd.Series) -> dict[str, float]:
        keys = ["close", "ema_fast", "ema_slow", "rsi", "atr", "vwap", "realized_vol"]
        return {key: float(row[key]) for key in keys if key in row.index}

    def _confidence(self, spread: float, close: float, rsi_value: float) -> float:
        """Bounded, deterministic confidence in [0, 1] — never learned, never an LLM."""
        if close <= 0:
            return 0.0
        spread_ratio = abs(spread) / close
        spread_component = min(spread_ratio / CONFIDENCE_SPREAD_REFERENCE, 1.0)
        rsi_component = min(max((rsi_value - self.rsi_long_min) / CONFIDENCE_RSI_REFERENCE, 0.0), 1.0)
        raw = 0.25 + 0.5 * spread_component + 0.25 * rsi_component
        return float(min(max(raw, 0.0), 1.0))

    def _signal(
        self,
        context: StrategyContext,
        side: Side,
        confidence: float,
        entry: float,
        stop: float | None,
        take_profit: float | None,
        indicators: dict[str, float],
        rationale: str,
        is_hold: bool = False,
    ) -> Signal:
        bar_time = None
        try:
            bar_time = context.frame.index[context.index].to_pydatetime()
        except Exception:  # noqa: BLE001 - index may not be a DatetimeIndex in tests
            bar_time = None
        return Signal(
            symbol=context.symbol,
            side=side,
            confidence=confidence,
            entry_reference=entry,
            stop=stop,
            take_profit=take_profit,
            indicators=indicators,
            rationale=rationale + (" [hold]" if is_hold else ""),
            timestamp=context.now or datetime.now(timezone.utc),
            strategy=self.name,
            bar_time=bar_time,
        )
