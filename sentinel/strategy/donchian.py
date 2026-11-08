"""Donchian channel breakout: the trend-following half of the research grid.

Entry is a close above the highest high of the previous ``entry_period`` bars;
exit is a close below the lowest low of the previous ``exit_period`` bars (a
shorter, faster channel, so winners are given room but losers are cut sooner),
or the ATR stop, or — for a position that simply goes nowhere — nothing at all,
which is the point of a trend follower.

Three properties matter for honesty, and each is testable:

* **No bar is inside its own channel.** Both channels are
  ``rolling(n).max/min().shift(1)``, so the value used at bar *t* is computed
  from bars strictly before *t*. A naive ``rolling(n)`` would let the entry bar
  define its own breakout level.
* **The re-entry cooldown is measured from the strategy's own exit intent**
  (:class:`~sentinel.strategy.state._StateMachine`), not from fills, so the
  signal stream is reproducible from bars alone and does not depend on account
  size or on whether the risk gate approved anything.
* **The optional regime filter is a plain SMA of the close.** ``regime_period=0``
  disables it; a positive value requires close above that SMA before any entry.
  It is a filter, never an exit — an exit on the regime would double-count the
  trend signal the channel already carries.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from ..errors import ReasoningError
from ..indicators import atr
from .base import Side, Signal, Strategy, StrategyContext
from .state import ENTER, EXIT, NONE, _StateMachine

EPS = 1e-12

#: Columns this strategy adds. Declared so the engine drops warm-up rows by
#: *this* strategy's warm-up, not by the reference strategy's.
BASE_COLUMNS: tuple[str, ...] = ("dc_entry_high", "dc_exit_low", "atr")


class DonchianBreakoutStrategy(Strategy):
    name = "donchian_breakout"

    def __init__(
        self,
        entry_period: int = 96,
        exit_period: int = 48,
        cooldown_bars: int = 24,
        atr_stop_mult: float = 2.0,
        regime_period: int = 0,
        atr_period: int = 14,
    ) -> None:
        for label, value in (
            ("entry_period", entry_period),
            ("exit_period", exit_period),
            ("atr_period", atr_period),
        ):
            if int(value) < 1:
                raise ReasoningError(f"{label} must be >= 1, got {value}")
        if int(cooldown_bars) < 0:
            raise ReasoningError(f"cooldown_bars must be >= 0, got {cooldown_bars}")
        if int(regime_period) < 0:
            raise ReasoningError(f"regime_period must be >= 0, got {regime_period}")
        if float(atr_stop_mult) <= 0:
            raise ReasoningError("atr_stop_mult must be positive")
        self.entry_period = int(entry_period)
        self.exit_period = int(exit_period)
        self.cooldown_bars = int(cooldown_bars)
        self.atr_stop_mult = float(atr_stop_mult)
        self.regime_period = int(regime_period)
        self.atr_period = int(atr_period)
        self._state = _StateMachine(cooldown_bars=self.cooldown_bars, max_hold_bars=0)

    # ------------------------------------------------------------- interface
    def reset(self) -> None:
        self._state.reset()

    @property
    def warmup_bars(self) -> int:
        return max(self.entry_period, self.exit_period, self.atr_period, self.regime_period) + 1

    @property
    def required_columns(self) -> tuple[str, ...]:
        """Columns that must be non-NaN before a bar can be evaluated."""
        columns = list(BASE_COLUMNS)
        if self.regime_period > 0:
            columns.append("dc_regime_sma")
        return tuple(columns)

    @property
    def params(self) -> dict[str, Any]:
        return {
            "entry_period": self.entry_period,
            "exit_period": self.exit_period,
            "cooldown_bars": self.cooldown_bars,
            "atr_stop_mult": self.atr_stop_mult,
            "regime_period": self.regime_period,
            "atr_period": self.atr_period,
        }

    def to_config(self) -> dict[str, Any]:
        return {"name": self.name, **self.params}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "DonchianBreakoutStrategy":
        params = dict(config.get("strategy", config))
        params.pop("name", None)
        allowed = {
            "entry_period", "exit_period", "cooldown_bars", "atr_stop_mult", "regime_period", "atr_period",
        }
        unknown = set(params) - allowed
        if unknown:
            raise ReasoningError(f"unknown strategy parameters: {sorted(unknown)}")
        return cls(**params)

    @staticmethod
    def prepare(frame: pd.DataFrame, granularity_seconds: int = 3600) -> pd.DataFrame:
        return DonchianBreakoutStrategy().prepare_with_params(frame, granularity_seconds)

    def prepare_with_params(self, frame: pd.DataFrame, granularity_seconds: int = 3600) -> pd.DataFrame:
        """Causal channel / ATR / regime columns using *this instance's* parameters."""
        result = frame.copy()
        result["dc_entry_high"] = (
            result["high"].rolling(window=self.entry_period, min_periods=self.entry_period).max().shift(1)
        )
        result["dc_exit_low"] = (
            result["low"].rolling(window=self.exit_period, min_periods=self.exit_period).min().shift(1)
        )
        result["atr"] = atr(result["high"], result["low"], result["close"], self.atr_period)
        if self.regime_period > 0:
            result["dc_regime_sma"] = (
                result["close"].rolling(window=self.regime_period, min_periods=self.regime_period).mean()
            )
        return result

    # ---------------------------------------------------------------- signal
    def generate_signal(self, context: StrategyContext) -> Signal:
        row = context.row
        close = float(row["close"])
        in_position = context.position_qty > EPS
        indicators = self._snapshot(row)

        missing = [column for column in self.required_columns if column not in row.index]
        if missing:
            raise ReasoningError(
                f"strategy context frame is missing {missing}; call prepare_with_params() first"
            )
        if any(math.isnan(float(row[column])) for column in self.required_columns):
            # Warm-up: the channel is not defined yet, so there is nothing to
            # break out of. Keep any position (the stop still protects it) and
            # open no new one.
            self._state.observe(context.index, action=NONE, in_position=in_position)
            return self._signal(
                context, Side.HOLD if in_position else Side.FLAT, 0.0, close, None, None, indicators,
                "Donchian warm-up incomplete: channel/ATR not defined yet, no trade.",
            )

        entry_high = float(row["dc_entry_high"])
        exit_low = float(row["dc_exit_low"])
        atr_value = float(row["atr"])
        regime_ok = True
        if self.regime_period > 0:
            regime_ok = close > float(row["dc_regime_sma"])

        if in_position:
            if close < exit_low:
                self._state.observe(context.index, action=EXIT, in_position=True)
                return self._signal(
                    context, Side.FLAT, 0.0, close, None, None, indicators,
                    f"Exit long: close {close:.2f} below the {self.exit_period}-bar low {exit_low:.2f}.",
                )
            self._state.observe(context.index, action=NONE, in_position=True)
            return self._signal(
                context, Side.HOLD, 0.0, close, None, None, indicators,
                f"Holding long: close {close:.2f} still above the {self.exit_period}-bar low {exit_low:.2f}.",
            )

        can_enter = close > entry_high and regime_ok and self._state.can_enter()
        if not can_enter:
            blocked = []
            if close <= entry_high:
                blocked.append(f"close {close:.2f} not above the {self.entry_period}-bar high {entry_high:.2f}")
            if not regime_ok:
                blocked.append(f"close {close:.2f} below the {self.regime_period}-bar regime SMA")
            if not self._state.can_enter():
                blocked.append(f"re-entry cooldown: {self._state.cooldown_remaining} bar(s) left")
            self._state.observe(context.index, action=NONE, in_position=False)
            return self._signal(
                context, Side.FLAT, 0.0, close, None, None, indicators,
                "No entry: " + "; ".join(blocked) + ".",
            )

        stop = close - self.atr_stop_mult * atr_value
        self._state.observe(context.index, action=ENTER, in_position=False)
        return self._signal(
            context, Side.LONG, 1.0, close, stop, None, indicators,
            f"Breakout: close {close:.2f} above the {self.entry_period}-bar high {entry_high:.2f}, "
            f"ATR{self.atr_period} {atr_value:.2f} sets stop {stop:.2f} ({self.atr_stop_mult:g}x ATR).",
        )

    # --------------------------------------------------------------- helpers
    def _snapshot(self, row: pd.Series) -> dict[str, float]:
        keys = ["close", "dc_entry_high", "dc_exit_low", "atr", "dc_regime_sma"]
        return {key: float(row[key]) for key in keys if key in row.index}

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
            rationale=rationale,
            timestamp=context.now or datetime.now(timezone.utc),
            strategy=self.name,
            bar_time=bar_time,
        )


__all__ = ["DonchianBreakoutStrategy", "BASE_COLUMNS"]
