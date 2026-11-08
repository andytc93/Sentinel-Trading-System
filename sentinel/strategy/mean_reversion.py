"""Bollinger dip buying with a regime filter: the opposite bet to Donchian.

Where the breakout strategy buys strength, this one buys *weakness* — a close
below the lower Bollinger band — and sells it back at the middle band. On its
own that is a dangerous bet in a downtrend (it keeps buying falling knives), so
two guards are part of the definition rather than optional extras:

* a **regime filter**: entries only while close is above a long SMA
  (``regime_period``, 0 disables). This is what makes it a dip buyer in an
  uptrend instead of a knife catcher;
* a **volatility cap**: entries only while annualized realized volatility is
  below ``vol_cap`` (0 disables). Bands widen with volatility, so without a cap
  the strategy would be most eager exactly when the market is most disorderly.

A **holding clock** (:class:`~sentinel.strategy.state._StateMachine`) closes a
trade that has not reached its target after ``hold_bars`` bars — a mean
reversion trade that never reverts is a trend that went the other way — and a
**cooldown** stops it from re-entering the same dip immediately after being
stopped out of it.

No-lookahead: the band mean/σ, the regime SMA and the volatility series are all
backward-looking windows that include the current close (which is known at the
close of bar *t*, the same bar the fill happens on). Nothing is shifted forward.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from ..errors import ReasoningError
from ..indicators import periods_per_year_for, realized_volatility
from .base import Side, Signal, Strategy, StrategyContext
from .state import ENTER, EXIT, NONE, _StateMachine

EPS = 1e-12

#: Columns this strategy adds.
BASE_COLUMNS: tuple[str, ...] = ("mr_mid", "mr_sd", "mr_vol")


class MeanReversionStrategy(Strategy):
    name = "mean_reversion"

    def __init__(
        self,
        band_period: int = 96,
        band_k: float = 1.5,
        regime_period: int = 200,
        vol_cap: float = 0.0,
        hold_bars: int = 20,
        cooldown_bars: int = 3,
        vol_period: int = 24,
    ) -> None:
        for label, value in (("band_period", band_period), ("vol_period", vol_period)):
            if int(value) < 2:
                raise ReasoningError(f"{label} must be >= 2, got {value}")
        if float(band_k) <= 0:
            raise ReasoningError("band_k must be positive")
        if int(regime_period) < 0:
            raise ReasoningError("regime_period must be >= 0")
        if float(vol_cap) < 0:
            raise ReasoningError("vol_cap must be >= 0")
        if int(hold_bars) < 0 or int(cooldown_bars) < 0:
            raise ReasoningError("hold_bars and cooldown_bars must be >= 0")
        self.band_period = int(band_period)
        self.band_k = float(band_k)
        self.regime_period = int(regime_period)
        self.vol_cap = float(vol_cap)
        self.hold_bars = int(hold_bars)
        self.cooldown_bars = int(cooldown_bars)
        self.vol_period = int(vol_period)
        self._state = _StateMachine(cooldown_bars=self.cooldown_bars, max_hold_bars=self.hold_bars)

    # ------------------------------------------------------------- interface
    def reset(self) -> None:
        self._state.reset()

    @property
    def warmup_bars(self) -> int:
        return max(self.band_period, self.regime_period, self.vol_period + 1) + 1

    @property
    def required_columns(self) -> tuple[str, ...]:
        columns = list(BASE_COLUMNS)
        if self.regime_period > 0:
            columns.append("mr_regime_sma")
        return tuple(columns)

    @property
    def params(self) -> dict[str, Any]:
        return {
            "band_period": self.band_period,
            "band_k": self.band_k,
            "regime_period": self.regime_period,
            "vol_cap": self.vol_cap,
            "hold_bars": self.hold_bars,
            "cooldown_bars": self.cooldown_bars,
            "vol_period": self.vol_period,
        }

    def to_config(self) -> dict[str, Any]:
        return {"name": self.name, **self.params}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MeanReversionStrategy":
        params = dict(config.get("strategy", config))
        params.pop("name", None)
        allowed = {
            "band_period", "band_k", "regime_period", "vol_cap", "hold_bars", "cooldown_bars", "vol_period",
        }
        unknown = set(params) - allowed
        if unknown:
            raise ReasoningError(f"unknown strategy parameters: {sorted(unknown)}")
        return cls(**params)

    @staticmethod
    def prepare(frame: pd.DataFrame, granularity_seconds: int = 3600) -> pd.DataFrame:
        return MeanReversionStrategy().prepare_with_params(frame, granularity_seconds)

    def prepare_with_params(self, frame: pd.DataFrame, granularity_seconds: int = 3600) -> pd.DataFrame:
        result = frame.copy()
        close = result["close"]
        rolling = close.rolling(window=self.band_period, min_periods=self.band_period)
        result["mr_mid"] = rolling.mean()
        # ddof=0 (population σ): the band is a description of the window, not an
        # estimate of a wider population. Fixed here so the value is stable
        # across pandas versions and reproducible from stored candles.
        result["mr_sd"] = rolling.std(ddof=0)
        result["mr_vol"] = realized_volatility(
            close, self.vol_period, periods_per_year_for(granularity_seconds)
        )
        if self.regime_period > 0:
            result["mr_regime_sma"] = close.rolling(
                window=self.regime_period, min_periods=self.regime_period
            ).mean()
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
            self._state.observe(context.index, action=NONE, in_position=in_position)
            return self._signal(
                context, Side.HOLD if in_position else Side.FLAT, 0.0, close, None, None, indicators,
                "Mean-reversion warm-up incomplete: bands/regime/volatility not defined yet, no trade.",
            )

        mid = float(row["mr_mid"])
        sd = float(row["mr_sd"])
        lower = mid - self.band_k * sd
        regime_ok = True
        if self.regime_period > 0:
            regime_ok = close > float(row["mr_regime_sma"])
        vol_ok = True
        if self.vol_cap > 0:
            vol_ok = float(row["mr_vol"]) <= self.vol_cap

        if in_position:
            reasons = []
            if close >= mid:
                reasons.append(f"close {close:.2f} back at the {self.band_period}-bar mean {mid:.2f}")
            if self._state.hold_expired():
                reasons.append(f"holding clock expired after {self._state.held_bars} bars")
            if self.regime_period > 0 and not regime_ok:
                reasons.append(f"close {close:.2f} fell below the {self.regime_period}-bar regime SMA")
            if reasons:
                self._state.observe(context.index, action=EXIT, in_position=True)
                return self._signal(
                    context, Side.FLAT, 0.0, close, None, None, indicators,
                    "Exit long: " + "; ".join(reasons) + ".",
                )
            self._state.observe(context.index, action=NONE, in_position=True)
            return self._signal(
                context, Side.HOLD, 0.0, close, None, None, indicators,
                f"Holding long: close {close:.2f} below the mean {mid:.2f}, "
                f"held {self._state.held_bars}/{self.hold_bars} bars.",
            )

        can_enter = close < lower and regime_ok and vol_ok and self._state.can_enter()
        if not can_enter:
            blocked = []
            if close >= lower:
                blocked.append(f"close {close:.2f} not below the lower band {lower:.2f}")
            if not regime_ok:
                blocked.append(f"close {close:.2f} below the {self.regime_period}-bar regime SMA")
            if not vol_ok:
                blocked.append(f"realized vol {float(row['mr_vol']):.3f} above cap {self.vol_cap:g}")
            if not self._state.can_enter():
                blocked.append(f"re-entry cooldown: {self._state.cooldown_remaining} bar(s) left")
            self._state.observe(context.index, action=NONE, in_position=False)
            return self._signal(
                context, Side.FLAT, 0.0, close, None, None, indicators,
                "No entry: " + "; ".join(blocked) + ".",
            )

        self._state.observe(context.index, action=ENTER, in_position=False)
        return self._signal(
            context, Side.LONG, 1.0, close, None, mid, indicators,
            f"Dip buy: close {close:.2f} below the lower band {lower:.2f} "
            f"(mean {mid:.2f}, {self.band_k:g}σ of {sd:.2f}), target back at the mean.",
        )

    # --------------------------------------------------------------- helpers
    def _snapshot(self, row: pd.Series) -> dict[str, float]:
        keys = ["close", "mr_mid", "mr_sd", "mr_vol", "mr_regime_sma"]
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


__all__ = ["MeanReversionStrategy", "BASE_COLUMNS"]
