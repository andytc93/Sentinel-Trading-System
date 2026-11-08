"""Deterministic technical indicators.

Rules that hold for every function here:

* **Pure**: no global state, no randomness, no clock access.
* **Causal (no lookahead)**: the value at bar *t* is computed from bars ≤ *t*
  only. Shifting a future bar can never change a past value — this is asserted
  by ``tests/test_indicators.py``.
* **Explicit warm-up**: bars before an indicator is defined are ``NaN`` rather
  than silently filled. Callers must check for warm-up themselves.

All functions take/return :class:`pandas.Series` (float64) unless noted.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

Number = float | int


def _series(values: Sequence[Number] | pd.Series | np.ndarray, name: str = "value") -> pd.Series:
    if isinstance(values, pd.Series):
        return values.astype(float)
    return pd.Series(np.asarray(values, dtype=float), name=name)


def _check_period(period: int) -> int:
    if not isinstance(period, int) or period < 1:
        raise ValueError(f"period must be a positive integer, got {period!r}")
    return period


def sma(values: Sequence[Number] | pd.Series, period: int) -> pd.Series:
    """Simple moving average. First non-NaN value sits at index ``period-1``."""
    _check_period(period)
    series = _series(values)
    return series.rolling(window=period, min_periods=period).mean()


def ema(values: Sequence[Number] | pd.Series, period: int) -> pd.Series:
    """Exponential moving average, seeded with the SMA of the first ``period`` bars.

    ``alpha = 2 / (period + 1)``; the first value is the SMA (industry standard),
    which makes the series reproducible across implementations.
    """
    _check_period(period)
    series = _series(values)
    arr = series.to_numpy(dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    n = arr.size
    if n < period:
        return pd.Series(out, index=series.index, name=series.name)
    if np.isnan(arr[:period]).any():
        # Do not fabricate a seed from incomplete data.
        return pd.Series(out, index=series.index, name=series.name)
    alpha = 2.0 / (period + 1.0)
    out[period - 1] = float(np.mean(arr[:period]))
    for i in range(period, n):
        if math.isnan(arr[i]):
            out[i] = out[i - 1]
            continue
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return pd.Series(out, index=series.index, name=series.name)


def rsi(values: Sequence[Number] | pd.Series, period: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index.

    First value at index ``period`` (``period`` price changes are needed).
    ``RSI = 100 - 100 / (1 + avg_gain / avg_loss)``; with no losses -> 100,
    with no gains -> 0.
    """
    _check_period(period)
    series = _series(values)
    arr = series.to_numpy(dtype=float)
    n = arr.size
    out = np.full(n, np.nan, dtype=float)
    if n <= period:
        return pd.Series(out, index=series.index, name=series.name)

    delta = np.diff(arr)
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    out[period] = _rsi_from(avg_gain, avg_loss)

    for i in range(period + 1, n):
        avg_gain = (avg_gain * (period - 1) + gains[i - 1]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i - 1]) / period
        out[i] = _rsi_from(avg_gain, avg_loss)
    return pd.Series(out, index=series.index, name=series.name)


def _rsi_from(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 50.0
    if avg_gain == 0.0:
        return 0.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def true_range(high: Sequence[Number] | pd.Series, low: Sequence[Number] | pd.Series, close: Sequence[Number] | pd.Series) -> pd.Series:
    """Wilder's true range; the first bar uses ``high - low`` (no previous close)."""
    h, l, c = _series(high, "high"), _series(low, "low"), _series(close, "close")
    prev_close = c.shift(1)
    ranges = pd.concat(
        [(h - l), (h - prev_close).abs(), (l - prev_close).abs()],
        axis=1,
    )
    tr = ranges.max(axis=1)
    tr.iloc[0] = float(h.iloc[0] - l.iloc[0])
    return tr.rename("true_range")


def atr(
    high: Sequence[Number] | pd.Series,
    low: Sequence[Number] | pd.Series,
    close: Sequence[Number] | pd.Series,
    period: int = 14,
) -> pd.Series:
    """Average True Range with Wilder smoothing. First value at index ``period-1``."""
    _check_period(period)
    tr = true_range(high, low, close)
    arr = tr.to_numpy(dtype=float)
    n = arr.size
    out = np.full(n, np.nan, dtype=float)
    if n < period:
        return pd.Series(out, index=tr.index, name="atr")
    out[period - 1] = float(np.mean(arr[:period]))
    for i in range(period, n):
        out[i] = (out[i - 1] * (period - 1) + arr[i]) / period
    return pd.Series(out, index=tr.index, name="atr")


def vwap(
    high: Sequence[Number] | pd.Series,
    low: Sequence[Number] | pd.Series,
    close: Sequence[Number] | pd.Series,
    volume: Sequence[Number] | pd.Series,
    window: int | None = None,
) -> pd.Series:
    """Volume-weighted average price of the typical price ``(h+l+c)/3``.

    ``window=None`` gives the cumulative session VWAP from the start of the
    series; otherwise a rolling window VWAP.
    """
    h, l, c, v = _series(high, "high"), _series(low, "low"), _series(close, "close"), _series(volume, "volume")
    typical = (h + l + c) / 3.0
    pv = typical * v
    if window is None:
        cum_vol = v.cumsum()
        result = pv.cumsum() / cum_vol
    else:
        _check_period(window)
        cum_vol = v.rolling(window=window, min_periods=window).sum()
        result = pv.rolling(window=window, min_periods=window).sum() / cum_vol
    return result.replace([np.inf, -np.inf], np.nan).rename("vwap")


def log_returns(close: Sequence[Number] | pd.Series) -> pd.Series:
    """Natural log returns; first bar is NaN."""
    series = _series(close, "close")
    return np.log(series / series.shift(1)).rename("log_return")


def realized_volatility(
    close: Sequence[Number] | pd.Series,
    period: int = 20,
    periods_per_year: int = 365 * 24,
) -> pd.Series:
    """Annualized realized volatility of log returns (sample stdev, ddof=1).

    ``periods_per_year`` must match the bar size: 365*24 for hourly bars,
    365*24*60 for minute bars, 365 for daily bars.
    """
    _check_period(period)
    returns = log_returns(close)
    vol = returns.rolling(window=period, min_periods=period).std(ddof=1) * math.sqrt(periods_per_year)
    return vol.rename("realized_volatility")


def periods_per_year_for(granularity_seconds: int) -> int:
    """Annualization factor for a bar size in seconds."""
    if granularity_seconds <= 0:
        raise ValueError("granularity must be positive")
    return int(round(365 * 24 * 3600 / granularity_seconds))


def indicator_frame(
    frame: pd.DataFrame,
    ema_fast: int,
    ema_slow: int,
    rsi_period: int,
    atr_period: int,
    vwap_window: int | None = None,
    realized_vol_period: int = 20,
    granularity_seconds: int = 3600,
) -> pd.DataFrame:
    """Add every indicator column the reference strategy needs, in place-safe fashion."""
    result = frame.copy()
    result["ema_fast"] = ema(frame["close"], ema_fast)
    result["ema_slow"] = ema(frame["close"], ema_slow)
    result["rsi"] = rsi(frame["close"], rsi_period)
    result["atr"] = atr(frame["high"], frame["low"], frame["close"], atr_period)
    result["vwap"] = vwap(frame["high"], frame["low"], frame["close"], frame["volume"], vwap_window)
    result["realized_vol"] = realized_volatility(
        frame["close"], realized_vol_period, periods_per_year_for(granularity_seconds)
    )
    return result


__all__ = [
    "sma",
    "ema",
    "rsi",
    "true_range",
    "atr",
    "vwap",
    "log_returns",
    "realized_volatility",
    "periods_per_year_for",
    "indicator_frame",
]
