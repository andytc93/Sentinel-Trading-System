"""Indicator tests with hand-computed expected values, plus a no-lookahead proof."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from sentinel.indicators import (
    atr,
    ema,
    indicator_frame,
    log_returns,
    periods_per_year_for,
    realized_volatility,
    rsi,
    sma,
    true_range,
    vwap,
)


# ------------------------------------------------------------------- SMA / EMA
def test_sma_hand_computed():
    values = [1, 2, 3, 4, 5]
    result = sma(values, 3)
    assert math.isnan(result.iloc[0]) and math.isnan(result.iloc[1])
    assert list(result.iloc[2:]) == [2.0, 3.0, 4.0]


def test_ema_hand_computed_seeded_with_sma():
    # period 3, alpha = 0.5; seed = mean(1,2,3) = 2 at index 2
    # idx3 = 0.5*4 + 0.5*2 = 3 ; idx4 = 0.5*5 + 0.5*3 = 4 ; idx5 = 0.5*6 + 0.5*4 = 5
    result = ema([1, 2, 3, 4, 5, 6], 3)
    assert list(result.iloc[:2].isna()) == [True, True]
    assert result.iloc[2] == pytest.approx(2.0)
    assert result.iloc[3] == pytest.approx(3.0)
    assert result.iloc[4] == pytest.approx(4.0)
    assert result.iloc[5] == pytest.approx(5.0)


def test_ema_insufficient_data_is_all_nan():
    assert ema([1, 2], 5).isna().all()


# ------------------------------------------------------------------------ RSI
def test_rsi_wilder_hand_computed():
    # prices give deltas [+1, -1, +2, -2, +3]; period 3 -> first RSI at index 3
    prices = [10, 11, 10, 12, 10, 13]
    result = rsi(prices, 3)
    assert result.iloc[:3].isna().all()
    # avg_gain = 1, avg_loss = 1/3  -> RS = 3 -> RSI = 75
    assert result.iloc[3] == pytest.approx(75.0)
    # Wilder: avg_gain = 2/3, avg_loss = 8/9 -> RS = 0.75 -> RSI = 100 - 100/1.75
    assert result.iloc[4] == pytest.approx(100.0 - 100.0 / 1.75)
    # Wilder: avg_gain = 13/9, avg_loss = 16/27 -> RS = 2.4375
    assert result.iloc[5] == pytest.approx(100.0 - 100.0 / (1.0 + 2.4375))


def test_rsi_bounds():
    rising = list(range(1, 40))
    falling = list(range(40, 1, -1))
    assert rsi(rising, 14).iloc[-1] == pytest.approx(100.0)
    assert rsi(falling, 14).iloc[-1] == pytest.approx(0.0)
    flat = [5.0] * 30
    assert rsi(flat, 14).iloc[-1] == pytest.approx(50.0)


# ------------------------------------------------------------------------ ATR
def test_true_range_and_atr_hand_computed():
    high = [10, 11, 12, 13, 14]
    low = [9, 9, 10, 10, 11]
    close = [9.5, 10, 11, 12, 13]

    tr = true_range(high, low, close)
    assert list(np.round(tr.to_numpy(), 10)) == [1.0, 2.0, 2.0, 3.0, 3.0]

    result = atr(high, low, close, 3)
    assert result.iloc[:2].isna().all()
    assert result.iloc[2] == pytest.approx(5 / 3)          # mean(1,2,2)
    assert result.iloc[3] == pytest.approx(19 / 9)         # (5/3*2 + 3)/3
    assert result.iloc[4] == pytest.approx(65 / 27)        # (19/9*2 + 3)/3


# ----------------------------------------------------------------------- VWAP
def test_vwap_cumulative_hand_computed():
    high = [10, 11]
    low = [8, 9]
    close = [9, 10]
    volume = [1, 1]
    # typical prices 9 and 10 -> cumulative VWAP 9 then 9.5
    result = vwap(high, low, close, volume)
    assert result.iloc[0] == pytest.approx(9.0)
    assert result.iloc[1] == pytest.approx(9.5)


def test_vwap_rolling_window_hand_computed():
    high = [10, 10, 15]
    low = [8, 8, 5]
    close = [9, 9, 10]
    volume = [1, 1, 1]
    result = vwap(high, low, close, volume, window=2)
    assert math.isnan(result.iloc[0])
    assert result.iloc[1] == pytest.approx(9.0)
    assert result.iloc[2] == pytest.approx((9.0 + 10.0) / 2)


# ------------------------------------------------------- realized volatility
def test_log_returns_hand_computed():
    result = log_returns([100.0, 110.0])
    assert math.isnan(result.iloc[0])
    assert result.iloc[1] == pytest.approx(math.log(1.1))


def test_realized_volatility_constant_growth_is_zero():
    closes = [100.0 * 1.1**i for i in range(6)]
    vol = realized_volatility(closes, period=3, periods_per_year=365 * 24)
    assert vol.iloc[:3].isna().all()
    assert vol.iloc[-1] == pytest.approx(0.0, abs=1e-12)


def test_realized_volatility_hand_computed_sample_stdev():
    # log returns exactly +1% then +3% -> sample std (ddof=1) = 0.0141421356...
    closes = [100.0, 100.0 * math.exp(0.01), 100.0 * math.exp(0.01) * math.exp(0.03)]
    vol = realized_volatility(closes, period=2, periods_per_year=1)
    expected = math.sqrt(((0.01 - 0.02) ** 2 + (0.03 - 0.02) ** 2) / 1.0)
    assert vol.iloc[-1] == pytest.approx(expected)
    assert vol.iloc[-1] == pytest.approx(0.014142135623730951)


def test_periods_per_year_for():
    assert periods_per_year_for(3600) == 8760
    assert periods_per_year_for(86400) == 365
    assert periods_per_year_for(60) == 525600


# ------------------------------------------------------------- no lookahead
def test_indicators_are_causal_no_lookahead(synthetic_frame):
    full = indicator_frame(
        synthetic_frame, ema_fast=12, ema_slow=26, rsi_period=14, atr_period=14,
        vwap_window=24, realized_vol_period=24, granularity_seconds=3600,
    )
    cutoff = len(synthetic_frame) - 10
    truncated = indicator_frame(
        synthetic_frame.iloc[:cutoff], ema_fast=12, ema_slow=26, rsi_period=14, atr_period=14,
        vwap_window=24, realized_vol_period=24, granularity_seconds=3600,
    )
    for column in ("ema_fast", "ema_slow", "rsi", "atr", "vwap", "realized_vol"):
        left = full[column].iloc[:cutoff].to_numpy()
        right = truncated[column].to_numpy()
        assert np.allclose(left, right, equal_nan=True), f"{column} changed when future bars were removed"


def test_future_bar_cannot_change_past_value():
    values = [10, 11, 12, 13, 14, 15]
    baseline = ema(values, 3)
    mutated = ema(values + [999.0], 3)  # a future bar appended later
    assert baseline.iloc[2] == mutated.iloc[2]
    # every pre-existing bar keeps its value, including the previously-last bar
    assert np.allclose(
        baseline.to_numpy(), mutated.iloc[: len(values)].to_numpy(), equal_nan=True
    )


# ------------------------------------------------------------------ guardrails
def test_period_must_be_positive():
    with pytest.raises(ValueError):
        sma([1, 2, 3], 0)
    with pytest.raises(ValueError):
        rsi([1, 2, 3], -1)
