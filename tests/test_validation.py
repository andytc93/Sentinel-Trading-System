"""Data-validation rejection tests — one per reason code."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from sentinel.data.base import OHLCV, Candle
from sentinel.data.validation import ValidationConfig, validate_candles
from sentinel.errors import DataValidationError, ValidationReason

from conftest import UTC, make_candles

CFG = ValidationConfig(
    max_data_age_seconds=7200,
    min_candles=30,
    gap_tolerance_fraction=0.02,
    max_missing_candles=2,
    max_bar_move_pct=35.0,
)


def test_valid_data_passes(synthetic_ohlcv):
    report = validate_candles(synthetic_ohlcv, CFG)
    assert report.ok is True
    assert report.reason_code is None
    assert report.candle_count == len(synthetic_ohlcv)
    assert report.missing_bars == 0


def test_empty_data(synthetic_ohlcv):
    empty = OHLCV(symbol="BTC-USD", granularity=3600, candles=[])
    with pytest.raises(DataValidationError) as excinfo:
        validate_candles(empty, CFG)
    assert excinfo.value.reason_code is ValidationReason.EMPTY_DATA
    assert "no candles" in str(excinfo.value)


def test_insufficient_history():
    small = make_candles(n=5)
    with pytest.raises(DataValidationError) as excinfo:
        validate_candles(small, CFG)
    assert excinfo.value.reason_code is ValidationReason.INSUFFICIENT_HISTORY


def test_stale_data():
    end = datetime.now(UTC) - timedelta(seconds=3600 * 10)
    stale = make_candles(n=60, start=end - timedelta(seconds=3600 * 59))
    with pytest.raises(DataValidationError) as excinfo:
        validate_candles(stale, CFG)
    assert excinfo.value.reason_code is ValidationReason.STALE_DATA
    assert "old" in str(excinfo.value)
    assert excinfo.value.details["max_age_seconds"] == 7200


def test_gapped_data(synthetic_ohlcv):
    candles = list(synthetic_ohlcv.candles)
    del candles[20:30]  # remove 10 consecutive hourly bars
    gapped = OHLCV(symbol="BTC-USD", granularity=3600, candles=candles)
    with pytest.raises(DataValidationError) as excinfo:
        validate_candles(gapped, CFG)
    assert excinfo.value.reason_code is ValidationReason.GAPPED_DATA
    assert excinfo.value.details["missing_bars"] == 10


def test_incomplete_data(synthetic_ohlcv):
    candles = list(synthetic_ohlcv.candles)
    broken = candles[40]
    candles[40] = Candle(
        time=broken.time, open=broken.open, high=broken.high, low=broken.low,
        close=float("nan"), volume=broken.volume,
    )
    with pytest.raises(DataValidationError) as excinfo:
        validate_candles(OHLCV(symbol="BTC-USD", granularity=3600, candles=candles), CFG)
    assert excinfo.value.reason_code is ValidationReason.INCOMPLETE_DATA


def test_incomplete_data_null_volume(synthetic_ohlcv):
    candles = list(synthetic_ohlcv.candles)
    broken = candles[10]
    candles[10] = Candle(
        time=broken.time, open=broken.open, high=broken.high, low=broken.low,
        close=broken.close, volume=float("nan"),
    )
    with pytest.raises(DataValidationError) as excinfo:
        validate_candles(OHLCV(symbol="BTC-USD", granularity=3600, candles=candles), CFG)
    assert excinfo.value.reason_code is ValidationReason.INCOMPLETE_DATA


def test_insane_data_high_below_low(synthetic_ohlcv):
    candles = list(synthetic_ohlcv.candles)
    broken = candles[12]
    candles[12] = Candle(
        time=broken.time, open=broken.open, high=broken.low - 1.0, low=broken.high + 1.0,
        close=broken.close, volume=broken.volume,
    )
    with pytest.raises(DataValidationError) as excinfo:
        validate_candles(OHLCV(symbol="BTC-USD", granularity=3600, candles=candles), CFG)
    assert excinfo.value.reason_code is ValidationReason.INSANE_DATA
    assert "high < low" in str(excinfo.value)


def test_insane_data_non_positive_price(synthetic_ohlcv):
    candles = list(synthetic_ohlcv.candles)
    broken = candles[7]
    candles[7] = Candle(
        time=broken.time, open=0.0, high=broken.high, low=0.0, close=broken.close, volume=broken.volume,
    )
    with pytest.raises(DataValidationError) as excinfo:
        validate_candles(OHLCV(symbol="BTC-USD", granularity=3600, candles=candles), CFG)
    assert excinfo.value.reason_code is ValidationReason.INSANE_DATA


def test_insane_data_open_outside_range(synthetic_ohlcv):
    candles = list(synthetic_ohlcv.candles)
    broken = candles[8]
    candles[8] = Candle(
        time=broken.time, open=broken.high * 1.5, high=broken.high, low=broken.low,
        close=broken.close, volume=broken.volume,
    )
    with pytest.raises(DataValidationError) as excinfo:
        validate_candles(OHLCV(symbol="BTC-USD", granularity=3600, candles=candles), CFG)
    assert excinfo.value.reason_code is ValidationReason.INSANE_DATA


def test_out_of_order_data(synthetic_ohlcv):
    candles = list(synthetic_ohlcv.candles)
    candles[15], candles[16] = candles[16], candles[15]
    with pytest.raises(DataValidationError) as excinfo:
        validate_candles(OHLCV(symbol="BTC-USD", granularity=3600, candles=candles), CFG)
    assert excinfo.value.reason_code is ValidationReason.OUT_OF_ORDER


def test_duplicate_timestamps_rejected(synthetic_ohlcv):
    candles = list(synthetic_ohlcv.candles)
    candles[5] = Candle(
        time=candles[4].time, open=candles[5].open, high=candles[5].high,
        low=candles[5].low, close=candles[5].close, volume=candles[5].volume,
    )
    with pytest.raises(DataValidationError) as excinfo:
        validate_candles(OHLCV(symbol="BTC-USD", granularity=3600, candles=candles), CFG)
    assert excinfo.value.reason_code is ValidationReason.OUT_OF_ORDER


def test_bad_granularity_rejected_at_construction():
    with pytest.raises(DataValidationError) as excinfo:
        OHLCV(symbol="BTC-USD", granularity=42, candles=[])
    assert excinfo.value.reason_code is ValidationReason.BAD_GRANULARITY


def test_report_without_raising(synthetic_ohlcv):
    empty = OHLCV(symbol="BTC-USD", granularity=3600, candles=[])
    report = validate_candles(empty, CFG, raise_on_fail=False)
    assert report.ok is False
    assert report.reason_code == ValidationReason.EMPTY_DATA.value
    assert report.as_dict()["symbol"] == "BTC-USD"


def test_suspicious_move_is_flagged_not_rejected():
    """A 40% single-bar jump is flagged for the risk gate, not silently accepted."""
    start = datetime.now(UTC) - timedelta(seconds=3600 * 59)
    candles = []
    for i in range(60):
        price = 100.0
        if i == 59:
            price = 200.0  # +100% bar
        candles.append(
            Candle(
                time=start + timedelta(seconds=3600 * i),
                open=price, high=price, low=price, close=price, volume=1.0,
            )
        )
    report = validate_candles(OHLCV(symbol="BTC-USD", granularity=3600, candles=candles), CFG)
    assert report.ok is True
    assert report.suspicious is True
    assert report.details["suspicious_time"] == candles[59].time.isoformat()


def test_future_bar_is_rejected():
    future_start = datetime.now(UTC) + timedelta(seconds=3600)
    candles = [
        Candle(
            time=future_start + timedelta(seconds=3600 * i),
            open=100.0, high=101.0, low=99.0, close=100.5, volume=1.0,
        )
        for i in range(60)
    ]
    with pytest.raises(DataValidationError) as excinfo:
        validate_candles(OHLCV(symbol="BTC-USD", granularity=3600, candles=candles), CFG)
    assert excinfo.value.reason_code is ValidationReason.STALE_DATA
    assert "future" in str(excinfo.value)
