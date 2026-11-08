"""Shared test fixtures and helpers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from sentinel.data.base import OHLCV, Candle, Ticker
from sentinel.engine.paper import EngineConfig
from sentinel.risk import RiskConfig

UTC = timezone.utc


def make_candles(
    n: int = 120,
    granularity: int = 3600,
    start: datetime | None = None,
    start_price: float = 100.0,
    drift: float = 0.001,
    amplitude: float = 0.004,
    volume: float = 10.0,
    symbol: str = "BTC-USD",
) -> OHLCV:
    """Deterministic synthetic candles (sine + drift), no randomness at all."""
    start_dt = start or (datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=granularity * n))
    candles = []
    for i in range(n):
        base = start_price * (1.0 + drift) ** i
        wave = 1.0 + amplitude * np.sin(i / 4.0)
        close = base * wave
        open_ = close * (1.0 - 0.001)
        high = max(open_, close) * 1.002
        low = min(open_, close) * 0.998
        candles.append(
            Candle(
                time=start_dt + timedelta(seconds=granularity * i),
                open=float(open_),
                high=float(high),
                low=float(low),
                close=float(close),
                volume=float(volume * (1.0 + 0.1 * np.cos(i / 3.0))),
            )
        )
    return OHLCV(symbol=symbol, granularity=granularity, candles=candles, source="synthetic")


@pytest.fixture()
def synthetic_ohlcv() -> OHLCV:
    return make_candles()


@pytest.fixture()
def synthetic_frame(synthetic_ohlcv: OHLCV) -> pd.DataFrame:
    return synthetic_ohlcv.to_frame()


@pytest.fixture()
def permissive_risk_config() -> RiskConfig:
    """Limits configured so a single rule can be tested in isolation."""
    return RiskConfig(
        max_position_pct_of_equity=10.0,
        max_risk_per_trade_pct=1.0,
        max_gross_exposure_pct=50.0,
        max_open_positions=3,
        max_symbol_concentration_pct=20.0,
        daily_loss_limit_pct=5.0,
        max_drawdown_pct=20.0,
        duplicate_order_cooldown_seconds=300,
        max_data_age_seconds=7200,
        min_order_notional=10.0,
        kill_switch_blocks_exits=False,
    )


@pytest.fixture()
def engine_config() -> EngineConfig:
    return EngineConfig(initial_equity=10_000.0, taker_fee_bps=40.0, slippage_bps=10.0, candle_window=200)


class FakeAdapter:
    """A scripted adapter: returns canned candles, or raises on demand."""

    name = "fake"

    def __init__(self, ohlcv: OHLCV | None = None, price: float = 100.0, failures: int = 0):
        self.ohlcv = ohlcv or make_candles(n=120)
        self.price = price
        self.failures = failures
        self.calls = 0

    def fetch_candles(self, symbol: str, granularity: int, start=None, end=None, limit=None) -> OHLCV:
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError(f"simulated outage #{self.calls}")
        return self.ohlcv

    def fetch_ticker(self, symbol: str) -> Ticker:
        if self.calls <= self.failures:
            raise ConnectionError("simulated ticker outage")
        return Ticker(symbol=symbol, price=self.price, bid=self.price - 0.5, ask=self.price + 0.5, time=datetime.now(UTC))

    def close(self) -> None:
        return None
