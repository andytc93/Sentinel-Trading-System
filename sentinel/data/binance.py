"""Binance adapter — deliberately NOT implemented in this build.

The interface is pluggable, so enabling Binance later is a matter of filling in
``fetch_candles``/``fetch_ticker`` against ``https://api.binance.com/api/v3``.
It is unimplemented here because the API is geo-blocked (HTTP 451) from this
environment, and shipping untested network code would be worse than shipping
none.
"""

from __future__ import annotations

from datetime import datetime

from ..errors import AdapterUnavailable
from .base import MarketDataAdapter, OHLCV, Ticker

_MESSAGE = (
    "BinanceAdapter is not implemented in this build: the Binance API is "
    "geo-blocked (HTTP 451) from the build environment. The adapter interface is "
    "pluggable — implement fetch_candles/fetch_ticker here to enable it locally."
)


class BinanceAdapter(MarketDataAdapter):
    name = "binance"

    def fetch_candles(
        self,
        symbol: str,
        granularity: int,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> OHLCV:
        raise AdapterUnavailable(_MESSAGE)

    def fetch_ticker(self, symbol: str) -> Ticker:
        raise AdapterUnavailable(_MESSAGE)
