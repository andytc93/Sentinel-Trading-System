"""Coinbase Exchange public market-data adapter (no API keys, ever).

Endpoints used (public, unauthenticated):

* ``GET https://api.exchange.coinbase.com/products/{PAIR}/candles?granularity=&start=&end=``
  returns rows ``[time, low, high, open, close, volume]`` (seconds since epoch),
  newest first, at most 300 candles per request, allowed granularities
  60/300/900/3600/21600/86400 (and 1/5/15/60/360/1440 minutes).
* ``GET https://api.exchange.coinbase.com/products/{PAIR}/ticker`` for price/bid/ask.

We paginate the requested window in 300-candle chunks, re-sort ascending and
deduplicate by bar time. A descriptive ``User-Agent`` is mandatory — without it
Cloudflare answers 403.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import requests

from ..errors import AdapterError
from ._noop import retry_call
from .base import (
    ALLOWED_GRANULARITIES,
    MAX_CANDLES_PER_REQUEST,
    MarketDataAdapter,
    OHLCV,
    Ticker,
    to_utc,
    utcnow,
)

DEFAULT_BASE_URL = "https://api.exchange.coinbase.com"
DEFAULT_USER_AGENT = "sentinel-paper-trading/0.1 (research; paper trading only)"
DEFAULT_TIMEOUT = 15.0


class CoinbaseAdapter(MarketDataAdapter):
    name = "coinbase"

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = DEFAULT_TIMEOUT,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = session or requests.Session()
        self._session.headers.update({"User-Agent": user_agent, "Accept": "application/json"})

    # ------------------------------------------------------------------ http
    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}{path}"
        try:
            response = self._session.get(url, params=params, timeout=self.timeout)
        except requests.RequestException as exc:
            raise AdapterError(f"GET {url} failed: {exc}") from exc
        if response.status_code >= 400:
            raise AdapterError(
                f"GET {url} -> HTTP {response.status_code}: {response.text[:200]!r}",
            )
        try:
            return response.json()
        except ValueError as exc:
            raise AdapterError(f"GET {url} returned non-JSON body") from exc

    # --------------------------------------------------------------- public
    def fetch_candles(
        self,
        symbol: str,
        granularity: int,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> OHLCV:
        if granularity not in ALLOWED_GRANULARITIES:
            raise AdapterError(f"granularity {granularity} not supported by Coinbase; use {ALLOWED_GRANULARITIES}")

        end_dt = to_utc(end) if end is not None else utcnow()
        if start is None:
            bars = limit or MAX_CANDLES_PER_REQUEST
            start_dt = end_dt - timedelta(seconds=granularity * bars)
        else:
            start_dt = to_utc(start)
        if start_dt >= end_dt:
            raise AdapterError(f"start ({start_dt}) must be before end ({end_dt})")

        window = timedelta(seconds=granularity * MAX_CANDLES_PER_REQUEST)
        rows: list[list[Any]] = []
        cursor = start_dt
        pages = 0
        max_pages = 200
        while cursor < end_dt and pages < max_pages:
            chunk_end = min(cursor + window, end_dt)
            params = {
                "granularity": granularity,
                "start": cursor.isoformat().replace("+00:00", "Z"),
                "end": chunk_end.isoformat().replace("+00:00", "Z"),
            }
            payload = retry_call(
                lambda p=params: self._get(f"/products/{symbol}/candles", p),
                attempts=2,
                backoff_seconds=1.0,
                label="coinbase.candles",
            )
            if not isinstance(payload, list):
                raise AdapterError(f"unexpected candles payload type {type(payload)!r}")
            rows.extend(payload)
            pages += 1
            cursor = chunk_end
            if limit is not None and len(rows) >= limit:
                break

        ohlcv = OHLCV.from_rows(rows, symbol=symbol, granularity=granularity, source=self.name).sorted_unique()
        if limit is not None and len(ohlcv) > limit:
            ohlcv = OHLCV(
                symbol=symbol,
                granularity=granularity,
                candles=ohlcv.candles[-limit:],
                source=self.name,
            )
        return ohlcv

    def fetch_ticker(self, symbol: str) -> Ticker:
        payload = retry_call(
            lambda: self._get(f"/products/{symbol}/ticker"),
            attempts=2,
            backoff_seconds=1.0,
            label="coinbase.ticker",
        )
        if not isinstance(payload, dict) or "price" not in payload:
            raise AdapterError(f"unexpected ticker payload for {symbol}: {payload!r}")

        def opt(key: str) -> float | None:
            value = payload.get(key)
            try:
                return float(value) if value not in (None, "") else None
            except (TypeError, ValueError):
                return None

        price = opt("price")
        if price is None:
            raise AdapterError(f"ticker for {symbol} carried no usable price")
        return Ticker(
            symbol=symbol,
            price=price,
            bid=opt("bid"),
            ask=opt("ask"),
            volume=opt("volume"),
            time=to_utc(payload.get("time")) if payload.get("time") else utcnow(),
        )

    def close(self) -> None:
        self._session.close()
