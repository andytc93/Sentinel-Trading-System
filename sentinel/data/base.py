"""Market-data adapter interface and normalized OHLCV types.

All adapters must return :class:`OHLCV` with timezone-aware UTC timestamps and
ascending, unique bar times. Bad data is rejected by :mod:`sentinel.data.validation`,
never smoothed over.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

import pandas as pd

from ..errors import AdapterError, ValidationReason

ALLOWED_GRANULARITIES: tuple[int, ...] = (60, 300, 900, 3600, 21600, 86400)
MAX_CANDLES_PER_REQUEST: int = 300


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_utc(value: datetime | str | int | float) -> datetime:
    """Coerce a timestamp (datetime, ISO-8601 string or epoch seconds/ms) to UTC."""
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    if isinstance(value, str):
        text = value.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:  # pragma: no cover - defensive
            raise AdapterError(f"unparseable timestamp {value!r}") from exc
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        seconds = value / 1000.0 if abs(value) > 1e11 else float(value)
        return datetime.fromtimestamp(seconds, tz=timezone.utc)
    raise AdapterError(f"unsupported timestamp type {type(value)!r}")


def _f(value: Any) -> float:
    """Coerce to float; None/'' become NaN so validation can flag them."""
    if value is None or value == "":
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


@dataclass(frozen=True)
class Candle:
    time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    def is_complete(self) -> bool:
        return all(
            isinstance(v, float) and not math.isnan(v)
            for v in (self.open, self.high, self.low, self.close, self.volume)
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "time": self.time.isoformat(),
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
        }


@dataclass(frozen=True)
class Ticker:
    symbol: str
    price: float
    bid: float | None = None
    ask: float | None = None
    volume: float | None = None
    time: datetime = field(default_factory=utcnow)

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "price": self.price,
            "bid": self.bid,
            "ask": self.ask,
            "volume": self.volume,
            "time": self.time.isoformat(),
        }


@dataclass
class OHLCV:
    """Normalized candle series for one symbol/granularity."""

    symbol: str
    granularity: int
    candles: list[Candle] = field(default_factory=list)
    source: str = "unknown"

    def __post_init__(self) -> None:
        if self.granularity not in ALLOWED_GRANULARITIES:
            from ..errors import DataValidationError

            raise DataValidationError(
                ValidationReason.BAD_GRANULARITY,
                f"granularity {self.granularity} not in {ALLOWED_GRANULARITIES}",
                granularity=self.granularity,
            )

    def __len__(self) -> int:
        return len(self.candles)

    @property
    def first(self) -> Candle | None:
        return self.candles[0] if self.candles else None

    @property
    def last(self) -> Candle | None:
        return self.candles[-1] if self.candles else None

    def sorted_unique(self) -> "OHLCV":
        """Deduplicate by timestamp (last write wins) and sort ascending."""
        by_time: dict[datetime, Candle] = {}
        for candle in self.candles:
            by_time[to_utc(candle.time)] = candle
        return OHLCV(
            symbol=self.symbol,
            granularity=self.granularity,
            candles=[by_time[t] for t in sorted(by_time)],
            source=self.source,
        )

    def to_frame(self) -> pd.DataFrame:
        """pandas DataFrame indexed by UTC bar time (ascending)."""
        rows = [
            {
                "time": to_utc(c.time),
                "open": _f(c.open),
                "high": _f(c.high),
                "low": _f(c.low),
                "close": _f(c.close),
                "volume": _f(c.volume),
            }
            for c in self.candles
        ]
        frame = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
        frame = frame.set_index("time").sort_index()
        return frame

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, symbol: str, granularity: int, source: str = "frame") -> "OHLCV":
        candles = [
            Candle(
                time=to_utc(idx),
                open=_f(row["open"]),
                high=_f(row["high"]),
                low=_f(row["low"]),
                close=_f(row["close"]),
                volume=_f(row["volume"]),
            )
            for idx, row in frame.iterrows()
        ]
        return cls(symbol=symbol, granularity=granularity, candles=candles, source=source)

    @classmethod
    def from_rows(cls, rows: Iterable[Sequence[Any]], symbol: str, granularity: int, source: str = "rows") -> "OHLCV":
        """Build from ``[time, low, high, open, close, volume]`` rows (Coinbase order)."""
        candles = [
            Candle(
                time=to_utc(row[0]),
                low=_f(row[1]),
                high=_f(row[2]),
                open=_f(row[3]),
                close=_f(row[4]),
                volume=_f(row[5]),
            )
            for row in rows
            if row is not None and len(row) >= 6
        ]
        return cls(symbol=symbol, granularity=granularity, candles=candles, source=source)


class MarketDataAdapter(ABC):
    """Public-market-data adapter. Implementations must be key-less.

    Adapters must never accept credentials: Sentinel is paper-trading-only and
    only ever reads public endpoints.
    """

    name: str = "abstract"

    @abstractmethod
    def fetch_candles(
        self,
        symbol: str,
        granularity: int,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> OHLCV:
        """Return normalized candles, ascending by time, paginating as needed."""

    @abstractmethod
    def fetch_ticker(self, symbol: str) -> Ticker:
        """Return the latest price/bid/ask."""

    def max_data_age_seconds(self, granularity: int) -> int:
        """Suggested staleness budget for this granularity (2 bars by default)."""
        return int(granularity * 2)

    def __enter__(self) -> "MarketDataAdapter":  # pragma: no cover - trivial
        return self

    def __exit__(self, *exc: object) -> None:  # pragma: no cover - trivial
        self.close()

    def close(self) -> None:
        """Release any underlying transport."""
