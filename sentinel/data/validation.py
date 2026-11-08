"""Market-data validation: reject stale, gapped, incomplete and insane data.

The validator is the second line of defence (the first is refusing to trust an
LLM). Nothing downstream ever sees a dataset that failed here: validation raises
:class:`~sentinel.errors.DataValidationError` carrying a machine-readable
``reason_code``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..errors import DataValidationError, ValidationReason
from .base import OHLCV, to_utc, utcnow


@dataclass(frozen=True)
class ValidationConfig:
    """Thresholds, all overridable from YAML."""

    max_data_age_seconds: int = 7200
    min_candles: int = 30
    #: fraction of expected bars that may be missing before we call it gapped
    gap_tolerance_fraction: float = 0.02
    #: absolute number of missing bars always tolerated (small holes are normal)
    max_missing_candles: int = 2
    #: a single bar's absolute move larger than this (in %) is "suspicious"
    max_bar_move_pct: float = 35.0
    require_positive_volume: bool = False
    #: allowed clock skew between the newest bar and "now", in seconds
    allow_future_seconds: int = 120


@dataclass
class ValidationReport:
    ok: bool
    symbol: str
    granularity: int
    candle_count: int
    first_time: datetime | None
    last_time: datetime | None
    age_seconds: float | None
    missing_bars: int
    expected_bars: int
    reason_code: str | None = None
    message: str | None = None
    suspicious: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "symbol": self.symbol,
            "granularity": self.granularity,
            "candle_count": self.candle_count,
            "first_time": self.first_time.isoformat() if self.first_time else None,
            "last_time": self.last_time.isoformat() if self.last_time else None,
            "age_seconds": self.age_seconds,
            "missing_bars": self.missing_bars,
            "expected_bars": self.expected_bars,
            "reason_code": self.reason_code,
            "message": self.message,
            "suspicious": self.suspicious,
            "details": self.details,
        }


def _fail(reason: ValidationReason, message: str, **details: Any) -> None:
    raise DataValidationError(reason, message, **details)


def validate_candles(
    ohlcv: OHLCV,
    config: ValidationConfig | None = None,
    now: datetime | None = None,
    raise_on_fail: bool = True,
) -> ValidationReport:
    """Validate a candle series; raise ``DataValidationError`` unless ``raise_on_fail``.

    Checks, in a fixed order (so tests and reasons are deterministic):

    1. non-empty
    2. enough history
    3. strictly increasing, unique bar times
    4. no NaN/None in OHLCV  -> INCOMPLETE_DATA
    5. sanity: prices > 0, high >= low, high >= max(o,c), low <= min(o,c) -> INSANE_DATA
    6. not stale (age of the newest bar) -> STALE_DATA
    7. not gapped beyond tolerance -> GAPPED_DATA
    """
    cfg = config or ValidationConfig()
    now_dt = to_utc(now) if now is not None else utcnow()
    candles = ohlcv.candles
    report = ValidationReport(
        ok=True,
        symbol=ohlcv.symbol,
        granularity=ohlcv.granularity,
        candle_count=len(candles),
        first_time=None,
        last_time=None,
        age_seconds=None,
        missing_bars=0,
        expected_bars=0,
    )

    def reject(reason: ValidationReason, message: str, **details: Any) -> ValidationReport:
        report.ok = False
        report.reason_code = reason.value
        report.message = message
        report.details.update(details)
        if raise_on_fail:
            _fail(reason, message, **details)
        return report

    # 1. empty
    if not candles:
        return reject(ValidationReason.EMPTY_DATA, f"no candles returned for {ohlcv.symbol}")

    # 2. history
    if len(candles) < cfg.min_candles:
        return reject(
            ValidationReason.INSUFFICIENT_HISTORY,
            f"{len(candles)} candles available, need at least {cfg.min_candles}",
            have=len(candles),
            need=cfg.min_candles,
        )

    times = [to_utc(c.time) for c in candles]
    report.first_time = times[0]
    report.last_time = times[-1]
    report.age_seconds = (now_dt - times[-1]).total_seconds()

    # 3. ordering / duplicates
    for previous, current in zip(times, times[1:]):
        if current <= previous:
            return reject(
                ValidationReason.OUT_OF_ORDER,
                f"bar times are not strictly increasing ({previous.isoformat()} -> {current.isoformat()})",
            )

    # 4. incomplete
    for candle, candle_time in zip(candles, times):
        if not candle.is_complete():
            return reject(
                ValidationReason.INCOMPLETE_DATA,
                f"candle at {candle_time.isoformat()} has missing/non-numeric OHLCV",
                candle_time=candle_time.isoformat(),
            )

    # 5. insane
    for candle, candle_time in zip(candles, times):
        values = (candle.open, candle.high, candle.low, candle.close)
        if any(v <= 0 for v in values) or candle.volume < 0:
            return reject(
                ValidationReason.INSANE_DATA,
                f"candle at {candle_time.isoformat()} has non-positive price or negative volume",
                candle_time=candle_time.isoformat(),
                candle=candle.as_dict(),
            )
        if candle.high < candle.low:
            return reject(
                ValidationReason.INSANE_DATA,
                f"candle at {candle_time.isoformat()} has high < low",
                candle_time=candle_time.isoformat(),
                candle=candle.as_dict(),
            )
        if candle.high < max(candle.open, candle.close) or candle.low > min(candle.open, candle.close):
            return reject(
                ValidationReason.INSANE_DATA,
                f"candle at {candle_time.isoformat()} has open/close outside the high-low range",
                candle_time=candle_time.isoformat(),
                candle=candle.as_dict(),
            )
        if cfg.require_positive_volume and candle.volume <= 0:
            return reject(
                ValidationReason.INSANE_DATA,
                f"candle at {candle_time.isoformat()} has zero volume",
                candle_time=candle_time.isoformat(),
            )

    # 6. staleness
    if report.age_seconds is not None and report.age_seconds > cfg.max_data_age_seconds:
        return reject(
            ValidationReason.STALE_DATA,
            (
                f"newest bar is {report.age_seconds:.0f}s old, "
                f"limit is {cfg.max_data_age_seconds}s ({ohlcv.symbol})"
            ),
            age_seconds=report.age_seconds,
            max_age_seconds=cfg.max_data_age_seconds,
        )
    if report.age_seconds is not None and report.age_seconds < -cfg.allow_future_seconds:
        return reject(
            ValidationReason.STALE_DATA,
            f"newest bar is {abs(report.age_seconds):.0f}s in the future — clock or feed is wrong",
            age_seconds=report.age_seconds,
        )

    # 7. gaps
    span_seconds = (times[-1] - times[0]).total_seconds()
    expected_bars = int(round(span_seconds / ohlcv.granularity)) + 1
    missing = max(expected_bars - len(candles), 0)
    report.expected_bars = expected_bars
    report.missing_bars = missing
    allowed = max(cfg.max_missing_candles, int(expected_bars * cfg.gap_tolerance_fraction))
    if missing > allowed:
        return reject(
            ValidationReason.GAPPED_DATA,
            (
                f"{missing} of {expected_bars} expected bars are missing "
                f"(tolerance {allowed}) for {ohlcv.symbol} @ {ohlcv.granularity}s"
            ),
            missing_bars=missing,
            expected_bars=expected_bars,
            tolerance=allowed,
        )

    # non-fatal suspicion flag: a single-bar move beyond the configured bound.
    # It does not reject here; it is surfaced to the risk gate which *does*.
    for previous, current in zip(candles, candles[1:]):
        if previous.close <= 0:
            continue
        move_pct = abs(current.close - previous.close) / previous.close * 100.0
        if move_pct > cfg.max_bar_move_pct:
            report.suspicious = True
            report.details["suspicious_move_pct"] = round(move_pct, 4)
            report.details["suspicious_time"] = current.time.isoformat()
            break

    return report
