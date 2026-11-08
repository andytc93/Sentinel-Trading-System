"""Typed errors for Sentinel.

Every failure that a caller may need to branch on carries a machine-readable
``reason_code`` plus a human-readable message.
"""

from __future__ import annotations

from enum import Enum
from typing import Any


class SentinelError(Exception):
    """Base class for all Sentinel errors."""


class ConfigError(SentinelError):
    """Configuration file missing, malformed or out of range."""


class LiveTradingNotPermitted(SentinelError):
    """Raised when anything tries to move this codebase out of paper mode."""


class DataError(SentinelError):
    """Base class for market-data problems."""


class ValidationReason(str, Enum):
    """Machine-readable reasons a dataset can be rejected."""

    EMPTY_DATA = "EMPTY_DATA"
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
    STALE_DATA = "STALE_DATA"
    GAPPED_DATA = "GAPPED_DATA"
    INCOMPLETE_DATA = "INCOMPLETE_DATA"
    INSANE_DATA = "INSANE_DATA"
    OUT_OF_ORDER = "OUT_OF_ORDER"
    BAD_GRANULARITY = "BAD_GRANULARITY"


class DataValidationError(DataError):
    """A dataset failed validation. Carries a typed reason code."""

    def __init__(self, reason_code: ValidationReason, message: str, **details: Any) -> None:
        self.reason_code = reason_code
        self.message_text = message
        self.details = details
        super().__init__(f"{reason_code.value}: {message}")

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.reason_code.value}: {self.message_text}"


class AdapterError(DataError):
    """The upstream market-data provider failed or returned something unusable."""


class AdapterUnavailable(AdapterError):
    """The adapter is intentionally not implemented/enabled in this build."""


class OrderError(SentinelError):
    """An order could not be simulated (bad quantity, oversell, duplicate id)."""


class ReasoningError(SentinelError):
    """The strategy could not produce a signal from the available context."""
