"""Shared market-data helpers (kept tiny to avoid package import cycles)."""

from __future__ import annotations

import time as _time
from typing import Callable, TypeVar

T = TypeVar("T")


def retry_call(fn: Callable[[], T], attempts: int = 2, backoff_seconds: float = 1.0, label: str = "call") -> T:
    """Run ``fn`` with a single retry (default) and linear backoff.

    ``attempts=2`` means: try once, retry once, then raise the last error. The
    paper-trading loop catches that error, logs ``cycle_skipped`` and moves on —
    an adapter outage must never kill the loop.
    """
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - deliberate: retry any transport failure
            last = exc
            if attempt < attempts:
                _time.sleep(backoff_seconds * attempt)
    assert last is not None
    raise last
