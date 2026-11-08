"""Sentinel Trading Systems — local-first, PAPER-TRADING-ONLY crypto research engine.

Hard invariant of this package: there is no code path that can place a real order,
touch a wallet, a private key or a seed phrase. ``trading_mode`` may only ever be
``paper`` (see :mod:`sentinel.safety`).
"""

__version__ = "0.1.0"

PAPER_TRADING_ONLY = True
