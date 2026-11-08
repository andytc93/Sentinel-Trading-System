"""Safety guardrails that live in code, not only in documentation.

The only permitted value of ``trading_mode`` anywhere in this codebase is
``paper``. :func:`assert_paper_mode` is called by the config loader and by the
CLI entrypoint, so a settings file claiming anything else aborts the process
instead of silently trading.

There is deliberately no "live" execution module in this repository: no order
submission requires credentials, no wallet code, no withdrawal code, and no
private-key handling exists — not even as stubs.
"""

from __future__ import annotations

import os
from typing import Final

from .errors import LiveTradingNotPermitted

PAPER: Final[str] = "paper"
PERMITTED_TRADING_MODES: Final[tuple[str, ...]] = (PAPER,)

#: Any configuration key whose presence would imply real-money execution.
FORBIDDEN_CONFIG_KEYS: Final[tuple[str, ...]] = (
    "api_secret",
    "api_key",
    "private_key",
    "seed_phrase",
    "mnemonic",
    "withdrawal_address",
    "live_trading",
    "leverage",
)


def assert_paper_mode(mode: str) -> str:
    """Return ``mode`` if it is paper mode, otherwise refuse to continue."""
    if mode not in PERMITTED_TRADING_MODES:
        raise LiveTradingNotPermitted(
            "trading_mode must be 'paper'; this build is paper-trading-only. "
            f"Refusing to start with trading_mode={mode!r}."
        )
    return mode


def assert_no_live_credentials() -> None:
    """Fail loudly if live-trading credentials are present in the environment.

    Sentinel never reads such credentials. Their presence is treated as a
    misconfiguration because it signals that live code was expected here.
    """
    found = [name for name in os.environ if name.upper().startswith(("COINBASE_", "BINANCE_"))]
    exposed = [n for n in found if any(k in n.lower() for k in ("key", "secret", "passphrase", "token"))]
    if exposed:
        raise LiveTradingNotPermitted(
            "Refusing to run: credential-like environment variables are set "
            f"({', '.join(sorted(exposed))}). Sentinel is paper-trading-only and "
            "must not be handed exchange credentials."
        )
