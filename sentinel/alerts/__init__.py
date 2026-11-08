"""Alerts package — outbound notifications only, disabled by default.

``sentinel.alerts.telegram`` is the only implementation. It sends a message
about something that has already happened (a startup, a rejection, a kill-switch
change, a daily-loss breach). No alert can approve, size, block or change a
trade, and the token lives only in an environment variable.
"""

from .telegram import (
    EVENT_DAILY_LOSS,
    EVENT_KILL_SWITCH,
    EVENT_RISK_REJECTION,
    EVENT_STARTUP,
    AlertResult,
    TelegramAlerter,
    build_alerter,
)

__all__ = [
    "TelegramAlerter",
    "AlertResult",
    "build_alerter",
    "EVENT_STARTUP",
    "EVENT_RISK_REJECTION",
    "EVENT_KILL_SWITCH",
    "EVENT_DAILY_LOSS",
]
