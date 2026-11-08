"""Optional outbound alerts (Telegram). Disabled by default.

Design rules, all of them testable:

* **Off unless asked for.** ``TELEGRAM_ALERTS_ENABLED`` must be truthy *and* a
  token *and* a chat id must be present. Any missing piece turns sending into a
  no-op that returns a reason instead of raising.
* **Token never leaks.** The token is read from the environment, held in a
  private attribute, redacted in ``__repr__``/:meth:`TelegramAlerter.health`, and
  scrubbed out of every error string and log line before it is written.
* **Never written to disk, never in a report.** Nothing in this package reads or
  writes a file, and nothing here touches the order path — an alert is a
  notification about something that already happened.
* **Failure is silent-ish.** Delivery problems are logged once at WARNING with
  the token removed; they never propagate to the caller.

Only stdlib + ``requests`` (already a dependency).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

from ..logging_setup import get_logger, log_event

ENV_ENABLED = "TELEGRAM_ALERTS_ENABLED"
ENV_TOKEN = "TELEGRAM_BOT_TOKEN"
ENV_CHAT_ID = "TELEGRAM_CHAT_ID"
ENV_TIMEOUT = "TELEGRAM_TIMEOUT"

#: Event names this platform can raise.
EVENT_STARTUP = "startup"
EVENT_RISK_REJECTION = "risk_rejection"
EVENT_KILL_SWITCH = "kill_switch"
EVENT_DAILY_LOSS = "daily_loss"

TRUTHY = ("1", "true", "yes", "on")

DEFAULT_TIMEOUT = 6.0


@dataclass
class AlertResult:
    """What happened to one alert attempt. Never an exception, never a token."""

    event: str
    delivered: bool = False
    skipped: bool = False
    reason: str = ""
    status_code: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "event": self.event,
            "delivered": self.delivered,
            "skipped": self.skipped,
            "reason": self.reason,
            "status_code": self.status_code,
        }


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in TRUTHY


class TelegramAlerter:
    """Sends short, factual notifications through the Telegram bot API."""

    name = "telegram"

    def __init__(
        self,
        token: str | None = None,
        chat_id: str | None = None,
        enabled: bool | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        http_post: Callable[..., Any] | None = None,
        logger: Any | None = None,
    ) -> None:
        self._token = (token or "").strip()
        self.chat_id = (chat_id or "").strip()
        self.enabled = _truthy(os.environ.get(ENV_ENABLED)) if enabled is None else bool(enabled)
        self.timeout = float(timeout)
        self._post = http_post
        self._logger = logger or get_logger("sentinel.alerts")
        self.sent: int = 0
        self.failed: int = 0
        self.skipped: int = 0
        self.last_result: AlertResult | None = None

    # ------------------------------------------------------------- no leaking
    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"TelegramAlerter(enabled={self.enabled}, chat_id={'set' if self.chat_id else 'unset'}, token={'set' if self._token else 'unset'})"

    __str__ = __repr__

    @property
    def configured(self) -> bool:
        return bool(self._token and self.chat_id)

    @property
    def available(self) -> bool:
        """True only when an alert would actually be attempted."""
        return bool(self.enabled and self.configured)

    def health(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "enabled": self.enabled,
            "configured": self.configured,
            "token_present": bool(self._token),
            "chat_id": self.chat_id or None,
            "sent": self.sent,
            "failed": self.failed,
            "skipped": self.skipped,
        }

    def _redact(self, text: str) -> str:
        """Remove the token (and any bot URL containing it) from a string."""
        out = str(text)
        if self._token:
            out = out.replace(self._token, "***REDACTED***")
        return out

    def _why_disabled(self) -> str:
        if not self.enabled:
            return f"telegram alerts disabled ({ENV_ENABLED} unset or false)"
        if not self._token:
            return f"telegram alerts enabled but {ENV_TOKEN} is unset"
        if not self.chat_id:
            return f"telegram alerts enabled but {ENV_CHAT_ID} is unset"
        return "telegram alerts unavailable"

    # ------------------------------------------------------------------ send
    def send(self, text: str, event: str = "alert") -> AlertResult:
        """Deliver one message. Returns a result; never raises, never logs a token."""
        if not self.available:
            result = AlertResult(event=event, skipped=True, reason=self._why_disabled())
            self.skipped += 1
            self.last_result = result
            log_event(self._logger, "alert_skipped", alert_event=event, reason=result.reason)
            return result
        url = f"https://api.telegram.org/bot{self._token}/sendMessage"
        payload = {"chat_id": self.chat_id, "text": self._redact(text), "disable_web_page_preview": True}
        try:
            if self._post is not None:
                response = self._post(url, payload, timeout=self.timeout)
            else:
                import requests

                response = requests.post(url, json=payload, timeout=self.timeout)
            status = int(getattr(response, "status_code", 0) or 0)
            ok = status == 200
            if ok:
                self.sent += 1
                log_event(self._logger, "alert_sent", alert_event=event, status_code=status)
                result = AlertResult(event=event, delivered=True, reason="delivered", status_code=status)
            else:
                self.failed += 1
                reason = f"telegram returned HTTP {status}"
                log_event(self._logger, "alert_failed", level=30, alert_event=event, status_code=status, reason=reason)
                result = AlertResult(event=event, reason=reason, status_code=status)
        except Exception as exc:  # noqa: BLE001 - delivery must never break a cycle
            self.failed += 1
            reason = f"telegram delivery failed ({type(exc).__name__})"
            log_event(self._logger, "alert_failed", level=30, alert_event=event, reason=reason, error=self._redact(str(exc)))
            result = AlertResult(event=event, reason=reason)
        self.last_result = result
        return result

    # ------------------------------------------------------------- event types
    def alert_startup(self, info: dict[str, Any]) -> AlertResult:
        lines = [
            "SENTINEL — PAPER TRADING ONLY",
            "startup",
            f"mode: {info.get('trading_mode', 'paper')}",
        ]
        for key in ("run_id", "symbols", "strategy", "database", "kill_switch"):
            if info.get(key) is not None:
                lines.append(f"{key}: {info[key]}")
        return self.send("\n".join(lines), event=EVENT_STARTUP)

    def alert_risk_rejection(self, info: dict[str, Any]) -> AlertResult:
        lines = [
            "SENTINEL — PAPER TRADING ONLY",
            "order rejected by the risk gate",
            f"reason: {info.get('reason_code', 'unknown')}",
            f"{info.get('symbol', '?')} {info.get('side', '?')}",
        ]
        if info.get("message"):
            lines.append(f"detail: {info['message']}")
        if info.get("run_id"):
            lines.append(f"run: {info['run_id']}")
        return self.send("\n".join(lines), event=EVENT_RISK_REJECTION)

    def alert_kill_switch(self, info: dict[str, Any]) -> AlertResult:
        state = "ENGAGED" if info.get("engaged", True) else "released"
        lines = [
            "SENTINEL — PAPER TRADING ONLY",
            f"kill switch {state}",
        ]
        if info.get("note"):
            lines.append(f"note: {info['note']}")
        if info.get("run_id"):
            lines.append(f"run: {info['run_id']}")
        return self.send("\n".join(lines), event=EVENT_KILL_SWITCH)

    def alert_daily_loss(self, info: dict[str, Any]) -> AlertResult:
        lines = [
            "SENTINEL — PAPER TRADING ONLY",
            "daily loss limit reached — new entries are blocked for the rest of the day",
            f"day P&L: {info.get('daily_pnl_pct', 'n/a')}% (limit {info.get('limit_pct', 'n/a')}%)",
        ]
        if info.get("equity") is not None:
            lines.append(f"paper equity: {info['equity']}")
        if info.get("run_id"):
            lines.append(f"run: {info['run_id']}")
        return self.send("\n".join(lines), event=EVENT_DAILY_LOSS)


def build_alerter(settings: dict[str, Any] | None = None, logger: Any | None = None) -> TelegramAlerter:
    """Build the alerter from an explicit dict, then the environment.

    Defaults are *off*: with no configuration at all this returns an alerter
    whose :meth:`TelegramAlerter.send` is a no-op.
    """
    config = dict(settings or {})
    token = config.get("token") or os.environ.get(ENV_TOKEN)
    chat_id = config.get("chat_id") or os.environ.get(ENV_CHAT_ID)
    enabled = config.get("enabled")
    if enabled is None:
        enabled = _truthy(os.environ.get(ENV_ENABLED))
    try:
        timeout = float(config.get("timeout") or os.environ.get(ENV_TIMEOUT) or DEFAULT_TIMEOUT)
    except (TypeError, ValueError):
        timeout = DEFAULT_TIMEOUT
    return TelegramAlerter(token=token, chat_id=chat_id, enabled=bool(enabled), timeout=timeout, logger=logger)


__all__ = [
    "TelegramAlerter",
    "AlertResult",
    "build_alerter",
    "EVENT_STARTUP",
    "EVENT_RISK_REJECTION",
    "EVENT_KILL_SWITCH",
    "EVENT_DAILY_LOSS",
    "ENV_ENABLED",
    "ENV_TOKEN",
    "ENV_CHAT_ID",
]
