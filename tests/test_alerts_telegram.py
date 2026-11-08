"""Telegram alerts — configured and unconfigured paths, with no real network.

The token is treated as radio-active: these tests assert it is read from the
environment only, never logged, never echoed in a health payload or report, and
that an unconfigured alerter is a clean no-op rather than an error.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sentinel.alerts import telegram as tg
from sentinel.alerts.telegram import (
    EVENT_DAILY_LOSS,
    EVENT_KILL_SWITCH,
    EVENT_RISK_REJECTION,
    EVENT_STARTUP,
    TelegramAlerter,
    build_alerter,
)
from sentinel.logging_setup import configure_logging

TOKEN = "123456:TEST-TOKEN-DO-NOT-LEAK-abcdefghijklmnop"
CHAT = "-1001234567890"


class FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}

    def json(self) -> dict:
        return self._payload


class FakeTransport:
    """Records calls instead of talking to Telegram."""

    def __init__(self, status_code: int = 200, boom: Exception | None = None) -> None:
        self.status_code = status_code
        self.boom = boom
        self.calls: list[dict] = []

    def __call__(self, url, payload, timeout=None):
        self.calls.append({"url": url, "payload": payload, "timeout": timeout})
        if self.boom is not None:
            raise self.boom
        return FakeResponse(self.status_code, {"ok": self.status_code == 200})


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (tg.ENV_ENABLED, tg.ENV_TOKEN, tg.ENV_CHAT_ID, tg.ENV_TIMEOUT):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def configured(transport: FakeTransport, **kwargs) -> TelegramAlerter:
    return TelegramAlerter(token=TOKEN, chat_id=CHAT, enabled=True, timeout=2.0, http_post=transport, **kwargs)


# --------------------------------------------------------------- unconfigured
def test_unset_environment_builds_a_disabled_alerter():
    alerter = build_alerter()
    assert alerter.enabled is False
    assert alerter.available is False
    assert alerter.configured is False
    assert alerter.health()["token_present"] is False


def test_disabled_alert_is_a_clean_no_op_and_never_calls_the_network():
    transport = FakeTransport()
    alerter = TelegramAlerter(token=None, chat_id=None, enabled=False, http_post=transport)
    result = alerter.send("should not be sent")
    assert result.skipped is True
    assert result.delivered is False
    assert "disabled" in result.reason
    assert transport.calls == []
    assert alerter.health()["skipped"] == 1


def test_enabled_but_half_configured_says_exactly_what_is_missing():
    transport = FakeTransport()
    no_token = TelegramAlerter(token=None, chat_id=CHAT, enabled=True, http_post=transport)
    assert tg.ENV_TOKEN in no_token.send("x").reason
    no_chat = TelegramAlerter(token=TOKEN, chat_id=None, enabled=True, http_post=transport)
    assert tg.ENV_CHAT_ID in no_chat.send("x").reason
    assert transport.calls == []


def test_enabling_requires_the_switch_not_just_the_token(monkeypatch):
    monkeypatch.setenv(tg.ENV_TOKEN, TOKEN)
    monkeypatch.setenv(tg.ENV_CHAT_ID, CHAT)
    assert build_alerter().enabled is False, "a token alone must not switch alerts on"
    monkeypatch.setenv(tg.ENV_ENABLED, "true")
    assert build_alerter().enabled is True


# ------------------------------------------------------------------ configured
def test_configured_alert_posts_the_documented_payload():
    transport = FakeTransport()
    result = configured(transport).send("hello from the paper engine", event="test")
    assert result.delivered is True and result.status_code == 200
    assert len(transport.calls) == 1
    call = transport.calls[0]
    assert call["payload"]["chat_id"] == CHAT
    assert call["payload"]["text"] == "hello from the paper engine"
    assert call["timeout"] == 2.0
    assert TOKEN in call["url"], "the token travels in the bot URL only"


def test_telegram_http_error_is_reported_not_raised():
    transport = FakeTransport(status_code=502)
    result = configured(transport).send("x")
    assert result.delivered is False
    assert "HTTP 502" in result.reason
    assert configured(FakeTransport()).health()["failed"] == 0


def test_network_error_is_swallowed():
    transport = FakeTransport(boom=ConnectionError("no route to host"))
    result = configured(transport).send("x")
    assert result.delivered is False
    assert "delivery failed" in result.reason


def test_token_never_appears_in_logs_repr_or_health():
    import logging

    from sentinel.logging_setup import JsonFormatter

    config = logging.getLogger("sentinel.alerts")
    config.setLevel(logging.DEBUG)
    collected: list[str] = []

    class Collect(logging.Handler):
        def emit(self, record):  # noqa: D102 - test helper
            collected.append(self.format(record))

    handler = Collect()
    handler.setFormatter(JsonFormatter())
    config.addHandler(handler)
    try:
        transport = FakeTransport(boom=ConnectionError(f"failed on https://api.telegram.org/bot{TOKEN}/sendMessage"))
        alerter = configured(transport)
        alerter.send("a rejection happened")
    finally:
        config.removeHandler(handler)

    logged = "\n".join(collected)
    assert collected, "the alert path must actually log something"
    assert TOKEN not in logged, "the bot token must never reach the log"
    assert "***REDACTED***" in logged
    assert TOKEN not in repr(alerter)
    assert TOKEN not in json.dumps(alerter.health())
    assert all(TOKEN != value for value in alerter.health().values())


def test_env_configured_alerter_reads_token_from_environment(monkeypatch):
    monkeypatch.setenv(tg.ENV_ENABLED, "1")
    monkeypatch.setenv(tg.ENV_TOKEN, TOKEN)
    monkeypatch.setenv(tg.ENV_CHAT_ID, CHAT)
    monkeypatch.setenv(tg.ENV_TIMEOUT, "3.5")
    alerter = build_alerter()
    assert alerter.available and alerter.timeout == 3.5
    assert alerter.health()["chat_id"] == CHAT


# -------------------------------------------------------------------- events
def test_startup_alert_states_the_mode_and_the_run():
    transport = FakeTransport()
    result = configured(transport).alert_startup(
        {"run_id": "tick-1", "trading_mode": "paper", "symbols": "BTC-USD", "kill_switch": "off"}
    )
    text = transport.calls[0]["payload"]["text"]
    assert result.event == EVENT_STARTUP
    assert "PAPER TRADING ONLY" in text
    assert "tick-1" in text and "BTC-USD" in text


def test_risk_rejection_alert_carries_the_reason_code():
    transport = FakeTransport()
    result = configured(transport).alert_risk_rejection(
        {"symbol": "BTC-USD", "side": "LONG", "reason_code": "POSITION_SIZE_CAP_EXCEEDED",
         "message": "notional 5000.00 within cap 1000.00", "run_id": "tick-1"}
    )
    text = transport.calls[0]["payload"]["text"]
    assert result.event == EVENT_RISK_REJECTION
    assert "POSITION_SIZE_CAP_EXCEEDED" in text
    assert "BTC-USD LONG" in text


def test_kill_switch_alert_reports_both_directions():
    transport = FakeTransport()
    configured(transport).alert_kill_switch({"engaged": True, "note": "operator stopped it"})
    configured(transport).alert_kill_switch({"engaged": False, "note": "released"})
    first, second = (call["payload"]["text"] for call in transport.calls)
    assert "kill switch ENGAGED" in first and "operator stopped it" in first
    assert "kill switch released" in second


def test_daily_loss_alert_mentions_the_limit():
    transport = FakeTransport()
    result = configured(transport).alert_daily_loss(
        {"daily_pnl_pct": -5.4, "limit_pct": 5.0, "equity": 9455.0, "run_id": "tick-9"}
    )
    text = transport.calls[0]["payload"]["text"]
    assert result.event == EVENT_DAILY_LOSS
    assert "-5.4%" in text and "5.0" in text
    assert "tick-9" in text


# ------------------------------------------------------------------ structural
def test_alerter_cannot_touch_the_order_path_or_the_disk():
    source = Path(tg.__file__).read_text(encoding="utf-8")
    for forbidden in ("open(", "Path(", "write_text", "os.environ[", "RiskGate", "PaperTradingEngine", "submit"):
        assert forbidden not in source, f"alerts/telegram.py must not contain {forbidden!r}"
    assert "os.environ.get" in source  # reads the env, never writes/prints it


def test_alerter_import_is_outside_the_decision_path():
    import sentinel.engine.paper as paper
    import sentinel.risk as risk
    import sentinel.strategy as strategy

    for module in (paper, risk, strategy):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "alerts" not in source
        assert "telegram" not in source.lower()
