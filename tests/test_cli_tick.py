"""The ``sentinel tick`` CLI command: one paper cycle, the n8n hook.

The engine is replaced by a scripted one here so the assertions are about the
*command's own* behaviour — alert routing, the explanation block, the exit code —
and never about a network round trip. (A real live-data tick was run manually
against Coinbase and is quoted in the task report.)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pytest

from sentinel.alerts.telegram import TelegramAlerter
from sentinel.cli import main
from sentinel.db.session import init_db, make_session_factory, set_kill_switch
from sentinel.engine.paper import CycleResult
from sentinel.llm.explain import DISCLAIMER

UTC = timezone.utc


class RecordingTransport:
    def __init__(self, status_code: int = 200) -> None:
        self.status_code = status_code
        self.calls: list[dict] = []

    def __call__(self, url, payload, timeout=None):
        self.calls.append({"url": url, "payload": payload})

        class R:
            def __init__(self, code: int) -> None:
                self.status_code = code

        return R(self.status_code)


@dataclass
class ScriptedEngine:
    """Returns canned CycleResults; records how it was constructed."""

    results: list[CycleResult]
    calls: list[dict] = field(default_factory=list)

    def run(self, symbols, cycles=1, sleep=None):  # noqa: D102
        self.calls.append({"symbols": list(symbols), "cycles": cycles, "sleep": sleep})
        return list(self.results)

    @property
    def portfolio(self):  # noqa: D102
        class P:
            @staticmethod
            def summary(marks):
                return {"equity": 10_000.0, "cash": 10_000.0, "open_positions": []}

        return P()

    _marks: dict = field(default_factory=dict)


@dataclass
class RecordingExplainer:
    """Captures the request it was handed, proving a verdict existed first."""

    name = "recording"
    requests: list[Any] = field(default_factory=list)
    text: str | None = "The gate rejected this entry because the day's loss limit was reached."

    def explain(self, request):  # noqa: D102
        self.requests.append(request)
        return self.text

    def health(self):  # noqa: D102
        return {"name": self.name, "available": self.text is not None}


def rejection(symbol="BTC-USD", reason="POSITION_SIZE_CAP_EXCEEDED", side="LONG") -> CycleResult:
    return CycleResult(
        symbol=symbol,
        status="rejected",
        reason_code=reason,
        message=f"notional 5000.00 within cap 1000.00 ({reason})",
        verdict=type("V", (), {"approved": False, "reason": type("R", (), {"value": reason})()})(),
        signal=type("S", (), {"side": type("D", (), {"value": side})(), "confidence": 0.61, "indicators": {"rsi": 58.2}})(),
        equity=9_455.0,
    )


@pytest.fixture()
def patched(monkeypatch, tmp_path):
    """Patch the CLI's engine/alerter/explainer; return handles for assertions."""
    state: dict[str, Any] = {}
    transport = RecordingTransport()
    alerter = TelegramAlerter(token="tok", chat_id="chat", enabled=True, http_post=transport)
    explainer = RecordingExplainer()
    state["transport"] = transport
    state["alerter"] = alerter
    state["explainer"] = explainer
    state["db_url"] = f"sqlite:///{tmp_path / 'tick.db'}"
    init_db(state["db_url"])

    def fake_engine(**kwargs):
        engine = ScriptedEngine(results=state.get("results", []))
        state["engine"] = engine
        return engine

    monkeypatch.setattr("sentinel.cli.PaperTradingEngine", fake_engine)
    monkeypatch.setattr("sentinel.cli.build_alerter", lambda logger=None: alerter)
    monkeypatch.setattr("sentinel.cli.build_explainer", lambda settings=None: explainer)
    monkeypatch.setattr("sentinel.cli.CoinbaseAdapter", lambda *a, **k: None)
    return state


def run_tick(patched, capsys, extra=()):
    code = main(["--database-url", patched["db_url"], "tick", "--symbol", "BTC-USD", *extra])
    out = capsys.readouterr().out
    return code, json.loads(out)


def test_tick_runs_exactly_one_cycle_and_reports_paper_mode(patched, capsys):
    patched["results"] = [CycleResult(symbol="BTC-USD", status="no_signal", message="nothing qualified")]
    code, payload = run_tick(patched, capsys)
    assert code == 0
    assert payload["command"] == "tick" and payload["mode"] == "paper"
    assert payload["cycles"] == 1
    assert patched["engine"].calls == [{"symbols": ["BTC-USD"], "cycles": 1, "sleep": 0.0}]
    assert payload["run_id"].startswith("tick-")
    assert payload["decisions"]["no_signal"] == 1


def test_tick_alerts_the_startup_without_blocking(patched, capsys):
    patched["results"] = [CycleResult(symbol="BTC-USD", status="no_signal", message="—")]
    _, payload = run_tick(patched, capsys)
    startup = patched["transport"].calls[0]["payload"]["text"]
    assert "PAPER TRADING ONLY" in startup
    assert payload["alerts"] == []  # nothing was rejected this cycle


def test_tick_notifies_a_risk_rejection(patched, capsys):
    patched["results"] = [rejection()]
    _, payload = run_tick(patched, capsys)
    assert payload["alerts"][0]["event"] == "risk_rejection"
    assert payload["alerts"][0]["delivered"] is True
    text = patched["transport"].calls[-1]["payload"]["text"]
    assert "POSITION_SIZE_CAP_EXCEEDED" in text


def test_tick_notifies_a_kill_switch_engagement_once(patched, capsys):
    patched["results"] = [
        rejection(symbol="BTC-USD", reason="KILL_SWITCH_ENGAGED"),
        rejection(symbol="ETH-USD", reason="KILL_SWITCH_ENGAGED"),
    ]
    _, payload = run_tick(patched, capsys)
    events = [alert["event"] for alert in payload["alerts"]]
    assert events == ["kill_switch"], "the same event must not be sent twice per tick"
    assert "kill switch ENGAGED" in patched["transport"].calls[-1]["payload"]["text"]


def test_tick_notifies_a_daily_loss_breach_with_the_limit(patched, capsys):
    patched["results"] = [rejection(reason="DAILY_LOSS_LIMIT_HIT")]
    _, payload = run_tick(patched, capsys)
    assert payload["alerts"][0]["event"] == "daily_loss"
    text = patched["transport"].calls[-1]["payload"]["text"]
    assert "daily loss limit" in text.lower()


def test_tick_alerts_are_skipped_cleanly_when_unconfigured(patched, capsys, monkeypatch):
    monkeypatch.setattr(
        "sentinel.cli.build_alerter",
        lambda logger=None: TelegramAlerter(token=None, chat_id=None, enabled=False),
    )
    patched["results"] = [rejection()]
    _, payload = run_tick(patched, capsys)
    assert payload["alerts"][0]["delivered"] is False
    assert payload["alerts"][0]["skipped"] is True
    assert "disabled" in payload["alerts"][0]["reason"]


def test_tick_attaches_an_explanation_only_after_a_verdict_exists(patched, capsys):
    patched["results"] = [rejection()]
    _, payload = run_tick(patched, capsys)
    # The explainer saw the *verdict* — reason code, symbol, gate message — not a proposal.
    request = patched["explainer"].requests[-1]
    assert request.reason_code == "POSITION_SIZE_CAP_EXCEEDED"
    assert request.symbol == "BTC-USD"
    assert "cap 1000.00" in request.rationale
    assert request.indicators == {"rsi": 58.2}
    assert payload["explanation"]["available"] is True
    assert payload["explanation"]["disclaimer"] == DISCLAIMER
    assert "Not advice" in payload["explanation"]["disclaimer"]


def test_tick_reports_an_unavailable_explanation_state(patched, capsys, monkeypatch):
    from sentinel.llm.explain import NullExplainer

    monkeypatch.setattr("sentinel.cli.build_explainer", lambda settings=None: NullExplainer())
    patched["results"] = [rejection()]
    _, payload = run_tick(patched, capsys)
    assert payload["explanation"]["available"] is False
    assert payload["explanation"]["text"] is None
    assert payload["explanation"]["unavailable_reason"]
    # and the decision itself is unchanged by the missing commentary
    assert payload["results"][0]["reason_code"] == "POSITION_SIZE_CAP_EXCEEDED"


def test_tick_with_no_verdict_says_so(patched, capsys):
    patched["results"] = [CycleResult(symbol="BTC-USD", status="no_signal", message="nothing")]
    _, payload = run_tick(patched, capsys)
    assert payload["explanation"]["available"] is False
    assert payload["explanation"]["unavailable_reason"] == "no verdict was produced this cycle"


def test_tick_reports_a_hard_failure_with_a_nonzero_exit_code(patched, capsys):
    patched["results"] = [CycleResult(symbol="BTC-USD", status="failed", message="adapter down")]
    code, payload = run_tick(patched, capsys)
    assert code == 1
    assert payload["decisions"]["skipped"] == 0 and payload["results"][0]["status"] == "failed"


def test_tick_never_mentions_live_trading(patched, capsys):
    patched["results"] = [rejection()]
    _, payload = run_tick(patched, capsys)
    blob = json.dumps(payload).lower()
    assert payload["mode"] == "paper"
    for forbidden in ("live order", "place_order", "api_secret", "private_key"):
        assert forbidden not in blob


def test_kill_switch_command_reports_the_alert_it_sent(patched, capsys):
    code = main(["--database-url", patched["db_url"], "kill-switch", "on", "--note", "operator test"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["kill_switch"]["engaged"] is True
    assert payload["alert"]["event"] == "kill_switch"
    assert "kill switch ENGAGED" in patched["transport"].calls[-1]["payload"]["text"]
    # the switch really moved in the database, not just in the message
    from sentinel.db.session import get_kill_switch, make_engine

    assert get_kill_switch(make_session_factory(make_engine(patched["db_url"]))) is True


def test_the_cli_exposes_a_tick_subcommand():
    from sentinel.cli import build_parser

    args = build_parser().parse_args(["tick", "--symbol", "BTC-USD"])
    assert args.command == "tick" and args.symbol == "BTC-USD"
    assert args.func.__name__ == "cmd_tick"
