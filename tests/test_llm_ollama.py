"""Ollama/Nemotron explain-only adapter — mock HTTP endpoint + degradation.

These tests do not touch a real Ollama server (there is none in this
environment). They run against a **local HTTP stub** that speaks the same
``POST /api/generate`` shape, so the request path, the timeout, the JSON parsing
and every failure mode are exercised for real rather than mocked out at the
function boundary.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sentinel.llm.explain import (
    DISCLAIMER,
    ExplanationRequest,
    NullExplainer,
    build_explainer,
    describe_decision,
)
from sentinel.llm.ollama import (
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT,
    KNOWN_MODELS,
    OllamaExplainer,
    _extract_text,
)


# ------------------------------------------------------------------ test stub
class _Handler(BaseHTTPRequestHandler):
    """Configurable Ollama stand-in. Class attributes are set per test."""

    mode = "ok"  # ok | garbage | http_500 | empty | slow
    body_text = "The trend filter saw price above its EMA and the gate approved a small test entry."
    received: list[dict] = []
    sleep_seconds = 0.0

    def do_GET(self):  # noqa: N802 - http.server API
        if self.path == "/api/tags":
            payload = json.dumps({"models": [{"name": DEFAULT_MODEL}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_error(404)

    def do_POST(self):  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            type(self).received.append(json.loads(raw))
        except json.JSONDecodeError:
            type(self).received.append({"unparsed": raw.decode(errors="replace")})
        if type(self).sleep_seconds:
            time.sleep(type(self).sleep_seconds)
        if type(self).mode == "http_500":
            self.send_error(500, "model exploded")
            return
        if type(self).mode == "garbage":
            payload = b"<html>not json at all</html>"
        elif type(self).mode == "empty":
            payload = json.dumps({"response": "   "}).encode()
        else:
            payload = json.dumps({"response": type(self).body_text, "done": True}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # noqa: A003 - silence the stub
        return None


@pytest.fixture()
def stub_server():
    """A real HTTP server on a free port; yields (base_url, handler_class)."""
    _Handler.mode = "ok"
    _Handler.sleep_seconds = 0.0
    _Handler.received = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield base, _Handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _request() -> ExplanationRequest:
    return ExplanationRequest(
        symbol="BTC-USD",
        side="LONG",
        rationale="EMA cross with RSI confirmation",
        reason_code="APPROVED",
        indicators={"rsi": 58.2, "ema_fast": 80100.5},
        equity=10_000.0,
        extra={"run_id": "test-run"},
    )


# ------------------------------------------------------------- happy path (HTTP)
def test_explain_calls_the_real_http_api_and_returns_prose(stub_server):
    base, handler = stub_server
    explainer = OllamaExplainer(model=DEFAULT_MODEL, base_url=base, timeout=5.0)
    text = explainer.explain(_request())
    assert text == handler.body_text
    assert explainer.available is True
    assert handler.received, "the adapter must actually issue an HTTP request"
    sent = handler.received[-1]
    assert sent["model"] == DEFAULT_MODEL
    assert sent["stream"] is False
    assert "BTC-USD" in sent["prompt"]
    assert "APPROVED" in sent["prompt"]
    assert "cannot place" in sent["system"]  # the system prompt forbids trading advice
    health = explainer.health()
    assert health["available"] is True and health["failures"] == 0
    assert health["last_latency_ms"] is not None


def test_explanation_is_labelled_machine_generated_commentary(stub_server):
    base, _ = stub_server
    payload = describe_decision(OllamaExplainer(base_url=base), _request())
    assert payload["available"] is True
    assert payload["text"]
    assert payload["disclaimer"] == DISCLAIMER
    assert "Not advice" in payload["disclaimer"]
    assert "never an input to the risk gate" in payload["disclaimer"]


def test_long_output_is_truncated(stub_server):
    base, handler = stub_server
    handler.body_text = "word " * 2000
    explainer = OllamaExplainer(base_url=base, max_chars=100)
    text = explainer.explain(_request())
    assert text is not None and len(text) < 200
    assert text.endswith("[…truncated by Sentinel]")


def test_probe_reads_the_model_list(stub_server):
    base, _ = stub_server
    probe = OllamaExplainer(model=DEFAULT_MODEL, base_url=base).probe()
    assert probe["reachable"] is True
    assert probe["model_present"] is True


# ------------------------------------------------------------ degradation paths
def test_model_down_returns_none_with_a_reason(stub_server):
    base, _ = stub_server
    server_port = int(base.rsplit(":", 1)[1])
    explainer = OllamaExplainer(base_url=f"http://127.0.0.1:{server_port + 1}", timeout=2.0)
    outcome = explainer.explain_with_reason(_request())
    assert outcome.text is None
    assert outcome.available is False
    assert "unreachable or unusable" in outcome.unavailable_reason
    assert outcome.disclaimer == DISCLAIMER
    assert explainer.health()["failures"] == 1
    assert explainer.explain(_request()) is None  # and it never raises


def test_garbage_body_returns_none_with_a_reason(stub_server):
    base, handler = stub_server
    handler.mode = "garbage"
    outcome = OllamaExplainer(base_url=base).explain_with_reason(_request())
    assert outcome.text is None
    assert "unreachable or unusable" in outcome.unavailable_reason


def test_http_error_returns_none_with_a_reason(stub_server):
    base, handler = stub_server
    handler.mode = "http_500"
    outcome = OllamaExplainer(base_url=base).explain_with_reason(_request())
    assert outcome.text is None
    assert "HTTP 500" in outcome.unavailable_reason


def test_empty_response_returns_none_with_a_reason(stub_server):
    base, handler = stub_server
    handler.mode = "empty"
    outcome = OllamaExplainer(base_url=base).explain_with_reason(_request())
    assert outcome.text is None
    assert "no usable text" in outcome.unavailable_reason


def test_slow_model_is_abandoned_by_the_timeout(stub_server):
    base, handler = stub_server
    handler.sleep_seconds = 3.0
    explainer = OllamaExplainer(base_url=base, timeout=0.4)
    started = time.perf_counter()
    outcome = explainer.explain_with_reason(_request())
    elapsed = time.perf_counter() - started
    assert outcome.text is None
    assert "unreachable or unusable" in outcome.unavailable_reason
    assert elapsed < 2.0, f"a slow model must not block the caller (took {elapsed:.2f}s)"


def test_describe_decision_surfaces_an_unavailable_state_without_a_model():
    payload = describe_decision(NullExplainer(), _request())
    assert payload["available"] is False
    assert payload["text"] is None
    assert payload["unavailable_reason"]
    assert payload["disclaimer"] == DISCLAIMER


# ------------------------------------------------------------------- selection
def test_build_explainer_defaults_to_noop(monkeypatch):
    for name in ("SENTINEL_LLM_BACKEND", "SENTINEL_LLM_ENABLED", "OLLAMA_MODEL", "OLLAMA_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    assert isinstance(build_explainer(), NullExplainer)
    assert isinstance(build_explainer({"backend": "typo-that-does-not-exist"}), NullExplainer)


def test_build_explainer_selects_ollama_from_settings_and_env(monkeypatch):
    from sentinel.llm.ollama import OllamaExplainer as Ollama

    chosen = build_explainer(
        {"backend": "ollama", "model": "nemotron-3.5-lightning:latest", "base_url": "http://127.0.0.1:11434"}
    )
    assert isinstance(chosen, Ollama)
    assert chosen.model == "nemotron-3.5-lightning:latest"

    monkeypatch.setenv("SENTINEL_LLM_BACKEND", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "nemotron-trench:latest")
    monkeypatch.setenv("OLLAMA_TIMEOUT", "3.5")
    from_env = build_explainer()
    assert isinstance(from_env, Ollama)
    assert from_env.timeout == 3.5


def test_both_documented_models_are_configurable():
    from sentinel.llm.ollama import OllamaExplainer as Ollama

    for model in KNOWN_MODELS:
        assert Ollama(model=model).model == model
    assert DEFAULT_TIMEOUT <= 15.0, "the trading loop must never wait long on a model"


def test_a_broken_but_configured_model_does_not_raise_on_construction(monkeypatch):
    monkeypatch.setenv("SENTINEL_LLM_BACKEND", "ollama")
    monkeypatch.setenv("OLLAMA_TIMEOUT", "not-a-number")
    explainer = build_explainer()
    assert explainer is not None
    assert explainer.health()["available"] is False


# ------------------------------------------------------------------- internals
def test_extract_text_rejects_anything_unusable():
    assert _extract_text({"response": "  hi  "}) == "hi"
    assert _extract_text({"response": ""}) is None
    assert _extract_text({"response": None}) is None
    assert _extract_text({"error": "model not found", "response": "text"}) is None
    assert _extract_text("not a dict") is None
    assert _extract_text({"message": {"content": "from chat api"}}) == "from chat api"
