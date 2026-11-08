"""Ollama / Nemotron explain-only adapter.

This module talks to a local Ollama server over plain HTTP. It is a **display**
component: it is handed a decision that has *already* been made and returns a
sentence of English about it, or ``None``.

Structural guarantees (asserted by ``tests/test_llm_isolation.py`` and
``tests/test_llm_ollama.py``):
* nothing in ``sentinel.risk``, ``sentinel.engine``, ``sentinel.strategy``,
  ``sentinel.data`` or ``sentinel.cli`` imports this module;
* every failure mode — model not installed, server down, connection refused,
  timeout, HTTP error, non-JSON body, empty body, absurd length — degrades to
  ``None`` plus a machine-readable reason in :meth:`OllamaExplainer.health`.
  No exception ever escapes :meth:`explain`, so a broken model can never stop a
  paper cycle, change a size, or flip a verdict;
* the returned text is labelled machine-generated commentary, never advice
  (:data:`sentinel.llm.explain.DISCLAIMER`).

The hard timeout is short (default 8 s) on purpose: the trading loop never waits
on a language model.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .explain import Explainer, ExplanationRequest

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "nemotron-trench:latest"
#: Models the owner is expected to pull. Kept here for documentation/validation.
KNOWN_MODELS = ("nemotron-trench:latest", "nemotron-3.5-lightning:latest")
DEFAULT_TIMEOUT = 8.0
#: Cap on the length of prose we are willing to hand to a human. Anything longer
#: is truncated, not trusted.
MAX_CHARS = 1200

SYSTEM_PROMPT = (
    "You are a read-only commentator for a PAPER-TRADING research tool. "
    "You cannot place, size, block or modify any order. In at most three short "
    "sentences, explain in plain English the decision you are given: what the "
    "signal saw and why the risk gate approved or rejected it. Do not give "
    "investment advice, do not predict prices, do not suggest trades."
)


@dataclass
class ExplanationOutcome:
    """The visible result of an explanation attempt.

    ``text`` is prose or ``None``; ``unavailable_reason`` is filled in whenever
    ``text`` is ``None`` so the dashboard can say *why* there is no commentary
    instead of silently showing nothing.
    """

    text: str | None = None
    unavailable_reason: str | None = None
    model: str | None = None
    backend: str = "ollama"
    disclaimer: str = ""
    latency_ms: float | None = None

    @property
    def available(self) -> bool:
        return self.text is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "text": self.text,
            "unavailable_reason": self.unavailable_reason,
            "model": self.model,
            "backend": self.backend,
            "disclaimer": self.disclaimer,
            "latency_ms": self.latency_ms,
        }


@dataclass
class _State:
    available: bool = False
    last_error: str | None = None
    attempts: int = 0
    failures: int = 0
    last_latency_ms: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class OllamaExplainer(Explainer):
    """Calls ``POST /api/generate`` on a local Ollama server, read-only."""

    name = "ollama"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        max_chars: int = MAX_CHARS,
        http_post: Callable[..., Any] | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.max_chars = int(max_chars)
        self._post = http_post
        self._state = _State()

    # ------------------------------------------------------------------ state
    @property
    def available(self) -> bool:
        """True once a call has succeeded. Never a precondition for trading."""
        return self._state.available

    def health(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "available": self._state.available,
            "model": self.model,
            "base_url": self.base_url,
            "timeout_seconds": self.timeout,
            "attempts": self._state.attempts,
            "failures": self._state.failures,
            "last_error": self._state.last_error,
            "last_latency_ms": self._state.last_latency_ms,
        }

    def probe(self) -> dict[str, Any]:
        """Check the server without generating text (``GET /api/tags``)."""
        try:
            import requests

            response = requests.get(f"{self.base_url}/api/tags", timeout=min(self.timeout, 5.0))
            response.raise_for_status()
            payload = response.json()
            models = [m.get("name") for m in payload.get("models", []) if isinstance(m, dict)]
            self._state.available = True
            self._state.last_error = None
            return {"reachable": True, "models": models, "model_present": self.model in models}
        except Exception as exc:  # noqa: BLE001 - degradation is the requirement
            self._state.available = False
            self._state.last_error = _short_error(exc)
            return {"reachable": False, "error": _short_error(exc), "models": [], "model_present": False}

    # --------------------------------------------------------------- generate
    def _raw_post(self, url: str, payload: dict[str, Any]) -> Any:
        if self._post is not None:
            return self._post(url, payload, timeout=self.timeout)
        import requests

        return requests.post(url, json=payload, timeout=self.timeout)

    def _build_payload(self, request: ExplanationRequest) -> dict[str, Any]:
        return {
            "model": self.model,
            "prompt": _render_prompt(request),
            "system": SYSTEM_PROMPT,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 160},
        }

    def explain(self, request: ExplanationRequest) -> str | None:
        """Prose about an already-made decision, or ``None``. Never raises."""
        return self.explain_with_reason(request).text

    def explain_with_reason(self, request: ExplanationRequest) -> ExplanationOutcome:
        """Like :meth:`explain`, but says *why* there is no text."""
        from .explain import DISCLAIMER

        self._state.attempts += 1
        payload = self._build_payload(request)
        started = time.perf_counter()
        try:
            response = self._raw_post(f"{self.base_url}/api/generate", payload)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            self._state.last_latency_ms = latency_ms
            status = getattr(response, "status_code", 200)
            if status is None or int(status) >= 400:
                self._state.failures += 1
                self._state.available = False
                reason = f"model returned HTTP {status}"
                self._state.last_error = reason
                return ExplanationOutcome(
                    unavailable_reason=reason, model=self.model, disclaimer=DISCLAIMER
                )
            body = response.json()
            text = _extract_text(body)
            if text is None:
                self._state.failures += 1
                self._state.available = False
                reason = "model returned a response with no usable text"
                self._state.last_error = reason
                return ExplanationOutcome(
                    unavailable_reason=reason, model=self.model, disclaimer=DISCLAIMER
                )
            self._state.available = True
            self._state.last_error = None
            if len(text) > self.max_chars:
                text = text[: self.max_chars].rstrip() + " […truncated by Sentinel]"
            return ExplanationOutcome(
                text=text,
                model=self.model,
                disclaimer=DISCLAIMER,
                latency_ms=self._state.last_latency_ms,
            )
        except Exception as exc:  # noqa: BLE001 - any failure means "no commentary"
            self._state.failures += 1
            self._state.available = False
            reason = f"model unreachable or unusable ({_short_error(exc)})"
            self._state.last_error = reason
            return ExplanationOutcome(
                unavailable_reason=reason, model=self.model, disclaimer=DISCLAIMER
            )


# ------------------------------------------------------------------- helpers
def _short_error(exc: BaseException) -> str:
    name = type(exc).__name__
    text = str(exc).strip().replace("\n", " ")
    if len(text) > 160:
        text = text[:157] + "..."
    return f"{name}: {text}" if text else name


def _extract_text(body: Any) -> str | None:
    """Pull usable prose out of an Ollama ``/api/generate`` (or chat) body."""
    if not isinstance(body, dict):
        return None
    if body.get("error"):
        return None
    text = body.get("response")
    if not isinstance(text, str) or not text.strip():
        message = body.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            text = message["content"]
    if not isinstance(text, str):
        return None
    cleaned = " ".join(text.split())
    if not cleaned:
        return None
    return cleaned


def _render_prompt(request: ExplanationRequest) -> str:
    lines = [
        "Decision already made by the deterministic risk gate:",
        f"- symbol: {request.symbol}",
        f"- side: {request.side}",
        f"- verdict/reason code: {request.reason_code or 'n/a'}",
        f"- strategy rationale: {request.rationale or 'n/a'}",
    ]
    if request.indicators:
        pretty = ", ".join(f"{k}={_fmt(v)}" for k, v in sorted(request.indicators.items()))
        lines.append(f"- indicators: {pretty}")
    if request.equity is not None:
        lines.append(f"- paper equity: {request.equity:.2f}")
    if request.extra:
        lines.append(f"- other context: {json.dumps(request.extra, default=str)[:400]}")
    lines.append("Explain that decision.")
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return str(value)


__all__ = [
    "OllamaExplainer",
    "ExplanationOutcome",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DEFAULT_TIMEOUT",
    "KNOWN_MODELS",
    "SYSTEM_PROMPT",
    "MAX_CHARS",
]
