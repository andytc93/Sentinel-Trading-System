"""LLM explanation hook — interface only in TASK 1.

**Structural guarantee:** an LLM can never authorise, size or gate a trade in
this codebase. The :class:`Explainer` interface has exactly one kind of method —
it *returns prose about a decision that has already been taken*. Nothing in
``sentinel.risk``, ``sentinel.engine``, ``sentinel.strategy`` or ``sentinel.cli``
imports this module, and ``tests/test_llm_isolation.py`` asserts that by scanning
the source. Even if a model returned nonsense, the only consequence would be a
misleading sentence in the log.

Ollama/Nemotron is not installed in the build environment, so
:func:`build_explainer` always returns the no-op implementation; it returns
``None`` cleanly and callers must degrade gracefully. Wiring a real HTTP client
to Ollama is Task 2 work and must keep this same shape: explain-only, called
*after* the risk gate, never consulted by it.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

#: Attached to every piece of model prose the platform ever displays. The
#: explanation is commentary about a decision that already happened; it is not
#: advice, not a signal, and not an input to anything.
DISCLAIMER = (
    "Machine-generated commentary about a decision the deterministic risk gate "
    "had already made. Not advice, and never an input to the risk gate."
)


@dataclass(frozen=True)
class ExplanationRequest:
    """Everything an explainer may look at. Deliberately read-only prose fuel."""

    symbol: str
    side: str
    rationale: str
    reason_code: str | None = None
    indicators: dict[str, float] | None = None
    equity: float | None = None
    extra: dict[str, Any] | None = None


class Explainer(ABC):
    """Turns an already-made decision into English. Cannot change the decision."""

    name: str = "abstract"
    available: bool = False

    @abstractmethod
    def explain(self, request: ExplanationRequest) -> str | None:
        """Return prose, or ``None`` if no explanation is available."""

    def health(self) -> dict[str, Any]:
        return {"name": self.name, "available": self.available}


class NullExplainer(Explainer):
    """The default: no model reachable, no explanation, no exception."""

    name = "null"
    available = False

    def explain(self, request: ExplanationRequest) -> str | None:
        return None

    def unavailable_reason(self) -> str:
        return "LLM explanations are switched off (no model configured)"


def build_explainer(settings: dict[str, Any] | None = None) -> Explainer:
    """Return the explainer for this build.

    Selection order: explicit ``settings`` dict, then ``SENTINEL_LLM_BACKEND``,
    then the no-op. Only ``ollama`` builds a real HTTP explainer; anything else
    (including a typo) falls back to :class:`NullExplainer` rather than raising —
    a misconfigured language model must never stop the platform.

    This function is called by display code only (the CLI and the dashboard).
    Nothing on the decision path imports it.
    """
    config = dict(settings or {})
    backend = (
        config.get("backend")
        or os.environ.get("SENTINEL_LLM_BACKEND")
        or "null"
    ).strip().lower()
    enabled = config.get("enabled")
    if enabled is None:
        enabled = os.environ.get("SENTINEL_LLM_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
    if backend != "ollama" and not enabled:
        return NullExplainer()

    from .ollama import DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_TIMEOUT, OllamaExplainer

    model = str(config.get("model") or os.environ.get("OLLAMA_MODEL") or DEFAULT_MODEL)
    base_url = str(config.get("base_url") or os.environ.get("OLLAMA_BASE_URL") or DEFAULT_BASE_URL)
    try:
        timeout = float(config.get("timeout") or os.environ.get("OLLAMA_TIMEOUT") or DEFAULT_TIMEOUT)
    except (TypeError, ValueError):
        timeout = DEFAULT_TIMEOUT
    return OllamaExplainer(model=model, base_url=base_url, timeout=timeout)


def describe_decision(explainer: Explainer, request: ExplanationRequest) -> dict[str, Any]:
    """Display-ready explanation payload. Never raises, never blocks a trade.

    Returns ``{"available": False, "text": None, "unavailable_reason": ...,
    "disclaimer": ...}`` when the model is down, slow or returns junk, so the
    dashboard can show an explicit state instead of an empty box.
    """
    backend = getattr(explainer, "name", "unknown")
    try:
        outcome = explainer.explain_with_reason(request)  # type: ignore[attr-defined]
        payload = outcome.as_dict()
        payload.setdefault("disclaimer", DISCLAIMER)
        return payload
    except AttributeError:
        pass
    except Exception as exc:  # noqa: BLE001 - commentary can never break a cycle
        return {
            "available": False,
            "text": None,
            "backend": backend,
            "unavailable_reason": f"explainer failed: {type(exc).__name__}",
            "disclaimer": DISCLAIMER,
        }
    try:
        text = explainer.explain(request)
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "text": None,
            "backend": backend,
            "unavailable_reason": f"explainer failed: {type(exc).__name__}",
            "disclaimer": DISCLAIMER,
        }
    if text is None:
        reason = getattr(explainer, "unavailable_reason", None)
        return {
            "available": False,
            "text": None,
            "backend": backend,
            "unavailable_reason": (
                reason() if callable(reason) else (reason or "no explanation available")
            ),
            "disclaimer": DISCLAIMER,
        }
    return {"available": True, "text": text, "backend": backend, "unavailable_reason": None, "disclaimer": DISCLAIMER}


__all__ = [
    "Explainer",
    "NullExplainer",
    "ExplanationRequest",
    "build_explainer",
    "describe_decision",
    "DISCLAIMER",
]
