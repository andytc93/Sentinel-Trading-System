"""LLM hook package — explain-only, display-only.

``sentinel.llm.explain``   the interface, the no-op and :func:`describe_decision`
``sentinel.llm.ollama``    the real Ollama/Nemotron HTTP adapter (Task 2)

Nothing on the decision path imports this package: the risk gate, the strategy,
the engine and the data adapters are LLM-free by construction, and
``tests/test_llm_isolation.py`` re-asserts that by scanning the source at test
time. An explanation is generated *after* a decision exists, is attached for
display and is labelled machine-generated commentary.
"""

from .explain import (
    DISCLAIMER,
    Explainer,
    ExplanationRequest,
    NullExplainer,
    build_explainer,
    describe_decision,
)
from .ollama import DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_TIMEOUT, ExplanationOutcome, OllamaExplainer

__all__ = [
    "Explainer",
    "NullExplainer",
    "ExplanationRequest",
    "build_explainer",
    "describe_decision",
    "DISCLAIMER",
    "OllamaExplainer",
    "ExplanationOutcome",
    "DEFAULT_MODEL",
    "DEFAULT_BASE_URL",
    "DEFAULT_TIMEOUT",
]
