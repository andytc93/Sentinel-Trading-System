"""Structural proof that a language model can never touch a trading decision.

Three independent arguments, all mechanical:

1. **No decision-path import.** ``risk/``, ``engine/``, ``strategy/``, ``data/``,
   ``indicators/`` and ``db/`` contain no reference to ``sentinel.llm`` at all.
2. **No explainer parameter.** The constructors of ``RiskGate`` and
   ``PaperTradingEngine`` cannot even receive an explainer: the signature has no
   such parameter. An LLM therefore has no way to reach them.
3. **Behavioural equivalence.** A full paper cycle produces identical results
   whether a (dead) Ollama explainer exists in the process or not, and the
   decision row is already stored before any explanation is requested.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest
from sqlalchemy import select

from conftest import FakeAdapter, make_candles
from sentinel.config import load_strategy_config
from sentinel.db.models import Decision
from sentinel.db.repo import Repository
from sentinel.db.session import init_db, make_session_factory, set_kill_switch
from sentinel.engine.paper import EngineConfig, PaperTradingEngine
from sentinel.llm.ollama import OllamaExplainer
from sentinel.risk import RiskConfig, RiskGate
from sentinel.strategy import build_strategy

PACKAGE_ROOT = Path(__file__).resolve().parent.parent / "sentinel"
DECISION_PATH_PACKAGES = ("risk", "engine", "strategy", "data", "indicators", "db")
DEAD_MODEL = "http://127.0.0.1:1"


def _strategy():
    return build_strategy(load_strategy_config()["strategy"])



def test_decision_path_packages_never_reference_the_llm():
    pattern = re.compile(r"(from|import)\s+[\w.]*\bllm\b")
    checked = 0
    for module in DECISION_PATH_PACKAGES:
        for path in (PACKAGE_ROOT / module).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert not pattern.search(text), f"{path} imports an LLM module"
            assert "explain" not in text, f"{path} references the explainer"
            checked += 1
    assert checked >= 12, f"only {checked} decision-path files were scanned"


def test_risk_gate_and_engine_cannot_accept_an_explainer():
    for target in (RiskGate, PaperTradingEngine):
        parameters = set(inspect.signature(target.__init__).parameters)
        assert not {p for p in parameters if "explain" in p or "llm" in p or "model" in p}, (
            f"{target.__name__} must not be able to receive an LLM"
        )
    # The explainer's own interface returns prose and nothing else.
    from sentinel.llm.explain import Explainer, ExplanationRequest, NullExplainer

    for target in (Explainer, NullExplainer, OllamaExplainer):
        public = [name for name in dir(target) if not name.startswith("_")]
        assert "explain" in public
        assert not {"approve", "size", "submit", "place", "authorize"} & set(public)


def test_a_dead_model_does_not_change_a_single_decision(tmp_path):
    """Run the same cycle twice: with a broken explainer present, and without."""
    candles = make_candles(n=120)

    def run(tag: str) -> dict:
        db_url = f"sqlite:///{tmp_path / (tag + '.db')}"
        db = init_db(db_url)
        repo = Repository(make_session_factory(db))
        engine = PaperTradingEngine(
            adapter=FakeAdapter(ohlcv=candles, price=100.0),
            strategy=_strategy(),
            risk_gate=RiskGate(RiskConfig()),
            config=EngineConfig(initial_equity=10_000.0, taker_fee_bps=40.0, slippage_bps=10.0),
            repository=repo,
            run_id=f"isolation-{tag}",
        )
        result = engine.run(["BTC-USD"], cycles=1, sleep=0.0)[0].as_dict()
        # Drop identifiers that embed the run id: they are not trading content.
        if result.get("fill"):
            result["fill"].pop("order_id", None)   # embeds the run id
            result["fill"].pop("ts", None)         # wall-clock stamp, not content
        return result

    baseline = run("without-llm")

    explainer = OllamaExplainer(base_url=DEAD_MODEL, timeout=0.2)
    with_llm = run("with-llm")
    # The adapter is real and was never able to reach a model...
    assert explainer.health()["available"] is False
    assert explainer.explain_with_reason  # ...yet it exists in the process.
    # ...and the trading result is byte-for-byte what it was without any model.
    assert baseline == with_llm, "a model being up or down changed a trading result"


def test_the_decision_row_exists_before_any_explanation_is_requested(tmp_path):
    """The explainer is handed prose fuel from a verdict that is already stored."""
    from sentinel.llm.explain import ExplanationRequest, describe_decision

    db_url = f"sqlite:///{tmp_path / 'ordering.db'}"
    db = init_db(db_url)
    factory = make_session_factory(db)
    set_kill_switch(factory, True, note="isolation test")
    repo = Repository(factory)
    engine = PaperTradingEngine(
        adapter=FakeAdapter(ohlcv=make_candles(n=120), price=100.0),
        strategy=_strategy(),
        risk_gate=RiskGate(RiskConfig()),
        config=EngineConfig(),
        repository=repo,
        run_id="ordering",
    )
    result = engine.run(["BTC-USD"], cycles=1, sleep=0.0)[0]
    assert result.verdict is not None, "a cycle must always end in a verdict"
    assert result.reason_code == "KILL_SWITCH_ENGAGED"

    with factory() as session:
        row = session.execute(select(Decision).order_by(Decision.id.desc()).limit(1)).scalar_one()
    assert row.reason_code == "KILL_SWITCH_ENGAGED"
    assert row.approved is False

    payload = describe_decision(
        OllamaExplainer(base_url=DEAD_MODEL, timeout=0.2),
        ExplanationRequest(
            symbol=result.symbol,
            side="LONG",
            rationale=result.message,
            reason_code=result.reason_code,
        ),
    )
    # Commentary unavailable; the stored decision is untouched by the attempt.
    assert payload["available"] is False
    assert payload["unavailable_reason"]
    assert result.reason_code == "KILL_SWITCH_ENGAGED"
    with factory() as session:
        assert int(session.execute(select(Decision.id)).scalars().all().__len__()) >= 1


def test_explanations_are_never_labelled_as_advice():
    from sentinel.llm.explain import DISCLAIMER

    lowered = DISCLAIMER.lower()
    assert "not advice" in lowered
    assert "machine-generated" in lowered
    for aggressive in ("you should buy", "recommend", "guaranteed", "profit"):
        assert aggressive not in lowered


@pytest.mark.parametrize("module", ["sentinel/web/app.py", "sentinel/web/store.py"])
def test_web_layer_does_not_import_the_engine_or_the_risk_gate(module):
    text = (Path(__file__).resolve().parent.parent / module).read_text(encoding="utf-8")
    assert "from ..engine" not in text and "from ..risk" not in text
    assert "from ..strategy" not in text
