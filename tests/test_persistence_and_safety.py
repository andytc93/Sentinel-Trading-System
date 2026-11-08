"""Persistence, safety guardrails, config loading and LLM isolation.

The isolation tests are structural: they assert that no module in the decision
path can import the LLM, and that no code anywhere performs an authenticated
HTTP write (i.e. there is nowhere to place a real order).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from conftest import make_candles

from sentinel.config import (
    Settings,
    build_engine_config,
    config_dir,
    load_fill_config,
    load_risk_config,
    load_settings,
    load_strategy_config,
)
from sentinel.data.validation import ValidationConfig, validate_candles
from sentinel.db.repo import NullRepository, Repository, build_repository
from sentinel.db.session import (
    get_kill_switch,
    init_db,
    make_session_factory,
    resolve_database_url,
    set_kill_switch,
    system_state_rows,
)
from sentinel.engine.paper import EngineConfig
from sentinel.errors import ConfigError, LiveTradingNotPermitted
from sentinel.llm.explain import ExplanationRequest, NullExplainer, build_explainer
from sentinel.risk import RiskConfig, RiskGate
from sentinel.safety import assert_no_live_credentials, assert_paper_mode
from sentinel.strategy import build_strategy

UTC = timezone.utc
PACKAGE_ROOT = Path(__file__).resolve().parent.parent / "sentinel"


# ------------------------------------------------------------------ safety
def test_paper_mode_is_the_only_permitted_mode():
    assert assert_paper_mode("paper") == "paper"
    for bad in ("live", "LIVE", "real", "", "testnet"):
        with pytest.raises(LiveTradingNotPermitted):
            assert_paper_mode(bad)


def test_settings_reject_any_non_paper_trading_mode():
    with pytest.raises(LiveTradingNotPermitted):
        Settings.from_dict({"trading_mode": "live"})
    with pytest.raises(LiveTradingNotPermitted):
        EngineConfig(trading_mode="live")


def test_shipped_settings_are_paper():
    settings = load_settings()
    assert settings.trading_mode == "paper"


def test_live_credentials_in_environment_abort_startup(monkeypatch):
    monkeypatch.setenv("COINBASE_API_SECRET", "should-never-be-here")
    with pytest.raises(LiveTradingNotPermitted):
        assert_no_live_credentials()
    monkeypatch.delenv("COINBASE_API_SECRET")
    assert_no_live_credentials()  # clean environment passes


def test_no_module_submits_authenticated_requests():
    """A real order needs an authenticated POST. There must be none, anywhere.

    TASK 2 added exactly two outbound POSTs, neither of which can reach an
    exchange: ``llm/ollama.py`` talks to a *local* model (explain-only) and
    ``alerts/telegram.py`` sends a notification (disabled by default, token from
    the environment). Both are named here explicitly, checked to be free of
    exchange hosts and signing, and every other file must still contain no write
    verb at all.
    """
    allowed_transports = {"ollama.py": "api/generate", "telegram.py": "api.telegram.org"}
    offenders: list[str] = []
    seen_allowed: list[str] = []
    for path in PACKAGE_ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for needle in ("hmac", "sign("):
            assert needle not in text, f"{path} contains signing code"
        if any(needle in text for needle in (".post(", ".put(", ".delete(")):
            if path.name in allowed_transports:
                assert allowed_transports[path.name] in text, f"{path} is not the call we allowed"
                for host in ("api.exchange.coinbase.com", "api.binance.com", "exchange.coinbase"):
                    assert host not in text, f"{path} posts to an exchange"
                seen_allowed.append(path.name)
            else:
                offenders.append(path.name)
    assert offenders == []
    assert sorted(seen_allowed) == ["ollama.py", "telegram.py"], (
        "the allow-list of outbound POSTs changed; re-verify before widening it"
    )


def test_wallet_and_key_handling_does_not_exist():
    """No wallet/signing code anywhere; the words appear only in the guard module."""
    forbidden = (
        "private_key", "seed_phrase", "mnemonic", "web3", "eth_account",
        "ccxt", "sign_transaction", "withdraw(",
    )
    for path in PACKAGE_ROOT.rglob("*.py"):
        if path.name == "safety.py":
            continue
        text = path.read_text(encoding="utf-8").lower()
        for needle in forbidden:
            assert needle not in text, f"{path} contains {needle!r}"


def test_llm_cannot_be_in_the_gate_path():
    """No decision-path module may import the LLM hook.

    TASK 2 widened this deliberately: the *CLI* now imports the explainer,
    because that is where display wiring belongs — it renders prose about
    verdicts that have already been stored. The four decision-path packages stay
    strictly LLM-free, and ``tests/test_llm_isolation.py`` adds the stronger
    arguments: no explainer parameter exists on ``RiskGate`` or
    ``PaperTradingEngine``, and a dead model changes no result.
    """
    import re

    pattern = re.compile(r"(from|import)\s+[\w.]*\bllm\b")
    checked = 0
    for module in ("risk", "engine", "strategy", "data"):
        for path in (PACKAGE_ROOT / module).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert not pattern.search(text), f"{path} imports an LLM module"
            assert "explain" not in text, f"{path} references the explainer"
            checked += 1
    assert checked >= 8


def test_null_explainer_degrades_cleanly():
    explainer = build_explainer()
    assert isinstance(explainer, NullExplainer)
    assert explainer.available is False
    assert explainer.explain(ExplanationRequest(symbol="BTC-USD", side="LONG", rationale="x")) is None
    assert explainer.health()["available"] is False


# ------------------------------------------------------------------ config
def test_shipped_config_files_load_and_are_coherent():
    settings = load_settings()
    risk = load_risk_config()
    strategy_config = load_strategy_config()
    fees = load_fill_config()
    assert settings.symbols
    assert settings.granularity in (60, 300, 900, 3600, 21600, 86400)
    assert risk.max_position_pct_of_equity <= risk.max_symbol_concentration_pct
    assert risk.max_symbol_concentration_pct <= risk.max_gross_exposure_pct
    assert fees.taker_fee_bps > 0 and fees.slippage_bps >= 0
    strategy = build_strategy(strategy_config)
    assert strategy.name == "trend_momentum"
    assert strategy.warmup_bars > 0
    engine_config = build_engine_config(settings, fees)
    assert engine_config.trading_mode == "paper"


def test_config_dir_is_the_repo_config_directory():
    assert config_dir().name == "config"
    assert (config_dir() / "risk.yaml").exists()


def test_unknown_settings_key_is_rejected(tmp_path):
    bad = tmp_path / "settings.yaml"
    bad.write_text("trading_mode: paper\nsymbols: [BTC-USD]\nnot_a_setting: 1\n")
    with pytest.raises(ConfigError):
        load_settings(bad)


def test_live_mode_in_yaml_file_is_refused(tmp_path):
    bad = tmp_path / "settings.yaml"
    bad.write_text("trading_mode: live\nsymbols: [BTC-USD]\n")
    with pytest.raises(LiveTradingNotPermitted):
        load_settings(bad)


def test_missing_config_file_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_settings(tmp_path / "nope.yaml")


def test_database_url_is_configurable(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite:////tmp/other.db")
    assert resolve_database_url(None) == "sqlite:////tmp/other.db"
    assert resolve_database_url("postgresql+psycopg://u@h/db") == "postgresql+psycopg://u@h/db"
    monkeypatch.delenv("DATABASE_URL")


# ------------------------------------------------------------- persistence
@pytest.fixture()
def repo(tmp_path):
    engine = init_db(f"sqlite:///{tmp_path / 'sentinel.db'}")
    factory = make_session_factory(engine)
    return Repository(factory), factory


def test_init_db_creates_every_table_and_seeds_kill_switch(repo):
    repository, factory = repo
    assert get_kill_switch(factory) is False
    status = repository.status()
    assert status["database"] == "connected"
    assert status["counts"]["runs"] == 0
    assert any(row["key"] == "kill_switch" for row in status["system_state"])


def test_kill_switch_round_trip(repo):
    repository, factory = repo
    payload = set_kill_switch(factory, True, note="manual stop")
    assert payload["engaged"] is True
    assert get_kill_switch(factory) is True
    assert repository.kill_switch() is True
    set_kill_switch(factory, False, note="resumed")
    assert get_kill_switch(factory) is False
    keys = [row["key"] for row in system_state_rows(factory)]
    assert "kill_switch" in keys


def test_candles_round_trip_and_are_not_overwritten(repo):
    repository, _ = repo
    ohlcv = make_candles(n=40)
    inserted = repository.upsert_candles(ohlcv)
    assert inserted == 40
    assert repository.upsert_candles(ohlcv) == 0  # idempotent, additive only
    assert repository.candle_count("BTC-USD", 3600) == 40
    loaded = repository.load_candles("BTC-USD", 3600, limit=10)
    assert len(loaded) == 10
    assert loaded.candles[-1].time == ohlcv.candles[-1].time


def test_repository_persists_the_full_audit_trail(repo):
    from sentinel.engine.fills import FillConfig, FillModel
    from sentinel.engine.portfolio import Portfolio

    repository, _ = repo
    repository.ensure_run("audit-run", kind="paper", symbols=["BTC-USD"], strategy="stub")
    assert repository.status("audit-run")["latest_run"]["run_id"] == "audit-run"

    model = FillModel(FillConfig(taker_fee_bps=40.0, slippage_bps=10.0))
    portfolio = Portfolio(cash=1_000.0, starting_equity=1_000.0)
    fill = model.simulate_market_fill("BTC-USD", "BUY", 1.0, 100.0, ts=datetime.now(UTC))
    trade = portfolio.apply_fill(fill)
    repository.save_fill("audit-run", fill, realized_pnl=trade.realized_pnl)
    repository.save_position("audit-run", portfolio.positions["BTC-USD"], mark_price=101.0)
    point = portfolio.snapshot(datetime.now(UTC), {"BTC-USD": 101.0})
    repository.save_equity("audit-run", point)

    status = repository.status("audit-run")
    assert status["counts"]["fills"] == 1
    assert status["counts"]["positions"] == 1
    assert status["counts"]["equity_snapshots"] == 1
    assert status["open_positions"][0]["symbol"] == "BTC-USD"
    assert status["latest_equity"]["equity"] == pytest.approx(point.equity)
    assert status["latest_equity"]["equity"] == pytest.approx(1_000.4996, abs=0.01)
    repository.finish_run("audit-run", note="done")


def test_recent_orders_query_feeds_the_duplicate_guard(repo):
    repository, _ = repo
    repository.ensure_run("dup-query")
    now = datetime.now(UTC)
    repository.save_order("dup-query", "id-1", "BTC-USD", "BUY", 1.0, 100.0, ts=now - timedelta(seconds=5))
    repository.save_order("dup-query", "id-2", "ETH-USD", "BUY", 1.0, 100.0, ts=now)
    recent = repository.recent_orders("dup-query", 300, now)
    assert {r.symbol for r in recent} == {"BTC-USD", "ETH-USD"}
    assert repository.known_client_order_ids("dup-query") == {"id-1", "id-2"}
    stale = repository.recent_orders("dup-query", 1, now)
    assert all(r.symbol != "BTC-USD" for r in stale)


def test_null_repository_is_a_safe_default():
    repository = build_repository(None)
    assert isinstance(repository, NullRepository)
    assert repository.enabled is False
    assert repository.kill_switch() is False
    assert repository.recent_orders(None, 300) == []
    assert repository.status()["database"] == "disabled"
