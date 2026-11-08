"""Read-only dashboard: every endpoint, the empty-database case, and the
proof that nothing in this layer can change trading state or write to disk.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from sentinel.db.models import (
    BacktestResultRow,
    Candle,
    Decision,
    EquitySnapshot,
    FillRow,
    OrderRow,
    PositionRow,
    Run,
    SignalRow,
    utcnow_naive,
)
from sentinel.db.session import init_db, make_session_factory
from sentinel.llm.explain import NullExplainer
from sentinel.web.app import create_app
from sentinel.web.store import ReadOnlyStore, redact_url

UTC = timezone.utc
JSON_ENDPOINTS = [
    "/health",
    "/api/health",
    "/api/meta",
    "/api/signals",
    "/api/decisions",
    "/api/positions",
    "/api/fills",
    "/api/equity",
    "/api/pnl",
    "/api/risk",
    "/api/backtests",
    "/api/runs",
    "/api/logs",
    "/api/overview",
    "/api/llm",
    "/api/explanations",
    "/api/alerts",
]


def _seed(db_url: str, log_file: Path) -> None:
    """Insert a small but complete audit trail, the way the engine would."""
    db = init_db(db_url)
    factory = make_session_factory(db)
    now = utcnow_naive()
    with factory() as session:
        session.add(Run(run_id="paper-test-1", kind="paper", mode="paper", symbols=["BTC-USD"],
                        strategy="trend_momentum", started_at=now, ended_at=now, note="seeded"))
        session.add(Candle(symbol="BTC-USD", granularity=3600, time=now - timedelta(hours=1),
                           open=100.0, high=101.0, low=99.0, close=100.5, volume=5.0, source="test"))
        session.add(SignalRow(run_id="paper-test-1", ts=now, bar_time=now, symbol="BTC-USD",
                              strategy="trend_momentum", side="LONG", confidence=0.61,
                              entry_reference=100.5, stop=98.0, take_profit=105.0,
                              indicators={"rsi": 58.2, "ema_fast": 100.1},
                              rationale="EMA cross", acted_on=False))
        session.flush()
        signal_id = session.query(SignalRow.id).order_by(SignalRow.id.desc()).first()[0]
        session.add(Decision(run_id="paper-test-1", ts=now, symbol="BTC-USD", side="LONG",
                             approved=False, reason_code="POSITION_SIZE_CAP_EXCEEDED",
                             message="notional 5000.00 within cap 1000.00", requested_qty=50.0,
                             approved_qty=0.0, price=100.5, signal_id=signal_id,
                             checks=[
                                 {"name": "order_geometry", "passed": True, "reason": "APPROVED"},
                                 {"name": "position_size", "passed": False,
                                  "reason": "POSITION_SIZE_CAP_EXCEEDED",
                                  "detail": "notional 5000.00 within cap 1000.00"},
                             ]))
        session.flush()
        decision_id = session.query(Decision.id).order_by(Decision.id.desc()).first()[0]
        session.add(OrderRow(run_id="paper-test-1", client_order_id="c-1", decision_id=decision_id,
                             ts=now, symbol="BTC-USD", side="LONG", qty=10.0,
                             requested_price=100.5, status="filled", detail="paper fill"))
        session.flush()
        order_id = session.query(OrderRow.id).order_by(OrderRow.id.desc()).first()[0]
        session.add(FillRow(run_id="paper-test-1", order_id=order_id, ts=now, symbol="BTC-USD",
                            side="BUY", qty=10.0, price=100.9, reference_price=100.5,
                            notional=1009.0, fee=4.04, slippage_cost=4.0, realized_pnl=0.0))
        session.add(PositionRow(run_id="paper-test-1", ts=now, symbol="BTC-USD", qty=10.0,
                                avg_entry=100.9, mark_price=101.5, market_value=1015.0,
                                unrealized_pnl=6.0, realized_pnl=0.0, fees_paid=4.04, is_open=True))
        session.add(EquitySnapshot(run_id="paper-test-1", ts=now, equity=9992.0, cash=8985.0,
                                   positions_value=1015.0, realized_pnl=0.0, unrealized_pnl=6.0,
                                   peak_equity=10_000.0, drawdown_pct=0.08, label="full"))
        session.add(BacktestResultRow(run_id="paper-test-1", ts=now, symbol="BTC-USD",
                                      granularity=3600, label="full", start_time=now,
                                      end_time=now, total_return_pct=-2.29, max_drawdown_pct=2.29,
                                      win_rate=0.0, trade_count=21, fees_paid=166.07,
                                      final_equity=9770.8, initial_equity=10_000.0,
                                      metrics={"bars": 248}))
        session.commit()
    log_file.write_text(
        json.dumps({"ts": now.isoformat(), "level": "INFO", "event": "cycle_result",
                    "run_id": "paper-test-1", "symbol": "BTC-USD", "status": "rejected",
                    "reason_code": "POSITION_SIZE_CAP_EXCEEDED"}) + "\n",
        encoding="utf-8",
    )


@pytest.fixture()
def populated(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'dash.db'}"
    log_file = tmp_path / "sentinel.jsonl"
    _seed(db_url, log_file)
    store = ReadOnlyStore(database_url=db_url, log_file=str(log_file), risk_limits={"max_open_positions": 3})
    return TestClient(create_app(store=store, explainer=NullExplainer())), db_url, log_file


@pytest.fixture()
def empty(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'empty.db'}"
    init_db(db_url)  # tables, zero rows
    store = ReadOnlyStore(database_url=db_url, log_file=str(tmp_path / "no-such-log.jsonl"), risk_limits={})
    return TestClient(create_app(store=store, explainer=NullExplainer())), tmp_path


# ---------------------------------------------------------------------- health
def test_health_reports_db_mode_kill_switch_candle_age_and_last_run(populated):
    client, _, _ = populated
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["trading_mode"] == "paper"
    assert body["read_only"] is True
    assert body["writes_possible"] is False
    assert body["database"]["reachable"] is True and body["database"]["dialect"] == "sqlite"
    assert body["kill_switch"]["engaged"] is False
    assert body["newest_candle"]["symbol"] == "BTC-USD"
    assert 3000 < body["newest_candle"]["age_seconds"] < 4000
    assert body["last_run_id"] == "paper-test-1"
    assert body["counts"]["signals"] == 1 and body["counts"]["fills"] == 1
    assert "/api/signals" in client.get("/api/meta").json()["endpoints"]


def test_health_never_exposes_a_database_password(tmp_path):
    store = ReadOnlyStore(
        database_url="postgresql+psycopg://sentinel:sup3rs3cret@localhost:5432/sentinel",
        log_file=None,
    )
    assert "sup3rs3cret" not in store.health()["database"]["url"]
    assert redact_url("postgresql+psycopg://u:p@h:5432/db") == "postgresql+psycopg://u:***@h:5432/db"


# ----------------------------------------------------------------- empty cases
def test_every_endpoint_works_on_an_empty_database(empty):
    client, _ = empty
    for path in JSON_ENDPOINTS:
        response = client.get(path)
        assert response.status_code == 200, f"{path} -> {response.status_code}"
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["last_run_id"] is None
    assert health["newest_candle"] is None
    assert set(health["counts"].values()) == {0}
    assert client.get("/api/signals").json()["signals"] == []
    assert client.get("/api/positions").json()["positions"] == []
    assert client.get("/api/decisions").json()["decisions"] == []
    assert client.get("/api/pnl").json()["equity_curve"] == []
    assert client.get("/api/backtests").json()["results"] == []
    assert client.get("/api/risk").json()["state"]["equity"] is None
    assert client.get("/api/logs").json()["exists"] is False
    assert client.get("/").status_code == 200


def test_missing_database_file_reports_degraded_instead_of_creating_it(tmp_path):
    missing = tmp_path / "nope" / "absent.db"
    store = ReadOnlyStore(database_url=f"sqlite:///{missing}", log_file=None)
    client = TestClient(create_app(store=store, explainer=NullExplainer()))
    body = client.get("/health").json()
    assert body["status"] == "degraded"
    assert body["database"]["reachable"] is False
    assert body["database"]["error"]
    assert not missing.exists(), "the read-only dashboard must never create a database file"
    # An unreachable database is reported honestly (503), not as an empty list.
    unavailable = client.get("/api/signals")
    assert unavailable.status_code == 503
    assert unavailable.json()["error"] == "database_unavailable"
    assert client.get("/").status_code == 200


# ---------------------------------------------------------------- data tables
def test_signals_endpoint_returns_stored_signals(populated):
    client, _, _ = populated
    body = client.get("/api/signals?limit=5").json()
    assert body["count"] == 1
    signal = body["signals"][0]
    assert signal["symbol"] == "BTC-USD" and signal["side"] == "LONG"
    assert signal["indicators"]["rsi"] == 58.2
    assert client.get("/api/signals?symbol=ETH-USD").json()["count"] == 0


@pytest.mark.parametrize(
    "path,key",
    [
        ("/api/positions", "positions"),
        ("/api/fills", "fills"),
        ("/api/equity", "points"),
        ("/api/backtests", "results"),
        ("/api/runs", "runs"),
        ("/api/decisions", "decisions"),
    ],
)
def test_list_endpoints_return_the_seeded_rows(populated, path, key):
    client, _, _ = populated
    body = client.get(path).json()
    assert body["count"] == 1, f"{path} did not return the seeded row"
    assert isinstance(body[key], list) and body[key]


def test_decisions_carry_the_rejection_reason(populated):
    client, _, _ = populated
    body = client.get("/api/decisions?approved=false").json()
    decision = body["decisions"][0]
    assert decision["approved"] is False
    assert decision["reason_code"] == "POSITION_SIZE_CAP_EXCEEDED"
    assert decision["failed_checks"][0]["reason"] == "POSITION_SIZE_CAP_EXCEEDED"
    assert "cap 1000.00" in decision["failed_checks"][0]["detail"]
    assert client.get("/api/decisions?approved=true").json()["count"] == 0


def test_positions_and_pnl_reflect_the_ledger(populated):
    client, _, _ = populated
    positions = client.get("/api/positions").json()
    assert positions["open_positions"][0]["symbol"] == "BTC-USD"
    assert positions["open_positions"][0]["market_value"] == 1015.0
    pnl = client.get("/api/pnl").json()
    assert pnl["latest"]["equity"] == 9992.0
    assert pnl["fees_paid"] == 4.04
    assert pnl["slippage_cost"] == 4.0
    assert pnl["total_return_pct"] == 0.0  # one snapshot: no return to measure yet
    assert pnl["current_drawdown_pct"] == 0.08
    assert pnl["peak_equity"] == 10_000.0
    assert "never moved" not in pnl["note"] and "No real money" in pnl["note"]


def test_risk_endpoint_reports_limits_and_exposure(populated):
    client, _, _ = populated
    body = client.get("/api/risk").json()
    assert body["trading_mode"] == "paper"
    assert body["state"]["open_positions"] == 1
    assert body["state"]["gross_exposure"] == 1015.0
    assert body["blocks"]["kill_switch_engaged"] is False
    assert body["rejections_by_reason"] == {"POSITION_SIZE_CAP_EXCEEDED": 1}
    assert "cannot change" in body["note"]


def test_risk_endpoint_flags_an_engaged_kill_switch(tmp_path):
    from sentinel.db.session import make_engine, make_session_factory, set_kill_switch

    db_url = f"sqlite:///{tmp_path / 'ks.db'}"
    engine = init_db(db_url)
    set_kill_switch(make_session_factory(engine), True, note="test")
    client = TestClient(create_app(store=ReadOnlyStore(database_url=db_url, log_file=None)))
    body = client.get("/api/risk").json()
    assert body["blocks"]["kill_switch_engaged"] is True
    assert "test" in body["kill_switch"]["note"]
    assert client.get("/health").json()["kill_switch"]["engaged"] is True


def test_backtests_expose_in_and_out_of_sample_labels(populated):
    client, _, _ = populated
    result = client.get("/api/backtests").json()["results"][0]
    assert result["label"] == "full"
    assert result["fees_paid"] == pytest.approx(166.07)
    assert result["metrics"]["bars"] == 248


def test_logs_endpoint_tails_structured_json(populated):
    client, _, _ = populated
    body = client.get("/api/logs?lines=10").json()
    assert body["exists"] is True
    assert body["entries"][0]["event"] == "cycle_result"
    assert body["entries"][0]["reason_code"] == "POSITION_SIZE_CAP_EXCEEDED"
    assert client.get("/api/logs?lines=99999").json()["requested"] == 500  # clamped


def test_requested_limits_are_clamped(populated):
    client, _, _ = populated
    assert client.get("/api/signals?limit=100000").json()["limit"] == 500
    assert client.get("/api/signals?limit=0").status_code == 422  # nonsense is refused, not guessed


# ---------------------------------------------------------------- llm display
def test_llm_endpoint_is_honest_and_does_not_call_a_model(populated):
    client, _, _ = populated
    body = client.get("/api/llm").json()
    assert body["available"] is False
    assert body["explain_only"] is True and body["gates_trades"] is False
    assert "Machine-generated" in body["disclaimer"]


def test_explanations_are_off_by_default_and_labelled(populated):
    client, _, _ = populated
    default = client.get("/api/explanations").json()
    assert default["asked_model"] is False
    assert default["explanations"][0]["explanation"]["available"] is False
    assert "not requested" in default["explanations"][0]["explanation"]["unavailable_reason"]
    asked = client.get("/api/explanations?explain=true").json()
    assert asked["asked_model"] is True
    assert asked["explanations"][0]["reason_code"] == "POSITION_SIZE_CAP_EXCEEDED"
    assert asked["explanations"][0]["explanation"]["unavailable_reason"]


def test_alert_endpoint_reports_configuration_without_the_token(populated):
    client, _, _ = populated
    body = client.get("/api/alerts").json()
    assert body["telegram"]["enabled"] is False
    assert body["telegram"]["token_present"] is False
    assert "never stored" in body["note"]


# --------------------------------------------------------------------- html
def test_html_page_renders_the_same_data(populated):
    client, _, _ = populated
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    for fragment in ("Read-only dashboard", "BTC-USD", "POSITION_SIZE_CAP_EXCEEDED",
                     "kill switch", "Structured log tail", "machine-generated", "9992"):
        assert fragment.lower() in html.lower(), f"the page is missing {fragment!r}"


def test_html_page_renders_on_an_empty_database(empty):
    client, _ = empty
    html = client.get("/").text
    assert "No equity snapshots stored yet" in html
    assert "No decisions stored yet" in html


# ------------------------------------------------------- read-only enforcement
def test_no_route_can_change_trading_state(populated):
    client, _, _ = populated
    app = client.app
    methods: set[str] = set()
    for route in app.routes:
        methods |= set(getattr(route, "methods", set()) or set())
    assert methods <= {"GET", "HEAD"}, f"unexpected HTTP methods exposed: {methods}"


@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
@pytest.mark.parametrize("path", ["/", "/health", "/api/signals", "/api/risk", "/api/overview"])
def test_write_methods_are_refused_with_405(populated, method, path):
    client, _, _ = populated
    response = getattr(client, method)(path)
    assert response.status_code == 405
    assert response.json()["error"] == "method_not_allowed"
    assert "read-only" in response.json()["detail"].lower()
    assert "Allow" in response.headers


def test_a_kill_switch_route_does_not_exist(populated):
    client, _, _ = populated
    for path in ("/kill-switch", "/api/kill-switch", "/api/orders", "/api/control", "/start"):
        assert client.get(path).status_code == 404


def test_web_layer_contains_no_write_paths():
    """No INSERT/UPDATE/DELETE/DDL and no write API anywhere in sentinel/web/."""
    web = Path(__file__).resolve().parent.parent / "sentinel" / "web"
    files = sorted(web.rglob("*.py"))
    assert len(files) >= 4
    forbidden = (
        "insert(", "update(", "delete(", "drop_table", "create_all", "session.add",
        "session.commit", "session.flush", "session.delete", "session_scope",
        "executemany", "text(\"", "text('",
    )
    for path in files:
        source = path.read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in source, f"{path} contains a write path: {needle!r}"


def test_the_database_file_is_never_modified_by_the_dashboard(populated):
    client, db_url, log_file = populated

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    db_path = Path(db_url.split("sqlite:///")[-1])
    before_db, before_log = digest(db_path), digest(log_file)
    for path in JSON_ENDPOINTS + ["/", "/api/explanations?explain=true"]:
        assert client.get(path).status_code in (200, 503, 500)
    assert digest(db_path) == before_db, "the dashboard wrote to the database file"
    assert digest(log_file) == before_log, "the dashboard wrote to the log file"


def test_the_store_opens_sqlite_read_only(populated):
    _, db_url, _ = populated
    store = ReadOnlyStore(database_url=db_url, log_file=None)
    with pytest.raises(Exception) as error:
        with store.engine.begin() as connection:
            connection.execute(text("create table nope (id integer)"))
    assert "readonly" in str(error.value).lower() or "read-only" in str(error.value).lower()


def test_store_and_app_import_no_engine_or_risk_gate_modules():
    web = Path(__file__).resolve().parent.parent / "sentinel" / "web"
    for path in web.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for forbidden in ("from ..engine", "from ..risk", "from ..strategy", "RiskGate", "PaperTradingEngine"):
            assert forbidden not in source, f"{path} reaches into the trading engine: {forbidden}"
