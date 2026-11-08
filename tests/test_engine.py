"""Fill/fee/slippage arithmetic, portfolio accounting and the paper loop."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from conftest import FakeAdapter, make_candles

from sentinel.db.repo import Repository
from sentinel.db.session import init_db, make_session_factory, set_kill_switch
from sentinel.engine.fills import FillConfig, FillModel
from sentinel.engine.paper import EngineConfig, PaperTradingEngine
from sentinel.engine.portfolio import Portfolio
from sentinel.errors import OrderError
from sentinel.risk import RejectReason, RiskConfig, RiskGate
from sentinel.strategy.base import Side, Signal, Strategy, StrategyContext

UTC = timezone.utc


# --------------------------------------------------------------------- fills
@pytest.fixture()
def fill_model() -> FillModel:
    return FillModel(FillConfig(taker_fee_bps=40.0, slippage_bps=10.0))


def test_market_price_applies_adverse_slippage(fill_model):
    assert fill_model.market_price("BUY", 100.0) == pytest.approx(100.1)
    assert fill_model.market_price("SELL", 100.0) == pytest.approx(99.9)


def test_fee_is_bps_of_notional(fill_model):
    assert fill_model.fee(100.1) == pytest.approx(0.4004)
    assert fill_model.fee(0.0) == 0.0


def test_simulate_market_fill_math(fill_model):
    fill = fill_model.simulate_market_fill("BTC-USD", "BUY", qty=2.0, reference_price=100.0)
    assert fill.price == pytest.approx(100.1)
    assert fill.notional == pytest.approx(200.2)
    assert fill.fee == pytest.approx(0.8008)
    assert fill.slippage_cost == pytest.approx(0.2)
    assert fill.side == "BUY"


def test_fill_model_rejects_bad_inputs(fill_model):
    with pytest.raises(ValueError):
        fill_model.simulate_market_fill("BTC-USD", "BUY", qty=0.0, reference_price=100.0)
    with pytest.raises(ValueError):
        fill_model.market_price("SIDEWAYS", 100.0)
    with pytest.raises(ValueError):
        FillConfig(taker_fee_bps=-1)


def test_stop_fill_gap_fills_at_the_open_worse_than_the_stop(fill_model):
    fill = fill_model.simulate_stop_fill(
        symbol="BTC-USD", side="SELL", qty=1.0, stop_price=95.0,
        bar_open=94.0, bar_high=96.0, bar_low=93.0,
    )
    assert fill is not None
    assert fill.price == pytest.approx(94.0 * 0.999)
    assert fill.order_type == "stop"


def test_stop_fill_not_triggered_returns_none(fill_model):
    assert fill_model.simulate_stop_fill(
        symbol="BTC-USD", side="SELL", qty=1.0, stop_price=95.0,
        bar_open=98.0, bar_high=99.0, bar_low=96.0,
    ) is None


def test_buy_stop_fill_math(fill_model):
    fill = fill_model.simulate_stop_fill(
        symbol="BTC-USD", side="BUY", qty=1.0, stop_price=105.0,
        bar_open=106.0, bar_high=107.0, bar_low=104.0,
    )
    assert fill is not None
    assert fill.price == pytest.approx(106.0 * 1.001)


# ----------------------------------------------------------------- portfolio
def test_portfolio_exact_accounting_with_no_costs():
    """Zero fee, zero slippage: every number is exactly checkable by hand."""
    free = FillModel(FillConfig(taker_fee_bps=0.0, slippage_bps=0.0))
    portfolio = Portfolio(cash=1_000.0, starting_equity=1_000.0)
    portfolio.apply_fill(free.simulate_market_fill("BTC-USD", "BUY", 1.0, 100.0))
    assert portfolio.cash == pytest.approx(900.0)
    assert portfolio.positions["BTC-USD"].avg_entry == pytest.approx(100.0)
    trade = portfolio.apply_fill(free.simulate_market_fill("BTC-USD", "SELL", 1.0, 120.0))
    assert trade.realized_pnl == pytest.approx(20.0)
    assert portfolio.cash == pytest.approx(1_020.0)
    assert portfolio.fees_paid == 0.0


def test_portfolio_average_entry_and_realized_pnl(fill_model):
    portfolio = Portfolio(cash=10_000.0, starting_equity=10_000.0)
    buy1 = fill_model.simulate_market_fill("BTC-USD", "BUY", 1.0, 100.0)
    buy2 = fill_model.simulate_market_fill("BTC-USD", "BUY", 1.0, 110.0)
    portfolio.apply_fill(buy1)
    portfolio.apply_fill(buy2)

    position = portfolio.positions["BTC-USD"]
    expected_avg = (buy1.price + buy2.price) / 2.0  # equal sizes, weighted average
    assert position.qty == pytest.approx(2.0)
    assert position.avg_entry == pytest.approx(expected_avg)
    spent = (buy1.notional + buy1.fee) + (buy2.notional + buy2.fee)
    assert portfolio.cash == pytest.approx(10_000.0 - spent)

    sell = fill_model.simulate_market_fill("BTC-USD", "SELL", 2.0, 120.0)
    trade = portfolio.apply_fill(sell)
    assert trade.realized_pnl == pytest.approx((sell.price - expected_avg) * 2.0 - sell.fee)
    assert portfolio.realized_pnl == pytest.approx(trade.realized_pnl)
    assert portfolio.open_qty("BTC-USD") == 0.0
    assert portfolio.cash == pytest.approx(10_000.0 - spent + sell.notional - sell.fee)
    assert portfolio.fees_paid == pytest.approx(buy1.fee + buy2.fee + sell.fee)


def test_portfolio_cannot_oversell(fill_model):
    portfolio = Portfolio(cash=1_000.0, starting_equity=1_000.0)
    portfolio.apply_fill(fill_model.simulate_market_fill("BTC-USD", "BUY", 1.0, 100.0))
    with pytest.raises(OrderError):
        portfolio.apply_fill(fill_model.simulate_market_fill("BTC-USD", "SELL", 5.0, 100.0))


def test_portfolio_cannot_buy_without_cash(fill_model):
    portfolio = Portfolio(cash=50.0, starting_equity=50.0)
    with pytest.raises(OrderError):
        portfolio.apply_fill(fill_model.simulate_market_fill("BTC-USD", "BUY", 1.0, 100.0))


def test_equity_snapshot_tracks_peak_and_drawdown(fill_model):
    portfolio = Portfolio(cash=1_000.0, starting_equity=1_000.0)
    portfolio.apply_fill(fill_model.simulate_market_fill("BTC-USD", "BUY", 5.0, 100.0))
    up = portfolio.snapshot(datetime.now(UTC), {"BTC-USD": 150.0})
    assert up.equity > 1_000.0
    assert up.drawdown_pct == 0.0
    down = portfolio.snapshot(datetime.now(UTC), {"BTC-USD": 50.0})
    assert down.drawdown_pct > 0.0
    assert down.peak_equity == pytest.approx(up.equity)


# ---------------------------------------------------------------- paper loop
class AlwaysLongStrategy(Strategy):
    """Deterministic stub: always wants to be long. Used to exercise execution."""

    name = "always_long"

    @property
    def warmup_bars(self) -> int:
        return 5

    @staticmethod
    def prepare(frame, granularity_seconds: int = 3600):
        return frame.copy()

    def prepare_with_params(self, frame, granularity_seconds: int = 3600):
        return frame.copy()

    def generate_signal(self, context: StrategyContext) -> Signal:
        close = float(context.row["close"])
        if context.position_qty > 1e-12:
            return Signal(
                symbol=context.symbol, side=Side.FLAT, confidence=0.9, entry_reference=close,
                stop=close * 0.98, take_profit=close * 1.05, indicators={"close": close},
                rationale="stub exit", timestamp=datetime.now(UTC), strategy=self.name,
            )
        return Signal(
            symbol=context.symbol, side=Side.LONG, confidence=0.9, entry_reference=close,
            stop=close * 0.98, take_profit=close * 1.05, indicators={"close": close},
            rationale="stub entry", timestamp=datetime.now(UTC), strategy=self.name,
        )


def engine_config(**overrides) -> EngineConfig:
    payload = dict(
        initial_equity=10_000.0, taker_fee_bps=40.0, slippage_bps=10.0,
        cycle_seconds=0.0, candle_window=120, max_retries=1, retry_backoff_seconds=0.0,
    )
    payload.update(overrides)
    return EngineConfig(**payload)


def build_engine(tmp_path, adapter, strategy=None, config=None, db_name="engine.db", with_db=True):
    repository = None
    factory = None
    if with_db:
        engine = init_db(f"sqlite:///{tmp_path / db_name}")
        factory = make_session_factory(engine)
        repository = Repository(factory)
    paper = PaperTradingEngine(
        adapter=adapter,
        strategy=strategy or AlwaysLongStrategy(),
        risk_gate=RiskGate(RiskConfig()),
        config=config or engine_config(),
        repository=repository,
        granularity=3600,
        run_id="test-run",
    )
    return paper, repository, factory


def test_engine_executes_approved_fill_and_persists_everything(tmp_path):
    paper, repo, factory = build_engine(tmp_path, FakeAdapter(price=100.0))
    results = paper.run(["BTC-USD"], cycles=1, sleep=0)
    assert len(results) == 1
    assert results[0].status == "executed"
    assert results[0].fill is not None
    assert results[0].fill.fee > 0
    assert paper.portfolio.open_qty("BTC-USD") > 0

    status = repo.status()
    assert status["counts"]["signals"] == 1
    assert status["counts"]["decisions"] == 1
    assert status["counts"]["orders"] == 2  # the submitted order and the filled marker
    assert status["counts"]["fills"] == 1
    assert status["counts"]["positions"] == 1
    assert status["counts"]["equity_snapshots"] == 1
    assert status["kill_switch"] is False
    assert status["latest_equity"]["equity"] > 0
    assert status["open_positions"][0]["symbol"] == "BTC-USD"


def test_engine_standalone_without_database():
    paper, _, _ = build_engine(None, FakeAdapter(price=100.0), with_db=False)
    results = paper.run(["BTC-USD"], cycles=1, sleep=0)
    assert results[0].status == "executed"


def test_engine_skips_cycle_after_repeated_adapter_failure(tmp_path):
    adapter = FakeAdapter(price=100.0, failures=5)  # both attempts fail
    paper, repo, _ = build_engine(tmp_path, adapter)
    results = paper.run(["BTC-USD"], cycles=1, sleep=0)  # must not raise
    assert results[0].status == "skipped"
    assert "fetch failed" in results[0].message
    assert repo.status()["counts"]["fills"] == 0


def test_engine_retries_once_then_succeeds(tmp_path):
    adapter = FakeAdapter(price=100.0, failures=1)  # first attempt fails, retry works
    paper, repo, _ = build_engine(tmp_path, adapter)
    results = paper.run(["BTC-USD"], cycles=1, sleep=0)
    assert results[0].status == "executed"


def test_engine_respects_kill_switch(tmp_path):
    paper, repo, factory = build_engine(tmp_path, FakeAdapter(price=100.0))
    set_kill_switch(factory, True, note="test")
    results = paper.run(["BTC-USD"], cycles=1, sleep=0)
    assert results[0].status == "rejected"
    assert results[0].reason_code == RejectReason.KILL_SWITCH_ENGAGED.value
    status = repo.status()
    assert status["kill_switch"] is True
    assert status["counts"]["fills"] == 0
    assert status["rejections_by_reason"][RejectReason.KILL_SWITCH_ENGAGED.value] == 1


def test_engine_rejects_stale_synthetic_data(tmp_path):
    from datetime import timedelta

    stale = make_candles(n=60, start=datetime.now(UTC) - timedelta(hours=200))
    paper, repo, _ = build_engine(tmp_path, FakeAdapter(ohlcv=stale))
    results = paper.run(["BTC-USD"], cycles=1, sleep=0)
    assert results[0].status == "skipped"
    assert results[0].reason_code == "STALE_DATA"


def test_duplicate_order_guard_blocks_the_second_identical_order(tmp_path):
    paper, repo, factory = build_engine(tmp_path, FakeAdapter(price=100.0))
    first = paper.run_cycle("BTC-USD")
    assert first.status == "executed"
    # simulate a flat book again (position closed) without pretending we lost money
    paper.portfolio.positions["BTC-USD"].qty = 0.0
    paper.portfolio.day_start_equity = paper.portfolio.equity(paper._marks)
    second = paper.run_cycle("BTC-USD")  # same symbol, same side, seconds later
    assert second.status == "rejected"
    assert second.reason_code == RejectReason.DUPLICATE_ORDER.value


def test_repository_blocks_duplicate_client_order_id(tmp_path):
    _, repo, _ = build_engine(tmp_path, FakeAdapter(), with_db=True)
    repo.ensure_run("dup-run")
    first = repo.save_order("dup-run", "same-id", "BTC-USD", "BUY", 1.0, 100.0)
    assert first.skipped is False
    second = repo.save_order("dup-run", "same-id", "BTC-USD", "BUY", 1.0, 100.0)
    assert second.skipped is True
    assert "duplicate" in second.detail
