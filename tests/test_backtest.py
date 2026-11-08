"""Backtest tests: time-based split, metrics, risk gate reuse, fill model reuse."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from conftest import make_candles

from sentinel.data.base import Candle, OHLCV
from sentinel.engine.backtest import Backtester, time_split_index
from sentinel.engine.paper import EngineConfig
from sentinel.risk import RiskConfig, RiskGate
from sentinel.strategy.trend_momentum import TrendMomentumStrategy

UTC = timezone.utc


def make_strategy(**overrides) -> TrendMomentumStrategy:
    params = dict(
        ema_fast=5, ema_slow=10, rsi_period=14, rsi_long_min=52.0, rsi_exit_max=48.0,
        atr_period=14, atr_stop_mult=2.0, atr_take_profit_mult=3.0,
        vwap_window=24, realized_vol_period=24, min_confidence=0.0,
    )
    params.update(overrides)
    return TrendMomentumStrategy(**params)


def make_gate(**overrides) -> RiskGate:
    base = RiskConfig()
    if overrides:
        base = RiskConfig(**{**base.as_dict(), **overrides})
    return RiskGate(base)


def run_backtest(ohlcv, strat=None, risk_gate=None, equity=10_000.0, split=0.7):
    backtester = Backtester(
        strategy=strat or make_strategy(),
        risk_gate=risk_gate or make_gate(),
        engine_config=EngineConfig(initial_equity=equity, taker_fee_bps=40.0, slippage_bps=10.0, candle_window=200),
        split_fraction=split,
    )
    return backtester.run(ohlcv)


def rising_market(n: int = 600) -> OHLCV:
    """Steady up-trend with a small wave — the reference strategy's home turf."""
    return make_candles(n=n, start_price=100.0, drift=0.004, amplitude=0.002)


def collapse_after_rally() -> OHLCV:
    """200 rising hours, then a persistent 2%/hour collapse: stops must fire."""
    start = datetime.now(UTC) - timedelta(hours=300)
    candles = []
    for i in range(300):
        if i < 200:
            close = 100.0 * (1.0 + 0.004) ** i
            low = close * 0.999
            high = close * 1.001
        else:
            close = 100.0 * (1.0 + 0.004) ** 200 * (1.0 - 0.02) ** (i - 199)
            high = close * 1.001
            low = close * 0.975  # intrabar dip deep enough to touch a 2x-ATR stop
        candles.append(
            Candle(time=start + timedelta(hours=i), open=close, high=high, low=low, close=close, volume=10.0)
        )
    return OHLCV(symbol="BTC-USD", granularity=3600, candles=candles, source="synthetic")


# ------------------------------------------------------------------- split
def test_time_split_index_is_time_based_and_deterministic():
    assert time_split_index(100, 0.7) == 70
    assert time_split_index(1000, 0.7) == 700
    assert time_split_index(3, 0.7) == 2
    assert time_split_index(100, 0.7) == time_split_index(100, 0.7)


def test_time_split_index_guards_bad_input():
    with pytest.raises(ValueError):
        time_split_index(100, 0.0)
    with pytest.raises(ValueError):
        time_split_index(100, 1.0)


def test_in_sample_and_out_of_sample_are_disjoint_and_ordered():
    result = run_backtest(rising_market(n=400))
    assert result.in_sample.bars > 0
    assert result.out_of_sample.bars > 0
    assert result.in_sample.end_time <= result.out_of_sample.start_time
    assert result.full.bars == result.in_sample.bars + result.out_of_sample.bars
    # out-of-sample starts from the equity the run actually had at the boundary
    assert result.out_of_sample.initial_equity == pytest.approx(
        result.equity_curve[result.in_sample.bars - 1]["equity"]
    )


def test_metrics_are_finite_and_consistent():
    result = run_backtest(rising_market(n=500))
    for metrics in (result.in_sample, result.out_of_sample, result.full):
        assert math.isfinite(metrics.total_return_pct)
        assert math.isfinite(metrics.max_drawdown_pct)
        assert 0.0 <= metrics.max_drawdown_pct <= 100.0
        assert 0.0 <= metrics.win_rate <= 100.0
        assert metrics.trade_count >= 0
        assert metrics.fees_paid >= 0.0
    assert result.full.initial_equity == pytest.approx(10_000.0)
    assert result.as_dict()["symbol"] == "BTC-USD"
    assert result.as_dict()["out_of_sample"]["label"] == "out_of_sample"


def test_rising_market_produces_trades_and_friction_is_charged():
    result = run_backtest(rising_market(n=600))
    assert result.full.trade_count >= 1, "an up-trending series should trigger at least one round trip"
    assert result.full.fees_paid > 0.0
    assert len(result.trades) >= 2  # at least a buy and a sell


def test_risk_gate_blocks_entries_in_backtest_too():
    result = run_backtest(rising_market(n=600), risk_gate=make_gate(max_open_positions=0))
    assert result.full.trade_count == 0
    assert result.rejections.get("MAX_OPEN_POSITIONS_EXCEEDED", 0) >= 1


def test_portfolio_health_limits_are_enforced_in_backtest():
    result = run_backtest(
        rising_market(n=600),
        risk_gate=make_gate(max_drawdown_pct=0.5, daily_loss_limit_pct=0.5),
    )
    assert result.rejections, "tight portfolio limits should refuse at least one entry"


def test_stop_loss_is_simulated_intrabar():
    result = run_backtest(collapse_after_rally())
    stops = [t for t in result.trades if t.get("kind") == "stop"]
    assert stops, "the collapse should have triggered a stop-loss exit"
    assert stops[0]["side"] == "SELL"
    assert result.full.trade_count >= 1


def test_backtest_is_deterministic():
    ohlcv = rising_market(n=300)
    first = run_backtest(ohlcv)
    second = run_backtest(ohlcv)
    assert first.full.as_dict() == second.full.as_dict()
    assert first.equity_curve[-1] == second.equity_curve[-1]


def test_backtest_rejects_too_few_bars():
    tiny = make_candles(n=20)
    with pytest.raises(ValueError):
        run_backtest(OHLCV(symbol=tiny.symbol, granularity=tiny.granularity, candles=tiny.candles))


def test_backtest_can_write_to_a_repository(tmp_path):
    from sentinel.db.repo import Repository
    from sentinel.db.session import init_db, make_session_factory

    engine = init_db(f"sqlite:///{tmp_path / 'bt.db'}")
    repo = Repository(make_session_factory(engine))
    repo.ensure_run("bt-run", kind="backtest")
    backtester = Backtester(
        strategy=make_strategy(),
        risk_gate=make_gate(),
        engine_config=EngineConfig(initial_equity=10_000.0),
        repository=repo,
        run_id="bt-run",
    )
    result = backtester.run(rising_market(n=400))
    for label in ("in_sample", "out_of_sample", "full"):
        saved = repo.save_backtest_metrics("bt-run", getattr(result, label), symbol="BTC-USD", granularity=3600)
        assert saved.skipped is False
    status = repo.status("bt-run")
    assert status["counts"]["backtest_results"] == 3
