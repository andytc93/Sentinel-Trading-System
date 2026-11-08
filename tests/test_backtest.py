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
from sentinel.strategy.base import Side, Signal, Strategy, StrategyContext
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


def oscillating_market(n: int = 600) -> OHLCV:
    """A market that genuinely waves: the trend flips, so entries and exits occur.

    ``rising_market`` is monotonic, and with ``Side.HOLD`` honoured the reference
    strategy correctly buys once and sits still on it. Anything that wants to
    observe round trips needs a series with real reversals.
    """
    return make_candles(n=n, start_price=100.0, drift=0.002, amplitude=0.02)


def choppy_market(n: int = 600) -> OHLCV:
    """No drift, large swings: trades lose, so equity draws down and re-entries trip limits."""
    return make_candles(n=n, start_price=100.0, drift=0.0, amplitude=0.05)


class LongOnceWithStop(Strategy):
    """Enter once with a fixed stop, then hold. Only the stop can close it.

    Used to test the stop path in isolation: the reference strategy exits on its
    own trend flip long before a stop would be reached, and re-enters after
    every exit, which makes a stop assertion depend on churn rather than on the
    stop mechanism itself.
    """

    name = "long_once_with_stop"

    def __init__(self, stop_fraction: float = 0.10) -> None:
        self.stop_fraction = float(stop_fraction)
        self.entered = False

    @property
    def warmup_bars(self) -> int:
        return 1

    def generate_signal(self, context: StrategyContext) -> Signal:
        close = float(context.row["close"])
        bar_time = context.frame.index[context.index].to_pydatetime()
        now = context.now or datetime.now(UTC)
        if context.position_qty > 1e-12:
            return Signal(
                symbol=context.symbol, side=Side.HOLD, confidence=0.0, entry_reference=close,
                stop=None, take_profit=None, indicators={"close": close},
                rationale="holding: the stop is live", timestamp=now, strategy=self.name,
                bar_time=bar_time,
            )
        if self.entered:
            return Signal(
                symbol=context.symbol, side=Side.HOLD, confidence=0.0, entry_reference=close,
                stop=None, take_profit=None, indicators={"close": close},
                rationale="stopped out already; no re-entry in this test", timestamp=now,
                strategy=self.name, bar_time=bar_time,
            )
        self.entered = True
        return Signal(
            symbol=context.symbol, side=Side.LONG, confidence=1.0, entry_reference=close,
            stop=close * (1.0 - self.stop_fraction), take_profit=None,
            indicators={"close": close}, rationale="single entry with a stop", timestamp=now,
            strategy=self.name, bar_time=bar_time,
        )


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
    """A *waving* market makes the trend flip, so entries and exits both happen.

    Note what changed with the ``Side.HOLD`` fix: on a monotonic rise the
    reference strategy now buys once and then *holds* (one trade, zero round
    trips, fees = the single entry fee). It used to exit every bar because
    "stay long" was expressed as ``FLAT``, which produced hundreds of round
    trips whose cost was mistaken for a strategy result. The old version of this
    test asserted that churn, so it was measuring the defect. A market that
    genuinely oscillates is the honest way to exercise entries and exits.
    """
    result = run_backtest(oscillating_market(n=600))
    assert result.full.trade_count >= 1, "an oscillating series should trigger round trips"
    assert result.full.fees_paid > 0.0
    assert len(result.trades) >= 2  # at least a buy and a sell


def test_monotonic_uptrend_is_bought_once_and_held():
    """The HOLD regression: a steady rise must not be bought and sold per bar."""
    result = run_backtest(rising_market(n=600))
    buys = [t for t in result.trades if t["side"] == "BUY"]
    sells = [t for t in result.trades if t["side"] == "SELL"]
    assert len(buys) == 1, f"expected a single entry, got {len(buys)}"
    assert sells == [], "the position should still be open at the end of the run"
    assert result.full.trade_count == 0  # nothing was closed
    assert result.full.fees_paid == pytest.approx(buys[0]["fee"])


def test_risk_gate_blocks_entries_in_backtest_too():
    result = run_backtest(rising_market(n=600), risk_gate=make_gate(max_open_positions=0))
    assert result.full.trade_count == 0
    assert result.rejections.get("MAX_OPEN_POSITIONS_EXCEEDED", 0) >= 1


def test_portfolio_health_limits_are_enforced_in_backtest():
    result = run_backtest(
        choppy_market(n=600),
        risk_gate=make_gate(max_drawdown_pct=0.5, daily_loss_limit_pct=0.5),
    )
    assert result.rejections, "tight portfolio limits should refuse at least one entry"
    assert "MAX_DRAWDOWN_EXCEEDED" in result.rejections


def test_stop_loss_is_simulated_intrabar():
    """The stop path, isolated: enter once, then only the stop can close it.

    The reference strategy would exit on its own trend flip long before a stop
    was reached, so this uses a strategy that enters once and then holds — which
    also exercises ``Side.HOLD`` keeping the position open while the stop is live.
    """
    result = run_backtest(collapse_after_rally(), strat=LongOnceWithStop(stop_fraction=0.10))
    stops = [t for t in result.trades if t.get("kind") == "stop"]
    assert stops, "the collapse should have triggered a stop-loss exit"
    assert stops[0]["side"] == "SELL"
    assert result.full.trade_count >= 1
    assert [t for t in result.trades if t["side"] == "BUY"], "the stop needs a position to close"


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
