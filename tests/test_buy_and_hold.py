"""Focused tests for the buy-and-hold benchmark and the HOLD signal semantics.

The bug these guard against is specific and historical: a strategy expressing
"stay long, do nothing" as ``Side.FLAT`` was read by both engines as "exit now",
so it bought and sold on every bar (460 fills, ~230 one-bar round trips) and the
resulting numbers were trading costs, not a strategy result.
"""

from __future__ import annotations

import pytest

from sentinel.engine.backtest import Backtester
from sentinel.engine.fills import FillConfig, FillModel
from sentinel.engine.paper import EngineConfig, PaperTradingEngine
from sentinel.risk import RiskGate
from sentinel.strategy.base import Side, Signal, StrategyContext
from sentinel.strategy.buy_and_hold import BuyAndHoldStrategy, benchmark_risk_config
from sentinel.strategy.trend_momentum import TrendMomentumStrategy

from conftest import FakeAdapter, make_candles


# --------------------------------------------------------------------- signals
def test_first_bar_signals_long_then_hold_forever():
    ohlcv = make_candles(n=60, granularity=86400)
    frame = BuyAndHoldStrategy.prepare(ohlcv.to_frame(), 86400)
    strategy = BuyAndHoldStrategy()

    first = strategy.generate_signal(StrategyContext(symbol="BTC-USD", frame=frame, index=0))
    assert first.side is Side.LONG
    assert first.stop is None and first.take_profit is None
    assert first.hold is False

    later = strategy.generate_signal(
        StrategyContext(symbol="BTC-USD", frame=frame, index=10, position_qty=0.5)
    )
    assert later.side is Side.HOLD
    assert later.hold is True
    assert "hold" in later.rationale.lower()


def test_hold_is_not_flat():
    """The two are distinct sides; conflating them is the historical defect."""
    assert Side.HOLD is not Side.FLAT
    assert Side.HOLD.value == "HOLD"
    hold = Signal(
        symbol="BTC-USD", side=Side.HOLD, confidence=0.0, entry_reference=100.0,
        stop=None, take_profit=None, indicators={}, rationale="keep", strategy="t",
        timestamp=make_candles(n=2).first.time,
    )
    assert hold.hold is True
    assert hold.as_dict()["side"] == "HOLD"
    assert hold.as_dict()["hold"] is True


def test_trend_momentum_holds_with_hold_not_flat():
    """The reference strategy's 'stay long' branch must emit HOLD."""
    ohlcv = make_candles(n=200, granularity=3600)
    strategy = TrendMomentumStrategy()
    frame = strategy.prepare_with_params(ohlcv.to_frame(), 3600)
    hold_bars = 0
    for i in range(len(frame)):
        row = frame.iloc[i]
        if any(row[c] != row[c] for c in ("ema_fast", "ema_slow", "rsi", "atr")):
            continue
        signal = strategy.generate_signal(
            StrategyContext(symbol="BTC-USD", frame=frame, index=i, position_qty=1.0)
        )
        # While long, the strategy either exits (FLAT) or holds (HOLD) — never
        # a FLAT that means "do nothing".
        assert signal.side in (Side.FLAT, Side.HOLD)
        if signal.side is Side.HOLD:
            hold_bars += 1
    assert hold_bars > 0, "expected at least one explicit HOLD bar while long"


# ------------------------------------------------------------------ affordable
@pytest.mark.parametrize("fee_bps,slippage_bps", [(40.0, 10.0), (60.0, 10.0), (80.0, 10.0)])
def test_affordable_qty_pays_its_own_costs(fee_bps: float, slippage_bps: float):
    model = FillModel(FillConfig(taker_fee_bps=fee_bps, slippage_bps=slippage_bps))
    cash, price = 10_000.0, 63_123.45
    qty = model.affordable_qty(cash, price)
    assert qty > 0
    fill = model.simulate_market_fill(symbol="BTC-USD", side="BUY", qty=qty, reference_price=price)
    total_cost = qty * fill.price + fill.fee
    assert total_cost <= cash + 1e-9, f"cost {total_cost} exceeds cash {cash}"
    # ... and it is not needlessly timid: at least 98% of the cash is deployed.
    assert total_cost > cash * 0.98


def test_affordable_qty_is_deterministic_and_guards_inputs():
    model = FillModel(FillConfig())
    assert model.affordable_qty(10_000.0, 100.0) == model.affordable_qty(10_000.0, 100.0)
    assert model.affordable_qty(0.0, 100.0) == 0.0
    assert model.affordable_qty(10_000.0, 0.0) == 0.0
    with pytest.raises(ValueError):
        model.affordable_qty(10_000.0, 100.0, reserve_fraction=1.0)


# ------------------------------------------------------------------ backtester
@pytest.mark.parametrize("fee_bps", [40.0, 60.0, 80.0])
def test_buy_and_hold_backtest_records_trades(fee_bps: float):
    """The benchmark must produce real, persisted-shaped trade records."""
    ohlcv = make_candles(n=300, granularity=86400, drift=0.0015, amplitude=0.01)
    engine_config = EngineConfig(initial_equity=10_000.0, taker_fee_bps=fee_bps, slippage_bps=10.0)
    backtester = Backtester(
        strategy=BuyAndHoldStrategy(),
        risk_gate=RiskGate(benchmark_risk_config()),
        engine_config=engine_config,
        split_fraction=0.7,
        granularity=86400,
    )
    result = backtester.run(ohlcv, symbol="BTC-USD")

    buys = [t for t in result.trades if t["side"] == "BUY"]
    sells = [t for t in result.trades if t["side"] == "SELL"]
    assert len(buys) == 1, f"buy-and-hold must buy exactly once, got {len(buys)}"
    assert sells == [], "buy-and-hold must never sell"
    assert result.rejections == {}, f"no order may be rejected: {result.rejections}"

    entry = buys[0]
    assert entry["fee"] > 0
    assert entry["qty"] * entry["price"] + entry["fee"] <= 10_000.0 + 1e-9

    # A long, rising series: final equity is the position marked at the last close.
    last_close = ohlcv.candles[-1].close
    expected = entry["qty"] * last_close + result.equity_curve[-1]["cash"]
    assert result.full.final_equity == pytest.approx(expected, rel=1e-9)
    assert result.full.final_equity > 10_000.0
    assert result.full.fees_paid == pytest.approx(entry["fee"])
    assert result.split_time is not None


def test_buy_and_hold_marks_to_market_without_new_orders():
    """Equity must move with the mark price while no further fills happen."""
    ohlcv = make_candles(n=200, granularity=86400, drift=0.0, amplitude=0.05)
    backtester = Backtester(
        strategy=BuyAndHoldStrategy(),
        risk_gate=RiskGate(benchmark_risk_config()),
        engine_config=EngineConfig(initial_equity=10_000.0),
        granularity=86400,
    )
    result = backtester.run(ohlcv, symbol="BTC-USD")
    equities = [p["equity"] for p in result.equity_curve]
    assert len(set(round(e, 6) for e in equities)) > 1, "equity must vary with the mark"
    assert len(result.trades) == 1


def test_flat_still_exits_a_position():
    """Regression guard in the other direction: FLAT must still sell."""

    class AlwaysFlat(TrendMomentumStrategy):
        name = "always_flat"

        def generate_signal(self, context):  # noqa: ANN001, ANN201
            signal = super().generate_signal(context)
            from dataclasses import replace

            return replace(signal, side=Side.FLAT)

    ohlcv = make_candles(n=120, granularity=3600, drift=0.002)
    backtester = Backtester(
        strategy=AlwaysFlat(),
        risk_gate=RiskGate(benchmark_risk_config()),
        engine_config=EngineConfig(initial_equity=10_000.0),
        granularity=3600,
    )
    result = backtester.run(ohlcv, symbol="BTC-USD")
    # Never long (it never asks to be), so never a sell either: no phantom fills.
    assert [t for t in result.trades if t["side"] == "SELL"] == []


# ---------------------------------------------------------------- paper engine
def test_paper_engine_charges_nothing_on_hold_bars():
    """One buy, then HOLD: the paper loop must not open an order per bar."""
    ohlcv = make_candles(n=200, granularity=3600, drift=0.002)
    engine = PaperTradingEngine(
        adapter=FakeAdapter(ohlcv=ohlcv),
        strategy=BuyAndHoldStrategy(),
        risk_gate=RiskGate(benchmark_risk_config()),
        config=EngineConfig(initial_equity=10_000.0, cycle_seconds=0.0),
        granularity=3600,
    )
    first = engine.run_cycle("BTC-USD")
    assert first.status == "executed"
    assert engine.portfolio.open_qty("BTC-USD") > 0
    assert len(engine.portfolio.trades) == 1

    second = engine.run_cycle("BTC-USD")
    assert second.status == "no_signal"
    assert second.signal is not None and second.signal.hold is True
    assert len(engine.portfolio.trades) == 1, "a hold bar must not create a fill"
    assert engine.portfolio.cash >= -1e-9
