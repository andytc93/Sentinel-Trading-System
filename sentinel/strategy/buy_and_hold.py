"""Benchmark strategy: buy on the first evaluated bar and never sell.

This is the *reference* every long-biased strategy has to beat. In a window
where the asset rose, any long-biased rule earns a positive return from market
drift alone; buy-and-hold is the number that separates drift from edge. It is a
research benchmark, not a trading strategy anyone would run: it never exits, so
its drawdown is whatever the asset's drawdown was.

Two properties matter for honesty:

* **It buys exactly once.** The first bar the backtester evaluates produces a
  ``LONG`` signal; every bar after that produces ``Side.HOLD`` — an explicit
  "keep the position, do nothing" that both engines honour by *not* creating an
  order. (A real defect once expressed "stay long" as ``FLAT``, which both
  engines read as "exit now": that bought and sold on every single bar and the
  resulting negative numbers were trading costs, not a strategy result.)
* **It sizes to the whole account, costs included.** ``all_in = True`` tells the
  engine to ask :meth:`~sentinel.engine.fills.FillModel.affordable_qty` for a
  quantity whose *total* cash cost — notional plus slippage plus taker fee —
  still fits inside available cash. A naive ``equity / price`` buy cannot pay
  its own fee and the portfolio rightly refuses it
  (``OrderError: insufficient cash``), which is exactly why this benchmark
  recorded zero rows in earlier runs.

There are no parameters: buy-and-hold has nothing to tune, which is the point.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..errors import ReasoningError
from ..risk import RiskConfig
from .base import Side, Signal, Strategy, StrategyContext

#: Quantity threshold below which a position counts as flat (matches Portfolio).
EPS = 1e-12


def benchmark_risk_config(**overrides: Any) -> RiskConfig:
    """Risk limits a *benchmark* run needs, and nothing more.

    Buy-and-hold puts the whole account into one symbol, so the paper-trading
    caps that exist to stop concentration (10% per trade, 20% per symbol, 50%
    gross) would reject the very first order. Raising them to 100% is the only
    change: every other limit — kill switch, staleness, sanity, duplicate
    guard, daily loss, max drawdown — keeps its configured value and still has
    the final say.

    This is *research configuration*. It is never the default for paper trading,
    which keeps the conservative limits from ``config/risk.yaml``.
    """
    defaults: dict[str, Any] = {
        "max_position_pct_of_equity": 100.0,
        "max_symbol_concentration_pct": 100.0,
        "max_gross_exposure_pct": 100.0,
        "max_open_positions": 1,
    }
    defaults.update(overrides)
    return RiskConfig(**defaults)


class BuyAndHoldStrategy(Strategy):
    """Buy the first evaluated bar, hold forever, mark to market."""

    name = "buy_and_hold"

    #: Tells the engine to size the entry from *affordable* cash (fee and
    #: slippage included) instead of asking the risk gate for a notional cap.
    all_in: bool = True

    def __init__(self, confidence: float = 1.0) -> None:
        self.confidence = float(confidence)

    @property
    def warmup_bars(self) -> int:
        """No indicators are needed: the very first bar is tradeable."""
        return 1

    @property
    def required_columns(self) -> tuple[str, ...]:
        """Empty on purpose: no indicator column can trim a benchmark.

        The engine must treat this as a real value, not as "unset" — an
        ``or``-style default would replace it with the reference strategy's
        indicator list and silently trim (or crash) the benchmark.
        """
        return ()

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "BuyAndHoldStrategy":
        params = dict(config.get("strategy", config))
        params.pop("name", None)
        allowed = {"confidence"}
        unknown = set(params) - allowed
        if unknown:
            raise ReasoningError(f"unknown strategy parameters: {sorted(unknown)}")
        return cls(**params)

    @staticmethod
    def prepare(frame: pd.DataFrame, granularity_seconds: int = 3600) -> pd.DataFrame:
        """Pass-through. Buy-and-hold has no indicators, so it adds no columns."""
        return frame.copy()

    def to_config(self) -> dict[str, Any]:
        return {"name": self.name}

    def generate_signal(self, context: StrategyContext) -> Signal:
        close = float(context.row["close"])
        held = float(context.position_qty)
        bar_time = None
        try:
            bar_time = context.frame.index[context.index].to_pydatetime()
        except Exception:  # noqa: BLE001 - index may not be a DatetimeIndex in tests
            bar_time = None

        if held > EPS:
            return Signal(
                symbol=context.symbol,
                side=Side.HOLD,
                confidence=0.0,
                entry_reference=close,
                stop=None,
                take_profit=None,
                indicators={"close": close},
                rationale=(
                    f"Buy-and-hold: already long {held:.8f} {context.symbol}, "
                    f"mark {close:.2f}. Benchmark never exits."
                ),
                timestamp=context.now or _utcnow(),
                strategy=self.name,
                bar_time=bar_time,
            )

        return Signal(
            symbol=context.symbol,
            side=Side.LONG,
            confidence=self.confidence,
            entry_reference=close,
            stop=None,
            take_profit=None,
            indicators={"close": close},
            rationale=(
                f"Buy-and-hold entry: first evaluated bar at {close:.2f}. "
                "No stop, no target, no exit — this is the benchmark."
            ),
            timestamp=context.now or _utcnow(),
            strategy=self.name,
            bar_time=bar_time,
        )


def _utcnow():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc)


__all__ = ["BuyAndHoldStrategy", "benchmark_risk_config"]
