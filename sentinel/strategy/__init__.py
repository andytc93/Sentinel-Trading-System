from .base import Side, Signal, Strategy, StrategyContext
from .buy_and_hold import BuyAndHoldStrategy, benchmark_risk_config
from .donchian import DonchianBreakoutStrategy
from .mean_reversion import MeanReversionStrategy
from .trend_momentum import TrendMomentumStrategy

AVAILABLE_STRATEGIES = {
    "trend_momentum": TrendMomentumStrategy,
    "donchian_breakout": DonchianBreakoutStrategy,
    "mean_reversion": MeanReversionStrategy,
    "buy_and_hold": BuyAndHoldStrategy,
}


def build_strategy(config: dict) -> Strategy:
    """Instantiate the strategy named in ``config`` ('name' key, default trend_momentum)."""
    name = (config or {}).get("name", "trend_momentum")
    if name not in AVAILABLE_STRATEGIES:
        raise KeyError(f"unknown strategy {name!r}; available: {sorted(AVAILABLE_STRATEGIES)}")
    return AVAILABLE_STRATEGIES[name].from_config(config)


__all__ = [
    "Side",
    "Signal",
    "Strategy",
    "StrategyContext",
    "TrendMomentumStrategy",
    "DonchianBreakoutStrategy",
    "MeanReversionStrategy",
    "BuyAndHoldStrategy",
    "benchmark_risk_config",
    "AVAILABLE_STRATEGIES",
    "build_strategy",
]
