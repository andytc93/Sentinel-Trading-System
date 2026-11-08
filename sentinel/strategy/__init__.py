"""Strategy implementations."""

from .base import Side, Signal, Strategy, StrategyContext
from .trend_momentum import TrendMomentumStrategy

AVAILABLE_STRATEGIES = {"trend_momentum": TrendMomentumStrategy}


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
    "AVAILABLE_STRATEGIES",
    "build_strategy",
]
