"""Research harness: frozen candidate grid, metrics, and walk-forward folds.

Nothing in this package places an order or talks to a network. It reads stored
candles, runs the *same* :class:`~sentinel.engine.backtest.Backtester` that paper
trading uses, and writes every record — including failures — to JSON.
"""
