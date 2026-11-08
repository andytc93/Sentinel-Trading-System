"""Backtesting with the *same* strategy, risk gate and fill model as paper mode.

Design notes that matter for honesty:

* The simulation walks bar by bar and evaluates the strategy at bar *t* using
  only that bar's causal indicator values, then fills at bar *t*'s close plus
  slippage. It does not peek at bar *t+1*.
* Every entry passes through :class:`~sentinel.risk.RiskGate` with the live
  portfolio state, exactly as paper trading does — so limits that block trades
  in production also block them here.
* Stops are checked intrabar against the bar's low; a gap through the stop fills
  at the open (worse), never at the stop price.
* The train/test split is **time-based** (default 70/30) and reported separately.
  The portfolio carries across the split boundary — out-of-sample starts from the
  equity the strategy actually had at that moment, with no reset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from ..data.base import OHLCV, to_utc
from ..db.repo import NullRepository
from ..logging_setup import get_logger, log_event
from ..risk import OrderIntent, RecentOrder, RiskGate, build_risk_context
from ..strategy.base import Side, Strategy, StrategyContext
from .paper import EngineConfig, RepositoryLike
from .fills import FillModel
from .portfolio import Portfolio


@dataclass
class BacktestMetrics:
    label: str
    start_time: datetime | None
    end_time: datetime | None
    initial_equity: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    win_rate: float
    trade_count: int
    fees_paid: float
    bars: int
    wins: int = 0
    losses: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "initial_equity": round(self.initial_equity, 8),
            "final_equity": round(self.final_equity, 8),
            "total_return_pct": round(self.total_return_pct, 6),
            "max_drawdown_pct": round(self.max_drawdown_pct, 6),
            "win_rate": round(self.win_rate, 6),
            "trade_count": self.trade_count,
            "wins": self.wins,
            "losses": self.losses,
            "fees_paid": round(self.fees_paid, 8),
            "bars": self.bars,
        }


@dataclass
class BacktestResult:
    symbol: str
    granularity: int
    split_index: int
    split_fraction: float
    in_sample: BacktestMetrics
    out_of_sample: BacktestMetrics
    full: BacktestMetrics
    equity_curve: list[dict[str, Any]] = field(default_factory=list)
    trades: list[dict[str, Any]] = field(default_factory=list)
    rejections: dict[str, int] = field(default_factory=dict)
    split_time: datetime | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "granularity": self.granularity,
            "split_fraction": self.split_fraction,
            # ``split_index`` indexes the *prepared frame* this run walked, not
            # the caller's candle list (indicator warm-up rows are dropped). Slice
            # by ``split_time`` to stay in the caller's coordinate space.
            "split_index": self.split_index,
            "split_time": self.split_time.isoformat() if self.split_time else None,
            "in_sample": self.in_sample.as_dict(),
            "out_of_sample": self.out_of_sample.as_dict(),
            "full": self.full.as_dict(),
            "rejections": self.rejections,
            "trade_count": len(self.trades),
        }


def time_split_index(n_bars: int, fraction: float = 0.7) -> int:
    """Index of the first out-of-sample bar (time-based split)."""
    if not 0 < fraction < 1:
        raise ValueError("split fraction must be between 0 and 1")
    if n_bars < 2:
        return n_bars
    index = int(round(n_bars * fraction))
    return max(1, min(index, n_bars - 1))


class Backtester:
    def __init__(
        self,
        strategy: Strategy,
        risk_gate: RiskGate,
        engine_config: EngineConfig | None = None,
        split_fraction: float = 0.7,
        repository: RepositoryLike | None = None,
        run_id: str | None = None,
        logger: Any | None = None,
        granularity: int = 3600,
    ) -> None:
        self.strategy = strategy
        self.risk_gate = risk_gate
        self.config = engine_config or EngineConfig()
        self.split_fraction = split_fraction
        self.repository = repository or NullRepository()
        self.run_id = run_id or "backtest"
        self.logger = logger or get_logger("sentinel.backtest")
        self.granularity = granularity
        self.fill_model = FillModel(self.config.fill_config)
        self._active_stop: dict[str, float] = {}

    # ------------------------------------------------------------------- run
    def run(
        self,
        ohlcv: OHLCV,
        symbol: str | None = None,
        split_index: int | None = None,
    ) -> BacktestResult:
        """Backtest ``ohlcv``.

        ``split_index`` lets a caller place the in/out boundary explicitly (the
        walk-forward harness does). It is an index into **the candle list you
        passed in**, i.e. relative to ``ohlcv`` — *not* an index into the frame
        this method walks after indicator warm-up rows are dropped. Those are
        two different coordinate spaces, and mixing them is a real defect: it
        once made each variant score a different, shorter out-of-sample window
        (its own warm-up long). To make that impossible, the boundary is
        resolved to a **timestamp** before any row is dropped and re-anchored on
        the prepared frame afterwards, so the out-of-sample window always starts
        at the bar the caller declared and is exactly as long as declared.
        """
        symbol = symbol or ohlcv.symbol
        # One strategy instance is reused across a sweep; per-run state
        # (cooldowns, holding clocks) must not leak from the previous run.
        reset = getattr(self.strategy, "reset", None)
        if callable(reset):
            reset()
        frame = ohlcv.to_frame()
        requested_split_time: datetime | None = None
        if split_index is not None:
            if not 0 <= int(split_index) < len(frame):
                raise ValueError(
                    f"split_index {split_index} is outside the candle list (0..{len(frame) - 1}); "
                    "it is relative to the series passed in, not to the post-warm-up frame"
                )
            requested_split_time = to_utc(frame.index[int(split_index)].to_pydatetime())
        if hasattr(self.strategy, "prepare_with_params"):
            frame = self.strategy.prepare_with_params(frame, ohlcv.granularity)  # type: ignore[attr-defined]
        else:
            frame = self.strategy.prepare(frame, ohlcv.granularity)
        # Indicator warm-up is only meaningful for strategies that *have*
        # indicators. A benchmark such as buy-and-hold adds no columns and must
        # not be silently trimmed (or crashed) by an indicator-shaped rule.
        #
        # The subset comes from the strategy's own ``required_columns`` so each
        # variant is trimmed by *its* warm-up. The ``is None`` test is
        # deliberate: ``required or fallback`` would replace an empty tuple —
        # a real value meaning "no warm-up" — with the fallback and quietly
        # truncate every benchmark.
        required = getattr(self.strategy, "required_columns", None)
        if required is None:
            required = ("ema_fast", "ema_slow", "rsi", "atr")
        indicator_columns = [c for c in required if c in frame.columns]
        if indicator_columns:
            frame = frame.dropna(subset=indicator_columns)
        if len(frame) < 30:
            raise ValueError(f"not enough bars after warm-up to backtest ({len(frame)})")

        warmup = max(getattr(self.strategy, "warmup_bars", 30), 5)
        start = min(warmup, max(len(frame) - 2, 1))
        if requested_split_time is not None:
            # Re-anchor the declared boundary on the *prepared* frame: the first
            # bar at or after the declared timestamp. Warm-up rows were dropped,
            # so a raw offset would land somewhere else entirely.
            position = int(frame.index.searchsorted(requested_split_time, side="left"))
            if position < 1 or position >= len(frame):
                raise ValueError(
                    f"declared split at {requested_split_time.isoformat()} falls outside the "
                    f"evaluable frame ({len(frame)} bars, {frame.index[0]} .. {frame.index[-1]})"
                )
            split_index = position
        else:
            split_index = time_split_index(len(frame), self.split_fraction)
        split_time = to_utc(frame.index[split_index].to_pydatetime())

        portfolio = Portfolio(cash=self.config.initial_equity, starting_equity=self.config.initial_equity)
        marks: dict[str, float] = {}
        recent: list[RecentOrder] = []
        self._active_stop = {}
        rejections: dict[str, int] = {}
        curve: list[dict[str, Any]] = []
        trade_events: list[dict[str, Any]] = []
        current_day = to_utc(frame.index[start].to_pydatetime()).date()

        for i in range(start, len(frame)):
            bar_time = to_utc(frame.index[i].to_pydatetime())
            # daily loss limit is measured from the day's opening equity, so it
            # resets at each UTC day boundary exactly as it does in paper mode.
            if bar_time.date() != current_day:
                current_day = bar_time.date()
                portfolio.day_start_equity = portfolio.equity(marks)
            close = float(frame["close"].iloc[i])
            marks[symbol] = close
            held = portfolio.open_qty(symbol)

            # 1. stop-loss check intrabar (before any signal evaluation)
            pending_stop = self._active_stop.get(symbol)
            if held > 1e-12 and pending_stop:
                fill = self.fill_model.simulate_stop_fill(
                    symbol=symbol,
                    side="SELL",
                    qty=held,
                    stop_price=pending_stop,
                    bar_open=float(frame["open"].iloc[i]),
                    bar_high=float(frame["high"].iloc[i]),
                    bar_low=float(frame["low"].iloc[i]),
                    ts=bar_time,
                )
                if fill is not None:
                    trade = portfolio.apply_fill(fill, note="stop-loss")
                    trade_events.append({**trade.as_dict(), "fill_price": fill.price, "slippage_cost": fill.slippage_cost, "kind": "stop", "equity": portfolio.cash})
                    self._active_stop.pop(symbol, None)
                    held = 0.0
                    marks[symbol] = close

            # 2. strategy signal on this bar's (causal) indicator values
            context = StrategyContext(symbol=symbol, frame=frame, index=i, position_qty=held, now=bar_time)
            signal = self.strategy.generate_signal(context)

            # HOLD is an explicit "keep what you have, do nothing". It creates no
            # intent, so no order and no fill: a strategy that wants to sit still
            # must not pay two sets of fees per bar. FLAT only ever means exit.
            if signal.side is Side.HOLD:
                intent = None
            elif signal.side is Side.LONG and held <= 1e-12:
                # A full-equity entry (``all_in``) is sized from cash *after*
                # slippage and fee, because a naive equity/price buy cannot pay
                # its own costs and the portfolio would refuse the fill.
                entry_qty = (
                    self.fill_model.affordable_qty(portfolio.cash, close)
                    if getattr(self.strategy, "all_in", False)
                    else 0.0  # 0.0 asks the risk gate to size the order
                )
                intent = OrderIntent(
                    symbol=symbol, side="LONG", qty=entry_qty, price=close,
                    stop=signal.stop, take_profit=signal.take_profit,
                    client_order_id=f"bt-{symbol}-{i}-LONG", order_type="market",
                )
            elif signal.side is Side.FLAT and held > 1e-12:
                intent = OrderIntent(
                    symbol=symbol, side="FLAT", qty=held, price=close,
                    client_order_id=f"bt-{symbol}-{i}-FLAT", order_type="market", reduce_only=True,
                )
            else:
                intent = None

            if intent is not None:
                ctx = build_risk_context(
                    intent=intent,
                    positions={s: p.qty for s, p in portfolio.positions.items()},
                    marks=marks,
                    cash=portfolio.cash,
                    equity=portfolio.equity(marks),
                    age_seconds=0.0,  # historical bar, fresh by construction
                    kill_switch=False,
                    suspicious=False,
                    day_start_equity=portfolio.day_start_equity,
                    peak_equity=portfolio.peak_equity,
                    recent_orders=recent,
                    now=bar_time,
                )
                verdict = self.risk_gate.evaluate(ctx)
                if verdict.approved:
                    side = "BUY" if intent.side == "LONG" else "SELL"
                    fill = self.fill_model.simulate_market_fill(
                        symbol=symbol, side=side, qty=verdict.approved_qty, reference_price=close, ts=bar_time,
                        order_id=intent.client_order_id,
                    )
                    trade = portfolio.apply_fill(fill, note="signal")
                    recent.append(RecentOrder(symbol=symbol, side=intent.side, ts=bar_time, client_order_id=intent.client_order_id))
                    trade_events.append({**trade.as_dict(), "fill_price": fill.price, "slippage_cost": fill.slippage_cost, "kind": "signal", "equity": portfolio.cash})
                    if side == "BUY":
                        self._active_stop[symbol] = signal.stop
                    else:
                        self._active_stop.pop(symbol, None)
                    log_event(
                        self.logger, "backtest_fill", run_id=self.run_id, symbol=symbol, side=side,
                        qty=verdict.approved_qty, price=fill.price, fee=fill.fee, bar=bar_time.isoformat(),
                    )
                else:
                    rejections[verdict.reason_code] = rejections.get(verdict.reason_code, 0) + 1

            point = portfolio.snapshot(bar_time, marks)
            curve.append(
                {
                    "ts": bar_time.isoformat(),
                    "equity": round(point.equity, 8),
                    "cash": round(point.cash, 8),
                    "positions_value": round(point.positions_value, 8),
                    "drawdown_pct": round(point.drawdown_pct, 6),
                }
            )

        # Equity the strategy actually carried into the out-of-sample period:
        # the last in-sample mark, not a reset. This keeps the two segments
        # comparable as one continuous run.
        in_sample_points = [p for p in curve if datetime.fromisoformat(p["ts"]) < split_time]
        boundary_equity = (
            in_sample_points[-1]["equity"] if in_sample_points else self.config.initial_equity
        )

        result = BacktestResult(
            symbol=symbol,
            granularity=ohlcv.granularity,
            split_index=split_index,
            split_fraction=self.split_fraction,
            in_sample=self._metrics(
                curve, trade_events, label="in_sample", split_time=split_time,
                initial_equity=self.config.initial_equity,
            ),
            out_of_sample=self._metrics(
                curve, trade_events, label="out_of_sample", split_time=split_time,
                initial_equity=boundary_equity,
            ),
            full=self._metrics(
                curve, trade_events, label="full", initial_equity=self.config.initial_equity
            ),
            equity_curve=curve,
            trades=trade_events,
            rejections=rejections,
            split_time=split_time,
        )
        log_event(self.logger, "backtest_complete", run_id=self.run_id, **result.as_dict())
        return result

    # --------------------------------------------------------------- metrics
    def _metrics(
        self,
        curve: list[dict[str, Any]],
        trades: list[dict[str, Any]],
        label: str,
        split_time: datetime | None = None,
        initial_equity: float | None = None,
    ) -> BacktestMetrics:
        if label == "in_sample":
            points = [p for p in curve if split_time is None or datetime.fromisoformat(p["ts"]) < split_time]
        elif label == "out_of_sample":
            points = [p for p in curve if split_time is not None and datetime.fromisoformat(p["ts"]) >= split_time]
        else:
            points = curve

        if not points:
            equity = initial_equity or self.config.initial_equity
            return BacktestMetrics(
                label=label, start_time=None, end_time=None, initial_equity=equity,
                final_equity=equity, total_return_pct=0.0, max_drawdown_pct=0.0, win_rate=0.0,
                trade_count=0, fees_paid=0.0, bars=0,
            )

        if initial_equity is not None:
            first_equity = initial_equity
        else:
            first_equity = points[0]["equity"]
        final_equity = points[-1]["equity"]

        peak = first_equity
        max_dd = 0.0
        for point in points:
            peak = max(peak, point["equity"])
            if peak > 0:
                max_dd = max(max_dd, (peak - point["equity"]) / peak * 100.0)

        start_dt = datetime.fromisoformat(points[0]["ts"])
        end_dt = datetime.fromisoformat(points[-1]["ts"])
        if label == "in_sample":
            segment_trades = [t for t in trades if datetime.fromisoformat(t["ts"]) < split_time] if split_time else trades
        elif label == "out_of_sample":
            segment_trades = [t for t in trades if datetime.fromisoformat(t["ts"]) >= split_time] if split_time else []
        else:
            segment_trades = trades

        closed = [t for t in segment_trades if str(t["side"]).upper() == "SELL"]
        wins = sum(1 for t in closed if t["realized_pnl"] > 0)
        losses = sum(1 for t in closed if t["realized_pnl"] <= 0)
        fees = sum(float(t["fee"]) for t in segment_trades)
        return BacktestMetrics(
            label=label,
            start_time=start_dt.replace(tzinfo=timezone.utc),
            end_time=end_dt.replace(tzinfo=timezone.utc),
            initial_equity=first_equity,
            final_equity=final_equity,
            total_return_pct=(final_equity / first_equity - 1.0) * 100.0 if first_equity > 0 else 0.0,
            max_drawdown_pct=max_dd,
            win_rate=(wins / len(closed) * 100.0) if closed else 0.0,
            trade_count=len(closed),
            fees_paid=fees,
            bars=len(points),
            wins=wins,
            losses=losses,
        )


__all__ = ["Backtester", "BacktestMetrics", "BacktestResult", "time_split_index"]
