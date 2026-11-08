"""The paper-trading engine.

Loop shape (one cycle per symbol):

1. fetch candles + ticker through the adapter, **retrying once with backoff**;
   any remaining failure is logged as ``cycle_skipped`` and the loop continues —
   an upstream outage must never crash the process or corrupt state;
2. validate the data (stale/gapped/incomplete/insane → skip, logged with reason);
3. compute indicators and ask the strategy for a signal (pure, deterministic);
4. persist the signal;
5. ask the **risk gate** — the only thing that can authorise an order;
6. if approved, simulate a fill (fees + slippage), book it, persist order/fill/
   position/equity rows.

Nothing here can reach a real exchange: there is no credentialed transport in
this package. ``trading_mode`` is asserted to be ``paper`` at construction.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

import pandas as pd

from ..data.base import MarketDataAdapter, OHLCV, to_utc, utcnow
from ..data.validation import ValidationConfig, validate_candles
from ..db.repo import NullRepository
from ..errors import DataValidationError, SentinelError
from ..logging_setup import get_logger, log_event, get_run_id
from ..risk import OrderIntent, RecentOrder, RejectReason, RiskContext, RiskGate, build_risk_context
from ..safety import assert_paper_mode
from ..strategy.base import Side, Signal, Strategy, StrategyContext
from .fills import Fill, FillConfig, FillModel
from .portfolio import Portfolio


class RepositoryLike(Protocol):
    def save_signal(self, *a: Any, **k: Any) -> Any: ...
    def save_decision(self, *a: Any, **k: Any) -> Any: ...
    def save_order(self, *a: Any, **k: Any) -> Any: ...
    def save_fill(self, *a: Any, **k: Any) -> Any: ...
    def save_position(self, *a: Any, **k: Any) -> Any: ...
    def save_equity(self, *a: Any, **k: Any) -> Any: ...
    def recent_orders(self, *a: Any, **k: Any) -> list[RecentOrder]: ...
    def known_client_order_ids(self, run_id: str | None = ...) -> set[str]: ...
    def kill_switch(self) -> bool: ...
    def ensure_run(self, *a: Any, **k: Any) -> Any: ...
    def finish_run(self, run_id: str, note: str | None = ...) -> None: ...


@dataclass(frozen=True)
class EngineConfig:
    initial_equity: float = 10_000.0
    taker_fee_bps: float = 40.0
    slippage_bps: float = 10.0
    cycle_seconds: float = 15.0
    candle_window: int = 200
    max_retries: int = 1
    retry_backoff_seconds: float = 1.0
    trading_mode: str = "paper"

    def __post_init__(self) -> None:
        assert_paper_mode(self.trading_mode)
        if self.initial_equity <= 0:
            raise ValueError("initial_equity must be positive")
        if self.candle_window < 30:
            raise ValueError("candle_window must be >= 30 so indicators can warm up")

    @property
    def fill_config(self) -> FillConfig:
        return FillConfig(taker_fee_bps=self.taker_fee_bps, slippage_bps=self.slippage_bps)


@dataclass
class CycleResult:
    symbol: str
    status: str  # executed | rejected | no_signal | skipped
    signal: Signal | None = None
    verdict: Any | None = None
    fill: Fill | None = None
    reason_code: str | None = None
    message: str = ""
    equity: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "status": self.status,
            "side": self.signal.side.value if self.signal else None,
            "confidence": round(self.signal.confidence, 4) if self.signal else None,
            "reason_code": self.reason_code,
            "message": self.message,
            "fill": self.fill.as_dict() if self.fill else None,
            "equity": self.equity,
        }


class PaperTradingEngine:
    """Live-ish paper loop over real public market data."""

    def __init__(
        self,
        adapter: MarketDataAdapter,
        strategy: Strategy,
        risk_gate: RiskGate,
        config: EngineConfig | None = None,
        validation_config: ValidationConfig | None = None,
        repository: RepositoryLike | None = None,
        granularity: int = 3600,
        run_id: str | None = None,
        logger: Any | None = None,
    ) -> None:
        self.config = config or EngineConfig()
        assert_paper_mode(self.config.trading_mode)  # belt and braces
        self.adapter = adapter
        self.strategy = strategy
        self.risk_gate = risk_gate
        self.validation_config = validation_config or ValidationConfig()
        self.repository = repository or NullRepository()
        self.granularity = granularity
        self.run_id = run_id or get_run_id()
        self.logger = logger or get_logger("sentinel.engine")
        self.fill_model = FillModel(self.config.fill_config)
        self.portfolio = Portfolio(cash=self.config.initial_equity, starting_equity=self.config.initial_equity)
        self.warmup_bars = max(getattr(strategy, "warmup_bars", 30), 30)
        self._recent_orders: list[RecentOrder] = []
        self._client_order_ids: set[str] = set()
        self._marks: dict[str, float] = {}

    # ------------------------------------------------------------------ setup
    def start(self) -> None:
        self.repository.ensure_run(
            run_id=self.run_id,
            kind="paper",
            mode="paper",
            symbols=getattr(self, "symbols", []),
            strategy=getattr(self.strategy, "name", None),
            config={
                "engine": {
                    "initial_equity": self.config.initial_equity,
                    "taker_fee_bps": self.config.taker_fee_bps,
                    "slippage_bps": self.config.slippage_bps,
                },
                "risk": self.risk_gate.config.as_dict(),
                "strategy": self.strategy.to_config() if hasattr(self.strategy, "to_config") else {},
            },
        )
        log_event(self.logger, "engine_started", run_id=self.run_id, mode="paper", strategy=getattr(self.strategy, "name", None))

    def finish(self, note: str | None = None) -> None:
        self.repository.finish_run(self.run_id, note)
        log_event(self.logger, "engine_finished", run_id=self.run_id, note=note)

    # -------------------------------------------------------------- data path
    def _fetch(self, symbol: str) -> OHLCV:
        """Adapter call with one retry and backoff (the failure-tolerant boundary)."""
        attempts = self.config.max_retries + 1
        last: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return self.adapter.fetch_candles(symbol, self.granularity, limit=self.config.candle_window)
            except Exception as exc:  # noqa: BLE001 - deliberately broad: never crash the loop
                last = exc
                log_event(
                    self.logger, "adapter_error", level=40, run_id=self.run_id,
                    symbol=symbol, attempt=attempt, attempts=attempts, error=str(exc),
                )
                if attempt < attempts:
                    time.sleep(self.config.retry_backoff_seconds * attempt)
        assert last is not None
        raise last

    def _ticker_price(self, symbol: str, fallback: float) -> float:
        try:
            return float(self.adapter.fetch_ticker(symbol).price)
        except Exception as exc:  # noqa: BLE001
            log_event(self.logger, "ticker_error", level=30, run_id=self.run_id, symbol=symbol, error=str(exc))
            return fallback

    # ----------------------------------------------------------------- cycles
    def run_cycle(self, symbol: str, now: datetime | None = None) -> CycleResult:
        now_dt = to_utc(now) if now is not None else utcnow()
        try:
            ohlcv = self._fetch(symbol)
        except Exception as exc:  # noqa: BLE001 - skip the cycle, keep the loop alive
            message = f"data fetch failed after retry: {exc}"
            log_event(self.logger, "cycle_skipped", level=40, run_id=self.run_id, symbol=symbol, reason=message)
            return CycleResult(symbol=symbol, status="skipped", message=message)

        try:
            report = validate_candles(ohlcv, self.validation_config, now=now_dt)
        except DataValidationError as exc:
            log_event(
                self.logger, "data_rejected", level=40, run_id=self.run_id,
                symbol=symbol, reason_code=exc.reason_code.value, message=str(exc),
            )
            return CycleResult(
                symbol=symbol, status="skipped", reason_code=exc.reason_code.value, message=str(exc)
            )

        frame = self.strategy.prepare_with_params(ohlcv.to_frame(), self.granularity) if hasattr(
            self.strategy, "prepare_with_params"
        ) else self.strategy.prepare(ohlcv.to_frame(), self.granularity)

        if len(frame) < self.warmup_bars:
            message = f"only {len(frame)} bars, need {self.warmup_bars} for warm-up"
            log_event(self.logger, "warmup_incomplete", level=30, run_id=self.run_id, symbol=symbol, message=message)
            return CycleResult(symbol=symbol, status="skipped", message=message)

        mark = float(frame["close"].iloc[-1])
        self._marks[symbol] = mark
        last_bar_time = frame.index[-1].to_pydatetime()
        age_seconds = max((now_dt - to_utc(last_bar_time)).total_seconds(), 0.0)

        context = StrategyContext(
            symbol=symbol,
            frame=frame,
            index=len(frame) - 1,
            position_qty=self.portfolio.open_qty(symbol),
            now=now_dt,
        )
        signal = self.strategy.generate_signal(context)
        signal_row = self.repository.save_signal(self.run_id, signal, acted_on=False)
        log_event(
            self.logger, "signal", run_id=self.run_id, symbol=symbol, side=signal.side.value,
            confidence=round(signal.confidence, 4), rationale=signal.rationale,
            indicators={k: round(v, 6) for k, v in signal.indicators.items()},
        )

        held = self.portfolio.open_qty(symbol)
        if signal.side is Side.HOLD:
            # Explicit "keep the position, do nothing". No intent is built, so
            # no order exists and nothing is charged. (Reading HOLD as an exit
            # is the defect that made a passive strategy trade every bar.)
            return CycleResult(
                symbol=symbol, status="no_signal", signal=signal,
                message="strategy signalled hold: keeping the current position",
                equity=self.portfolio.equity(self._marks),
            )

        if signal.side is Side.FLAT and held <= 1e-12:
            return CycleResult(
                symbol=symbol, status="no_signal", signal=signal,
                message="no position to exit and no entry qualified",
                equity=self.portfolio.equity(self._marks),
            )

        if signal.side is Side.LONG:
            # A full-equity strategy (``all_in``) is sized from cash after fee
            # and slippage; 0.0 otherwise asks the risk gate to size the order.
            entry_qty = (
                self.fill_model.affordable_qty(self.portfolio.cash, mark)
                if getattr(self.strategy, "all_in", False)
                else 0.0
            )
            intent = OrderIntent(
                symbol=symbol,
                side="LONG",
                qty=entry_qty,
                price=mark,
                stop=signal.stop,
                take_profit=signal.take_profit,
                client_order_id=self._next_client_order_id(symbol, "LONG"),
                order_type="market",
            )
        else:
            intent = OrderIntent(
                symbol=symbol,
                side="FLAT",
                qty=held,
                price=mark,
                client_order_id=self._next_client_order_id(symbol, "FLAT"),
                order_type="market",
                reduce_only=True,
            )

        kill = bool(self.repository.kill_switch())
        risk_context = build_risk_context(
            intent=intent,
            positions={s: p.qty for s, p in self.portfolio.positions.items()},
            marks=self._marks,
            cash=self.portfolio.cash,
            equity=self.portfolio.equity(self._marks),
            age_seconds=age_seconds,
            kill_switch=kill,
            suspicious=report.suspicious,
            day_start_equity=self.portfolio.day_start_equity,
            peak_equity=self.portfolio.peak_equity,
            recent_orders=self._recent_orders + self.repository.recent_orders(
                self.run_id, self.risk_gate.config.duplicate_order_cooldown_seconds, now_dt
            ),
            now=now_dt,
            detail=report.details.get("suspicious_time"),
        )
        verdict = self.risk_gate.evaluate(risk_context)
        decision_row = self.repository.save_decision(
            self.run_id, verdict, symbol=symbol, side=intent.side,
            requested_qty=intent.qty, price=mark,
            signal_id=getattr(signal_row, "id", None), ts=now_dt,
        )
        log_event(
            self.logger, "risk_decision", run_id=self.run_id, symbol=symbol, side=intent.side,
            approved=verdict.approved, reason_code=verdict.reason_code, message=verdict.message,
            approved_qty=verdict.approved_qty,
        )

        if not verdict.approved:
            self._record_rejected_order(intent, verdict, decision_row)
            return CycleResult(
                symbol=symbol, status="rejected", signal=signal, verdict=verdict,
                reason_code=verdict.reason_code, message=verdict.message,
                equity=self.portfolio.equity(self._marks),
            )

        fill = self.execute_approved(intent, verdict.approved_qty, mark, now_dt, decision_row)
        return CycleResult(
            symbol=symbol, status="executed", signal=signal, verdict=verdict, fill=fill,
            reason_code=verdict.reason_code, message=verdict.message,
            equity=self.portfolio.equity(self._marks),
        )

    # ----------------------------------------------------------- execution
    def execute_approved(
        self,
        intent: OrderIntent,
        qty: float,
        reference_price: float,
        ts: datetime,
        decision_row: Any = None,
    ) -> Fill:
        """Simulate and persist an order the risk gate has already approved.

        This is the ONLY method that turns an intention into a fill, and it is
        never called with an unapproved intent: the gate verdict is the sole
        authorisation path.
        """
        fill_side = "BUY" if intent.side == "LONG" else "SELL"
        order_row = self.repository.save_order(
            self.run_id,
            client_order_id=intent.client_order_id or self._next_client_order_id(intent.symbol, intent.side),
            symbol=intent.symbol,
            side=fill_side,
            qty=qty,
            requested_price=reference_price,
            order_type=intent.order_type,
            stop_price=intent.stop,
            take_profit=intent.take_profit,
            status="new",
            detail="approved by risk gate",
            decision_id=getattr(decision_row, "id", None),
            ts=ts,
        )
        fill = self.fill_model.simulate_market_fill(
            symbol=intent.symbol,
            side=fill_side,
            qty=qty,
            reference_price=reference_price,
            ts=ts,
            order_id=intent.client_order_id,
            order_type=intent.order_type,
        )
        try:
            trade = self.portfolio.apply_fill(fill, note=f"run {self.run_id}")
        except SentinelError as exc:
            self.repository.save_order(
                self.run_id,
                client_order_id=f"{intent.client_order_id}-failed",
                symbol=intent.symbol,
                side=fill_side,
                qty=qty,
                requested_price=reference_price,
                status="rejected",
                detail=str(exc)[:500],
                ts=ts,
            )
            log_event(self.logger, "fill_rejected", level=40, run_id=self.run_id, symbol=intent.symbol, error=str(exc))
            raise

        self.repository.save_fill(self.run_id, fill, order_id=getattr(order_row, "id", None), realized_pnl=trade.realized_pnl)
        self.repository.save_order(
            self.run_id,
            client_order_id=f"{intent.client_order_id}-filled",
            symbol=intent.symbol,
            side=fill_side,
            qty=qty,
            requested_price=reference_price,
            status="filled",
            detail=f"filled at {fill.price:.8f}, fee {fill.fee:.8f}, slippage {fill.slippage_cost:.8f}",
            decision_id=getattr(decision_row, "id", None),
            ts=ts,
        )
        self._marks[intent.symbol] = fill.price
        self._recent_orders.append(
            RecentOrder(symbol=intent.symbol, side=intent.side, ts=ts, client_order_id=intent.client_order_id)
        )

        position = self.portfolio.positions[intent.symbol]
        self.repository.save_position(self.run_id, position, mark_price=self._marks[intent.symbol], ts=ts)
        point = self.portfolio.snapshot(ts, self._marks)
        self.repository.save_equity(self.run_id, point)

        log_event(
            self.logger, "fill", run_id=self.run_id, symbol=intent.symbol, side=fill_side, qty=qty,
            price=fill.price, reference_price=reference_price, fee=fill.fee,
            slippage_cost=fill.slippage_cost, realized_pnl=trade.realized_pnl,
            equity=round(point.equity, 8),
        )
        return fill

    def _record_rejected_order(self, intent: OrderIntent, verdict: Any, decision_row: Any) -> None:
        self.repository.save_order(
            self.run_id,
            client_order_id=f"{intent.client_order_id}-rejected",
            symbol=intent.symbol,
            side="BUY" if intent.side == "LONG" else "SELL",
            qty=intent.qty,
            requested_price=intent.price,
            order_type=intent.order_type,
            status="rejected",
            detail=f"{verdict.reason_code}: {verdict.message}"[:500],
            decision_id=getattr(decision_row, "id", None),
        )

    def _next_client_order_id(self, symbol: str, side: str) -> str:
        return f"{self.run_id}-{symbol}-{side}-{uuid.uuid4().hex[:10]}"

    # -------------------------------------------------------------- the loop
    def run_replay(self, ohlcv: OHLCV, symbol: str, lookback: int = 120) -> CycleResult:
        """Catch-up replay: re-evaluate the newest ``lookback`` bars of already
        fetched, already validated candles and execute the most recent entry the
        risk gate approves.

        This exists for two honest reasons: after downtime you want to know what
        you *would* have done, and a live hour that simply has no setup produces
        no order rows to inspect. Semantics that matter:

        * the fill is priced at that historical bar's close and timestamped with
          that bar (it is a replay, not a fill at the current price);
        * data staleness is measured on the newest bar of the feed, because that
          is what "is our data current?" actually means — the gate is told the
          same age the live cycle would report;
        * the risk gate still has the final say, so its verdict is recorded and
          returned exactly as in live cycles.
        """
        now_dt = utcnow()
        report = validate_candles(ohlcv, self.validation_config, now=now_dt)
        frame = self.strategy.prepare_with_params(ohlcv.to_frame(), self.granularity) if hasattr(
            self.strategy, "prepare_with_params"
        ) else self.strategy.prepare(ohlcv.to_frame(), self.granularity)
        if len(frame) < self.warmup_bars:
            return CycleResult(symbol=symbol, status="skipped", message=f"only {len(frame)} bars for replay")

        feed_age = max((now_dt - to_utc(frame.index[-1].to_pydatetime())).total_seconds(), 0.0)
        start = max(len(frame) - lookback, self.warmup_bars)
        last_verdict: Any | None = None
        last_signal: Signal | None = None
        for index in range(start, len(frame)):
            bar_time = to_utc(frame.index[index].to_pydatetime())
            close = float(frame["close"].iloc[index])
            self._marks[symbol] = close
            held = self.portfolio.open_qty(symbol)
            context = StrategyContext(symbol=symbol, frame=frame, index=index, position_qty=held, now=bar_time)
            signal = self.strategy.generate_signal(context)
            last_signal = signal
            signal_row = self.repository.save_signal(self.run_id, signal)
            if signal.side is not Side.LONG or held > 1e-12:
                continue

            intent = OrderIntent(
                symbol=symbol, side="LONG", qty=0.0, price=close,
                stop=signal.stop, take_profit=signal.take_profit,
                client_order_id=self._next_client_order_id(symbol, "LONG"), order_type="market",
            )
            verdict = self.risk_gate.evaluate(
                build_risk_context(
                    intent=intent,
                    positions={s: p.qty for s, p in self.portfolio.positions.items()},
                    marks=self._marks,
                    cash=self.portfolio.cash,
                    equity=self.portfolio.equity(self._marks),
                    age_seconds=feed_age,
                    kill_switch=bool(self.repository.kill_switch()),
                    suspicious=report.suspicious,
                    day_start_equity=self.portfolio.day_start_equity,
                    peak_equity=self.portfolio.peak_equity,
                    recent_orders=self._recent_orders
                    + self.repository.recent_orders(
                        self.run_id, self.risk_gate.config.duplicate_order_cooldown_seconds, now_dt
                    ),
                    now=now_dt,
                    detail=report.details.get("suspicious_time"),
                )
            )
            last_verdict = verdict
            decision_row = self.repository.save_decision(
                self.run_id, verdict, symbol=symbol, side="LONG", requested_qty=intent.qty,
                price=close, signal_id=getattr(signal_row, "id", None), ts=bar_time,
            )
            log_event(
                self.logger, "risk_decision", run_id=self.run_id, symbol=symbol, side="LONG",
                approved=verdict.approved, reason_code=verdict.reason_code, message=verdict.message,
                approved_qty=verdict.approved_qty, mode="replay", bar=bar_time.isoformat(),
            )
            if not verdict.approved:
                self._record_rejected_order(intent, verdict, decision_row)
                return CycleResult(
                    symbol=symbol, status="rejected", signal=signal, verdict=verdict,
                    reason_code=verdict.reason_code, message=verdict.message,
                    equity=self.portfolio.equity(self._marks),
                )
            fill = self.execute_approved(intent, verdict.approved_qty, close, bar_time, decision_row)
            log_event(
                self.logger, "replay_entry", run_id=self.run_id, symbol=symbol,
                bar=bar_time.isoformat(), price=fill.price, qty=fill.qty,
            )
            return CycleResult(
                symbol=symbol, status="executed", signal=signal, verdict=verdict, fill=fill,
                reason_code=verdict.reason_code,
                message=(
                    f"replay entry at bar {bar_time.isoformat()} close {close:.2f} "
                    f"(historical bar, newest feed bar is {feed_age:.0f}s old)"
                ),
                equity=self.portfolio.equity(self._marks),
            )
        message = "no long entry in the replayed window"
        if last_verdict is not None:
            message = last_verdict.message
        return CycleResult(
            symbol=symbol, status="no_signal", signal=last_signal, verdict=last_verdict,
            reason_code=last_verdict.reason_code if last_verdict else None, message=message,
            equity=self.portfolio.equity(self._marks),
        )

    def run(self, symbols: list[str], cycles: int = 1, sleep: float | None = None) -> list[CycleResult]:
        """Run ``cycles`` full passes over ``symbols``. Never raises on data errors."""
        self.symbols = list(symbols)
        self.start()
        interval = self.config.cycle_seconds if sleep is None else sleep
        results: list[CycleResult] = []
        try:
            for cycle in range(1, cycles + 1):
                log_event(self.logger, "cycle_start", run_id=self.run_id, cycle=cycle, cycles=cycles, symbols=symbols)
                for symbol in symbols:
                    try:
                        result = self.run_cycle(symbol)
                    except Exception as exc:  # noqa: BLE001 - a bad cycle must not kill the loop
                        log_event(
                            self.logger, "cycle_error", level=40, run_id=self.run_id,
                            symbol=symbol, cycle=cycle, error=str(exc), error_type=type(exc).__name__,
                        )
                        result = CycleResult(symbol=symbol, status="skipped", message=f"cycle error: {exc}")
                    results.append(result)
                    log_event(self.logger, "cycle_result", run_id=self.run_id, cycle=cycle, **result.as_dict())
                if cycle < cycles and interval > 0:
                    time.sleep(interval)
        finally:
            self.finish(note=f"completed {cycles} cycle(s) over {', '.join(symbols)}")
        return results

    # ------------------------------------------------------------- reporting
    def state(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "mode": "paper",
            "portfolio": self.portfolio.summary(self._marks),
            "marks": self._marks,
            "started_at": utcnow().isoformat(),
        }


__all__ = ["EngineConfig", "PaperTradingEngine", "CycleResult"]
