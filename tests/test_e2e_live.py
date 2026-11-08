"""End-to-end test against the REAL Coinbase public API (no keys, read-only).

This test is deliberately not mocked: it fetches live BTC-USD candles from
``api.exchange.coinbase.com``, validates them, computes indicators, asks the
reference strategy for a signal, pushes the order through the risk gate,
simulates a fill with fees and slippage, persists every row and reads the result
back with ``status``.

Two real paths are exercised:

1. the live paper loop (``PaperTradingEngine.run``) over real market data — an
   hour of a quiet market may legitimately end in ``no_signal``, so this asserts
   the loop completed and persisted its signal/decision rows, whatever the
   verdict;
2. a replay over the same real candles that finds the most recent bar where the
   strategy genuinely wanted to go long, and executes *that* through the gate —
   which is exactly what the live loop would have done had it been running.

Run only this one:  .venv/bin/python -m pytest -q -m live
"""

from __future__ import annotations

import json
from datetime import timezone

import pytest

from sentinel.config import load_fill_config, load_risk_config, load_settings, load_strategy_config
from sentinel.data.coinbase import CoinbaseAdapter
from sentinel.data.validation import validate_candles
from sentinel.db.repo import Repository
from sentinel.db.session import init_db, make_session_factory
from sentinel.engine.paper import PaperTradingEngine
from sentinel.logging_setup import configure_logging, new_run_id, set_run_id
from sentinel.risk import OrderIntent, RiskGate, build_risk_context
from sentinel.strategy import build_strategy
from sentinel.strategy.base import Side, StrategyContext

UTC = timezone.utc
SYMBOL = "BTC-USD"
GRANULARITY = 3600
LIVE_BARS = 200

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def live_ohlcv():
    with CoinbaseAdapter() as adapter:
        ohlcv = adapter.fetch_candles(SYMBOL, GRANULARITY, limit=LIVE_BARS)
    assert len(ohlcv) > 100, f"Coinbase returned only {len(ohlcv)} candles"
    validate_candles(ohlcv, load_settings().validation_config())
    return ohlcv


def _engine_config(settings, fill_config):
    from sentinel.engine.paper import EngineConfig

    return EngineConfig(
        initial_equity=settings.initial_equity,
        taker_fee_bps=fill_config.taker_fee_bps,
        slippage_bps=fill_config.slippage_bps,
        cycle_seconds=0.0,
        candle_window=max(settings.candles_per_fetch, 120),
        trading_mode="paper",
    )


def test_end_to_end_live_coinbase(tmp_path):
    settings = load_settings()
    risk_config = load_risk_config()
    strategy = build_strategy(load_strategy_config())
    fill_config = load_fill_config()
    run_id = new_run_id("e2e")
    set_run_id(run_id)
    configure_logging("INFO", log_file=str(tmp_path / "e2e.jsonl"))

    db_url = f"sqlite:///{tmp_path / 'e2e.db'}"
    engine_db = init_db(db_url)
    factory = make_session_factory(engine_db)
    repo = Repository(factory)

    adapter = CoinbaseAdapter()
    try:
        # 1. real candles, validated, stored
        ohlcv = adapter.fetch_candles(SYMBOL, GRANULARITY, limit=LIVE_BARS)
        report = validate_candles(ohlcv, settings.validation_config())
        assert report.ok
        inserted = repo.upsert_candles(ohlcv)
        assert inserted > 100
        stored = repo.load_candles(SYMBOL, GRANULARITY, limit=LIVE_BARS)
        assert len(stored) == inserted

        # 2. the live paper loop over real market data
        paper = PaperTradingEngine(
            adapter=adapter,
            strategy=strategy,
            risk_gate=RiskGate(risk_config),
            config=_engine_config(settings, fill_config),
            validation_config=settings.validation_config(),
            repository=repo,
            granularity=GRANULARITY,
            run_id=run_id,
        )
        results = paper.run([SYMBOL], cycles=1, sleep=0)
        assert len(results) == 1
        assert results[0].status in ("executed", "rejected", "no_signal", "skipped")
        assert results[0].status != "skipped", results[0].message

        # 3. replay the real candles to execute a genuine entry signal
        frame = strategy.prepare_with_params(stored.to_frame(), GRANULARITY)
        filled = None
        signals_seen = 0
        for index in range(max(len(frame) - 120, strategy.warmup_bars), len(frame)):
            bar_time = frame.index[index].to_pydatetime()
            held = paper.portfolio.open_qty(SYMBOL)
            context = StrategyContext(symbol=SYMBOL, frame=frame, index=index, position_qty=held, now=bar_time)
            signal = strategy.generate_signal(context)
            if signal.side is not Side.LONG:
                continue
            signals_seen += 1
            repo.save_signal(run_id, signal)
            intent = OrderIntent(
                symbol=SYMBOL, side="LONG", qty=0.0, price=signal.entry_reference,
                stop=signal.stop, take_profit=signal.take_profit,
                client_order_id=f"{run_id}-replay-{index}", order_type="market",
            )
            marks = dict(paper._marks)
            marks[SYMBOL] = signal.entry_reference
            verdict = paper.risk_gate.evaluate(
                build_risk_context(
                    intent=intent,
                    positions={s: p.qty for s, p in paper.portfolio.positions.items()},
                    marks=marks,
                    cash=paper.portfolio.cash,
                    equity=paper.portfolio.equity(marks),
                    age_seconds=0.0,
                    kill_switch=repo.kill_switch(),
                    day_start_equity=paper.portfolio.day_start_equity,
                    peak_equity=paper.portfolio.peak_equity,
                    now=bar_time,
                )
            )
            decision = repo.save_decision(
                run_id, verdict, symbol=SYMBOL, side="LONG",
                requested_qty=intent.qty, price=signal.entry_reference, ts=bar_time,
            )
            matched = verdict.approved
            if matched:
                filled = paper.execute_approved(intent, verdict.approved_qty, signal.entry_reference, bar_time, decision)
                break
        assert signals_seen >= 1, "the strategy found no long entry in the last 120 real hours"
        assert filled is not None, "a real entry signal was approved but no fill was persisted"

        # 4. everything is in the database and readable back
        status = repo.status(run_id)
        counts = status["counts"]
        assert counts["candles"] > 100
        assert counts["signals"] >= 1
        assert counts["decisions"] >= 1
        assert counts["orders"] >= 1
        assert counts["fills"] >= 1
        assert counts["positions"] >= 1
        assert counts["equity_snapshots"] >= 1
        assert status["latest_equity"]["equity"] > 0
        assert status["open_positions"], "the replay entry should leave an open position"

        # 5. the CLI's status view renders the same state as JSON
        summary = {
            "run_id": run_id,
            "counts": counts,
            "latest_equity": status["latest_equity"],
            "open_positions": status["open_positions"],
            "kill_switch": status["kill_switch"],
            "last_signal": status["latest_signals"][0] if status["latest_signals"] else None,
            "simulated_fill": filled.as_dict(),
            "rejections_by_reason": status["rejections_by_reason"],
        }
        print(json.dumps(summary, indent=2, default=str))
        assert summary["simulated_fill"]["fee"] > 0
    finally:
        adapter.close()

