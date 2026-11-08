"""Command-line interface: ``python -m sentinel.cli <command>``.

Commands
--------
``init-db``        create tables (additive; never drops) and seed the kill switch
``fetch``          pull real Coinbase candles, validate them and store them
``backtest``       run the strategy with the real risk gate over stored candles
``paper --cycles N`` run the live-ish paper loop over real market data
``tick``           run exactly ONE paper cycle — the n8n scheduling hook
``status``         print the current risk/portfolio/DB state as JSON
``kill-switch``    ``on`` / ``off`` — the global stop, stored in the database

Every command exits non-zero on a hard failure, and no command can place a real
order: this package contains no credentialed transport at all.

The CLI is also the only place where *display* components are wired: the optional
Telegram notifier (outbound, disabled by default) and the explain-only Ollama
adapter. Both are consulted **after** the risk gate has already produced a
verdict, neither is imported by ``risk``/``engine``/``strategy``/``data``, and
neither can influence whether an order is placed or how big it is.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from .alerts import TelegramAlerter, build_alerter
from .config import (
    build_engine_config,
    config_dir,
    load_fill_config,
    load_risk_config,
    load_settings,
    load_strategy_config,
)
from .data.coinbase import CoinbaseAdapter
from .data.validation import DataValidationError, validate_candles
from .db.repo import Repository
from .db.session import init_db, make_engine, make_session_factory, resolve_database_url
from .engine.backtest import Backtester
from .engine.paper import PaperTradingEngine
from .errors import SentinelError
from .llm import ExplanationRequest, build_explainer, describe_decision
from .logging_setup import configure_logging, get_logger, log_event, new_run_id, set_run_id
from .risk import RiskGate
from .safety import assert_no_live_credentials, assert_paper_mode
from .strategy import build_strategy

#: Reason codes that deserve their own notification, not the generic one.
KILL_SWITCH_REASON = "KILL_SWITCH_ENGAGED"
DAILY_LOSS_REASON = "DAILY_LOSS_LIMIT_HIT"



# --------------------------------------------------------------------- helpers
def _bootstrap(args: argparse.Namespace) -> dict[str, Any]:
    settings = load_settings(getattr(args, "settings", None))
    assert_paper_mode(settings.trading_mode)
    assert_no_live_credentials()
    log_file = settings.log_file
    if log_file and not Path(log_file).is_absolute():
        log_file = str(Path("/srv/sentinel-trading") / log_file)
    configure_logging(settings.log_level, log_file=log_file)
    logger = get_logger("sentinel.cli")
    risk_config = load_risk_config(getattr(args, "risk_config", None))
    strategy_config = load_strategy_config(getattr(args, "strategy_config", None))
    fill_config = load_fill_config(getattr(args, "risk_config", None))
    return {
        "settings": settings,
        "risk_config": risk_config,
        "strategy_config": strategy_config,
        "fill_config": fill_config,
        "logger": logger,
    }


def _repository(db_url: str | None, logger: Any) -> tuple[Repository, Any]:
    url = resolve_database_url(db_url)
    engine = init_db(url)
    factory = make_session_factory(engine)
    return Repository(factory, logger=logger), factory


def _symbols(args: argparse.Namespace, settings: Any) -> list[str]:
    if getattr(args, "symbol", None):
        return [args.symbol]
    return list(settings.symbols)


# -------------------------------------------------------------------- commands
def cmd_init_db(args: argparse.Namespace) -> int:
    ctx = _bootstrap(args)
    url = resolve_database_url(args.database_url or ctx["settings"].database_url)
    engine = init_db(url)
    with engine.connect() as connection:
        tables = sorted(engine.dialect.get_table_names(connection))
    payload = {
        "status": "ok",
        "database_url": url,
        "dialect": engine.dialect.name,
        "tables": tables,
        "trading_mode": ctx["settings"].trading_mode,
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    ctx = _bootstrap(args)
    settings = ctx["settings"]
    logger = ctx["logger"]
    repo, _ = _repository(args.database_url or settings.database_url, logger)
    run_id = new_run_id("fetch")
    set_run_id(run_id)
    repo.ensure_run(
        run_id=run_id,
        kind="fetch",
        mode="paper",
        symbols=_symbols(args, settings),
        strategy=None,
        config={"granularity": args.granularity or settings.granularity},
    )
    summary: dict[str, Any] = {"status": "ok", "symbols": {}}
    failures = 0
    with CoinbaseAdapter() as adapter:
        for symbol in _symbols(args, settings):
            granularity = args.granularity or settings.granularity
            limit = args.limit or settings.candles_per_fetch
            try:
                ohlcv = adapter.fetch_candles(symbol, granularity, limit=limit)
                report = validate_candles(ohlcv, settings.validation_config())
            except DataValidationError as exc:
                failures += 1
                summary["symbols"][symbol] = {"status": "rejected", "reason_code": exc.reason_code.value, "message": str(exc)}
                log_event(logger, "fetch_rejected", level=40, symbol=symbol, reason_code=exc.reason_code.value, message=str(exc))
                continue
            except SentinelError as exc:
                failures += 1
                summary["symbols"][symbol] = {"status": "failed", "message": str(exc)}
                log_event(logger, "fetch_failed", level=40, symbol=symbol, error=str(exc))
                continue
            inserted = repo.upsert_candles(ohlcv)
            summary["symbols"][symbol] = {
                "status": "ok",
                "candles_fetched": len(ohlcv),
                "candles_inserted": inserted,
                "first": report.first_time.isoformat() if report.first_time else None,
                "last": report.last_time.isoformat() if report.last_time else None,
                "age_seconds": round(report.age_seconds or 0.0, 1),
                "missing_bars": report.missing_bars,
                "suspicious": report.suspicious,
                "last_close": ohlcv.last.close if ohlcv.last else None,
            }
            log_event(logger, "fetch_ok", symbol=symbol, candles=len(ohlcv), inserted=inserted)
    summary["total_candles_in_db"] = repo.candle_count()
    repo.finish_run(run_id, note=f"fetched {summary['total_candles_in_db']} candles total in db")
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


def cmd_backtest(args: argparse.Namespace) -> int:
    ctx = _bootstrap(args)
    settings = ctx["settings"]
    logger = ctx["logger"]
    repo, _ = _repository(args.database_url or settings.database_url, logger)
    run_id = new_run_id("backtest")
    set_run_id(run_id)
    strategy = build_strategy(ctx["strategy_config"])
    risk_gate = RiskGate(ctx["risk_config"])
    engine_config = build_engine_config(settings, ctx["fill_config"])
    backtester = Backtester(
        strategy=strategy,
        risk_gate=risk_gate,
        engine_config=engine_config,
        split_fraction=args.split or settings.backtest_split_fraction,
        repository=repo,
        run_id=run_id,
        logger=logger,
        granularity=args.granularity or settings.granularity,
    )
    out: dict[str, Any] = {"status": "ok", "run_id": run_id, "symbols": {}}
    exit_code = 0
    with CoinbaseAdapter() as adapter:
        for symbol in _symbols(args, settings):
            granularity = args.granularity or settings.granularity
            limit = args.limit or settings.candles_per_fetch
            stored = repo.load_candles(symbol, granularity, limit=limit)
            source = "database"
            if len(stored) < settings.min_candles and not args.no_fetch:
                try:
                    fresh = adapter.fetch_candles(symbol, granularity, limit=limit)
                    validate_candles(fresh, settings.validation_config())
                    repo.upsert_candles(fresh)
                    stored = repo.load_candles(symbol, granularity, limit=limit)
                    source = "coinbase (fetched now)"
                except SentinelError as exc:
                    out["symbols"][symbol] = {"status": "failed", "message": str(exc)}
                    log_event(logger, "backtest_data_failed", level=40, symbol=symbol, error=str(exc))
                    exit_code = 1
                    continue
            if len(stored) < settings.min_candles:
                out["symbols"][symbol] = {
                    "status": "failed",
                    "message": f"only {len(stored)} candles available, need {settings.min_candles}",
                }
                exit_code = 1
                continue
            result = backtester.run(stored, symbol=symbol)
            repo.ensure_run(
                run_id=run_id, kind="backtest", mode="paper", symbols=[symbol],
                strategy=strategy.name,
                config={"risk": ctx["risk_config"].as_dict(), "strategy": strategy.to_config(), "granularity": granularity},
            )
            for label in ("in_sample", "out_of_sample", "full"):
                repo.save_backtest_metrics(run_id, getattr(result, label), symbol=symbol, granularity=granularity)
            for point in result.equity_curve:
                from .engine.portfolio import EquityPoint
                from datetime import datetime, timezone

                repo.save_equity(
                    run_id,
                    EquityPoint(
                        ts=datetime.fromisoformat(point["ts"]),
                        equity=point["equity"],
                        cash=point["cash"],
                        positions_value=point["positions_value"],
                        realized_pnl=0.0,
                        unrealized_pnl=0.0,
                        peak_equity=point["equity"],
                        drawdown_pct=point["drawdown_pct"],
                    ),
                    label="full",
                )
            out["symbols"][symbol] = {
                "status": "ok",
                "data_source": source,
                "bars": len(stored),
                **{k: v for k, v in result.as_dict().items() if k not in ("symbol", "granularity")},
            }
    repo.finish_run(run_id, note="backtest complete")
    print(json.dumps(out, indent=2))
    return exit_code


def cmd_paper(args: argparse.Namespace) -> int:
    ctx = _bootstrap(args)
    settings = ctx["settings"]
    logger = ctx["logger"]
    repo, _ = _repository(args.database_url or settings.database_url, logger)
    run_id = new_run_id("paper")
    set_run_id(run_id)
    strategy = build_strategy(ctx["strategy_config"])
    risk_gate = RiskGate(ctx["risk_config"])
    engine_config = build_engine_config(settings, ctx["fill_config"])
    engine = PaperTradingEngine(
        adapter=CoinbaseAdapter(),
        strategy=strategy,
        risk_gate=risk_gate,
        config=engine_config,
        validation_config=settings.validation_config(),
        repository=repo,
        granularity=args.granularity or settings.granularity,
        run_id=run_id,
        logger=logger,
    )
    symbols = _symbols(args, settings)
    cycles = args.cycles
    exit_code = 0
    if args.replay:
        # Catch-up replay over freshly fetched real candles: re-evaluates the
        # newest bars and executes the most recent entry the gate approves.
        engine.symbols = symbols
        engine.start()
        results = []
        for symbol in symbols:
            try:
                with CoinbaseAdapter() as adapter:
                    ohlcv = adapter.fetch_candles(symbol, engine.granularity, limit=engine.config.candle_window)
                report = validate_candles(ohlcv, settings.validation_config())
                repo.upsert_candles(ohlcv)
                result = engine.run_replay(ohlcv, symbol, lookback=args.replay)
            except SentinelError as exc:
                result = type("R", (), {"as_dict": lambda self, e=exc, s=symbol: {
                    "symbol": s, "status": "failed", "reason_code": type(e).__name__, "message": str(e)}})()
                exit_code = 1
            results.append(result)
            log_event(logger, "replay_result", run_id=run_id, **result.as_dict())
        engine.finish(note=f"replay of last {args.replay} bars over {', '.join(symbols)}")
    else:
        results = engine.run(symbols, cycles=cycles, sleep=args.sleep)
    summary = {
        "status": "ok" if exit_code == 0 else "partial",
        "run_id": run_id,
        "mode": "paper",
        "cycles": cycles,
        "replay_lookback": args.replay,
        "symbols": symbols,
        "results": [r.as_dict() for r in results],
        "portfolio": engine.portfolio.summary(engine._marks),
        "decisions": {
            "executed": sum(1 for r in results if r.status == "executed"),
            "rejected": sum(1 for r in results if r.status == "rejected"),
            "no_signal": sum(1 for r in results if r.status == "no_signal"),
            "skipped": sum(1 for r in results if r.status == "skipped"),
        },
    }
    print(json.dumps(summary, indent=2))
    if exit_code:
        return exit_code
    hard_failure = all(r.status in ("skipped", "failed") for r in results) and bool(results)
    return 1 if hard_failure else 0


def cmd_tick(args: argparse.Namespace) -> int:
    """One paper cycle, no sleeping — the hook an n8n Schedule Trigger calls.

    Notification and explanation wiring lives *here*, after the risk gate has
    already produced a verdict. Neither can approve, size, block or alter a
    trade: the notifier sends prose about the past, the explainer returns prose
    about the past, and both degrade to a no-op when unconfigured.
    """
    ctx = _bootstrap(args)
    settings = ctx["settings"]
    logger = ctx["logger"]
    repo, _ = _repository(args.database_url or settings.database_url, logger)
    run_id = new_run_id("tick")
    set_run_id(run_id)
    strategy = build_strategy(ctx["strategy_config"])
    risk_gate = RiskGate(ctx["risk_config"])
    engine_config = build_engine_config(settings, ctx["fill_config"])
    engine = PaperTradingEngine(
        adapter=CoinbaseAdapter(),
        strategy=strategy,
        risk_gate=risk_gate,
        config=engine_config,
        validation_config=settings.validation_config(),
        repository=repo,
        granularity=args.granularity or settings.granularity,
        run_id=run_id,
        logger=logger,
    )
    symbols = _symbols(args, settings)
    alerter: TelegramAlerter = build_alerter(logger=logger)
    explainer = build_explainer()

    startup = alerter.alert_startup(
        {
            "run_id": run_id,
            "trading_mode": settings.trading_mode,
            "symbols": ", ".join(symbols),
            "strategy": getattr(strategy, "name", "unknown"),
            "database": "sqlite" if resolve_database_url(settings.database_url).startswith("sqlite") else "postgres",
            "kill_switch": "engaged" if repo.kill_switch() else "off",
        }
    )
    log_event(logger, "tick_start", run_id=run_id, symbols=symbols, alerts=startup.as_dict())

    results = engine.run(symbols, cycles=1, sleep=0.0)

    notifications: list[dict[str, Any]] = []
    seen_events: set[str] = set()
    for result in results:
        if result.status != "rejected" or not result.reason_code:
            continue
        info = {
            "symbol": result.symbol,
            "side": result.signal.side.value if result.signal else None,
            "reason_code": result.reason_code,
            "message": result.message,
            "run_id": run_id,
            "equity": result.equity,
        }
        if result.reason_code == KILL_SWITCH_REASON:
            if "kill_switch" in seen_events:
                continue
            seen_events.add("kill_switch")
            notifications.append(alerter.alert_kill_switch({"engaged": True, "note": result.message, "run_id": run_id}).as_dict())
        elif result.reason_code == DAILY_LOSS_REASON:
            if "daily_loss" in seen_events:
                continue
            seen_events.add("daily_loss")
            notifications.append(
                alerter.alert_daily_loss(
                    {
                        **info,
                        "limit_pct": ctx["risk_config"].daily_loss_limit_pct,
                    }
                ).as_dict()
            )
        else:
            notifications.append(alerter.alert_risk_rejection(info).as_dict())

    explanation = _tick_explanation(explainer, results)
    log_event(
        logger,
        "tick_finished",
        run_id=run_id,
        executed=sum(1 for r in results if r.status == "executed"),
        rejected=sum(1 for r in results if r.status == "rejected"),
        explanation_available=explanation["available"],
    )

    payload = {
        "status": "ok",
        "command": "tick",
        "run_id": run_id,
        "mode": "paper",
        "cycles": 1,
        "symbols": symbols,
        "results": [r.as_dict() for r in results],
        "portfolio": engine.portfolio.summary(engine._marks),
        "decisions": {
            "executed": sum(1 for r in results if r.status == "executed"),
            "rejected": sum(1 for r in results if r.status == "rejected"),
            "no_signal": sum(1 for r in results if r.status == "no_signal"),
            "skipped": sum(1 for r in results if r.status == "skipped"),
        },
        "alerts": notifications,
        "explanation": explanation,
        "next": "read-only dashboard: python -m sentinel.web (127.0.0.1:8010)",
    }
    print(json.dumps(payload, indent=2, default=str))
    hard_failure = all(r.status in ("skipped", "failed") for r in results) and bool(results)
    return 1 if hard_failure else 0


def _tick_explanation(explainer: Any, results: Sequence[Any]) -> dict[str, Any]:
    """Prose about the newest verdict, or an explicit "unavailable" state."""
    for result in reversed(list(results)):
        if result.verdict is None and not result.reason_code:
            continue
        request = ExplanationRequest(
            symbol=result.symbol,
            side=result.signal.side.value if result.signal else "FLAT",
            rationale=result.message or "risk gate verdict",
            reason_code=result.reason_code
            or getattr(getattr(result.verdict, "reason", None), "value", None),
            indicators=getattr(result.signal, "indicators", None) if result.signal else None,
            equity=result.equity,
            extra={"status": result.status},
        )
        return describe_decision(explainer, request)
    return {
        "available": False,
        "text": None,
        "backend": getattr(explainer, "name", "unknown"),
        "unavailable_reason": "no verdict was produced this cycle",
    }


def cmd_status(args: argparse.Namespace) -> int:
    ctx = _bootstrap(args)
    logger = ctx["logger"]
    repo, _ = _repository(args.database_url or ctx["settings"].database_url, logger)
    payload = repo.status(getattr(args, "run_id", None))
    payload["database_url"] = resolve_database_url(args.database_url or ctx["settings"].database_url)
    payload["trading_mode"] = ctx["settings"].trading_mode
    payload["risk_limits"] = ctx["risk_config"].as_dict()
    payload["fees"] = asdict(ctx["fill_config"])
    print(json.dumps(payload, indent=2, default=str))
    return 0


def cmd_kill_switch(args: argparse.Namespace) -> int:
    ctx = _bootstrap(args)
    logger = ctx["logger"]
    repo, _ = _repository(args.database_url or ctx["settings"].database_url, logger)
    engaged = args.state == "on"
    payload = repo.set_kill_switch(engaged, note=args.note or f"kill switch turned {args.state} via CLI")
    log_event(logger, "kill_switch_changed", engaged=engaged, note=payload.get("note"))
    # Notify after the switch has already moved: an alert can never decide this.
    alerter = build_alerter(logger=logger)
    notification = alerter.alert_kill_switch(
        {"engaged": engaged, "note": payload.get("note")}
    )
    print(json.dumps({"status": "ok", "kill_switch": payload, "alert": notification.as_dict()}, indent=2))
    return 0


# ----------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sentinel.cli",
        description="Sentinel Trading Systems — paper-trading-only crypto research engine.",
    )
    parser.add_argument("--settings", help="path to settings.yaml (default: config/settings.yaml)")
    parser.add_argument("--risk-config", help="path to risk.yaml (default: config/risk.yaml)")
    parser.add_argument("--strategy-config", help="path to strategy.yaml (default: config/strategy.yaml)")
    parser.add_argument("--database-url", help="override DATABASE_URL / settings.database_url")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p = subparsers.add_parser("init-db", help="create tables and seed the kill switch")
    p.set_defaults(func=cmd_init_db)

    p = subparsers.add_parser("fetch", help="fetch real Coinbase candles into the database")
    p.add_argument("--symbol", help="single pair, e.g. BTC-USD (default: all configured symbols)")
    p.add_argument("--granularity", type=int, help="bar size in seconds (60/300/900/3600/21600/86400)")
    p.add_argument("--limit", type=int, help="number of candles to fetch (default: settings.candles_per_fetch)")
    p.set_defaults(func=cmd_fetch)

    p = subparsers.add_parser("backtest", help="backtest the strategy over stored/real candles")
    p.add_argument("--symbol", help="single pair, e.g. BTC-USD")
    p.add_argument("--granularity", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--split", type=float, help="in-sample fraction, default 0.7")
    p.add_argument("--no-fetch", action="store_true", help="never hit the network; use stored candles only")
    p.set_defaults(func=cmd_backtest)

    p = subparsers.add_parser("paper", help="run the paper-trading loop over real market data")
    p.add_argument("--cycles", type=int, default=1, help="how many full passes over the symbols")
    p.add_argument("--symbol", help="single pair, e.g. BTC-USD")
    p.add_argument("--granularity", type=int)
    p.add_argument("--sleep", type=float, default=None, help="seconds between cycles (default: settings.cycle_seconds)")
    p.add_argument(
        "--replay",
        type=int,
        default=0,
        metavar="BARS",
        help=(
            "catch-up mode: re-evaluate the newest BARS of freshly fetched candles and "
            "execute the most recent entry the risk gate approves (fills are priced at "
            "that historical bar's close and stamped with its time)"
        ),
    )
    p.set_defaults(func=cmd_paper)

    p = subparsers.add_parser(
        "tick",
        help="run exactly ONE paper cycle, no sleeping — the n8n Schedule Trigger hook",
    )
    p.add_argument("--symbol", help="single pair, e.g. BTC-USD (default: all configured symbols)")
    p.add_argument("--granularity", type=int)
    p.set_defaults(func=cmd_tick)

    p = subparsers.add_parser("status", help="print risk, portfolio and database state as JSON")

    p.add_argument("--run-id", help="inspect a specific run instead of the latest")
    p.set_defaults(func=cmd_status)

    p = subparsers.add_parser("kill-switch", help="engage or release the global kill switch")
    p.add_argument("state", choices=["on", "off"])
    p.add_argument("--note", help="free-text note stored with the change")
    p.set_defaults(func=cmd_kill_switch)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except SentinelError as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__, "message": str(exc)}, indent=2))
        return 2
    except KeyboardInterrupt:  # pragma: no cover
        print(json.dumps({"status": "interrupted"}, indent=2))
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
