"""Prove the buy-and-hold benchmark end to end, at 40 / 60 / 80 bps taker fees.

The benchmark recorded ZERO rows in every earlier run. The cause was arithmetic,
not modelling: a full-equity buy sized as ``equity / price`` cannot afford its
own taker fee and slippage, so the portfolio refused the fill with
``OrderError: insufficient cash for simulated buy: need 10050.04, have
10000.00`` and the run produced no trades at all. ``BuyAndHoldStrategy`` is
marked ``all_in``, so the engine asks
:meth:`sentinel.engine.fills.FillModel.affordable_qty` for a quantity whose total
cost — notional + slippage + fee — fits inside cash.

This script runs the real stored BTC-USD *daily* series through the same
``Backtester`` paper trading uses, and prints what came out: fills executed, the
entry price, final equity, total return and fees paid. It also writes the
metrics into the database so "records exist" is checkable with a query rather
than taken on trust.

Usage::

    python scripts/demo_buy_and_hold.py [--symbol BTC-USD] [--granularity 86400]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel.db.repo import build_repository  # noqa: E402
from sentinel.db.session import init_db, make_session_factory  # noqa: E402
from sentinel.engine.backtest import Backtester  # noqa: E402
from sentinel.engine.paper import EngineConfig  # noqa: E402
from sentinel.risk import RiskGate  # noqa: E402
from sentinel.strategy.buy_and_hold import BuyAndHoldStrategy, benchmark_risk_config  # noqa: E402

DEFAULT_DB = "sqlite:////srv/research/sentinel.db"
FEE_LEVELS = (40.0, 60.0, 80.0)
SLIPPAGE_BPS = 10.0
INITIAL_EQUITY = 10_000.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the buy-and-hold benchmark and print its records.")
    parser.add_argument("--symbol", default="BTC-USD")
    parser.add_argument("--granularity", type=int, default=86400)
    parser.add_argument("--database-url", default=DEFAULT_DB)
    parser.add_argument("--out", default="/srv/research_out/bh_full_demo.json")
    args = parser.parse_args(argv)

    engine = init_db(args.database_url)
    repo = build_repository(make_session_factory(engine))
    ohlcv = repo.load_candles(args.symbol, args.granularity)
    if len(ohlcv) == 0:
        print(f"no stored candles for {args.symbol} @ {args.granularity}s — fetch them first", file=sys.stderr)
        return 2

    print(f"series      : {args.symbol} {args.granularity}s, {len(ohlcv)} bars "
          f"from {ohlcv.first.time.isoformat()} to {ohlcv.last.time.isoformat()}")
    print(f"account     : {INITIAL_EQUITY:.2f} USD, buy once at the first evaluated bar, never exit")
    print(f"split       : time-based 70/30 (out-of-sample is the last 30% of bars)")
    print()

    summary = []
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for fee_bps in FEE_LEVELS:
        # One run id per invocation so repeated demos append rather than
        # overwrite, and the row count printed below belongs to this run alone.
        run_id = f"bh-demo-{int(fee_bps)}bps-{stamp}"
        config = EngineConfig(
            initial_equity=INITIAL_EQUITY, taker_fee_bps=fee_bps, slippage_bps=SLIPPAGE_BPS
        )
        backtester = Backtester(
            strategy=BuyAndHoldStrategy(),
            risk_gate=RiskGate(benchmark_risk_config()),
            engine_config=config,
            split_fraction=0.7,
            repository=repo,
            run_id=run_id,
            granularity=args.granularity,
        )
        repo.ensure_run(
            run_id=run_id, kind="backtest", mode="paper", symbols=[args.symbol],
            strategy="buy_and_hold",
            config={"engine": {"initial_equity": INITIAL_EQUITY, "taker_fee_bps": fee_bps,
                               "slippage_bps": SLIPPAGE_BPS}, "benchmark": True},
        )
        result = backtester.run(ohlcv, symbol=args.symbol)
        for label in ("in_sample", "out_of_sample", "full"):
            repo.save_backtest_metrics(run_id, getattr(result, label), symbol=args.symbol,
                                       granularity=args.granularity)
        repo.finish_run(run_id, note=f"buy-and-hold benchmark at {fee_bps:.0f} bps")

        buys = [t for t in result.trades if t["side"] == "BUY"]
        sells = [t for t in result.trades if t["side"] == "SELL"]
        entry = buys[0] if buys else None
        row = {
            "fee_bps": fee_bps,
            "slippage_bps": SLIPPAGE_BPS,
            "run_id": run_id,
            "bars": result.full.bars,
            "fills": len(result.trades),
            "buys": len(buys),
            "sells": len(sells),
            "entry_time": entry["ts"] if entry else None,
            "entry_price": entry["price"] if entry else None,
            "entry_qty": entry["qty"] if entry else None,
            "entry_notional": round(entry["qty"] * entry["price"], 8) if entry else None,
            "entry_fee": entry["fee"] if entry else None,
            "final_equity": result.full.final_equity,
            "total_return_pct": result.full.total_return_pct,
            "max_drawdown_pct": result.full.max_drawdown_pct,
            "fees_paid": result.full.fees_paid,
            "oos_return_pct": result.out_of_sample.total_return_pct,
            "rejections": result.rejections,
        }
        summary.append(row)

        print(f"=== {fee_bps:.0f} bps taker + {SLIPPAGE_BPS:.0f} bps slippage ===")
        if entry is None:
            print("  !! NO FILLS RECORDED (this is the failure mode being fixed)")
        else:
            print(f"  fills executed : {len(result.trades)} (buys {len(buys)}, sells {len(sells)})")
            print(f"  entry          : {entry['ts']}  price {entry['price']:.2f}  "
                  f"qty {entry['qty']:.8f}  notional {entry['qty'] * entry['price']:.2f}")
            print(f"  entry fee      : {entry['fee']:.4f}")
            print(f"  final equity   : {result.full.final_equity:.2f} "
                  f"(start {INITIAL_EQUITY:.2f})")
            print(f"  total return   : {result.full.total_return_pct:.4f} %  "
                  f"(out-of-sample {result.out_of_sample.total_return_pct:.4f} %)")
            print(f"  fees paid      : {result.full.fees_paid:.4f}")
            print(f"  max drawdown   : {result.full.max_drawdown_pct:.2f} %")
        print(f"  rejections     : {result.rejections or '{}'}")
        print()

    # Records actually in the database, not just in this process.
    print("=== database rows written (this run only) ===")
    from sqlalchemy import text

    with engine.connect() as connection:
        for row in summary:
            count = connection.execute(
                text("select count(*) from backtest_results where run_id = :run_id"),
                {"run_id": row["run_id"]},
            ).scalar_one()
            print(f"  {row['run_id']:<34} backtest_results rows={count}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {
            "symbol": args.symbol,
            "granularity": args.granularity,
            "bars": len(ohlcv),
            "first": ohlcv.first.time.isoformat(),
            "last": ohlcv.last.time.isoformat(),
            "initial_equity": INITIAL_EQUITY,
            "slippage_bps": SLIPPAGE_BPS,
            "results": summary,
        },
        indent=2,
    ) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
