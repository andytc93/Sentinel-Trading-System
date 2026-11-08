"""Run the frozen research grid over stored candles and print the distribution.

Reads candles from the database only — never the network — runs the same
``Backtester`` paper trading uses, and writes every record (including failures)
to JSON. The summary it prints is the table the study reports: for each symbol
and fee level, how many variants were positive, the median, the best and the
worst, plus the buy-and-hold benchmark on the same bars, same cost model and
same split.

Usage::

    python scripts/research_run.py --granularity 86400 --fees 40,60,80 \
        --folds 4 --test-bars 180 --prep-bars 730

    python scripts/research_run.py --table-only /srv/research_out/daily.json

Environment: ``SENTINEL_RESEARCH_OUT`` (default ``/srv/research_out``),
``SENTINEL_DATABASE_URL`` (default ``sqlite:////srv/research/sentinel.db``).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel.db.repo import build_repository  # noqa: E402
from sentinel.db.session import init_db, make_session_factory  # noqa: E402
from sentinel.research.candidates import CANDIDATES, FAMILY_COUNTS  # noqa: E402
from sentinel.research.sweep import (  # noqa: E402
    DEFAULT_INITIAL_EQUITY,
    DEFAULT_SLIPPAGE_BPS,
    FEE_LEVELS,
    run_sweep,
)

DEFAULT_DB = "sqlite:////srv/research/sentinel.db"
DEFAULT_OUT = "/srv/research_out"
BENCHMARKS = {"bh_capped", "bh_full"}


# ------------------------------------------------------------------ summaries
def distribution(records: list[dict[str, Any]], symbol: str, fee: float, exclude: set[str]) -> dict[str, Any]:
    """Distribution of full-series net return for one symbol and fee level."""
    rows = [
        r
        for r in records
        if r["tier"] == "full"
        and r["symbol"] == symbol
        and float(r["fee_bps"]) == float(fee)
        and r["candidate"] not in exclude
        and not r.get("error")
    ]
    values = [(r["candidate"], r["segments"]["full"]["net_return_pct"]) for r in rows]
    values.sort(key=lambda item: item[1])
    if not values:
        return {"symbol": symbol, "fee_bps": fee, "variants": 0}
    returns = [v for _, v in values]
    return {
        "symbol": symbol,
        "fee_bps": fee,
        "variants": len(values),
        "median": round(statistics.median(returns), 6),
        "mean": round(statistics.fmean(returns), 6),
        "best": round(values[-1][1], 6),
        "best_candidate": values[-1][0],
        "worst": round(values[0][1], 6),
        "worst_candidate": values[0][0],
        "positive": sum(1 for v in returns if v > 0),
        "negative": sum(1 for v in returns if v <= 0),
        "stdev": round(statistics.pstdev(returns), 6) if len(returns) > 1 else 0.0,
    }


def fold_summary(records: list[dict[str, Any]], symbol: str, fee: float, exclude: set[str]) -> dict[str, Any]:
    """Per-variant mean of fold OOS returns, and how many folds were positive."""
    by_variant: dict[str, list[float]] = {}
    for r in records:
        if (
            r["tier"] == "walk_forward"
            and r["symbol"] == symbol
            and float(r["fee_bps"]) == float(fee)
            and r["candidate"] not in exclude
            and not r.get("error")
        ):
            by_variant.setdefault(r["candidate"], []).append(r["segments"]["out_of_sample"]["net_return_pct"])
    if not by_variant:
        return {"symbol": symbol, "fee_bps": fee, "variants": 0}
    means = {name: statistics.fmean(values) for name, values in by_variant.items()}
    ordered = sorted(means.items(), key=lambda item: item[1])
    best_name = ordered[-1][0]
    return {
        "symbol": symbol,
        "fee_bps": fee,
        "variants": len(means),
        "median_of_means": round(statistics.median(list(means.values())), 6),
        "best_mean": round(ordered[-1][1], 6),
        "best_candidate": best_name,
        "best_fold_values": [round(v, 6) for v in by_variant[best_name]],
        "best_folds_positive": sum(1 for v in by_variant[best_name] if v > 0),
        "positive_means": sum(1 for v in means.values() if v > 0),
    }


def benchmark_rows(records: list[dict[str, Any]], symbol: str, fee: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for r in records:
        if (
            r["tier"] == "full"
            and r["symbol"] == symbol
            and float(r["fee_bps"]) == float(fee)
            and r["candidate"] in BENCHMARKS
            and not r.get("error")
        ):
            seg = r["segments"]
            out[r["candidate"]] = {
                "full_return_pct": seg["full"]["net_return_pct"],
                "full_drawdown_pct": seg["full"]["max_drawdown_pct"],
                "oos_return_pct": seg["out_of_sample"]["net_return_pct"],
                "oos_drawdown_pct": seg["out_of_sample"]["max_drawdown_pct"],
                "fills": seg["full"]["fills"],
                "fees_paid": seg["full"]["fees_paid"],
                "avg_exposure_pct": seg["full"]["avg_exposure_pct"],
            }
    return out


def print_tables(dump: dict[str, Any], exclude: set[str] | None = None) -> None:
    exclude = exclude if exclude is not None else {"bh_full"}
    records = dump["records"]
    meta = dump["meta"]
    symbols = meta["symbols"]
    fees = meta["fee_levels"]

    print(f"candidates={meta['candidates']} records={meta['records']} errors={meta['errors']} "
          f"fee_levels={fees} slippage={meta['slippage_bps']}bps")
    print()
    print("=== full series, net return %, costs included ===")
    print(f"{'symbol':<9}{'fee':>5}{'n':>4}{'median':>10}{'mean':>10}{'best':>10}{'worst':>10}{'>0':>5}  best_candidate")
    for symbol in symbols:
        for fee in fees:
            d = distribution(records, symbol, fee, exclude)
            if not d.get("variants"):
                print(f"{symbol:<9}{fee:>5.0f}{0:>4}  (no records)")
                continue
            print(
                f"{symbol:<9}{fee:>5.0f}{d['variants']:>4}{d['median']:>10.3f}{d['mean']:>10.3f}"
                f"{d['best']:>10.3f}{d['worst']:>10.3f}{d['positive']:>5}  {d['best_candidate']}"
            )
    print()
    print("=== walk-forward, out-of-sample only (base fee level) ===")
    print(f"{'symbol':<9}{'fee':>5}{'n':>4}{'median':>10}{'best':>10}{'folds>0':>9}  best_candidate  fold values")
    for symbol in symbols:
        for fee in fees:
            f = fold_summary(records, symbol, fee, exclude)
            if not f.get("variants"):
                continue
            print(
                f"{symbol:<9}{fee:>5.0f}{f['variants']:>4}{f['median_of_means']:>10.3f}{f['best_mean']:>10.3f}"
                f"{f['best_folds_positive']:>9}  {f['best_candidate']}  {f['best_fold_values']}"
            )
    print()
    print("=== buy-and-hold benchmark, same bars / same costs / same split ===")
    for symbol in symbols:
        for fee in fees:
            rows = benchmark_rows(records, symbol, fee)
            for name, row in rows.items():
                print(
                    f"{symbol:<9}{fee:>5.0f}  {name:<10} full {row['full_return_pct']:>9.3f}%  "
                    f"dd {row['full_drawdown_pct']:>6.2f}%  oos {row['oos_return_pct']:>8.3f}%  "
                    f"fills {row['fills']:>3}  fees {row['fees_paid']:>9.2f}  exposure {row['avg_exposure_pct']:>6.2f}%"
                )
    print()


# ---------------------------------------------------------------------- main
def load_series(database_url: str, symbols: list[str], granularity: int):
    engine = init_db(database_url)
    repo = build_repository(make_session_factory(engine))
    series = {}
    coverage = {}
    for symbol in symbols:
        ohlcv = repo.load_candles(symbol, granularity)
        if len(ohlcv) == 0:
            raise SystemExit(f"no stored candles for {symbol} @ {granularity}s in {database_url}")
        series[symbol] = ohlcv
        coverage[symbol] = {
            "granularity": granularity,
            "bars": len(ohlcv),
            "first": ohlcv.first.time.isoformat(),
            "last": ohlcv.last.time.isoformat(),
        }
    return series, coverage


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", default="BTC-USD,ETH-USD")
    parser.add_argument("--granularity", type=int, default=86400)
    parser.add_argument("--fees", default=",".join(str(int(f)) for f in FEE_LEVELS))
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--test-bars", type=int, default=180)
    parser.add_argument("--prep-bars", type=int, default=730)
    parser.add_argument("--initial-equity", type=float, default=DEFAULT_INITIAL_EQUITY)
    parser.add_argument("--slippage-bps", type=float, default=DEFAULT_SLIPPAGE_BPS)
    parser.add_argument("--no-walk-forward", action="store_true")
    parser.add_argument("--database-url", default=os.environ.get("SENTINEL_DATABASE_URL", DEFAULT_DB))
    parser.add_argument("--out-dir", default=os.environ.get("SENTINEL_RESEARCH_OUT", DEFAULT_OUT))
    parser.add_argument("--tag", default="daily")
    parser.add_argument("--table-only", default=None, help="reprint tables from an existing dump")
    args = parser.parse_args(argv)

    if args.table_only:
        dump = json.loads(Path(args.table_only).read_text())
        print_tables(dump)
        return 0

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    fees = [float(f) for f in args.fees.split(",") if f.strip()]
    series, coverage = load_series(args.database_url, symbols, args.granularity)

    started = time.time()

    def progress(done: int, total: int, symbol: str, fee: float) -> None:
        print(f"  [{done}/{total}] {symbol} {fee:.0f}bps ({time.time() - started:.0f}s)", flush=True)

    dump = run_sweep(
        CANDIDATES,
        series,
        fee_levels=fees,
        slippage_bps=args.slippage_bps,
        initial_equity=args.initial_equity,
        folds=args.folds,
        test_bars=args.test_bars,
        prep_bars=args.prep_bars,
        walk_forward=not args.no_walk_forward,
        progress=progress,
    )
    dump["meta"]["coverage"] = coverage
    dump["meta"]["family_counts"] = FAMILY_COUNTS
    dump["meta"]["elapsed_seconds"] = round(time.time() - started, 1)
    dump["meta"]["database_url"] = args.database_url

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.tag}.json"
    out_path.write_text(json.dumps(dump, indent=2) + "\n")

    print()
    print_tables(dump)
    print(f"wrote {out_path}  ({dump['meta']['records']} records, {dump['meta']['errors']} errors, "
          f"{dump['meta']['elapsed_seconds']}s)")
    for record in dump["records"]:
        if record.get("error"):
            print(f"  ERROR {record['candidate']} {record['symbol']} {record['fee_bps']}bps "
                  f"tier={record['tier']} fold={record['fold']}: {record['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
