"""Print the research tables from a stored sweep dump, including the gate check.

Nothing here re-runs a backtest: it reads the JSON the runner wrote, so every
number in a report can be traced to a record. The one thing it holds as data is
the **published** daily 40 bps table from ``TASK3_REPORT.md`` §R4, because the
gate is "does the rebuilt harness reproduce it" and that comparison has to be
made against the published figures verbatim.

Usage::

    python scripts/research_tables.py /srv/research_out/daily_full.json
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

#: TASK3_REPORT.md §R4 — 3,223 daily bars, 2018-01-01 .. 2026-10-28, 40 bps.
PUBLISHED_DAILY_40 = {
    "BTC-USD": {"variants": 45, "median": 0.229, "best": 50.051, "best_candidate": "tm_default",
                "worst": -20.585, "positive": 23},
    "ETH-USD": {"variants": 45, "median": 4.177, "best": 133.296, "best_candidate": "dc_e96_x48_cd24_s2_r0",
                "worst": -18.525, "positive": 29},
}

BENCHMARKS = {"bh_capped", "bh_full"}


def _full_records(dump: dict[str, Any], exclude: set[str]) -> list[dict[str, Any]]:
    return [
        r for r in dump["records"]
        if r["tier"] == "full" and not r.get("error") and r["candidate"] not in exclude
    ]


def distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = sorted((r["segments"]["full"]["net_return_pct"], r["candidate"]) for r in rows)
    returns = [v for v, _ in values]
    return {
        "variants": len(values),
        "median": statistics.median(returns),
        "mean": statistics.fmean(returns),
        "best": values[-1][0],
        "best_candidate": values[-1][1],
        "worst": values[0][0],
        "worst_candidate": values[0][1],
        "positive": sum(1 for v in returns if v > 0),
    }


def dump_frequency(dump: dict[str, Any]) -> int | None:
    """Bar granularity in seconds, read from the dump's coverage (None if unknown)."""
    values = {
        int(c["granularity"]) for c in dump["meta"].get("coverage", {}).values()
        if c.get("granularity") is not None
    }
    return values.pop() if len(values) == 1 else None


def _frequency_label(granularity: int | None) -> str:
    return {86400: "daily", 3600: "hourly", 900: "15m", 60: "1m"}.get(granularity or -1, f"{granularity}s")


def gate_table(dump: dict[str, Any], frequency: int | None = None) -> None:
    """Compare against the published DAILY table — only meaningful for a daily dump."""
    if frequency is None:
        frequency = dump_frequency(dump)
    if frequency != 86400:
        print(f"=== GATE: skipped — this dump is {_frequency_label(frequency)}, not daily; "
              f"the published table it would compare against is the 3,223-bar daily 40 bps run ===\n")
        return
    rows = _full_records(dump, exclude={"bh_full"})
    print("=== GATE: published daily 40 bps table vs this rebuild (45 variants, bh_full excluded) ===")
    print(f"{'symbol':<9}{'source':<10}{'n':>4}{'median':>10}{'best':>10}{'worst':>10}{'>0':>5}  best_candidate")
    for symbol, published in PUBLISHED_DAILY_40.items():
        rebuilt = distribution([r for r in rows if r["symbol"] == symbol and float(r["fee_bps"]) == 40.0])
        print(f"{symbol:<9}{'published':<10}{published['variants']:>4}{published['median']:>10.3f}"
              f"{published['best']:>10.3f}{published['worst']:>10.3f}{published['positive']:>5}  {published['best_candidate']}")
        print(f"{'':<9}{'rebuilt':<10}{rebuilt['variants']:>4}{rebuilt['median']:>10.3f}"
              f"{rebuilt['best']:>10.3f}{rebuilt['worst']:>10.3f}{rebuilt['positive']:>5}  {rebuilt['best_candidate']}")
        print(f"{'':<9}{'delta':<10}{'':>4}{rebuilt['median'] - published['median']:>+10.3f}"
              f"{rebuilt['best'] - published['best']:>+10.3f}{rebuilt['worst'] - published['worst']:>+10.3f}"
              f"{rebuilt['positive'] - published['positive']:>+5}")
    print()


def sweep_table(dump: dict[str, Any], frequency: int | None = None) -> None:
    rows = _full_records(dump, exclude={"bh_full"})
    fees = sorted({float(r["fee_bps"]) for r in rows})
    label = "daily" if frequency is None else _frequency_label(frequency)
    print(f"=== {label} cost sweep: full-series net return % (45 strategy/benchmark variants) ===")
    print(f"{'symbol':<9}{'fee':>5}{'n':>4}{'median':>10}{'mean':>10}{'best':>10}{'worst':>10}{'>0':>5}  best_candidate")
    for symbol in sorted({r["symbol"] for r in rows}):
        for fee in fees:
            d = distribution([r for r in rows if r["symbol"] == symbol and float(r["fee_bps"]) == fee])
            print(f"{symbol:<9}{fee:>5.0f}{d['variants']:>4}{d['median']:>10.3f}{d['mean']:>10.3f}"
                  f"{d['best']:>10.3f}{d['worst']:>10.3f}{d['positive']:>5}  {d['best_candidate']}")
    print()


def break_even_table(dump: dict[str, Any]) -> None:
    rows = _full_records(dump, exclude={"bh_full"})
    fees = sorted({float(r["fee_bps"]) for r in rows})
    print("=== break-even fee (gross P&L / traded notional, bps) at each fee level ===")
    print(f"{'symbol':<9}{'fee':>5}{'n':>4}{'median':>10}{'best':>10}{'>fee':>6}  best_candidate")
    for symbol in sorted({r["symbol"] for r in rows}):
        for fee in fees:
            subset = [r for r in rows if r["symbol"] == symbol and float(r["fee_bps"]) == fee]
            pairs = sorted((r["segments"]["full"]["break_even_fee_bps"], r["candidate"]) for r in subset)
            values = [v for v, _ in pairs]
            print(f"{symbol:<9}{fee:>5.0f}{len(values):>4}{statistics.median(values):>10.1f}{values[-1]:>10.1f}"
                  f"{sum(1 for v in values if v > fee):>6}  {pairs[-1][1]}")
    print()


def benchmark_table(dump: dict[str, Any]) -> None:
    rows = [r for r in dump["records"] if r["tier"] == "full" and not r.get("error")]
    fees = sorted({float(r["fee_bps"]) for r in rows})
    print("=== buy-and-hold, same bars / same cost model / same split ===")
    print(f"{'symbol':<9}{'fee':>5}{'variant':<11}{'full%':>10}{'maxDD%':>9}{'oos%':>9}{'exposure%':>11}{'return/unit':>13}")
    for symbol in sorted({r["symbol"] for r in rows}):
        for fee in fees:
            for r in rows:
                if r["symbol"] == symbol and float(r["fee_bps"]) == fee and r["candidate"] in BENCHMARKS:
                    s = r["segments"]["full"]
                    print(f"{symbol:<9}{fee:>5.0f}{r['candidate']:<11}{s['net_return_pct']:>10.3f}"
                          f"{s['max_drawdown_pct']:>9.2f}{r['segments']['out_of_sample']['net_return_pct']:>9.3f}"
                          f"{s['avg_exposure_pct']:>11.2f}{s['return_on_deployed_capital_pct']:>13.1f}")
    print()


def head_to_head(dump: dict[str, Any]) -> None:
    """Best non-benchmark variant vs full buy-and-hold, on both return bases."""
    rows = [r for r in dump["records"] if r["tier"] == "full" and not r.get("error")]
    fees = sorted({float(r["fee_bps"]) for r in rows})
    print("=== best strategy vs full buy-and-hold (absolute return and per unit of deployed capital) ===")
    print(f"{'symbol':<9}{'fee':>5}{'best_variant':<28}{'ret%':>9}{'dd%':>8}{'ret/deployed%':>15}"
          f"{'bh_ret%':>10}{'bh_dd%':>8}{'bh_ret/deployed%':>19}")
    for symbol in sorted({r["symbol"] for r in rows}):
        for fee in fees:
            strategies = [r for r in rows if r["symbol"] == symbol and float(r["fee_bps"]) == fee
                          and r["candidate"] not in BENCHMARKS]
            if not strategies:
                continue
            best = max(strategies, key=lambda r: r["segments"]["full"]["net_return_pct"])
            bh = next((r for r in rows if r["symbol"] == symbol and float(r["fee_bps"]) == fee
                       and r["candidate"] == "bh_full"), None)
            s = best["segments"]["full"]
            b = bh["segments"]["full"] if bh else {}
            print(f"{symbol:<9}{fee:>5.0f}{best['candidate']:<28}{s['net_return_pct']:>9.3f}"
                  f"{s['max_drawdown_pct']:>8.2f}{s['return_on_deployed_capital_pct']:>15.1f}"
                  f"{b.get('net_return_pct', float('nan')):>10.3f}{b.get('max_drawdown_pct', float('nan')):>8.2f}"
                  f"{b.get('return_on_deployed_capital_pct', float('nan')):>19.1f}")
    print()


def truncation_table(dump: dict[str, Any]) -> None:
    """Which runs were cut short by a risk limit — a truncated strategy is not a strategy result."""
    print("=== risk-limit rejections (a shut-down variant measures a truncated strategy) ===")
    hits = [r for r in dump["records"] if r.get("rejections")]
    print(f"records with any rejection: {len(hits)} / {len(dump['records'])}")
    seen: dict[tuple[str, str], dict[str, int]] = {}
    for r in hits:
        key = (r["candidate"], r["symbol"])
        agg = seen.setdefault(key, {})
        for reason, count in r["rejections"].items():
            agg[reason] = agg.get(reason, 0) + count
    for (candidate, symbol), agg in sorted(seen.items()):
        print(f"  {candidate:<28} {symbol:<9} {agg}")
    if not seen:
        print("  none")
    print()


def walk_forward_table(dump: dict[str, Any]) -> None:
    rows = [r for r in dump["records"] if r["tier"] == "walk_forward" and not r.get("error")]
    if not rows:
        return
    fees = sorted({float(r["fee_bps"]) for r in rows})
    print("=== walk-forward, out-of-sample only (folds run at the base fee level) ===")
    print(f"{'symbol':<9}{'fee':>5}{'n':>4}{'median_of_means':>16}{'best_mean':>10}{'folds>0':>9}  best_candidate  fold values")
    for symbol in sorted({r["symbol"] for r in rows}):
        for fee in fees:
            by_variant: dict[str, list[float]] = {}
            for r in rows:
                if r["symbol"] == symbol and float(r["fee_bps"]) == fee and r["candidate"] not in {"bh_full"}:
                    by_variant.setdefault(r["candidate"], []).append(r["segments"]["out_of_sample"]["net_return_pct"])
            if not by_variant:
                continue
            means = {name: statistics.fmean(v) for name, v in by_variant.items()}
            best = max(means, key=means.get)
            print(f"{symbol:<9}{fee:>5.0f}{len(means):>4}{statistics.median(means.values()):>16.3f}"
                  f"{means[best]:>10.3f}{sum(1 for v in by_variant[best] if v > 0):>9}  {best}  "
                  f"{[round(v, 3) for v in by_variant[best]]}")
    print()


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    if not argv:
        print(__doc__)
        return 2
    dump = json.loads(Path(argv[0]).read_text())
    meta = dump["meta"]
    print(f"dump: {argv[0]}")
    print(f"candidates={meta['candidates']} records={meta['records']} errors={meta['errors']} "
          f"fee_levels={meta['fee_levels']} slippage={meta['slippage_bps']}bps "
          f"folds={meta['folds']}x{meta['test_bars']} bars (prep {meta['prep_bars']})")
    for symbol, coverage in meta.get("coverage", {}).items():
        print(f"  {symbol}: {coverage['bars']} bars {coverage['first']} .. {coverage['last']}")
    print()
    frequency = dump_frequency(dump)
    gate_table(dump, frequency)
    sweep_table(dump, frequency)
    break_even_table(dump)
    benchmark_table(dump)
    head_to_head(dump)
    walk_forward_table(dump)
    truncation_table(dump)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
