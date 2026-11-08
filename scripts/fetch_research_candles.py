"""Fetch long research candle series into the database — via the production path.

Why this script exists: Task 3's findings have to be reproducible from *stored
candles alone*, so research data goes in exactly where paper trading puts it —
``CoinbaseAdapter.fetch_candles`` → ``Repository.upsert_candles`` — and is then
read back with ``Repository.load_candles``. Nothing here bypasses the adapter,
the validator or the repository, and nothing here can place an order: there is
no credentialed transport in this package at all.

Two things are deliberately different from a live fetch:

* **Staleness is not an error.** A series that starts in 2018 is *supposed* to
  be old, so the historical run validates gaps and sanity but sets the
  staleness budget to "unbounded". Live paper trading keeps its 7200 s budget.
* **Coverage is measured from the database, not from the response.** The point
  of the exercise is "what do we actually have stored", so the first/last bar,
  the row count and the missing-bar count are read back after the upsert.

Usage (one granularity per invocation; coverage.json is merged, not replaced)::

    python scripts/fetch_research_candles.py \
        --granularity 3600 --start 2024-10-01T00:00:00Z
    python scripts/fetch_research_candles.py \
        --granularity 86400 --start 2018-01-01T00:00:00Z

A compact gzip CSV copy of every series is written to ``--archive-dir`` so a
container reset costs a copy, not a refetch.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel.data.coinbase import CoinbaseAdapter  # noqa: E402
from sentinel.data.validation import ValidationConfig, validate_candles  # noqa: E402
from sentinel.db.repo import build_repository  # noqa: E402
from sentinel.db.session import init_db, make_session_factory  # noqa: E402
from sentinel.errors import SentinelError  # noqa: E402

DEFAULT_DB = "sqlite:////srv/research/sentinel.db"
DEFAULT_OUT = "/srv/research_out/coverage.json"
DEFAULT_ARCHIVE = "/home/team/shared/sentinel-data"
DEFAULT_SYMBOLS = ("BTC-USD", "ETH-USD")

#: A historical backfill must not be rejected for being old. Everything else
#: (gaps, impossible moves, missing volume) is still enforced.
HISTORICAL_VALIDATION = ValidationConfig(
    max_data_age_seconds=10**9,
    min_candles=30,
    gap_tolerance_fraction=0.02,
    max_missing_candles=2,
    max_bar_move_pct=35.0,
)


def parse_start(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = raw.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def expected_bars(first: datetime, last: datetime, granularity: int) -> int:
    return int((last - first).total_seconds() // granularity) + 1


def archive_series(ohlcv: Any, archive_dir: Path) -> Path:
    """Write a compact, dependency-free copy (gzip CSV) for durability."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    path = archive_dir / f"{ohlcv.symbol}_{ohlcv.granularity}.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        handle.write("time,open,high,low,close,volume\n")
        for candle in ohlcv.candles:
            handle.write(
                f"{candle.time.astimezone(timezone.utc).isoformat()},"
                f"{candle.open!r},{candle.high!r},{candle.low!r},"
                f"{candle.close!r},{candle.volume!r}\n"
            )
    return path


def merge_coverage(out_path: Path, entries: dict[str, Any]) -> dict[str, Any]:
    existing: dict[str, Any] = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
        except json.JSONDecodeError:
            existing = {}
    series = dict(existing.get("series", {}))
    series.update(entries)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "database_url": existing.get("database_url") if not entries else None,
        "series": series,
    }
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch research candles through the production data path.")
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--granularity", type=int, required=True, help="bar size in seconds (3600, 86400)")
    parser.add_argument("--start", default=None, help="ISO-8601 UTC start of the window, e.g. 2018-01-01T00:00:00Z")
    parser.add_argument("--end", default=None, help="ISO-8601 UTC end (default: now)")
    parser.add_argument("--database-url", default=DEFAULT_DB)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--archive-dir", default=DEFAULT_ARCHIVE)
    parser.add_argument("--no-archive", action="store_true")
    args = parser.parse_args(argv)

    start = parse_start(args.start)
    end = parse_start(args.end)
    out_path = Path(args.out)
    archive_dir = Path(args.archive_dir)

    engine = init_db(args.database_url)
    repo = build_repository(make_session_factory(engine))
    if repo is None:  # pragma: no cover - defensive
        print("could not build a repository", file=sys.stderr)
        return 2

    entries: dict[str, Any] = {}
    failures = 0
    with CoinbaseAdapter() as adapter:
        for symbol in args.symbols:
            key = f"{symbol}:{args.granularity}"
            try:
                fetched = adapter.fetch_candles(symbol, args.granularity, start=start, end=end)
            except SentinelError as exc:
                failures += 1
                entries[key] = {"status": "failed", "error": str(exc)}
                print(f"[FAIL] {key}: {exc}", file=sys.stderr)
                continue
            try:
                report = validate_candles(fetched, HISTORICAL_VALIDATION)
            except SentinelError as exc:
                failures += 1
                entries[key] = {"status": "rejected", "error": str(exc)}
                print(f"[REJECT] {key}: {exc}", file=sys.stderr)
                continue

            inserted = repo.upsert_candles(fetched)
            stored = repo.load_candles(symbol, args.granularity)
            first, last = stored.first, stored.last
            count = len(stored)
            expected = expected_bars(first.time, last.time, args.granularity) if first and last else 0
            entry = {
                "status": "ok",
                "symbol": symbol,
                "granularity": args.granularity,
                "requested_start": start.isoformat() if start else None,
                "fetched": len(fetched),
                "inserted": inserted,
                "stored_count": count,
                "first": first.time.astimezone(timezone.utc).isoformat() if first else None,
                "last": last.time.astimezone(timezone.utc).isoformat() if last else None,
                "expected_bars": expected,
                "missing_bars": max(expected - count, 0),
                "suspicious_bars": report.details.get("suspicious_count"),
                "first_close": first.close if first else None,
                "last_close": last.close if last else None,
                "archived_to": None,
            }
            if not args.no_archive:
                path = archive_series(stored, archive_dir)
                entry["archived_to"] = str(path)
                entry["archive_bytes"] = path.stat().st_size
            entries[key] = entry
            print(
                f"[OK] {key}: fetched={len(fetched)} inserted={inserted} stored={count} "
                f"first={entry['first']} last={entry['last']} missing={entry['missing_bars']}"
            )

    payload = merge_coverage(out_path, entries)
    payload["database_url"] = args.database_url
    payload["series"].update(entries)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    print("\n=== COVERAGE (all series measured from the database) ===")
    header = f"{'series':<20}{'count':>8}{'first':>22}{'last':>22}{'expected':>10}{'missing':>9}"
    print(header)
    print("-" * len(header))
    for key in sorted(payload["series"]):
        item = payload["series"][key]
        if item.get("status") != "ok":
            print(f"{key:<20}{item.get('status', '?'):>8}")
            continue
        print(
            f"{key:<20}{item['stored_count']:>8}{str(item['first']):>22}{str(item['last']):>22}"
            f"{item['expected_bars']:>10}{item['missing_bars']:>9}"
        )
    print(f"\nwrote {out_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
