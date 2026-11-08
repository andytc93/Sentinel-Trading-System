"""The sweep: frozen candidates × symbols × fee levels × (full series | folds).

Two coordinate spaces have caused real defects here, so this module is written
to make mixing them impossible:

* a :class:`Fold` carries **absolute** indices into the series it was built from
  (``prep_start``, ``end_index``) and **one slice-relative** index
  (``split_index``, relative to the slice handed to the backtester). The
  backtester receives only the slice and the slice-relative index, and resolves
  it to a timestamp before any warm-up row is dropped — so each variant is
  scored on exactly the declared window, whatever its own warm-up length.
* every record reports the **scored** window next to the **declared** one, and a
  mismatch is recorded as an error rather than silently averaged in.

Nothing is ever dropped: a variant that raises produces a record with ``error``
set, because a sweep that quietly loses its failures is how a defect like
"the benchmark recorded zero rows" survives several sessions.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Iterable, Sequence

from ..data.base import OHLCV, to_utc
from ..engine.backtest import Backtester, BacktestResult
from ..engine.paper import EngineConfig
from ..risk import RiskConfig, RiskGate
from ..strategy.buy_and_hold import benchmark_risk_config
from .candidates import Candidate
from .metrics import all_segments

DEFAULT_INITIAL_EQUITY = 10_000.0
DEFAULT_SLIPPAGE_BPS = 10.0
#: Fee levels the study pre-registered.
FEE_LEVELS: tuple[float, ...] = (40.0, 60.0, 80.0)


@dataclass(frozen=True)
class Fold:
    """One walk-forward fold: prep window + test window, in two coordinate spaces."""

    index: int  # 0 = newest fold
    prep_start: int  # absolute index in the series of the slice start
    split_index: int  # *slice-relative* index of the first out-of-sample bar
    end_index: int  # absolute index, exclusive
    test_bars: int
    test_start: datetime
    test_end: datetime

    @property
    def slice_bars(self) -> int:
        return self.end_index - self.prep_start

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "prep_start": self.prep_start,
            "split_index": self.split_index,
            "end_index": self.end_index,
            "slice_bars": self.slice_bars,
            "test_bars": self.test_bars,
            "test_start": self.test_start.isoformat(),
            "test_end": self.test_end.isoformat(),
        }


def walk_forward_folds(
    ohlcv: OHLCV,
    folds: int = 4,
    test_bars: int = 180,
    prep_bars: int = 730,
) -> list[Fold]:
    """Consecutive, non-overlapping, contiguous folds, newest first (index 0).

    The newest fold ends at the newest bar, so the fold set always describes the
    most recent ``folds × test_bars`` bars. Each fold's slice begins ``prep_bars``
    bars before its test window so the strategy has a warm-up it never scores.
    """
    if folds < 1 or test_bars < 1 or prep_bars < 1:
        raise ValueError("folds, test_bars and prep_bars must all be >= 1")
    times = [to_utc(c.time) for c in ohlcv.candles]
    n = len(times)
    if n < folds * test_bars + 1:
        raise ValueError(f"series too short ({n} bars) for {folds} folds of {test_bars} bars")
    out: list[Fold] = []
    for i in range(folds):
        end = n - i * test_bars
        test_start_index = end - test_bars
        prep_start = max(test_start_index - prep_bars, 0)
        out.append(
            Fold(
                index=i,
                prep_start=prep_start,
                split_index=test_start_index - prep_start,
                end_index=end,
                test_bars=test_bars,
                test_start=times[test_start_index],
                test_end=times[end - 1],
            )
        )
    return out


def slice_ohlcv(ohlcv: OHLCV, start: int, end: int) -> OHLCV:
    """``[start, end)`` slice of a candle series, same symbol/granularity."""
    if not 0 <= start < end <= len(ohlcv):
        raise ValueError(f"bad slice [{start}, {end}) for a {len(ohlcv)}-bar series")
    return OHLCV(
        symbol=ohlcv.symbol,
        granularity=ohlcv.granularity,
        candles=list(ohlcv.candles[start:end]),
        source=ohlcv.source,
    )


def risk_config_for(candidate: Candidate) -> RiskConfig:
    """The risk configuration a candidate is run under.

    Benchmarks need ``benchmark_risk_config()`` (100 % exposure caps) or their
    very first full-equity order is rejected by the 10 % cap. Every other
    variant runs under the **default** configuration — the same limits paper
    trading uses — which is what the published grid did, and which means the
    ``max_drawdown_pct: 20`` limit can shut a losing variant down part-way
    through a series. That is reported, never hidden: the runner records
    rejections per variant and the notes say which runs were truncated.
    """
    return benchmark_risk_config() if candidate.full_equity else RiskConfig()


def _backtest(
    candidate: Candidate,
    ohlcv: OHLCV,
    fee_bps: float,
    slippage_bps: float,
    initial_equity: float,
    split_index: int | None = None,
    split_fraction: float = 0.7,
) -> BacktestResult:
    backtester = Backtester(
        strategy=candidate.build(),
        risk_gate=RiskGate(risk_config_for(candidate)),
        engine_config=EngineConfig(
            initial_equity=initial_equity, taker_fee_bps=fee_bps, slippage_bps=slippage_bps
        ),
        split_fraction=split_fraction,
        granularity=ohlcv.granularity,
        run_id=f"research-{candidate.name}-{ohlcv.symbol}-{int(fee_bps)}",
    )
    return backtester.run(ohlcv, symbol=ohlcv.symbol, split_index=split_index)


def run_full_series(
    candidate: Candidate,
    ohlcv: OHLCV,
    fee_bps: float,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    initial_equity: float = DEFAULT_INITIAL_EQUITY,
) -> dict[str, Any]:
    """One variant over the whole series, with a single time-based 70/30 split."""
    record: dict[str, Any] = {
        "candidate": candidate.name,
        "family": candidate.family,
        "symbol": ohlcv.symbol,
        "granularity": ohlcv.granularity,
        "fee_bps": fee_bps,
        "slippage_bps": slippage_bps,
        "tier": "full",
        "fold": None,
        "bars_in_series": len(ohlcv),
        "benchmark": candidate.benchmark,
    }
    try:
        result = _backtest(candidate, ohlcv, fee_bps, slippage_bps, initial_equity)
        record["segments"] = all_segments(result, initial_equity=initial_equity)
        record["split_time"] = result.split_time.isoformat() if result.split_time else None
        record["scored_bars"] = result.full.bars
        record["declared_bars"] = len(ohlcv)
        record["fills"] = len(result.trades)
        record["rejections"] = dict(result.rejections)
    except Exception as exc:  # noqa: BLE001 - a failure is data, not a crash
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc(limit=4)
    return record


def run_fold(
    candidate: Candidate,
    ohlcv: OHLCV,
    fold: Fold,
    fee_bps: float,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    initial_equity: float = DEFAULT_INITIAL_EQUITY,
) -> dict[str, Any]:
    """One variant on one fold; only the out-of-sample window is scored."""
    window = slice_ohlcv(ohlcv, fold.prep_start, fold.end_index)
    record: dict[str, Any] = {
        "candidate": candidate.name,
        "family": candidate.family,
        "symbol": ohlcv.symbol,
        "granularity": ohlcv.granularity,
        "fee_bps": fee_bps,
        "slippage_bps": slippage_bps,
        "tier": "walk_forward",
        "fold": fold.index,
        "benchmark": candidate.benchmark,
        "declared_bars": fold.test_bars,
        "declared_test_start": fold.test_start.isoformat(),
        "declared_test_end": fold.test_end.isoformat(),
    }
    try:
        result = _backtest(
            candidate, window, fee_bps, slippage_bps, initial_equity, split_index=fold.split_index
        )
        oos = result.out_of_sample
        record["segments"] = {"out_of_sample": all_segments(result, initial_equity=initial_equity)["out_of_sample"]}
        record["scored_bars"] = oos.bars
        record["scored_test_start"] = oos.start_time.isoformat() if oos.start_time else None
        record["scored_test_end"] = oos.end_time.isoformat() if oos.end_time else None
        record["fills"] = len(result.trades)
        record["rejections"] = dict(result.rejections)
        # The boundary-alignment invariant: a fold must score exactly the window
        # the caller declared, whatever the variant's warm-up. A violation is
        # recorded as an error so it can never be averaged in unnoticed.
        if oos.bars != fold.test_bars or (oos.start_time and to_utc(oos.start_time) != fold.test_start):
            record["error"] = (
                f"fold window misaligned: declared {fold.test_bars} bars from {fold.test_start.isoformat()}, "
                f"scored {oos.bars} bars from {record['scored_test_start']}"
            )
    except Exception as exc:  # noqa: BLE001
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc(limit=4)
    return record


def run_sweep(
    candidates: Sequence[Candidate],
    series: dict[str, OHLCV],
    fee_levels: Iterable[float] = FEE_LEVELS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    initial_equity: float = DEFAULT_INITIAL_EQUITY,
    folds: int = 4,
    test_bars: int = 180,
    prep_bars: int = 730,
    walk_forward: bool = True,
    progress: Any = None,
) -> dict[str, Any]:
    """Run every candidate on every symbol at every fee level, plus folds."""
    records: list[dict[str, Any]] = []
    fold_sets: dict[str, list[dict[str, Any]]] = {}
    total = 0
    for symbol, ohlcv in series.items():
        fold_sets[symbol] = [f.as_dict() for f in walk_forward_folds(ohlcv, folds, test_bars, prep_bars)] if walk_forward else []
        for fee in fee_levels:
            for candidate in candidates:
                total += 1
    done = 0
    for symbol, ohlcv in series.items():
        folds_here = walk_forward_folds(ohlcv, folds, test_bars, prep_bars) if walk_forward else []
        for fee in fee_levels:
            for candidate in candidates:
                records.append(run_full_series(candidate, ohlcv, fee, slippage_bps, initial_equity))
                done += 1
                if progress and done % 10 == 0:
                    progress(done, total, symbol, fee)
                # Folds run at the base fee level only (the cheapest), exactly as
                # the pre-registered scheme did: the walk-forward is a
                # robustness check on the *best* case, not a fee sweep.
                if fee == min(fee_levels):
                    for fold in folds_here:
                        records.append(run_fold(candidate, ohlcv, fold, fee, slippage_bps, initial_equity))
    errors = [r for r in records if r.get("error")]
    return {
        "meta": {
            "initial_equity": initial_equity,
            "slippage_bps": slippage_bps,
            "fee_levels": list(fee_levels),
            "folds": folds,
            "test_bars": test_bars,
            "prep_bars": prep_bars,
            "walk_forward": walk_forward,
            "candidates": len(candidates),
            "symbols": list(series),
            "records": len(records),
            "errors": len(errors),
            "generated_at": datetime.now(tz=None).isoformat(),
        },
        "fold_geometry": fold_sets,
        "records": records,
    }


__all__ = [
    "Fold",
    "walk_forward_folds",
    "slice_ohlcv",
    "risk_config_for",
    "run_full_series",
    "run_fold",
    "run_sweep",
    "FEE_LEVELS",
    "DEFAULT_INITIAL_EQUITY",
    "DEFAULT_SLIPPAGE_BPS",
]
