"""Research metrics: the cost decomposition a strategy result has to survive.

A net return on its own says nothing about whether a strategy beat its costs.
These metrics make the cost side explicit, so a positive number can be audited:

* ``gross_pnl`` — what the trades would have made with **no** fee and **no**
  slippage (net P&L with the costs added back);
* ``break_even_fee_bps`` — ``gross_pnl / traded_notional × 10 000``: the taker
  fee, in basis points, at which this variant's net result would be exactly
  zero. If that number is below the fee actually charged, the variant cannot
  win, whatever its return looked like in a cheaper world;
* ``fees_share_of_gross_pct`` — how much of the gross profit the fees alone ate;
* ``avg_exposure_pct`` and ``return_on_deployed_capital`` — a 10 %-notional
  strategy returning +50 % has deployed very little, and comparing it to
  buy-and-hold's +340 % without that context is misleading in both directions.

Every figure is computed from the same stored bars, the same fill model and the
same ledger as paper trading; nothing here is re-derived from prices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..engine.backtest import BacktestResult

#: Segments every record carries.
SEGMENTS = ("full", "in_sample", "out_of_sample")


def _segment_points(result: BacktestResult, segment: str) -> list[dict[str, Any]]:
    if segment == "full":
        return list(result.equity_curve)
    if result.split_time is None:
        return []
    split = result.split_time
    if segment == "in_sample":
        return [p for p in result.equity_curve if datetime.fromisoformat(p["ts"]) < split]
    if segment == "out_of_sample":
        return [p for p in result.equity_curve if datetime.fromisoformat(p["ts"]) >= split]
    raise ValueError(f"unknown segment {segment!r}")


def _segment_trades(result: BacktestResult, segment: str) -> list[dict[str, Any]]:
    if segment == "full":
        return list(result.trades)
    if result.split_time is None:
        return []
    split = result.split_time
    if segment == "in_sample":
        return [t for t in result.trades if datetime.fromisoformat(t["ts"]) < split]
    if segment == "out_of_sample":
        return [t for t in result.trades if datetime.fromisoformat(t["ts"]) >= split]
    raise ValueError(f"unknown segment {segment!r}")


@dataclass
class ResearchMetrics:
    """Cost-aware metrics for one variant, one symbol, one fee level, one segment."""

    segment: str
    net_return_pct: float
    max_drawdown_pct: float
    bars: int
    fills: int
    round_trips: int
    wins: int
    losses: int
    fees_paid: float
    slippage_cost: float
    traded_notional: float
    net_pnl: float
    gross_pnl: float
    fees_share_of_gross_pct: float
    avg_exposure_pct: float
    return_on_deployed_capital_pct: float
    break_even_fee_bps: float
    rejections: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "segment": self.segment,
            "net_return_pct": round(self.net_return_pct, 6),
            "max_drawdown_pct": round(self.max_drawdown_pct, 6),
            "bars": self.bars,
            "fills": self.fills,
            "round_trips": self.round_trips,
            "wins": self.wins,
            "losses": self.losses,
            "fees_paid": round(self.fees_paid, 6),
            "slippage_cost": round(self.slippage_cost, 6),
            "traded_notional": round(self.traded_notional, 6),
            "net_pnl": round(self.net_pnl, 6),
            "gross_pnl": round(self.gross_pnl, 6),
            "fees_share_of_gross_pct": round(self.fees_share_of_gross_pct, 6),
            "avg_exposure_pct": round(self.avg_exposure_pct, 6),
            "return_on_deployed_capital_pct": round(self.return_on_deployed_capital_pct, 6),
            "break_even_fee_bps": round(self.break_even_fee_bps, 6),
            "rejections": dict(self.rejections),
        }


def compute_metrics(result: BacktestResult, segment: str = "full", initial_equity: float | None = None) -> ResearchMetrics:
    """Cost decomposition for one segment of a backtest result.

    ``net_return_pct`` and ``max_drawdown_pct`` are the engine's own figures
    (same code paper trading reports), so a research row and a paper row can
    never disagree about what a return means. The cost fields are computed from
    the trade ledger.
    """
    points = _segment_points(result, segment)
    trades = _segment_trades(result, segment)

    engine_metrics = {
        "full": result.full,
        "in_sample": result.in_sample,
        "out_of_sample": result.out_of_sample,
    }[segment]

    start_equity = initial_equity if initial_equity is not None else engine_metrics.initial_equity
    final_equity = points[-1]["equity"] if points else start_equity
    net_pnl = final_equity - start_equity

    fees = sum(float(t["fee"]) for t in trades)
    slippage = sum(float(t.get("slippage_cost", 0.0)) for t in trades)
    notional = sum(float(t["qty"]) * float(t["fill_price"]) for t in trades if t.get("fill_price") is not None)
    gross_pnl = net_pnl + fees + slippage

    closes = [t for t in trades if str(t["side"]).upper() == "SELL"]
    wins = sum(1 for t in closes if float(t["realized_pnl"]) > 0)
    losses = sum(1 for t in closes if float(t["realized_pnl"]) <= 0)

    exposures = []
    for point in points:
        equity = float(point["equity"])
        if equity > 0:
            exposures.append(float(point["positions_value"]) / equity * 100.0)
    avg_exposure = sum(exposures) / len(exposures) if exposures else 0.0

    break_even = (gross_pnl / notional * 10_000.0) if notional > 0 else 0.0
    fees_share = (fees / gross_pnl * 100.0) if gross_pnl > 0 else float("nan")

    granularity = result.granularity or 86400
    days = (len(points) * granularity) / 86_400.0
    return ResearchMetrics(
        segment=segment,
        net_return_pct=engine_metrics.total_return_pct,
        max_drawdown_pct=engine_metrics.max_drawdown_pct,
        bars=len(points),
        fills=len(trades),
        round_trips=len(closes),
        wins=wins,
        losses=losses,
        fees_paid=fees,
        slippage_cost=slippage,
        traded_notional=notional,
        net_pnl=net_pnl,
        gross_pnl=gross_pnl,
        fees_share_of_gross_pct=fees_share,
        avg_exposure_pct=avg_exposure,
        return_on_deployed_capital_pct=(net_pnl / start_equity * 100.0 / (avg_exposure / 100.0)) if avg_exposure > 0 else 0.0,
        break_even_fee_bps=break_even,
        rejections=dict(result.rejections),
    )


def all_segments(result: BacktestResult, initial_equity: float | None = None) -> dict[str, dict[str, Any]]:
    """Metrics for ``full``, ``in_sample`` and ``out_of_sample`` in one call."""
    out: dict[str, dict[str, Any]] = {}
    for segment in SEGMENTS:
        out[segment] = compute_metrics(result, segment, initial_equity=initial_equity).as_dict()
    return out


__all__ = ["ResearchMetrics", "SEGMENTS", "compute_metrics", "all_segments"]
