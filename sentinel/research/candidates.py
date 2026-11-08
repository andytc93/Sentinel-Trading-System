"""The frozen candidate grid — as *data*, so the harness can disclose it.

46 variants, pre-registered before any of them was measured:

* **4 × trend_momentum** — the reference strategy at three speeds plus a
  legacy-compatibility copy that reproduces the pre-``Side.HOLD`` behaviour;
* **16 × donchian_breakout** — 4 × (entry, exit, cooldown) shapes × 2 ATR stop
  multiples × 2 regime settings;
* **24 × mean_reversion** — 3 band periods × 2 band widths × 2 regime settings ×
  2 volatility caps;
* **2 × buy_and_hold** — ``bh_capped`` (the same 10 % notional cap every other
  variant gets) and ``bh_full`` (exposure caps lifted to 100 %, the classic
  full-equity benchmark). Both go through the same fill model and ledger, so the
  difference between them is purely exposure.

Why a grid at all, and why frozen: one strategy on one symbol proves nothing —
any rule will look good somewhere. The honest way to report research is to fix
the whole family up front, run all of it, and show the *distribution*, including
how many variants a random search would have to try before one looked good. The
grid is frozen here, in code, so it cannot be quietly re-cut after seeing
results.

Parameter provenance (stated because it matters for reproducing the published
table): the family counts, the naming scheme and the four donchian shapes
(96/48/24, 168/72/48, 96/48/0, 72/36/12), the two ATR stops (2.0, 3.5) and the
two regime settings (0, 200) survive in the Task 3 report's variant names
(``dc_e96_x48_cd24_s2_r0``, ``dc_e168_x72_cd48_s3.5_r200`` …) and in its
"4 × (entry, exit, cooldown) × 2 × 2" description, as do ``tm_default``,
``tm_fast``, ``tm_slow`` (whose warm-ups are quoted in §R2 as 25/20/49 bars) and
``mr_p96_k1.5_r200_v0``. The remaining mean-reversion parameter values (band
periods 48/96/192, widths 1.5/2.5, vol caps 0/1.5) are **reconstructed** to fill
the stated 3 × 2 × 2 × 2 shape — the lost source is not recoverable, and that is
recorded rather than hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..strategy.base import Side, Signal, Strategy, StrategyContext
from ..strategy.buy_and_hold import BuyAndHoldStrategy
from ..strategy.donchian import DonchianBreakoutStrategy
from ..strategy.mean_reversion import MeanReversionStrategy
from ..strategy.trend_momentum import TrendMomentumStrategy


class LegacyHoldAliasingStrategy(Strategy):
    """``trend_momentum`` with the ``Side.HOLD`` fix reverted.

    The pre-fix engine treated "stay long, do nothing" as ``FLAT``, i.e. *exit
    now*: it bought and sold on every single bar and its P&L was the cost of
    that churn. This wrapper strips the hold signal back to that behaviour so the
    old numbers stay reproducible and comparable on today's code — it is a
    historical control, not a candidate anyone should trade.
    """

    name = "trend_momentum_legacy_hold"

    def __init__(self, **params: Any) -> None:
        self._inner = TrendMomentumStrategy(**params)

    @property
    def warmup_bars(self) -> int:
        return self._inner.warmup_bars

    @property
    def required_columns(self) -> tuple[str, ...]:
        return self._inner.required_columns

    def reset(self) -> None:
        self._inner.reset()

    def prepare_with_params(self, frame, granularity_seconds: int = 3600):  # type: ignore[no-untyped-def]
        return self._inner.prepare_with_params(frame, granularity_seconds)

    def prepare(self, frame, granularity_seconds: int = 3600):  # type: ignore[no-untyped-def]
        return self._inner.prepare(frame, granularity_seconds)

    def generate_signal(self, context: StrategyContext) -> Signal:
        signal = self._inner.generate_signal(context)
        if signal.side is not Side.HOLD:
            return signal
        return Signal(
            symbol=signal.symbol,
            side=Side.FLAT,  # the pre-fix meaning of "hold": exit
            confidence=signal.confidence,
            entry_reference=signal.entry_reference,
            stop=signal.stop,
            take_profit=signal.take_profit,
            indicators=signal.indicators,
            rationale=signal.rationale + " [legacy: hold expressed as FLAT]",
            timestamp=signal.timestamp,
            strategy=self.name,
            bar_time=signal.bar_time,
        )

    def to_config(self) -> dict[str, Any]:
        return {"name": self.name, **self._inner.params}


class CappedBuyAndHoldStrategy(BuyAndHoldStrategy):
    """Buy-and-hold through the *ordinary* 10 % notional cap.

    Same signal, different sizing: ``all_in = False`` means the risk gate sizes
    the order from its configured cap (10 % of equity) instead of the engine
    sizing it from affordable cash. Without this the "capped" benchmark silently
    became a second full-equity benchmark — the gate's 100 % cap from
    ``benchmark_risk_config()`` approves an all-in order — and the grid would
    have reported two identical benchmarks instead of one capped and one full.
    """

    name = "buy_and_hold_capped"

    #: Gate-sized, not cash-sized.
    all_in: bool = False


@dataclass(frozen=True)
class Candidate:
    """One frozen variant: a name, a family, its parameters, and how to build it."""

    name: str
    family: str
    params: dict[str, Any]
    factory: Callable[[], Strategy]
    benchmark: bool = False
    #: True only for the full-equity benchmark: it needs the 100 % exposure
    #: caps from ``benchmark_risk_config()`` *and* cash-sized (``all_in``)
    #: entries. The capped benchmark keeps the default risk limits.
    full_equity: bool = False
    note: str = ""

    def build(self) -> Strategy:
        """A fresh strategy instance (never shared between runs)."""
        return self.factory()

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "params": dict(self.params),
            "benchmark": self.benchmark,
            "full_equity": self.full_equity,
            "note": self.note,
        }


# --------------------------------------------------------------------- families
def _trend_candidates() -> list[Candidate]:
    return [
        Candidate(
            name="tm_default", family="trend_momentum", params={},
            factory=TrendMomentumStrategy,
            note="reference strategy, shipped defaults (EMA 12/26, RSI 14, ATR 14)",
        ),
        Candidate(
            name="tm_fast", family="trend_momentum",
            params={"ema_fast": 8, "ema_slow": 20, "rsi_period": 10, "atr_period": 10,
                    "vwap_window": 12, "realized_vol_period": 14},
            factory=lambda: TrendMomentumStrategy(
                ema_fast=8, ema_slow=20, rsi_period=10, atr_period=10,
                vwap_window=12, realized_vol_period=14,
            ),
            note="faster EMAs; 20-bar warm-up, matching the 20-row drop quoted in Task 3 §R2",
        ),
        Candidate(
            name="tm_slow", family="trend_momentum",
            params={"ema_fast": 20, "ema_slow": 49},
            factory=lambda: TrendMomentumStrategy(ema_fast=20, ema_slow=49),
            note="slower EMAs; 49-bar warm-up, matching the 49-row drop quoted in Task 3 §R2",
        ),
        Candidate(
            name="tm_default_legacy_hold", family="trend_momentum", params={},
            factory=LegacyHoldAliasingStrategy,
            note="historical control: reproduces the pre-Side.HOLD churn",
        ),
    ]


DONCHIAN_SHAPES: tuple[tuple[int, int, int], ...] = ((96, 48, 24), (168, 72, 48), (96, 48, 0), (72, 36, 12))
DONCHIAN_STOPS: tuple[float, ...] = (2.0, 3.5)
REGIME_SETTINGS: tuple[int, ...] = (0, 200)


def donchian_name(entry: int, exit_: int, cooldown: int, stop: float, regime: int) -> str:
    return f"dc_e{entry}_x{exit_}_cd{cooldown}_s{stop:g}_r{regime}"


def _donchian_candidates() -> list[Candidate]:
    out: list[Candidate] = []
    for entry, exit_, cooldown in DONCHIAN_SHAPES:
        for stop in DONCHIAN_STOPS:
            for regime in REGIME_SETTINGS:
                params = {
                    "entry_period": entry, "exit_period": exit_, "cooldown_bars": cooldown,
                    "atr_stop_mult": stop, "regime_period": regime,
                }
                out.append(
                    Candidate(
                        name=donchian_name(entry, exit_, cooldown, stop, regime),
                        family="donchian_breakout",
                        params=params,
                        factory=(lambda p=params: DonchianBreakoutStrategy(**p)),
                    )
                )
    return out


MR_PERIODS: tuple[int, ...] = (48, 96, 192)
MR_KS: tuple[float, ...] = (1.5, 2.5)
MR_VOL_CAPS: tuple[float, ...] = (0.0, 1.5)


def mean_reversion_name(period: int, k: float, regime: int, vol_cap: float) -> str:
    return f"mr_p{period}_k{k:g}_r{regime}_v{vol_cap:g}"


def _mean_reversion_candidates() -> list[Candidate]:
    out: list[Candidate] = []
    for period in MR_PERIODS:
        for k in MR_KS:
            for regime in REGIME_SETTINGS:
                for vol_cap in MR_VOL_CAPS:
                    params = {
                        "band_period": period, "band_k": k, "regime_period": regime, "vol_cap": vol_cap,
                    }
                    out.append(
                        Candidate(
                            name=mean_reversion_name(period, k, regime, vol_cap),
                            family="mean_reversion",
                            params=params,
                            factory=(lambda p=params: MeanReversionStrategy(**p)),
                        )
                    )
    return out


def _benchmark_candidates() -> list[Candidate]:
    return [
        Candidate(
            name="bh_capped", family="buy_and_hold", params={"exposure": "default 10% cap"},
            factory=CappedBuyAndHoldStrategy, benchmark=True,
            note="buy-and-hold through the ordinary 10% notional cap",
        ),
        Candidate(
            name="bh_full", family="buy_and_hold", params={"exposure": "100% caps"},
            factory=BuyAndHoldStrategy, benchmark=True, full_equity=True,
            note="full-equity benchmark; needs benchmark_risk_config() and all_in sizing",
        ),
    ]


def build_candidates() -> list[Candidate]:
    """The frozen 46-variant grid, in a stable order."""
    candidates = _trend_candidates() + _donchian_candidates() + _mean_reversion_candidates() + _benchmark_candidates()
    names = [c.name for c in candidates]
    if len(names) != len(set(names)):
        raise AssertionError("duplicate candidate names in the frozen grid")
    return candidates


#: The full grid, frozen at import time.
CANDIDATES: tuple[Candidate, ...] = tuple(build_candidates())

#: Grid size by family, quoted in every report.
FAMILY_COUNTS = {
    "trend_momentum": 4,
    "donchian_breakout": 16,
    "mean_reversion": 24,
    "buy_and_hold": 2,
}

__all__ = [
    "Candidate",
    "CappedBuyAndHoldStrategy",
    "LegacyHoldAliasingStrategy",
    "CANDIDATES",
    "FAMILY_COUNTS",
    "build_candidates",
    "donchian_name",
    "mean_reversion_name",
    "DONCHIAN_SHAPES",
    "DONCHIAN_STOPS",
    "REGIME_SETTINGS",
    "MR_PERIODS",
    "MR_KS",
    "MR_VOL_CAPS",
]
