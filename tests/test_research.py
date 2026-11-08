"""Tests for the research harness: the grid, the folds, the state, the metrics.

These tests exist to protect the properties the study's verdict depends on:

* the candidate grid is **frozen** at 46 variants and cannot be quietly re-cut;
* a walk-forward fold scores **exactly** the window it declares, for every
  variant's warm-up (the boundary-alignment regression: the harness once mixed
  a slice-relative index with an absolute one and scored each variant a
  different, shorter out-of-sample window);
* ``required_columns = ()`` means "no warm-up", not "unset" (an ``or``-style
  default silently trimmed every benchmark);
* the cooldown / holding-clock state is causal and replayable;
* the full-equity benchmark is actually affordable at every fee level (it once
  recorded zero rows because a full-equity buy could not pay its own fee);
* the cost decomposition adds up, and a research database is a **file**, not
  ``:memory:`` — two connections to ``sqlite:///:memory:`` see two different
  empty databases, which silently empties every research query.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from sentinel.data.base import OHLCV
from sentinel.db.repo import build_repository
from sentinel.db.session import init_db, make_session_factory
from sentinel.engine.backtest import Backtester
from sentinel.engine.paper import EngineConfig
from sentinel.research.candidates import (
    CANDIDATES,
    FAMILY_COUNTS,
    Candidate,
    CappedBuyAndHoldStrategy,
    LegacyHoldAliasingStrategy,
    build_candidates,
)
from sentinel.research.metrics import compute_metrics
from sentinel.research.sweep import (
    Fold,
    risk_config_for,
    run_fold,
    run_full_series,
    run_sweep,
    slice_ohlcv,
    walk_forward_folds,
)
from sentinel.risk import RiskConfig, RiskGate
from sentinel.strategy.base import Side, Signal, Strategy, StrategyContext
from sentinel.strategy.buy_and_hold import BuyAndHoldStrategy, benchmark_risk_config
from sentinel.strategy.donchian import DonchianBreakoutStrategy
from sentinel.strategy.mean_reversion import MeanReversionStrategy
from sentinel.strategy.state import ENTER, EXIT, NONE, _StateMachine
from sentinel.strategy.trend_momentum import TrendMomentumStrategy

from conftest import make_candles


# --------------------------------------------------------------------- fixtures
@pytest.fixture()
def daily_ohlcv() -> OHLCV:
    """1 000 daily bars with a real cycle in them (not a monotonic ramp)."""
    return make_candles(n=1000, granularity=86400, drift=0.0004, amplitude=0.06)


@pytest.fixture()
def choppy_ohlcv() -> OHLCV:
    """Genuinely oscillating equity: flat or monotonic series never exercise the
    drawdown / portfolio-health paths, which is why those fixtures have to
    swing both ways."""
    return make_candles(n=600, granularity=86400, drift=0.0, amplitude=0.25)


@pytest.fixture()
def file_db_url(tmp_path):
    """A *file* database. ``sqlite:///:memory:`` would give each connection its
    own empty database — the defect this fixture exists to keep out."""
    return f"sqlite:///{tmp_path / 'research.db'}"


class _NoWarmupStrategy(Strategy):
    """Buys once and holds. Declares no indicator columns at all."""

    name = "no_warmup"

    def __init__(self) -> None:
        self.bought = False

    @property
    def warmup_bars(self) -> int:
        return 1

    @property
    def required_columns(self) -> tuple[str, ...]:
        return ()

    def generate_signal(self, context: StrategyContext) -> Signal:
        close = float(context.row["close"])
        side = Side.LONG if not self.bought else Side.HOLD
        self.bought = True
        return Signal(
            symbol=context.symbol, side=side, confidence=1.0, entry_reference=close,
            stop=None, take_profit=None, indicators={"close": close}, rationale="test",
            timestamp=context.frame.index[context.index].to_pydatetime(), strategy=self.name,
        )


class _WarmupStrategy(_NoWarmupStrategy):
    """Same behaviour, but declares a warm-up column that is NaN for N bars."""

    name = "warmup"

    def __init__(self, warmup: int) -> None:
        super().__init__()
        self._warmup = int(warmup)

    @property
    def warmup_bars(self) -> int:
        return self._warmup

    @property
    def required_columns(self) -> tuple[str, ...]:
        return ("slow_indicator",)

    def prepare_with_params(self, frame: pd.DataFrame, granularity_seconds: int = 3600) -> pd.DataFrame:
        out = frame.copy()
        out["slow_indicator"] = out["close"].rolling(self._warmup).mean()
        return out


# ------------------------------------------------------------------------- grid
def test_grid_is_frozen_at_46_variants_with_the_documented_families():
    candidates = build_candidates()
    assert len(candidates) == 46
    counts: dict[str, int] = {}
    for candidate in candidates:
        counts[candidate.family] = counts.get(candidate.family, 0) + 1
    assert counts == FAMILY_COUNTS
    assert len({c.name for c in candidates}) == 46


def test_grid_contains_every_variant_name_that_survives_in_the_published_report():
    names = {c.name for c in CANDIDATES}
    # Names quoted in TASK3_REPORT.md §R2/§R3/§R4 — the grid must still contain them.
    for expected in (
        "tm_default",
        "tm_fast",
        "tm_slow",
        "tm_default_legacy_hold",
        "dc_e96_x48_cd24_s2_r0",
        "dc_e168_x72_cd48_s3.5_r200",
        "mr_p96_k1.5_r200_v0",
        "bh_capped",
        "bh_full",
    ):
        assert expected in names


def test_only_the_full_equity_benchmark_gets_the_benchmark_risk_config():
    by_name = {c.name: c for c in CANDIDATES}
    assert risk_config_for(by_name["bh_full"]) == benchmark_risk_config()
    # The capped benchmark keeps the ordinary limits; otherwise it silently
    # becomes a second full-equity benchmark.
    assert risk_config_for(by_name["bh_capped"]).max_position_pct_of_equity == 10.0
    assert risk_config_for(by_name["tm_default"]).max_position_pct_of_equity == 10.0
    assert CappedBuyAndHoldStrategy.all_in is False
    assert BuyAndHoldStrategy.all_in is True


def test_legacy_hold_control_reproduces_the_pre_fix_churn():
    strategy = LegacyHoldAliasingStrategy()
    inner = TrendMomentumStrategy()
    frame = make_candles(n=400, granularity=86400, drift=0.002, amplitude=0.01).to_frame()
    prepared = strategy.prepare_with_params(frame, 86400)
    prepared_inner = inner.prepare_with_params(frame, 86400)
    holds = 0
    for i in range(200, len(prepared)):
        context = StrategyContext(symbol="BTC-USD", frame=prepared, index=i, position_qty=1.0)
        signal = strategy.generate_signal(context)
        inner_signal = inner.generate_signal(StrategyContext(symbol="BTC-USD", frame=prepared_inner, index=i, position_qty=1.0))
        if inner_signal.side is Side.HOLD:
            holds += 1
            # The control must turn every hold into an explicit exit.
            assert signal.side is Side.FLAT
        else:
            assert signal.side is inner_signal.side
    assert holds > 0, "fixture must produce hold bars for this test to mean anything"


# ----------------------------------------------------------------------- state
def test_state_cooldown_blocks_exactly_the_declared_number_of_bars():
    state = _StateMachine(cooldown_bars=3)
    state.observe(0, action=EXIT, in_position=True)
    assert state.can_enter() is False
    # Three blocked bars: the next three observations decrement the counter.
    state.observe(1, action=NONE, in_position=False)
    state.observe(2, action=NONE, in_position=False)
    assert state.can_enter() is False
    state.observe(3, action=NONE, in_position=False)
    assert state.can_enter() is True
    state.observe(4, action=NONE, in_position=False)
    assert state.can_enter() is True


def test_state_holding_clock_expires_and_resets_on_exit():
    state = _StateMachine(cooldown_bars=0, max_hold_bars=2)
    state.observe(0, action=ENTER, in_position=False)
    assert state.hold_expired() is False
    state.observe(1, action=NONE, in_position=True)
    state.observe(2, action=NONE, in_position=True)
    assert state.held_bars == 2
    assert state.hold_expired() is True
    state.observe(3, action=EXIT, in_position=True)
    assert state.held_bars == 0
    assert state.hold_expired() is False


def test_state_rejects_backwards_bars_so_a_replay_cannot_desync():
    state = _StateMachine(cooldown_bars=2)
    state.observe(10, action=NONE, in_position=False)
    with pytest.raises(ValueError):
        state.observe(9, action=NONE, in_position=False)


def test_state_is_truncation_invariant():
    """A replay stopped at bar t must see exactly the state the full run had at t."""
    script = [(i, EXIT if i == 3 else NONE, i > 3 and i < 7) for i in range(12)]
    full = _StateMachine(cooldown_bars=4)
    snapshots = {}
    for index, action, in_position in script:
        full.observe(index, action=action, in_position=in_position)
        snapshots[index] = (full.cooldown_remaining, full.held_bars)
    truncated = _StateMachine(cooldown_bars=4)
    for index, action, in_position in script[:8]:
        truncated.observe(index, action=action, in_position=in_position)
    assert (truncated.cooldown_remaining, truncated.held_bars) == snapshots[7]


# -------------------------------------------------------------------- strategy
def test_donchian_channel_never_contains_its_own_bar():
    strategy = DonchianBreakoutStrategy(entry_period=10, exit_period=5, cooldown_bars=2, atr_stop_mult=2.0)
    frame = make_candles(n=120, granularity=86400).to_frame()
    prepared = strategy.prepare_with_params(frame, 86400)
    for i in range(10, len(prepared)):
        prior_high = frame["high"].iloc[i - 10 : i].max()
        assert math.isclose(prepared["dc_entry_high"].iloc[i], prior_high)
        prior_low = frame["low"].iloc[i - 5 : i].min()
        assert math.isclose(prepared["dc_exit_low"].iloc[i], prior_low)


def test_donchian_holds_through_warmup_instead_of_selling():
    strategy = DonchianBreakoutStrategy(entry_period=50, exit_period=20, cooldown_bars=5)
    frame = make_candles(n=120, granularity=86400).to_frame()
    prepared = strategy.prepare_with_params(frame, 86400)
    # Bar 0: channel undefined. A position must be kept, not liquidated.
    signal = strategy.generate_signal(StrategyContext(symbol="BTC-USD", frame=prepared, index=0, position_qty=1.0))
    assert signal.side is Side.HOLD
    signal_flat = strategy.generate_signal(StrategyContext(symbol="BTC-USD", frame=prepared, index=0, position_qty=0.0))
    assert signal_flat.side is Side.FLAT


def test_donchian_breaks_out_and_then_respects_its_cooldown():
    strategy = DonchianBreakoutStrategy(entry_period=10, exit_period=5, cooldown_bars=3)
    frame = make_candles(n=200, granularity=86400, drift=0.004, amplitude=0.01).to_frame()
    prepared = strategy.prepare_with_params(frame, 86400)
    entries = 0
    last_exit = None
    for i in range(20, len(prepared)):
        signal = strategy.generate_signal(StrategyContext(symbol="BTC-USD", frame=prepared, index=i, position_qty=0.0))
        if signal.side is Side.LONG:
            entries += 1
            if last_exit is not None:
                assert i - last_exit > strategy.cooldown_bars
        if signal.side is Side.FLAT and signal.rationale.startswith("Exit"):
            last_exit = i
    assert entries >= 1


def _dip_in_uptrend(n: int = 400, step: float = 0.004, dip_every: int = 40, dip_pct: float = 0.06) -> OHLCV:
    """A steady uptrend interrupted by sharp one-bar dips.

    A smooth sine wave never produces a dip *below the lower band* while still
    *above* the regime SMA — the trough is below both. This fixture does, which
    is what a regime-filtered dip buyer is supposed to trade.
    """
    from datetime import datetime, timedelta, timezone

    from sentinel.data.base import Candle

    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    price = 100.0
    candles = []
    for i in range(n):
        if i and i % dip_every == 0:
            price *= 1.0 - dip_pct
        else:
            price *= 1.0 + step
        close = price
        open_ = close * (1.0 - 0.002)
        candles.append(
            Candle(
                time=start + timedelta(days=i),
                open=float(open_),
                high=float(max(open_, close) * 1.002),
                low=float(min(open_, close) * 0.998),
                close=float(close),
                volume=10.0,
            )
        )
    return OHLCV(symbol="BTC-USD", granularity=86400, candles=candles, source="synthetic")


def test_mean_reversion_only_buys_below_the_band_and_above_the_regime_sma():
    strategy = MeanReversionStrategy(band_period=20, band_k=1.0, regime_period=50, vol_cap=0.0)
    frame = _dip_in_uptrend(step=0.003, dip_pct=0.05).to_frame()
    prepared = strategy.prepare_with_params(frame, 86400)
    entries = 0
    for i in range(60, len(prepared)):
        row = prepared.iloc[i]
        signal = strategy.generate_signal(StrategyContext(symbol="BTC-USD", frame=prepared, index=i, position_qty=0.0))
        if signal.side is Side.LONG:
            entries += 1
            lower = row["mr_mid"] - 1.0 * row["mr_sd"]
            assert row["close"] < lower
            assert row["close"] > row["mr_regime_sma"]
    assert entries >= 1


def test_mean_reversion_volatility_cap_blocks_entries_in_a_storm():
    calm = MeanReversionStrategy(band_period=20, band_k=1.5, regime_period=0, vol_cap=0.0)
    capped = MeanReversionStrategy(band_period=20, band_k=1.5, regime_period=0, vol_cap=0.01)
    frame = make_candles(n=300, granularity=86400, drift=0.001, amplitude=0.2).to_frame()
    prepared_calm = calm.prepare_with_params(frame, 86400)
    prepared_capped = capped.prepare_with_params(frame, 86400)
    calm_entries = sum(
        1
        for i in range(60, len(prepared_calm))
        if calm.generate_signal(StrategyContext(symbol="BTC-USD", frame=prepared_calm, index=i)).side is Side.LONG
    )
    capped_entries = sum(
        1
        for i in range(60, len(prepared_capped))
        if capped.generate_signal(StrategyContext(symbol="BTC-USD", frame=prepared_capped, index=i)).side is Side.LONG
    )
    assert calm_entries > 0
    assert capped_entries == 0, "a 1% annualised vol cap must block every entry on a 20%-amplitude series"


def test_stateful_strategies_reset_between_runs():
    """A cooldown must not leak from one backtest into the next."""
    strategy = DonchianBreakoutStrategy(entry_period=10, exit_period=5, cooldown_bars=1000)
    frame = make_candles(n=200, granularity=86400, drift=0.004, amplitude=0.01).to_frame()
    prepared = strategy.prepare_with_params(frame, 86400)
    # Drive it into a cooldown, then reset and confirm entries are possible again.
    for i in range(20, 80):
        strategy.generate_signal(StrategyContext(symbol="BTC-USD", frame=prepared, index=i))
    assert strategy._state.cooldown_remaining > 0 or strategy._state.last_exit_index is None
    strategy.reset()
    assert strategy._state.cooldown_remaining == 0


# ------------------------------------------------------------------ the engine
def test_backtester_uses_the_strategys_own_required_columns(daily_ohlcv):
    """A strategy that declares no indicators keeps every bar (``()`` is a value)."""
    backtester = Backtester(
        strategy=_NoWarmupStrategy(),
        risk_gate=RiskGate(RiskConfig()),
        engine_config=EngineConfig(initial_equity=10_000.0, taker_fee_bps=40.0, slippage_bps=10.0),
        granularity=86400,
    )
    result = backtester.run(daily_ohlcv, symbol="BTC-USD")
    assert result.full.bars == len(daily_ohlcv) - 5  # only the engine's minimum warm-up, no indicator trim


def test_full_equity_benchmark_is_actually_affordable(daily_ohlcv):
    """The bug that made every benchmark record zero rows: 100% of cash + fee > cash."""
    for fee in (40.0, 60.0, 80.0):
        backtester = Backtester(
            strategy=BuyAndHoldStrategy(),
            risk_gate=RiskGate(benchmark_risk_config()),
            engine_config=EngineConfig(initial_equity=10_000.0, taker_fee_bps=fee, slippage_bps=10.0),
            granularity=86400,
        )
        result = backtester.run(daily_ohlcv, symbol="BTC-USD")
        buys = [t for t in result.trades if t["side"] == "BUY"]
        assert len(buys) == 1, f"{fee} bps: expected exactly one buy, got {result.trades}"
        assert result.trades[0]["qty"] * result.trades[0]["price"] + result.trades[0]["fee"] <= 10_000.0 + 1e-6
        assert result.rejections == {}


def test_split_index_is_slice_relative_and_lands_on_the_declared_bar(daily_ohlcv):
    """Passing an absolute index where a slice-relative one belongs is the
    coordinate-space bug that once shortened every out-of-sample window."""
    window = slice_ohlcv(daily_ohlcv, 500, 800)
    declared = window.candles[120].time
    backtester = Backtester(
        strategy=_NoWarmupStrategy(),
        risk_gate=RiskGate(RiskConfig()),
        engine_config=EngineConfig(initial_equity=10_000.0, taker_fee_bps=40.0, slippage_bps=10.0),
        granularity=86400,
    )
    result = backtester.run(window, symbol="BTC-USD", split_index=120)
    assert result.split_time == declared
    assert result.out_of_sample.start_time == declared
    assert result.out_of_sample.bars == 180


def test_split_index_outside_the_series_is_refused(daily_ohlcv):
    backtester = Backtester(
        strategy=_NoWarmupStrategy(),
        risk_gate=RiskGate(benchmark_risk_config()),
        engine_config=EngineConfig(initial_equity=10_000.0),
        granularity=86400,
    )
    with pytest.raises(ValueError):
        backtester.run(daily_ohlcv, symbol="BTC-USD", split_index=len(daily_ohlcv))


# ----------------------------------------------------------------------- folds
def test_walk_forward_geometry_is_ordered_contiguous_and_exactly_sized(daily_ohlcv):
    folds = walk_forward_folds(daily_ohlcv, folds=4, test_bars=180, prep_bars=730)
    assert [f.index for f in folds] == [0, 1, 2, 3]
    newest = folds[0]
    assert newest.end_index == len(daily_ohlcv)
    for fold in folds:
        # Each fold is exactly test_bars long in the caller's coordinate space.
        assert fold.end_index - (fold.prep_start + fold.split_index) == fold.test_bars
        # And the slice-relative boundary matches the absolute test start.
        assert fold.prep_start + fold.split_index == fold.end_index - fold.test_bars
        assert fold.split_index < fold.slice_bars
        assert fold.test_start == daily_ohlcv.candles[fold.end_index - fold.test_bars].time
        assert fold.test_end == daily_ohlcv.candles[fold.end_index - 1].time
    # Contiguous and non-overlapping, newest first.
    for newer, older in zip(folds, folds[1:]):
        assert older.end_index == newer.end_index - newer.test_bars


def test_every_warmup_length_scores_exactly_the_declared_window(daily_ohlcv):
    """The regression that matters: warm-up rows must not shift the boundary."""
    # prep_bars must exceed the longest warm-up plus the engine's own start
    # offset, or the walk would begin after the fold boundary.
    folds = walk_forward_folds(daily_ohlcv, folds=2, test_bars=90, prep_bars=500)
    for warmup in (0, 25, 169):
        strategy = _NoWarmupStrategy() if warmup == 0 else _WarmupStrategy(warmup)
        backtester = Backtester(
            strategy=strategy,
            risk_gate=RiskGate(RiskConfig()),
            engine_config=EngineConfig(initial_equity=10_000.0),
            granularity=86400,
        )
        for fold in folds:
            window = slice_ohlcv(daily_ohlcv, fold.prep_start, fold.end_index)
            result = backtester.run(window, symbol="BTC-USD", split_index=fold.split_index)
            assert result.out_of_sample.bars == fold.test_bars, f"warm-up {warmup} shifted the window"
            assert result.out_of_sample.start_time == fold.test_start


def test_run_fold_records_the_scored_window_next_to_the_declared_one(daily_ohlcv):
    by_name = {c.name: c for c in CANDIDATES}
    fold = walk_forward_folds(daily_ohlcv, folds=1, test_bars=90, prep_bars=300)[0]
    record = run_fold(by_name["tm_default"], daily_ohlcv, fold, 40.0)
    assert "error" not in record, record.get("error")
    assert record["scored_bars"] == record["declared_bars"] == 90
    assert record["scored_test_start"] == record["declared_test_start"]
    assert record["tier"] == "walk_forward"


# --------------------------------------------------------------------- metrics
def test_cost_decomposition_adds_up(daily_ohlcv):
    by_name = {c.name: c for c in CANDIDATES}
    record = run_full_series(by_name["tm_default"], daily_ohlcv, 40.0)
    assert "error" not in record, record.get("error")
    backtester = Backtester(
        strategy=TrendMomentumStrategy(),
        risk_gate=RiskGate(RiskConfig()),
        engine_config=EngineConfig(initial_equity=10_000.0, taker_fee_bps=40.0, slippage_bps=10.0),
        granularity=86400,
    )
    result = backtester.run(daily_ohlcv, symbol="BTC-USD")
    metrics = compute_metrics(result, "full", initial_equity=10_000.0)
    assert math.isclose(metrics.net_pnl, result.full.final_equity - 10_000.0, rel_tol=1e-9)
    assert math.isclose(metrics.gross_pnl, metrics.net_pnl + metrics.fees_paid + metrics.slippage_cost, rel_tol=1e-9)
    assert metrics.fills > 0
    if metrics.traded_notional > 0:
        assert math.isclose(
            metrics.break_even_fee_bps, metrics.gross_pnl / metrics.traded_notional * 10_000.0, rel_tol=1e-9
        )
    assert 0.0 <= metrics.avg_exposure_pct <= 100.0


def test_a_benchmark_with_no_trades_cannot_claim_a_break_even_fee(daily_ohlcv):
    """No trades means no break-even fee to report — 0.0, never a division error."""
    backtester = Backtester(
        strategy=_NoWarmupStrategy(),
        risk_gate=RiskGate(RiskConfig()),
        engine_config=EngineConfig(initial_equity=10_000.0, taker_fee_bps=40.0),
        granularity=86400,
    )
    window = slice_ohlcv(daily_ohlcv, 0, 60)
    result = backtester.run(window, symbol="BTC-USD", split_index=50)
    # The single entry happens in-sample, so the out-of-sample segment holds an
    # open position but has no trades at all.
    metrics = compute_metrics(result, "out_of_sample", initial_equity=10_000.0)
    assert metrics.traded_notional == 0.0
    assert metrics.break_even_fee_bps == 0.0


# ------------------------------------------------------------------ persistence
def test_research_database_must_be_a_file_not_memory(file_db_url, daily_ohlcv):
    """``sqlite:///:memory:`` gives each connection its own empty database.

    Two engines built from the same in-memory URL see two different databases,
    so a research query returns nothing and looks like "no data was stored".
    A file database is shared, and this test pins that.
    """
    engine_one = init_db(file_db_url)
    repo_one = build_repository(make_session_factory(engine_one))
    repo_one.upsert_candles(daily_ohlcv)

    engine_two = init_db(file_db_url)
    repo_two = build_repository(make_session_factory(engine_two))
    reloaded = repo_two.load_candles(daily_ohlcv.symbol, daily_ohlcv.granularity)
    assert len(reloaded) == len(daily_ohlcv)


# ---------------------------------------------------------------------- sweep
def test_sweep_records_failures_instead_of_dropping_them(daily_ohlcv):
    def boom() -> Strategy:
        raise RuntimeError("factory exploded")

    broken = Candidate(name="broken", family="test", params={}, factory=boom)
    dump = run_sweep(
        [broken], {"BTC-USD": daily_ohlcv}, fee_levels=[40.0], walk_forward=False, prep_bars=100, test_bars=50
    )
    assert dump["meta"]["records"] == 1
    assert dump["meta"]["errors"] == 1
    assert "factory exploded" in dump["records"][0]["error"]


def test_sweep_runs_every_candidate_on_every_symbol_at_every_fee(daily_ohlcv):
    candidates = [c for c in CANDIDATES if c.name in ("tm_default", "bh_full")]
    dump = run_sweep(
        candidates, {"BTC-USD": daily_ohlcv, "ETH-USD": daily_ohlcv},
        fee_levels=[40.0, 60.0], walk_forward=False,
    )
    assert dump["meta"]["records"] == 2 * 2 * 2
    assert dump["meta"]["errors"] == 0


def test_benchmark_beats_every_capped_variant_when_the_asset_rises(daily_ohlcv):
    """The comparison the whole study rests on: on a rising series a 10 %-capped
    variant cannot out-return full exposure, and full exposure is drift, not edge."""
    by_name = {c.name: c for c in CANDIDATES}
    capped = run_full_series(by_name["bh_capped"], daily_ohlcv, 40.0)["segments"]["full"]["net_return_pct"]
    full = run_full_series(by_name["bh_full"], daily_ohlcv, 40.0)["segments"]["full"]["net_return_pct"]
    assert full > capped > 0.0
