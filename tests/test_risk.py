"""Risk-gate tests: every rejection reason, sizing, and the duplicate guard.

Each rejection test is written so exactly one rule can fire, so the assertion on
``reason_code`` is meaningful rather than incidental.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from sentinel.risk import (
    MarketDataState,
    OrderIntent,
    PortfolioState,
    RecentOrder,
    RejectReason,
    RiskConfig,
    RiskContext,
    RiskGate,
    build_risk_context,
)

UTC = timezone.utc
NOW = datetime(2026, 10, 28, 12, 0, 0, tzinfo=UTC)


def gate(config: RiskConfig | None = None, **overrides) -> RiskGate:
    base = config or RiskConfig()
    if overrides:
        base = RiskConfig(**{**base.as_dict(), **overrides})
    return RiskGate(base)


def context(
    intent: OrderIntent | None = None,
    equity: float = 10_000.0,
    cash: float = 10_000.0,
    price: float = 100.0,
    positions: dict | None = None,
    marks: dict | None = None,
    age_seconds: float = 0.0,
    kill_switch: bool = False,
    suspicious: bool = False,
    day_start_equity: float | None = None,
    peak_equity: float | None = None,
    recent_orders: list | None = None,
) -> RiskContext:
    return RiskContext(
        intent=intent
        or OrderIntent(symbol="BTC-USD", side="LONG", qty=0.0, price=price, stop=price * 0.95),
        portfolio=PortfolioState(
            equity=equity,
            cash=cash,
            positions=positions or {},
            marks=marks or {},
            day_start_equity=day_start_equity if day_start_equity is not None else equity,
            peak_equity=peak_equity if peak_equity is not None else equity,
        ),
        market_data=MarketDataState(age_seconds=age_seconds, suspicious=suspicious),
        kill_switch=kill_switch,
        recent_orders=recent_orders or [],
        now=NOW,
    )


# ------------------------------------------------------------------ approvals
def test_approved_entry_with_auto_sizing():
    verdict = gate().evaluate(context())
    assert verdict.approved is True
    assert verdict.reason_code == RejectReason.APPROVED.value
    # notional cap = 10% of 10_000 = 1_000 -> 10 units at 100
    assert verdict.approved_qty == pytest.approx(10.0)
    assert len(verdict.checks) == 12  # every rule recorded, not short-circuited
    assert all(check.passed for check in verdict.checks)


def test_sizing_takes_the_tighter_of_notional_and_risk_budget():
    # 50% notional cap = 5_000 -> 50 units, but 1% risk budget = 100 over a
    # 5-dollar stop distance -> 20 units. Risk wins.
    verdict = gate(max_position_pct_of_equity=50.0).evaluate(
        context(intent=OrderIntent(symbol="BTC-USD", side="LONG", qty=0.0, price=100.0, stop=95.0))
    )
    assert verdict.approved is True
    assert verdict.approved_qty == pytest.approx(20.0)


def test_sizing_is_deterministic():
    gate_ = gate()
    assert gate_.size_position(10_000.0, 100.0, 95.0) == gate_.size_position(10_000.0, 100.0, 95.0)
    assert gate_.size_position(0.0, 100.0, 95.0) == 0.0
    assert gate_.size_position(10_000.0, 0.0, 95.0) == 0.0


# ------------------------------------------------------------------ rejections
def test_reject_kill_switch_engaged():
    verdict = gate().evaluate(context(kill_switch=True))
    assert verdict.approved is False
    assert verdict.reason_code == RejectReason.KILL_SWITCH_ENGAGED.value
    assert "kill switch" in verdict.message


def test_kill_switch_still_allows_reduce_only_exit():
    exit_intent = OrderIntent(symbol="BTC-USD", side="FLAT", qty=1.0, price=100.0, reduce_only=True)
    verdict = gate().evaluate(context(intent=exit_intent, positions={"BTC-USD": 1.0}, marks={"BTC-USD": 100.0}, cash=99.0, kill_switch=True))
    assert verdict.approved is True
    assert verdict.approved_qty == pytest.approx(1.0)


def test_kill_switch_can_be_configured_to_block_exits():
    exit_intent = OrderIntent(symbol="BTC-USD", side="FLAT", qty=1.0, price=100.0, reduce_only=True)
    verdict = gate(kill_switch_blocks_exits=True).evaluate(
        context(intent=exit_intent, positions={"BTC-USD": 1.0}, marks={"BTC-USD": 100.0}, kill_switch=True)
    )
    assert verdict.reason_code == RejectReason.KILL_SWITCH_ENGAGED.value


def test_reject_stale_data():
    verdict = gate().evaluate(context(age_seconds=7201))
    assert verdict.approved is False
    assert verdict.reason_code == RejectReason.STALE_DATA.value


def test_stale_data_limit_is_configurable():
    assert gate(max_data_age_seconds=60).evaluate(context(age_seconds=61)).reason_code == RejectReason.STALE_DATA.value
    assert gate(max_data_age_seconds=600).evaluate(context(age_seconds=61)).approved is True


def test_reject_suspicious_data():
    verdict = gate().evaluate(context(suspicious=True))
    assert verdict.reason_code == RejectReason.SUSPICIOUS_DATA.value


def test_reject_daily_loss_limit():
    verdict = gate().evaluate(context(equity=9_400.0, cash=9_400.0, day_start_equity=10_000.0, peak_equity=10_000.0))
    assert verdict.approved is False
    assert verdict.reason_code == RejectReason.DAILY_LOSS_LIMIT_HIT.value
    # exactly at the limit is a breach, not a pass
    assert gate().evaluate(
        context(equity=9_500.0, cash=9_500.0, day_start_equity=10_000.0, peak_equity=10_000.0)
    ).reason_code == RejectReason.DAILY_LOSS_LIMIT_HIT.value


def test_reject_max_drawdown():
    verdict = gate().evaluate(
        context(equity=7_500.0, cash=7_500.0, day_start_equity=7_500.0, peak_equity=10_000.0)
    )
    assert verdict.approved is False
    assert verdict.reason_code == RejectReason.MAX_DRAWDOWN_EXCEEDED.value
    assert "drawdown" in verdict.message


def test_reject_duplicate_order_within_cooldown():
    recent = [RecentOrder(symbol="BTC-USD", side="LONG", ts=NOW - timedelta(seconds=10))]
    verdict = gate().evaluate(context(recent_orders=recent))
    assert verdict.approved is False
    assert verdict.reason_code == RejectReason.DUPLICATE_ORDER.value
    assert "cooldown is 300s" in verdict.message


def test_duplicate_guard_ignores_other_symbol_side_and_old_orders():
    recent = [
        RecentOrder(symbol="ETH-USD", side="LONG", ts=NOW - timedelta(seconds=5)),
        RecentOrder(symbol="BTC-USD", side="FLAT", ts=NOW - timedelta(seconds=5)),
        RecentOrder(symbol="BTC-USD", side="LONG", ts=NOW - timedelta(seconds=301)),
    ]
    assert gate().evaluate(context(recent_orders=recent)).approved is True


def test_duplicate_guard_disabled_with_zero_cooldown():
    recent = [RecentOrder(symbol="BTC-USD", side="LONG", ts=NOW - timedelta(seconds=1))]
    assert gate(duplicate_order_cooldown_seconds=0).evaluate(context(recent_orders=recent)).approved is True


def test_reject_position_size_cap():
    intent = OrderIntent(symbol="BTC-USD", side="LONG", qty=25.0, price=100.0, stop=95.0)  # 2_500 notional > 1_000 cap
    verdict = gate().evaluate(context(intent=intent))
    assert verdict.approved is False
    assert verdict.reason_code == RejectReason.POSITION_SIZE_CAP_EXCEEDED.value
    assert "per-trade cap" in verdict.message


def test_reject_dust_order_via_auto_sizing():
    # 10% of 10 equity = 1 notional, below the 10-unit minimum -> size collapses to 0
    verdict = gate(min_order_notional=10.0).evaluate(context(equity=10.0, cash=10.0))
    assert verdict.reason_code == RejectReason.POSITION_SIZE_CAP_EXCEEDED.value
    assert "size resolves to zero" in verdict.message


def test_reject_symbol_concentration():
    verdict = gate(max_gross_exposure_pct=90.0).evaluate(
        context(positions={"BTC-USD": 15.0}, marks={"BTC-USD": 100.0}, cash=8_500.0, equity=10_000.0)
    )
    assert verdict.approved is False
    assert verdict.reason_code == RejectReason.SYMBOL_CONCENTRATION_EXCEEDED.value
    assert "concentration cap" in verdict.message


def test_reject_max_gross_exposure():
    verdict = gate(max_symbol_concentration_pct=50.0, max_gross_exposure_pct=20.0).evaluate(
        context(positions={"ETH-USD": 15.0}, marks={"ETH-USD": 100.0}, cash=8_500.0, equity=10_000.0)
    )
    assert verdict.approved is False
    assert verdict.reason_code == RejectReason.MAX_EXPOSURE_EXCEEDED.value


def test_reject_max_open_positions():
    verdict = gate(max_open_positions=1).evaluate(
        context(positions={"ETH-USD": 5.0}, marks={"ETH-USD": 100.0}, cash=9_000.0, equity=9_500.0)
    )
    assert verdict.approved is False
    assert verdict.reason_code == RejectReason.MAX_OPEN_POSITIONS_EXCEEDED.value


def test_adding_to_an_existing_symbol_is_not_a_new_position():
    verdict = gate(max_open_positions=1, max_symbol_concentration_pct=90.0).evaluate(
        context(positions={"BTC-USD": 1.0}, marks={"BTC-USD": 100.0}, cash=9_900.0, equity=10_000.0)
    )
    assert verdict.approved is True


def test_reject_insufficient_equity():
    intent = OrderIntent(symbol="BTC-USD", side="LONG", qty=5.0, price=100.0, stop=95.0)
    verdict = gate().evaluate(context(intent=intent, cash=100.0))
    assert verdict.approved is False
    assert verdict.reason_code == RejectReason.INSUFFICIENT_EQUITY.value


@pytest.mark.parametrize(
    "intent, expected_snippet",
    [
        (OrderIntent(symbol="BTC-USD", side="LONG", qty=-1.0, price=100.0), "quantity"),
        (OrderIntent(symbol="BTC-USD", side="LONG", qty=1.0, price=0.0), "price"),
        (OrderIntent(symbol="", side="LONG", qty=1.0, price=100.0), "symbol"),
        (OrderIntent(symbol="BTC-USD", side="SIDEWAYS", qty=1.0, price=100.0), "side"),
        (OrderIntent(symbol="BTC-USD", side="LONG", qty=1.0, price=100.0, stop=101.0), "must sit below"),
        (OrderIntent(symbol="BTC-USD", side="LONG", qty=1.0, price=100.0, take_profit=99.0), "must sit above"),
        (OrderIntent(symbol="BTC-USD", side="LONG", qty=1.0, price=100.0, order_type="market_on_close"), "order_type"),
    ],
)
def test_reject_invalid_order(intent, expected_snippet):
    verdict = gate().evaluate(context(intent=intent))
    assert verdict.approved is False
    assert verdict.reason_code == RejectReason.INVALID_ORDER.value
    assert expected_snippet in verdict.message


# ------------------------------------------------------- config sanity checks
@pytest.mark.parametrize("field", ["max_position_pct_of_equity", "max_drawdown_pct", "daily_loss_limit_pct"])
def test_risk_config_rejects_non_positive_limits(field):
    from sentinel.errors import ConfigError

    with pytest.raises(ConfigError):
        RiskConfig(**{field: 0})


def test_risk_config_rejects_unknown_keys():
    from sentinel.errors import ConfigError

    with pytest.raises(ConfigError):
        RiskConfig.from_dict({"risk": {"max_leverage": 10}})


def test_verdict_is_serialisable():
    verdict = gate().evaluate(context(suspicious=True))
    payload = verdict.as_dict()
    assert payload["approved"] is False
    assert payload["reason_code"] == "SUSPICIOUS_DATA"
    assert payload["checks"][3]["name"] == "data_sanity"


def test_build_risk_context_helper():
    ctx = build_risk_context(
        intent=OrderIntent(symbol="BTC-USD", side="LONG", qty=0.0, price=100.0),
        positions={}, marks={}, cash=1000.0, equity=1000.0, age_seconds=5.0, now=NOW,
    )
    assert ctx.portfolio.equity == 1000.0
    assert ctx.portfolio.drawdown_pct == 0.0
