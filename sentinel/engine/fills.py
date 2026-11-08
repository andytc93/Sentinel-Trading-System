"""Fill simulation: deterministic slippage and taker fees.

A paper fill is arithmetic, not a guess:

* market **buy**  fills at ``reference * (1 + slippage_bps/10_000)``
* market **sell** fills at ``reference * (1 - slippage_bps/10_000)``
* fee is ``qty * price * taker_fee_bps/10_000``, charged on top (buy) or
  deducted from proceeds (sell)
* a stop fills at the worse of the stop and the bar open (gaps hurt), then
  slippage is applied

Unfavourable by construction: slippage always moves the price against us.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

BPS = 10_000.0


def _round(value: float, places: int = 8) -> float:
    return float(round(value, places))


@dataclass(frozen=True)
class FillConfig:
    taker_fee_bps: float = 40.0
    slippage_bps: float = 10.0

    def __post_init__(self) -> None:
        if self.taker_fee_bps < 0:
            raise ValueError("taker_fee_bps must be >= 0")
        if self.slippage_bps < 0:
            raise ValueError("slippage_bps must be >= 0")


@dataclass(frozen=True)
class Fill:
    symbol: str
    side: str  # "BUY" or "SELL"
    qty: float
    reference_price: float
    price: float
    fee: float
    slippage_cost: float
    notional: float
    ts: datetime
    order_id: str | None = None
    order_type: str = "market"

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "side": self.side,
            "qty": self.qty,
            "reference_price": self.reference_price,
            "price": self.price,
            "fee": self.fee,
            "slippage_cost": self.slippage_cost,
            "notional": self.notional,
            "ts": self.ts.isoformat(),
            "order_id": self.order_id,
            "order_type": self.order_type,
        }


class FillModel:
    """Turns a reference price into an executed price plus a fee."""

    def __init__(self, config: FillConfig | None = None) -> None:
        self.config = config or FillConfig()

    # ------------------------------------------------------------- pricing
    def market_price(self, side: str, reference_price: float) -> float:
        if reference_price <= 0:
            raise ValueError(f"reference_price must be positive, got {reference_price}")
        slip = self.config.slippage_bps / BPS
        side_up = side.upper()
        if side_up == "BUY":
            return reference_price * (1.0 + slip)
        if side_up == "SELL":
            return reference_price * (1.0 - slip)
        raise ValueError(f"side must be BUY or SELL, got {side!r}")

    def fee(self, notional: float) -> float:
        return _round(abs(notional) * self.config.taker_fee_bps / BPS)

    def affordable_qty(self, cash: float, reference_price: float, reserve_fraction: float = 0.0) -> float:
        """Largest quantity whose *total* cash cost fits inside ``cash``.

        Total cost of a simulated market buy is ``qty * fill_price + fee`` where
        ``fill_price = reference * (1 + slippage)`` and the fee is charged on
        that notional. Sizing naively as ``cash / reference_price`` therefore
        asks for more money than the account has — the portfolio then refuses
        the fill with ``OrderError: insufficient cash`` and a full-equity
        benchmark records nothing at all. This solves

            qty * price * (1 + slippage) * (1 + fee_rate) <= cash * (1 - reserve)

        and floors to 8 decimals, so the cost is always within budget by
        construction. Deterministic: same inputs, same quantity.
        """
        if not (cash > 0) or not (reference_price > 0):
            return 0.0
        if not 0.0 <= reserve_fraction < 1.0:
            raise ValueError(f"reserve_fraction must be within [0, 1), got {reserve_fraction}")
        buy_price = self.market_price("BUY", reference_price)
        unit_cost = buy_price * (1.0 + self.config.taker_fee_bps / BPS)
        budget = cash * (1.0 - reserve_fraction)
        qty = budget / unit_cost
        qty = _round(qty)  # 8 dp, never rounded up by more than 5e-9
        if qty <= 0:
            return 0.0
        # Guard the rounding: shave until the cost genuinely fits.
        while qty > 0 and qty * buy_price + self.fee(qty * buy_price) > cash:
            qty = _round(qty - 1e-8)
        return max(qty, 0.0)

    def stop_price(
        self,
        side: str,
        stop_price: float,
        bar_open: float,
        bar_high: float,
        bar_low: float,
    ) -> float | None:
        """Return the fill price if the stop triggers inside this bar, else None."""
        side_up = side.upper()
        if side_up == "SELL":
            if bar_low > stop_price:
                return None
            base = min(stop_price, bar_open)  # a gap down fills at the open, worse than the stop
        elif side_up == "BUY":
            if bar_high < stop_price:
                return None
            base = max(stop_price, bar_open)
        else:
            raise ValueError(f"side must be BUY or SELL, got {side!r}")
        return self.market_price(side_up, max(base, 1e-12))

    # -------------------------------------------------------------- building
    def simulate_market_fill(
        self,
        symbol: str,
        side: str,
        qty: float,
        reference_price: float,
        ts: datetime | None = None,
        order_id: str | None = None,
        order_type: str = "market",
        price_override: float | None = None,
    ) -> Fill:
        if qty <= 0:
            raise ValueError(f"qty must be positive, got {qty}")
        price = price_override if price_override is not None else self.market_price(side, reference_price)
        notional = qty * price
        slippage_cost = abs(price - reference_price) * qty
        return Fill(
            symbol=symbol,
            side=side.upper(),
            qty=qty,
            reference_price=reference_price,
            price=price,
            fee=self.fee(notional),
            slippage_cost=_round(slippage_cost),
            notional=_round(notional),
            ts=ts or datetime.now(timezone.utc),
            order_id=order_id,
            order_type=order_type,
        )

    def simulate_stop_fill(
        self,
        symbol: str,
        side: str,
        qty: float,
        stop_price: float,
        bar_open: float,
        bar_high: float,
        bar_low: float,
        ts: datetime | None = None,
        order_id: str | None = None,
    ) -> Fill | None:
        fill_price = self.stop_price(side, stop_price, bar_open, bar_high, bar_low)
        if fill_price is None:
            return None
        return self.simulate_market_fill(
            symbol=symbol,
            side=side,
            qty=qty,
            reference_price=stop_price,
            ts=ts,
            order_id=order_id,
            order_type="stop",
            price_override=fill_price,
        )


__all__ = ["FillConfig", "Fill", "FillModel", "BPS"]
