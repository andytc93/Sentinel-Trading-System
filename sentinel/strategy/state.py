"""Causal, replayable per-bar state shared by the stateful research strategies.

Two clocks live here, and both are measured **in bars**, not in wall-clock time:

* a **re-entry cooldown** — how many bars must elapse after the strategy's own
  exit intent before it may enter again;
* a **holding clock** — how many bars a position has been open, so a
  mean-reversion trade can time out instead of waiting forever for a target that
  never arrives.

Why this is a separate object rather than two integers inside a strategy:

1. **Reproducibility.** The state is driven by the strategy's *own intents*, not
   by fills. A cooldown measured from fills would depend on whether the risk
   gate approved an order, so the same bars with a different account size would
   produce different signals — and the research result would no longer be a
   property of the data. Measured from intent, the whole state is replayable
   from bars alone.
2. **Causality.** :meth:`_StateMachine.observe` is called once per evaluated
   bar, *after* that bar's decision, and only ever reads state produced by bars
   at or before it. A replay truncated at bar *t* therefore sees exactly the
   state the full run saw at bar *t* — no lookahead, and truncation-invariant.
3. **Testability.** Cooldown arithmetic is the kind of thing that silently goes
   off by one; here it is one small class with its own unit tests.

Bars, not seconds: the stored research series has genuine holes (ten hourly
bars are missing from Coinbase's own data), so "24 hours of cooldown" expressed
in seconds would mean 23 bars across a gap. Counting evaluated bars keeps the
parameter meaning the same thing on every series.
"""

from __future__ import annotations

ENTER = "enter"
EXIT = "exit"
NONE = "none"

__all__ = ["ENTER", "EXIT", "NONE", "_StateMachine"]


class _StateMachine:
    """Cooldown and holding clock, advanced once per evaluated bar.

    Parameters
    ----------
    cooldown_bars:
        Bars that must pass after an exit before a new entry is allowed.
        ``0`` disables the cooldown.
    max_hold_bars:
        Bars after which an open position should be closed regardless of price.
        ``0`` disables the holding clock.
    """

    def __init__(self, cooldown_bars: int = 0, max_hold_bars: int = 0) -> None:
        for label, value in (("cooldown_bars", cooldown_bars), ("max_hold_bars", max_hold_bars)):
            if int(value) < 0:
                raise ValueError(f"{label} must be >= 0, got {value!r}")
        self.cooldown_bars = int(cooldown_bars)
        self.max_hold_bars = int(max_hold_bars)
        self.reset()

    # ------------------------------------------------------------- lifecycle
    def reset(self) -> None:
        """Return to the state a fresh series starts in."""
        self._last_bar_index: int | None = None
        self._cooldown_remaining = 0
        self._held_bars = 0
        self._last_exit_index: int | None = None

    # -------------------------------------------------------------- queries
    @property
    def cooldown_remaining(self) -> int:
        return self._cooldown_remaining

    @property
    def held_bars(self) -> int:
        return self._held_bars

    @property
    def last_exit_index(self) -> int | None:
        return self._last_exit_index

    def can_enter(self) -> bool:
        """True when the cooldown has elapsed (or was never triggered)."""
        return self._cooldown_remaining == 0

    def hold_expired(self) -> bool:
        """True when the holding clock has run out and the position must close."""
        return self.max_hold_bars > 0 and self._held_bars >= self.max_hold_bars

    # ------------------------------------------------------------- advance
    def observe(self, bar_index: int, action: str = NONE, in_position: bool = False) -> None:
        """Advance the state by one evaluated bar.

        ``action`` is what the strategy *decided* on this bar (``ENTER``,
        ``EXIT`` or ``NONE``) — never what the broker did.
        """
        if action not in (ENTER, EXIT, NONE):
            raise ValueError(f"action must be one of {ENTER!r}/{EXIT!r}/{NONE!r}, got {action!r}")
        if self._last_bar_index is not None and bar_index < self._last_bar_index:
            raise ValueError(
                f"state machine moved backwards: bar {bar_index} after bar {self._last_bar_index}; "
                "bars must be observed in ascending order"
            )
        self._last_bar_index = bar_index

        if action == EXIT:
            # Cooldown starts *now*: the bar of the exit itself does not count,
            # the next `cooldown_bars` bars are blocked.
            self._cooldown_remaining = self.cooldown_bars
            self._held_bars = 0
            self._last_exit_index = bar_index
            return
        if action == ENTER:
            self._held_bars = 0
            return
        if in_position:
            self._held_bars += 1
            return
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

    # ---------------------------------------------------------------- repr
    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"_StateMachine(cooldown_bars={self.cooldown_bars}, max_hold_bars={self.max_hold_bars}, "
            f"cooldown_remaining={self._cooldown_remaining}, held_bars={self._held_bars})"
        )
