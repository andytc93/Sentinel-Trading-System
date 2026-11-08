"""Configuration loading: YAML files plus a few environment overrides.

Nothing in this package hard-codes a limit, a threshold or a strategy parameter:
they all arrive from ``config/*.yaml``. The only exception is the
``trading_mode`` invariant, which is enforced *in code* and can never be
overridden to anything but ``paper``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .data.validation import ValidationConfig
from .engine.fills import FillConfig
from .engine.paper import EngineConfig
from .errors import ConfigError
from .risk import RiskConfig
from .safety import assert_paper_mode

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_DIR = REPO_ROOT / "config"


def config_dir() -> Path:
    return Path(os.environ.get("SENTINEL_CONFIG_DIR", DEFAULT_CONFIG_DIR))


def load_yaml(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise ConfigError(f"config file not found: {file_path}")
    try:
        data = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"could not parse {file_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{file_path} must contain a mapping at the top level")
    return data


@dataclass
class Settings:
    trading_mode: str = "paper"
    symbols: list[str] = field(default_factory=lambda: ["BTC-USD"])
    granularity: int = 3600
    candles_per_fetch: int = 300
    max_data_age_seconds: int = 7200
    database_url: str = "sqlite:////srv/sentinel-trading/sentinel.db"
    initial_equity: float = 10_000.0
    cycle_seconds: float = 5.0
    paper_cycles: int = 3
    log_level: str = "INFO"
    log_file: str | None = "logs/sentinel.jsonl"
    min_candles: int = 60
    gap_tolerance_fraction: float = 0.02
    max_missing_candles: int = 2
    max_bar_move_pct: float = 35.0
    backtest_split_fraction: float = 0.7
    backtest_warmup_bars: int = 40

    def __post_init__(self) -> None:
        assert_paper_mode(self.trading_mode)
        if not self.symbols:
            raise ConfigError("settings.symbols must list at least one pair")
        if self.granularity not in (60, 300, 900, 3600, 21600, 86400):
            raise ConfigError(f"settings.granularity {self.granularity} is not a Coinbase-allowed value")
        if self.initial_equity <= 0:
            raise ConfigError("settings.initial_equity must be positive")
        if not 0 < self.backtest_split_fraction < 1:
            raise ConfigError("settings.backtest_split_fraction must be between 0 and 1")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Settings":
        payload = dict(data)
        backtest = payload.pop("backtest", {}) or {}
        if "split_fraction" in backtest:
            payload["backtest_split_fraction"] = backtest["split_fraction"]
        if "warmup_bars" in backtest:
            payload["backtest_warmup_bars"] = backtest["warmup_bars"]
        allowed = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        unknown = set(payload) - allowed
        if unknown:
            raise ConfigError(f"unknown settings keys: {sorted(unknown)}")
        return cls(**payload)

    def validation_config(self) -> ValidationConfig:
        return ValidationConfig(
            max_data_age_seconds=self.max_data_age_seconds,
            min_candles=self.min_candles,
            gap_tolerance_fraction=self.gap_tolerance_fraction,
            max_missing_candles=self.max_missing_candles,
            max_bar_move_pct=self.max_bar_move_pct,
        )


def load_settings(path: str | Path | None = None) -> Settings:
    file_path = Path(path) if path else config_dir() / "settings.yaml"
    data = load_yaml(file_path)
    # DATABASE_URL from the environment always wins (owner's Postgres).
    if os.environ.get("DATABASE_URL"):
        data["database_url"] = os.environ["DATABASE_URL"]
    return Settings.from_dict(data)


def load_risk_config(path: str | Path | None = None) -> RiskConfig:
    file_path = Path(path) if path else config_dir() / "risk.yaml"
    return RiskConfig.from_dict(load_yaml(file_path))


def load_strategy_config(path: str | Path | None = None) -> dict[str, Any]:
    file_path = Path(path) if path else config_dir() / "strategy.yaml"
    data = load_yaml(file_path)
    if "strategy" not in data:
        raise ConfigError(f"{file_path} must contain a 'strategy' mapping")
    return data


def load_fill_config(path: str | Path | None = None) -> FillConfig:
    file_path = Path(path) if path else config_dir() / "risk.yaml"
    data = load_yaml(file_path)
    fees = data.get("fees") or {}
    allowed = {"taker_fee_bps", "slippage_bps"}
    unknown = set(fees) - allowed
    if unknown:
        raise ConfigError(f"unknown fee settings: {sorted(unknown)}")
    return FillConfig(**fees)


def build_engine_config(
    settings: Settings,
    fill: FillConfig,
    trading_mode: str | None = None,
) -> EngineConfig:
    """Compose the engine config, re-asserting paper mode on the way through."""
    mode = assert_paper_mode(trading_mode or settings.trading_mode)
    return EngineConfig(
        initial_equity=settings.initial_equity,
        taker_fee_bps=fill.taker_fee_bps,
        slippage_bps=fill.slippage_bps,
        cycle_seconds=settings.cycle_seconds,
        candle_window=max(settings.candles_per_fetch, 120),
        trading_mode=mode,
    )


__all__ = [
    "Settings",
    "config_dir",
    "load_yaml",
    "load_settings",
    "load_risk_config",
    "load_strategy_config",
    "load_fill_config",
    "build_engine_config",
    "REPO_ROOT",
    "DEFAULT_CONFIG_DIR",
]
