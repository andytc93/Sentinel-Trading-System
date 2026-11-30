"""Tests for the research-tables frequency gate (scripts/research_tables.py).

The published daily 40 bps table is only comparable to a DAILY dump; the gate
must refuse to compare it against an hourly dump. Regression for the bug the
Task 3c report flagged (a nonsense daily-vs-hourly gate printed for hourly
dumps) and the fix committed at 1f514ae.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import research_tables as rt  # noqa: E402


def _dump(granularity, symbols=("BTC-USD", "ETH-USD"), records=None):
    meta = {"candidates": 2, "records": 0, "errors": 0, "fee_levels": [40.0],
            "slippage_bps": 10.0, "folds": 4, "test_bars": 1440, "prep_bars": 2000}
    if granularity is not None:
        meta["coverage"] = {s: {"granularity": granularity, "bars": 100,
                                "first": "2024-01-01T00:00:00+00:00",
                                "last": "2024-01-05T00:00:00+00:00"}
                            for s in symbols}
    return {"meta": meta, "records": records or []}


def _strategy_record(symbol, net):
    return {"candidate": "tm_default", "symbol": symbol, "tier": "full",
            "fee_bps": 40.0, "benchmark": False, "fold": None,
            "segments": {"full": {"net_return_pct": net}}}


def test_dump_frequency_reads_coverage():
    assert rt.dump_frequency(_dump(3600)) == 3600
    assert rt.dump_frequency(_dump(86400)) == 86400


def test_dump_frequency_none_when_mixed_or_absent():
    mixed = _dump(3600)
    mixed["meta"]["coverage"]["ETH-USD"]["granularity"] = 86400
    assert rt.dump_frequency(mixed) is None
    assert rt.dump_frequency(_dump(None)) is None


def test_gate_skips_non_daily_dump(capsys):
    rt.gate_table(_dump(3600), 3600)
    out = capsys.readouterr().out
    assert "GATE: skipped" in out
    assert "hourly, not daily" in out
    assert "vs this rebuild" not in out


def test_gate_infers_frequency_from_dump(capsys):
    rt.gate_table(_dump(3600))  # frequency omitted -> derived from coverage
    out = capsys.readouterr().out
    assert "GATE: skipped" in out


def test_gate_compares_daily_dump(capsys):
    dump = _dump(86400, records=[_strategy_record("BTC-USD", 1.5),
                                 _strategy_record("ETH-USD", 2.5)])
    rt.gate_table(dump, 86400)
    out = capsys.readouterr().out
    assert "GATE: published daily 40 bps table vs this rebuild" in out
    assert "rebuilt" in out
    assert "delta" in out
