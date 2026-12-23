"""Synthetic-only coverage, pairing and uncertainty checks."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts" / "jup_orderbook_gate.py"
SPEC = importlib.util.spec_from_file_location("jup_orderbook_gate", PATH)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def synthetic():
    per_week = 7 * 24 * 12
    grid = pd.date_range("2025-09-01", periods=14 * per_week, freq="5min", tz="UTC")
    i = np.arange(len(grid))
    week = i // per_week
    y = (i // 4) % 2 == 0
    thought_up = y ^ (((i // 4 + 3 * week) % 31) < (4 + week % 4))
    chosen = i % 4 == 0
    p = np.where(chosen, np.where(thought_up, 0.75, 0.25), 0.5)
    flat = (~y) & (i % 193 == 0)
    return pd.DataFrame(
        dict(instrument="JUP-USDT", y=y, flat=flat, candidate=p, baseline=0.5), index=grid,
    ), grid


def test_unsupported_call_rates_withhold_point_even_with_perfect_hits():
    f, grid = synthetic()
    no_calls = gate.evaluate_jup_orderbook(f.assign(candidate=0.5), grid)
    assert no_calls["calls"] == 0
    assert no_calls["accuracy"] is None
    assert no_calls["accuracy_ci95"] is None
    rare = f.assign(candidate=0.5)
    rare.loc[grid[:8], "candidate"] = np.where(rare.y.iloc[:8], 0.9, 0.1)
    result = gate.evaluate_jup_orderbook(rare, grid)
    assert result["hits"] == result["calls"] == 8
    assert result["call_coverage"] == pytest.approx(8 / len(grid))
    assert result["accuracy"] is None
    assert result["status"] == "insufficient_coverage_or_support"


def test_same_calls_scoring_does_not_use_baseline_own_threshold_or_other_targets():
    f, grid = synthetic()
    a = gate.evaluate_jup_orderbook(f, grid)
    assert a["status"] == "passes_historical_jup_gate"
    assert a["accuracy_ci95"][0] >= 0.60
    assert a["advantage_ci95"][0] > 0
    assert a["brier_gain_same_calls_ci95"][0] > 0
    assert a["logloss_gain_same_calls_ci95"][0] > 0
    active = (f.candidate >= 0.60) | (f.candidate <= 0.40)
    assert a["baseline_hits_same_calls"] == (active & f.y & ~f.flat).sum()
    f.loc[~active, "baseline"] = np.where(f.loc[~active, "y"], 0.95, 0.05)
    b = gate.evaluate_jup_orderbook(f, grid)
    assert b["accuracy"] == a["accuracy"]
    assert b["baseline_accuracy_same_calls"] == a["baseline_accuracy_same_calls"]
    assert b["advantage_ci95"] == a["advantage_ci95"]
    assert b["brier_gain_same_calls_ci95"] == a["brier_gain_same_calls_ci95"]
    assert b["brier_gain_all"] < a["brier_gain_all"]
    assert b["status"] == "does_not_pass_jup_gate"


def test_missing_origins_are_not_treated_as_abstention_denominator():
    f, grid = synthetic()
    # Every remaining call is distributed across time; issue here is missing pairs.
    result = gate.evaluate_jup_orderbook(f.iloc[::2], grid)
    assert result["matched_coverage"] == 0.5
    assert result["call_coverage"] == 0.25
    assert result["accuracy"] is None


def test_identical_baseline_can_never_pass_even_above_60_percent():
    f, grid = synthetic()
    result = gate.evaluate_jup_orderbook(f.assign(baseline=f.candidate), grid)
    assert result["accuracy"] > 0.60
    assert result["advantage_ci95"] == [0.0, 0.0]
    assert result["brier_gain_same_calls_ci95"] == [0.0, 0.0]
    assert result["status"] == "does_not_pass_jup_gate"


def test_reject_duplicate_clock_wrong_grid_and_invalid_target():
    f, grid = synthetic()
    with pytest.raises(ValueError, match="unique"):
        gate.evaluate_jup_orderbook(pd.concat([f.iloc[:1], f]), grid)
    with pytest.raises(ValueError, match="contiguous"):
        gate.evaluate_jup_orderbook(f, grid[::2])
    with pytest.raises(ValueError, match="Flat outcome"):
        gate.evaluate_jup_orderbook(f.assign(flat=True), grid)
    with pytest.raises(ValueError, match="unpaired"):
        gate.evaluate_jup_orderbook(f.assign(baseline=np.nan), grid)
