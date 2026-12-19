"""Synthetic tests for the retrospective JUP confidence diagnostic."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "jup_confidence_audit", ROOT / "scripts" / "jup_confidence_audit.py"
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
sys.path.remove(str(ROOT / "scripts"))


def calendar():
    return pd.date_range("2025-01-06", periods=20, freq="7D", tz="UTC")


def test_fixed_masks_and_flats_count_against_both_models():
    idx = pd.date_range("2025-01-06", periods=4, freq="h", tz="UTC")
    f = pd.DataFrame(
        dict(score=[0.20, -0.2, -0.10, -0.30], ret=[0.02, 0.0, -0.02, -0.01],
             watch=[2, 0, 0, 1], up=[0.2, 0.1, 0.1, 0.1], down=[0.1, 0.2, 0.2, 0.2]),
        index=idx,
    )
    masks = audit.eligible_masks(f)
    assert masks["all"].sum() == 4
    assert masks["surge_alert"].sum() == 3
    assert masks["surge_selective"].sum() == 2
    calls = audit.paired(f, masks["surge_selective"])
    assert calls.hits.tolist() == [True, False]
    assert calls.base_hits.tolist() == [True, False]
    assert calls.flats.tolist() == [False, True]
    grid = calendar()
    result = audit.evaluate(calls, audit.weekly(calls, grid), audit.shared_draws(grid, 500), 4, 100)
    assert result["coverage"] == 0.02
    assert result["accuracy"] == 0.50
    assert result["status"] == "insufficient_coverage_or_support"


def test_shared_draws_respect_year_mix_and_family_bounds():
    grid = pd.date_range("2025-10-06", periods=22, freq="7D", tz="UTC")
    draws = audit.shared_draws(grid, 5000)
    assert (draws[:, grid.year == 2025].sum(axis=1) == (grid.year == 2025).sum()).all()
    assert (draws[:, grid.year == 2026].sum(axis=1) == (grid.year == 2026).sum()).all()
    weeks = np.array([[20, 10 + (i % 7), 11, 0] for i in range(len(grid))], dtype=float)
    paired = audit.uncertainty(weeks, draws)
    duplicate = audit.uncertainty(weeks, draws)
    np.testing.assert_allclose(paired["paired_gain_ci95"], duplicate["paired_gain_ci95"])
    lower, upper = paired["nominal_ci95"]
    adj_lower, adj_upper = paired["familywise_ci95"]
    assert adj_lower <= lower < upper <= adj_upper
    assert paired["effective_weeks"] == pytest.approx(len(grid))


def test_one_week_concentration_and_degenerate_perfection_are_not_evidence():
    grid = calendar()
    draws = audit.shared_draws(grid, 1000)
    weeks = np.array([[1000, 950, 510, 0]] + [[1, 0, 0, 0]] * (len(grid)-1), dtype=float)
    stats = audit.uncertainty(weeks, draws)
    assert stats["active_weeks"] == len(grid)
    assert stats["effective_weeks"] < 2
    assert stats["familywise_ci95"] is None
    perfect = np.array([[20, 20, 10, 0]] * len(grid), dtype=float)
    stats = audit.uncertainty(perfect, draws)
    assert stats["effective_calls"] is None
    assert stats["familywise_ci95"] is None
