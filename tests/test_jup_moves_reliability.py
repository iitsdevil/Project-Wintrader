"""Synthetic-only checks for the passive three-way JUP reliability audit."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def audit(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "jup_moves_reliability", scripts / "jup_moves_reliability.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture():
    idx = pd.date_range("2025-01-01", periods=3, freq="5min", tz="UTC")
    return pd.DataFrame(
        dict(
            target=idx + pd.Timedelta(minutes=5), observed=[0, 1, 2],
            **{"return": [-0.005, 0.004999, 0.005]},
            down=[0.75, 0.005, 0.0], inside=[0.245, 0.995, 0.0], up=[0.005, 0.0, 1.0],
            base_down=1 / 3, base_inside=1 / 3, base_up=1 / 3,
        ),
        index=idx,
    )


def test_exact_move_edges_and_unsafe_rows(audit):
    f = fixture()
    assert audit.validated(f, "5m", audit.LOCK).equals(f)
    with pytest.raises(ValueError, match="target"):
        audit.validated(f.assign(observed=[1, 1, 2]), "5m", audit.LOCK)
    with pytest.raises(ValueError, match="probability"):
        audit.validated(f.assign(base_up=0.9), "5m", audit.LOCK)
    with pytest.raises(ValueError, match="clock"):
        audit.validated(f, "5m", f.target.iloc[-1])


def test_baseline_paired_scoring_and_fixed_bin_boundaries(audit):
    f = fixture()
    t = audit.terms(f)
    assert t.top_correct.all()
    assert (t.brier_gain > 0).all() and (t.log_gain > 0).all()
    assert t.down_bias.tolist() == [-0.25, 0.005, 0.0]
    full = audit.reliability(f, f.index[0], f.target.iloc[-1])
    buckets = full["up"]["bins"]
    assert [row["low"] for row in buckets] == [0, 0.005, 0.5]
    assert [row["events"] for row in buckets] == [0, 0, 1]
    assert all(row["bias_ci95"] is None for row in buckets)


def test_scheduled_opportunities_and_short_block_support(audit):
    f = fixture()
    a = f.index[0]
    end = a + pd.Timedelta(minutes=25)
    p = audit.period(audit.terms(f), a, end, end, 300)
    assert (p["scheduled"], p["rows"], p["coverage"]) == (4, 3, 0.75)
    assert p["week_ci95"] is None
    idx = pd.date_range("2025-01-06", periods=12, freq="7D", tz="UTC")
    term = pd.DataFrame(dict(rows=1, gain=0.003), index=idx)
    ci = audit.shared_ci(term, idx[0], idx[-1] + pd.Timedelta(days=7), ["gain"])
    np.testing.assert_allclose(ci["gain"], [0.003, 0.003])
