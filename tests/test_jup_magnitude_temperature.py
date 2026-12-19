"""Synthetic unit tests for the fixed, causal magnitude calibration protocol."""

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
        "jup_magnitude_temperature", scripts / "jup_magnitude_temperature.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_outer_and_inner_boundary_labels_are_purged(audit):
    t = pd.to_datetime(
        ["2024-12-31 22:00", "2024-12-31 23:00", "2025-01-01 00:00",
         "2025-03-31 22:00", "2025-03-31 23:00", "2025-04-01 00:00"], utc=True,
    )
    f = pd.DataFrame({"target": t + pd.Timedelta(hours=1)}, index=t)
    prior, evaluate = audit.split(f, t[2], t[5])
    assert prior.index.equals(t[[0]])
    assert evaluate.index.equals(t[[2, 3]])


def fixture(n, start):
    i = pd.date_range(start, periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        dict(
            down=0.05, inside=0.9, up=0.05,
            base_down=0.2, base_inside=0.6, base_up=0.2,
            observed=np.tile([0, 1, 1, 1, 2], n // 5),
        ), index=i,
    )


def test_temperature_corrects_synthetic_overconfidence_without_changing_calls(audit):
    prior = fixture(100, "2024-10-01")
    test = fixture(100, "2025-01-01")
    scale = audit.fit_scale([prior, prior])
    assert 0.25 < scale < 1
    adjusted = audit.probabilities(np.log(test[audit.CLASSES].to_numpy()), scale)
    np.testing.assert_allclose(adjusted, np.tile([0.2, 0.6, 0.2], (len(test), 1)), atol=1e-8)
    result = audit.evaluate(test, scale)
    assert result.brier_gain.mean() > 0
    assert result.log_gain.mean() > 0
    np.testing.assert_allclose(result.brier, result.prior_brier)


def test_scoring_bootstraps_same_weeks_and_weights_horizons_equally(audit):
    i = pd.date_range("2025-01-06", periods=12, freq="7D", tz="UTC")
    fast = pd.DataFrame(dict(n=100, brier_gain=1.0, log_gain=2.0), index=i)
    slow = pd.DataFrame(dict(n=10, brier_gain=0.5, log_gain=0.0), index=i)
    ci = audit.paired_intervals({"5m": fast, "1h": slow}, i[-1] + pd.Timedelta(days=1))
    np.testing.assert_allclose(ci["brier_gain"], [0.03, 0.03])
    np.testing.assert_allclose(ci["log_gain"], [0.01, 0.01])
