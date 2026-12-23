"""Offline synthetic checks for the existing JUP/SOL 1h study."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import jup_leader_beta_audit

    return jup_leader_beta_audit


@pytest.mark.parametrize("change", ["off-grid", "non-UTC"])
def test_native_hour_archive_cannot_shift_forecast_origins(pilot, tmp_path, monkeypatch, change):
    monkeypatch.setattr(pilot, "ROOT", tmp_path)
    cfg = SimpleNamespace(evaluation=SimpleNamespace(holdout_start="2026-02-14"))
    dst = tmp_path / "reports/surge/JUPUSDT-1h.parquet"
    dst.parent.mkdir(parents=True)
    index = pd.date_range("2025-12-31 22:00", periods=4, freq="h", tz="UTC", name="origin")
    for valid in [True, False]:
        ix = index
        if not valid:
            ix = (index + pd.Timedelta(minutes=30) if change == "off-grid"
                  else index.tz_convert("America/New_York"))
        pd.DataFrame({"close": [100.0, 101.0, 103.0, 102.0]}, index=ix).to_parquet(dst)
        if valid:
            assert pilot.close("JUPUSDT", cfg).index.equals(index)
        else:
            with pytest.raises(ValueError, match="exact UTC hour timestamps"):
                pilot.close("JUPUSDT", cfg)


def test_annual_fold_purges_targets_at_both_boundaries(pilot):
    origins = pd.to_datetime(
        ["2024-12-31 22:00", "2024-12-31 23:00", "2025-01-01 00:00",
         "2025-12-31 22:00", "2025-12-31 23:00", "2026-01-01 00:00"],
        utc=True,
    )
    f = pd.DataFrame({"target": origins + pd.Timedelta(hours=1)}, index=origins)
    train, test = pilot.annual_split(f, 2025)
    assert train.index.equals(origins[[0]])
    assert test.index.equals(origins[[2, 3]])


def test_jup_leader_feature_unchanged_by_future_prices(pilot):
    rng = np.random.default_rng(7)
    idx = pd.date_range("2025-01-01", periods=700, freq="h", tz="UTC")
    leader = pd.Series(100 * np.exp(rng.normal(0, 0.02, len(idx)).cumsum()), index=idx)
    asset = leader * np.exp(rng.normal(0, 0.01, len(idx)))
    orig = pilot.catchup(asset, leader)
    assert orig.iloc[500:520].notna().all()
    a, b = asset.copy(), leader.copy()
    a.iloc[520:] *= 1.7
    b.iloc[520:] *= 0.7
    changed = pilot.catchup(a, b)
    pd.testing.assert_series_equal(orig.iloc[:520], changed.iloc[:520])
    assert not orig.iloc[520:].equals(changed.iloc[520:])
