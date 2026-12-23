"""Synthetic eligibility checks; no real market data or model fitting."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_ohlcv
from wintrader import pipeline
from wintrader.data.ohlcv import clean_ohlcv
from wintrader.targets import build_targets


def test_synthetic_primary_gap_is_never_a_resolved_horizon(cfg):
    cfg = cfg.targets
    raw = make_ohlcv(500)
    missing = 300
    gap_time = raw.index[missing]
    dirty = clean_ohlcv(raw.drop(index=gap_time), "1h")
    assert dirty.loc[gap_time, "is_gap"]
    complete = build_targets(raw, cfg)
    outcomes = build_targets(dirty, cfg)
    assert outcomes.index.equals(raw.index)
    for hname, h in cfg.horizons.items():
        cols = [c for c in outcomes if c.endswith(f"_{hname}")]
        n0 = missing - h
        # start, interior, and terminal missing bars all disqualify that outcome.
        assert outcomes[cols].iloc[n0:missing + 1].isna().all().all()
        assert outcomes[f"y_ret_{hname}"].iloc[n0 - 1] == complete[f"y_ret_{hname}"].iloc[n0 - 1]
        ret_name = f"y_ret_{hname}"
        assert outcomes[ret_name].iloc[missing + 1] == complete[ret_name].iloc[missing + 1]
        assert outcomes[f"y_ret_{hname}"].count() == complete[f"y_ret_{hname}"].count() - h - 1


def test_genuine_flat_zero_volume_target_is_observed(cfg):
    raw = make_ohlcv(500)
    t = raw.index[300]
    raw.loc[t, ["open", "high", "low", "close"]] = raw["close"].iloc[299]
    raw.loc[t, "volume"] = 0.0
    clean = clean_ohlcv(raw, "1h")
    assert not clean.loc[t, "is_gap"]
    obs = build_targets(clean, cfg.targets).iloc[299]
    assert (obs[["y_ret_1h", "y_up_1h", "y_vol_1h"]] == 0).all()


def test_shorter_data_than_horizon_has_no_targets(cfg):
    sample = make_ohlcv(45)
    y = build_targets(sample, cfg.targets)
    assert len(y) == 45
    assert y[[c for c in y if c.endswith("_1w")]].isna().all().all()


def test_observed_rows_are_filtered_only_within_already_purged_slices():
    y = pd.DataFrame({"ret": [0.1, np.nan, -0.2, 0.3, 0.9, -1.0, 0.4, np.nan, -0.1],
                      "up": [1, np.nan, 0, 1, 1, 0, 1, np.nan, 0], "vol": 0.01})
    fit, calib = pipeline.observed_fit_rows(y, np.array([0, 1, 2, 3]), np.array([6, 7, 8]))
    assert fit.tolist() == [0, 2, 3]
    assert calib.tolist() == [6, 8]
    with pytest.raises(ValueError, match="insufficient observed targets after purge"):
        pipeline.observed_fit_rows(y, np.array([0, 1, 2]), np.array([7, 8]))


def test_walk_forward_keeps_grid_and_pairs_baseline_to_observed_rows(cfg, monkeypatch):
    index = pd.date_range("2022-01-01", periods=12, freq="h", tz="UTC")
    x = pd.DataFrame({"feature": 1.0}, index=index)
    ret = np.array([0.2, np.nan, -0.1, 0.1, 0.9, -0.9, -0.2, 0.2, np.nan,
                    0.4, np.nan, np.nan])
    upside = np.where(np.isfinite(ret), (ret > 0).astype(float), np.nan)
    y = pd.DataFrame({"y_ret_1h": ret, "y_up_1h": upside, "y_vol_1h": np.where(
        np.isfinite(ret), 0.1, np.nan)}, index=index)
    seen = []

    def split(n, h, _):
        assert n == 12 and h == 1
        return [SimpleNamespace(fit=np.array([0, 1, 2, 3]), calib=np.array([6, 7, 8]),
                                test=np.array([9, 10, 11]))]

    def fake_model(x_, y_, fit, calib, cfg_):
        seen.append((fit.tolist(), calib.tolist()))
        booster = SimpleNamespace(feature_importance=lambda **kwargs: np.array([1.0]))
        return SimpleNamespace(
            direction=SimpleNamespace(clf=SimpleNamespace(booster_=booster)),
            predict=lambda xt: pd.DataFrame({"p_up": 0.5}, index=xt.index),
        )

    monkeypatch.setattr(pipeline, "walk_forward_splits", split)
    monkeypatch.setattr(pipeline, "_fit_model", fake_model)
    preds, _ = pipeline.walk_forward_predictions(x, y, "1h", cfg)
    assert seen == [([0, 2, 3], [6, 7])]
    assert preds.index.equals(index[9:12])
    assert np.allclose(preds.base_p_up, 3 / 5)
    assert preds.dropna(subset=["y_ret"]).index.equals(index[9:10])
