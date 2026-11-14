from __future__ import annotations

import numpy as np

from tests.conftest import make_ohlcv
from wintrader.data.ohlcv import clean_ohlcv, timeframe_to_timedelta
from wintrader.features.inputs import FeatureInputs
from wintrader.models.gbm import quantile_columns
from wintrader.pipeline import latest_forecast, make_dataset


def test_timeframe_parsing():
    assert timeframe_to_timedelta("4h").total_seconds() == 4 * 3600
    assert timeframe_to_timedelta("1w").days == 7


def test_clean_fills_gaps_causally_and_flags_them():
    df = make_ohlcv(50)
    holed = df.drop(df.index[[10, 11, 30]])
    dup = clean_ohlcv(holed.iloc[::-1], "1h")  # also unsorted on purpose
    assert len(dup) == 50 and dup.index.is_monotonic_increasing
    assert dup["is_gap"].sum() == 3
    assert dup["close"].iloc[11] == df["close"].iloc[9]  # previous close, never a later one
    assert dup["volume"].iloc[10] == 0.0


def test_predictions_are_well_formed(ohlcv, small_cfg):
    from wintrader.pipeline import evaluate_horizon

    x, y = make_dataset(FeatureInputs(ohlcv, "1h"), small_cfg)
    preds = evaluate_horizon(x, y, ohlcv["close"], "4h", small_cfg).predictions
    q = preds[quantile_columns(small_cfg.targets.quantiles)].to_numpy()
    assert (np.diff(q, axis=1) >= 0).all(), "quantiles cross"
    assert preds["p_up"].between(0, 1).all()
    assert (preds["vol"] > 0).all()
    assert preds.index.is_monotonic_increasing and preds.index.is_unique


def test_latest_forecast_shape(ohlcv, small_cfg):
    out = latest_forecast(FeatureInputs(ohlcv, "1h"), small_cfg)
    assert set(out["horizons"]) == set(small_cfg.targets.horizons)
    one = out["horizons"]["1h"]
    assert {"p_up", "q10", "q50", "q90", "vol", "confidence"} <= set(one)
    assert one["q10"] <= one["q50"] <= one["q90"]
