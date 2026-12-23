"""Synthetic checks for observed higher-timeframe bars and causal gaps."""

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_ohlcv
from wintrader.data.ohlcv import clean_ohlcv
from wintrader.features.build import align_to_base, build_features, resample_ohlcv
from wintrader.features.inputs import FeatureInputs


def test_aggregate_retains_closed_gap_but_accepts_observed_zero_volume():
    raw = make_ohlcv(22, start="2024-01-01")
    raw.iloc[:4, :4] = 100.0
    raw.loc[raw.index[:4], "volume"] = 0.0
    base = clean_ohlcv(raw.drop(index=raw.index[5]), "1h")
    assert base["is_gap"].iloc[5]
    out = resample_ohlcv(base, "1h", "4h", keep_grid=True)
    chart = resample_ohlcv(base, "1h", "4h")
    pd.testing.assert_frame_equal(chart, out.dropna(), check_freq=False)
    assert out.index.equals(raw.index[:20:4])
    assert out.iloc[0].to_dict() == {
        "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 0.0,
    }
    assert out.iloc[1].isna().all()
    assert out["close"].iloc[2] == raw["close"].iloc[11]
    aligned = align_to_base(out[["close"]], "4h", base.index, "1h")["close"]
    assert aligned.iloc[:3].isna().all()
    assert (aligned.iloc[3:7] == 100.0).all()
    assert aligned.iloc[7:11].isna().all()
    assert aligned.iloc[11] == raw["close"].iloc[11]


def test_higher_timeframe_features_never_bridge_an_interior_gap(cfg):
    raw = make_ohlcv(28, start="2024-01-01")
    base = clean_ohlcv(raw.drop(index=raw.index[9]), "1h")
    mtf = cfg.features.multi_timeframe.model_copy(update={
        "timeframes": ["4h"], "groups": ["returns"], "max_window": {"4h": 200},
    })
    features = cfg.features.model_copy(update={"multi_timeframe": mtf, "groups": ["returns"]})
    cfg = cfg.model_copy(update={"features": features})
    inputs = FeatureInputs(ohlcv=base, base_tf="1h")
    out = build_features(inputs, cfg)
    log_c = np.log(raw["close"])
    r1, r2 = out["htf4h_ret_1"], out["htf4h_ret_2"]
    assert out.index.equals(base.index)
    assert r1.iloc[7] == pytest.approx(log_c.iloc[7] - log_c.iloc[3])
    assert r1.iloc[10] == r1.iloc[7]
    assert r1.iloc[11:19].isna().all()
    # On row 15, both lag-2 closes exist, but the interior bucket is missing.
    assert np.isfinite(log_c.iloc[15] - log_c.iloc[7])
    assert r2.iloc[15:23].isna().all()
    assert r1.iloc[19] == pytest.approx(log_c.iloc[19] - log_c.iloc[15])
    assert r2.iloc[23] == pytest.approx(log_c.iloc[23] - log_c.iloc[15])
    for k in (11, 12, 17):
        pd.testing.assert_frame_equal(build_features(inputs.truncated(k), cfg), out.iloc[:k])


def test_higher_timeframe_still_has_feature_schema_when_all_buckets_invalid(cfg):
    base = make_ohlcv(12, start="2024-01-01")
    base = base.assign(is_gap=True)
    mtf = cfg.features.multi_timeframe.model_copy(update={"timeframes": ["4h"]})
    cfg = cfg.model_copy(update={"features": cfg.features.model_copy(
        update={"multi_timeframe": mtf},
    )})
    out = build_features(FeatureInputs(ohlcv=base, base_tf="1h"), cfg)
    columns = out.filter(like="htf4h_")
    assert columns.shape[1] > 0
    assert columns.isna().all().all()


@pytest.mark.parametrize("duplicate", [True, False])
def test_bad_base_clocks_cannot_hide_a_missing_constituent(duplicate):
    raw = make_ohlcv(12, start="2024-01-01")
    bad = raw.index.to_list()
    bad[5] = bad[4] if duplicate else bad[5] + pd.Timedelta(minutes=1)
    raw.index = pd.DatetimeIndex(bad)
    with pytest.raises(ValueError, match="unique, grid-aligned"):
        resample_ohlcv(raw, "1h", "4h", keep_grid=True)
