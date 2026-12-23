"""Synthetic checks for repaired-bar gaps in relative price and basis features."""

from dataclasses import replace

import numpy as np
import pandas as pd

from tests.conftest import make_inputs
from wintrader.data.ohlcv import clean_ohlcv
from wintrader.features.build import build_features
from wintrader.features.inputs import observed_close


def only_comparisons(cfg):
    f = cfg.features
    return cfg.model_copy(update={"features": f.model_copy(update={
        "groups": ["cross_asset", "derivatives"],
        "multi_timeframe": f.multi_timeframe.model_copy(update={"timeframes": []}),
    })})


def test_secondary_gap_never_produces_a_flat_reference_or_basis(cfg):
    cfg = only_comparisons(cfg)
    inputs = make_inputs(1050)
    i = 800
    t = inputs.ohlcv.index[i]
    ref = clean_ohlcv(inputs.reference.drop(index=t), "1h")
    perp = clean_ohlcv(inputs.perp.drop(index=t), "1h")
    complete = build_features(inputs, cfg)
    x = build_features(replace(inputs, reference=ref, perp=perp,
                               cross={**inputs.cross, "BTC/USDT": ref}), cfg)

    assert ref.loc[t, "is_gap"] and perp.loc[t, "is_gap"]
    cols = ["ref_ret_1", "ref_ret_4", "rel_ret_4", "ref_corr_168",
            "pair_rel_ret_168", "pair_corr_168", "basis", "basis_z_168"]
    pd.testing.assert_frame_equal(x[cols].iloc[:i], complete[cols].iloc[:i])
    assert x.loc[t, cols].isna().all()
    assert pd.isna(x["ref_ret_1"].iloc[i + 1])
    # A gap strictly inside a lookback remains invalid even with real endpoints.
    assert x[["ref_ret_4", "rel_ret_4"]].iloc[i + 1:i + 5].isna().all().all()
    assert x[["ref_ret_4", "rel_ret_4"]].iloc[i + 5].notna().all()
    assert x[["pair_rel_ret_168", "pair_corr_168", "ref_corr_168"]].iloc[i:i + 169].isna().all().all()
    assert x[["pair_rel_ret_168", "pair_corr_168", "ref_corr_168"]].iloc[i + 169].notna().all()
    assert pd.notna(x["basis"].iloc[i + 1])
    assert x["basis_z_168"].iloc[i:i + 168].isna().all()
    assert pd.notna(x["basis_z_168"].iloc[i + 168])


def test_own_gap_suppresses_relative_and_basis_but_does_not_erase_reference(cfg):
    cfg = only_comparisons(cfg)
    inputs = make_inputs(500)
    t = inputs.ohlcv.index[300]
    spot = clean_ohlcv(inputs.ohlcv.drop(index=t), "1h")
    x = build_features(replace(inputs, ohlcv=spot), cfg)
    assert pd.notna(x.loc[t, "ref_ret_1"])
    assert pd.isna(x.loc[t, "rel_ret_1"])
    assert pd.isna(x.loc[t, "basis"])
    assert x["rel_ret_4"].iloc[300:305].isna().all()


def test_genuine_flat_zero_volume_candle_is_not_a_synthetic_gap():
    bars = make_inputs(40).reference.copy()
    t = bars.index[27]
    bars.loc[t, ["open", "high", "low", "close"]] = bars["close"].iloc[26]
    bars.loc[t, "volume"] = 0.0
    clean = clean_ohlcv(bars, "1h")
    assert not clean.loc[t, "is_gap"]
    assert np.log(observed_close(clean)).diff().loc[t] == 0
