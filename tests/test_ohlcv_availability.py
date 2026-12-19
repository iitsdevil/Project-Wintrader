"""Synthetic point-in-time tests for OHLCV inputs and legacy prediction caches."""

import pandas as pd
import pytest

from tests.conftest import make_ohlcv
from wintrader.data.ohlcv import load_ohlcv
from wintrader.evaluation import engine
from wintrader.features.inputs import FeatureInputs
from wintrader.store import ParquetStore, dataset_id, stamp

HOUR = pd.Timedelta(hours=1)
SYMBOL = "JUP/USDT"
DATASET = dataset_id("ohlcv", "test", "1h", SYMBOL)


def test_nominal_availability_matches_the_decision_clock(tmp_path):
    bars = make_ohlcv(80)
    store = ParquetStore(tmp_path)
    store.upsert(DATASET, stamp(bars, bars.index + HOUR, "test"))
    clean = load_ohlcv(store, "test", SYMBOL, "1h")
    assert not clean.is_gap.any()
    assert FeatureInputs(clean, "1h").decision_times.equals(bars.index + HOUR)


@pytest.mark.parametrize("shift", [pd.Timedelta(hours=2), pd.Timedelta(seconds=-1)])
def test_delayed_or_early_close_does_not_enter_the_nominal_decision(tmp_path, shift):
    bars = make_ohlcv(80)
    published = pd.Series(bars.index + HOUR)
    published.iloc[20] += shift
    store = ParquetStore(tmp_path)
    store.upsert(DATASET, stamp(bars, pd.DatetimeIndex(published), "test"))
    with pytest.raises(ValueError, match="availability must equal the nominal bar close"):
        load_ohlcv(store, "test", SYMBOL, "1h")


def test_legacy_prediction_cache_requires_refit_after_gap_feature_change(cfg, tmp_path, monkeypatch):
    cfg = cfg.model_copy(update={"backtest": cfg.backtest.model_copy(update={
        "predictions_dir": tmp_path, "windows": ["expanding"], "horizons": ["1h"],
    })})
    inputs = FeatureInputs(make_ohlcv(3), "1h")
    current = engine.run_fingerprint(inputs, cfg)
    with monkeypatch.context() as m:
        m.setattr(engine, "_PREDICTION_CACHE_VERSION", 2)
        legacy = engine.run_fingerprint(inputs, cfg)
    pred = pd.DataFrame({"p_up": [0.6]}, index=inputs.ohlcv.index[:1])
    sample = engine.Run(SYMBOL, "1h", 1, "expanding", pred,
                        pd.DataFrame({"ret_1": [1.0]}))
    engine.save_runs([sample], cfg, legacy)
    assert engine.load_runs(cfg, SYMBOL, legacy) is not None
    assert legacy != current
    assert engine.load_runs(cfg, SYMBOL, current) is None
