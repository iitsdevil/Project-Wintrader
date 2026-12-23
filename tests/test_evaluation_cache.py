"""Synthetic checks for prediction cache reuse. Never read the market data store."""

from dataclasses import replace

import pandas as pd
import pytest

from tests.conftest import make_inputs
from wintrader.evaluation.engine import Run, load_runs, run_fingerprint, save_runs
from wintrader.holdout import HoldoutAccessError
from wintrader.pipeline import make_dataset


def test_reingestion_and_mapping_order_do_not_change_identity(cfg):
    a = make_inputs(100)
    b = make_inputs(100)
    b.series = dict(reversed(b.series.items()))
    b.cross = dict(reversed(b.cross.items()))
    b.series["funding_rate"]["ingested_at"] += pd.Timedelta(days=1)
    assert run_fingerprint(a, cfg) == run_fingerprint(b, cfg)


@pytest.mark.parametrize("feed,column", [
    ("ohlcv", "volume"), ("ohlcv", "high"), ("perp", "close"), ("reference", "close"),
    ("ETH/USDT", "close"), ("funding_rate", "funding_rate"), ("fear_greed", "fear_greed"),
    ("open_interest", "oi_value_usd"), ("taker_flow", "taker_buy_base"),
    ("crypto_news_sample", "news_crypto_tone"),
])
def test_revised_feed_invalidates_prediction_cache(cfg, feed, column):
    inputs = make_inputs(100)
    before = run_fingerprint(inputs, cfg)
    frames = {**inputs.cross, **inputs.series, "ohlcv": inputs.ohlcv, "perp": inputs.perp,
              "reference": inputs.reference}
    frame = frames[feed]
    frame.loc[frame.index[1], column] += 1
    assert before != run_fingerprint(inputs, cfg)


def test_clock_missing_feed_and_settings_affect_identity(cfg):
    inputs = make_inputs(100)
    key = run_fingerprint(inputs, cfg)
    assert key != run_fingerprint(replace(inputs, base_tf="30m"), cfg)
    assert key != run_fingerprint(replace(inputs, reference=None), cfg)
    changed = cfg.regime.model_copy(update={"trend_fast": cfg.regime.trend_fast + 1})
    assert key != run_fingerprint(inputs, cfg.model_copy(update={"regime": changed}))
    subset = cfg.backtest.model_copy(update={"horizons": ["1h"]})
    assert key != run_fingerprint(inputs, cfg.model_copy(update={"backtest": subset}))


def test_unused_feeds_do_not_invalidate_cache(cfg):
    groups = [g for g in cfg.features.groups if g not in ("orderflow", "news")]
    cfg = cfg.model_copy(update={"features": cfg.features.model_copy(update={"groups": groups})})
    inputs = make_inputs(100)
    key = run_fingerprint(inputs, cfg)
    del inputs.series["taker_flow"], inputs.series["crypto_news_sample"]
    assert key == run_fingerprint(inputs, cfg)


def test_delayed_funding_publication_rejects_cached_run(cfg, tmp_path):
    bt = cfg.backtest.model_copy(update={
        "predictions_dir": tmp_path, "windows": ["rolling"], "horizons": ["1h"]})
    cfg = cfg.model_copy(update={"backtest": bt})
    inputs = make_inputs(100)
    symbol = "RND/USDT"
    preds = inputs.ohlcv[["close"]].iloc[-3:]
    run = Run(symbol, "1h", 1, "rolling", preds, pd.DataFrame({"gain": [1.0]}))
    key = run_fingerprint(inputs, cfg)
    save_runs([run], cfg, key)
    assert load_runs(cfg, symbol, key) is not None
    rates = inputs.series["funding_rate"]
    rates.loc[rates.index[2], "available_time"] += pd.Timedelta(hours=2)
    assert load_runs(cfg, symbol, run_fingerprint(inputs, cfg)) is None


def test_fingerprint_rejects_synthetic_locked_dates(cfg):
    inputs = make_inputs(100)
    boundary = inputs.ohlcv.index[50].strftime("%Y-%m-%d")
    evaluation = cfg.evaluation.model_copy(update={"holdout_start": boundary})
    with pytest.raises(HoldoutAccessError):
        run_fingerprint(inputs, cfg.model_copy(update={"evaluation": evaluation}))


def test_out_of_order_release_blocks_evaluation_and_cache(cfg):
    # The delayed 00:00 funding event is unknown at the 08:00 decision, but
    # would be included in the next rate's 3d rolling sum before the PIT join.
    inputs = make_inputs(100)
    rates = inputs.series["funding_rate"]
    rates.loc[rates.index[3], "available_time"] += pd.Timedelta(hours=12)
    original = rates.copy()
    for entrypoint in (run_fingerprint, make_dataset):
        with pytest.raises(ValueError, match="funding_rate: .*publication times"):
            entrypoint(inputs, cfg)
    pd.testing.assert_frame_equal(inputs.series["funding_rate"], original)


def test_equal_publication_times_are_safe_and_disabled_feeds_are_ignored(cfg):
    inputs = make_inputs(100)
    rates = inputs.series["funding_rate"]
    rates.loc[rates.index[3], "available_time"] = rates.index[4]
    key = run_fingerprint(inputs, cfg)
    assert key
    groups = [g for g in cfg.features.groups if g != "derivatives"]
    off = cfg.model_copy(update={"features": cfg.features.model_copy(update={"groups": groups})})
    off_key = run_fingerprint(inputs, off)
    rates.loc[rates.index[3], "available_time"] += pd.Timedelta(hours=1)
    assert run_fingerprint(inputs, off) == off_key


def test_legacy_gap_predictions_are_not_reused(cfg, tmp_path, monkeypatch):
    from wintrader.evaluation import engine

    bt = cfg.backtest.model_copy(update={
        "predictions_dir": tmp_path, "windows": ["rolling"], "horizons": ["1h"]})
    cfg = cfg.model_copy(update={"backtest": bt})
    inputs = make_inputs(100)
    symbol = "RND/USDT"
    run = Run(symbol, "1h", 1, "rolling", inputs.ohlcv[["close"]].iloc[-3:],
              pd.DataFrame({"gain": [1.0]}))
    current = run_fingerprint(inputs, cfg)
    with monkeypatch.context() as legacy:
        legacy.setattr(engine, "_PREDICTION_CACHE_VERSION", 3)
        old = run_fingerprint(inputs, cfg)
        save_runs([run], cfg, old)
        assert load_runs(cfg, symbol, old) is not None
    assert current != old
    assert load_runs(cfg, symbol, old) is None
    assert load_runs(cfg, symbol, current) is None


def test_cached_resolved_outcome_at_cutoff_rejected(cfg, tmp_path):
    from wintrader.holdout import HoldoutAccessError, holdout_start

    bt = cfg.backtest.model_copy(update={
        "predictions_dir": tmp_path, "windows": ["rolling"], "horizons": ["1h"]})
    cfg = cfg.model_copy(update={"backtest": bt})
    time = holdout_start(cfg) - pd.Timedelta(hours=2)
    out = pd.DataFrame({"y_ret": [.1]}, index=pd.DatetimeIndex([time]))
    run = Run("RND/USDT", "1h", 1, "rolling", out, pd.DataFrame({"gain": [1.0]}))
    save_runs([run], cfg, "synthetic")
    with pytest.raises(HoldoutAccessError, match="cached outcomes"):
        load_runs(cfg, run.symbol, "synthetic")


def test_direct_forecast_scoring_and_simulation_cannot_cross_cutoff(cfg):
    from wintrader.evaluation.engine import Market, forecast_row, simulate
    from wintrader.holdout import HoldoutAccessError, holdout_start

    cutoff = holdout_start(cfg)
    early = pd.DatetimeIndex([cutoff - pd.Timedelta(hours=2)])
    at_boundary = pd.DatetimeIndex([cutoff - pd.Timedelta(hours=1)])
    preds = pd.DataFrame({"y_ret": [.03]}, index=early)
    run = Run("RND/USDT", "1h", 1, "rolling", preds, pd.DataFrame())
    with pytest.raises(HoldoutAccessError, match="cached outcomes"):
        forecast_row(run, pd.Series([100.0], index=early), cfg)
    with pytest.raises(HoldoutAccessError, match="simulation prices"):
        simulate(pd.Series([1.0], index=early),
                 Market(pd.Series([100.0, 103.0], index=early.append(at_boundary)), None),
                 cfg)
