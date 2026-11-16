"""The live forecast ledger: immutable forecasts, outcomes recorded once."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_ohlcv
from wintrader import ledger
from wintrader.monitor.live import log_prediction, read_predictions
from wintrader.store import ParquetStore

SYMBOL, H1 = "RND/USDT", pd.Timedelta(hours=1)


@pytest.fixture()
def c(cfg, tmp_path):
    """Holdout closed before the synthetic bars begin, so every forecast is live."""
    return cfg.model_copy(update={
        "data": cfg.data.model_copy(update={"symbols": [SYMBOL], "data_dir": tmp_path / "data"}),
        "production": cfg.production.model_copy(update={"horizons": ["1h", "4h"]}),
        "evaluation": cfg.evaluation.model_copy(update={
            "holdout_start": "2021-06-01", "holdout_end": "2021-12-01",
            "holdout_log": tmp_path / "holdout.log"}),
    })


def _forecast(store, horizon, bar, p_up=0.55, version=3):
    return log_prediction(store, SYMBOL, horizon, "champion", bar, bar + H1, {
        "p_up": p_up, "q10": -0.01, "q50": 0.0, "q90": 0.01, "vol": 0.008, "base_p_up": 0.5,
        "regime": "mid_vol/range", "confidence": "low", "model_version": version,
        "approved": True, "inputs_hash": "abc123", "top_features": "[]"})


def test_inputs_hash_identifies_the_exact_feature_row():
    row = pd.DataFrame({"a": [1.0], "b": [np.nan], "c": [3.0]})
    assert ledger.inputs_hash(row) == ledger.inputs_hash(row.copy()) and len(
        ledger.inputs_hash(row)) == 16
    assert ledger.inputs_hash(row) != ledger.inputs_hash(row.assign(c=3.0000001))
    assert ledger.inputs_hash(row) != ledger.inputs_hash(row[["b", "a", "c"]])
    assert ledger.inputs_hash(row) != ledger.inputs_hash(row.rename(columns={"a": "z"}))


def test_outcomes_are_written_once_when_the_horizon_has_passed(c, tmp_path):
    store = ParquetStore(c.data.data_dir)
    bars = make_ohlcv(300)
    close = bars["close"]
    made = [bars.index[i] for i in (100, 101, 102, 290, 297, 299)]
    for bar in made:
        assert _forecast(store, "1h", bar)
        assert _forecast(store, "4h", bar)
    before = read_predictions(store, SYMBOL, "1h", "champion").copy()

    # only the first three forecasts have an outcome when the data ends at bar 110
    assert ledger.record_outcomes(c, store, SYMBOL, close.iloc[:110]) == 6
    out = store.read(ledger.outcome_dataset(SYMBOL, "1h", "champion"))
    assert list(out.index) == made[:3]
    log_c = np.log(close)
    assert out["y_ret"].iloc[0] == pytest.approx(log_c.iloc[101] - log_c.iloc[100])
    assert out["y_up"].iloc[0] == float(close.iloc[101] > close.iloc[100])
    assert out["close_at_issue"].iloc[0] == close.iloc[100]
    assert out["close_at_target"].iloc[0] == close.iloc[101]
    assert (out["available_time"] == out.index + 2 * H1).all()  # close of the outcome bar
    four = store.read(ledger.outcome_dataset(SYMBOL, "4h", "champion"))
    assert four["y_ret"].iloc[0] == pytest.approx(log_c.iloc[104] - log_c.iloc[100])
    assert four["close_at_target"].iloc[0] == close.iloc[104]
    assert four["naive_vol"].notna().all() and (four["y_vol"] > 0).all()

    assert ledger.record_outcomes(c, store, SYMBOL, close.iloc[:110]) == 0  # nothing new
    # more data arrives - and the old prices are "revised": recorded outcomes do not move
    revised = close.copy()
    revised.iloc[:120] *= 1.5
    added = ledger.record_outcomes(c, store, SYMBOL, revised)
    assert added == 3  # 1h: bars 290 and 297; 4h: bar 290. Bar 299 is still open.
    again = store.read(ledger.outcome_dataset(SYMBOL, "1h", "champion"))
    assert list(again.index) == made[:5]
    pd.testing.assert_frame_equal(again.iloc[:3], out)
    # the forecast rows themselves were never rewritten
    pd.testing.assert_frame_equal(read_predictions(store, SYMBOL, "1h", "champion"), before)
    assert not _forecast(store, "1h", made[0], p_up=0.99)  # a second forecast for a bar is refused
    assert read_predictions(store, SYMBOL, "1h", "champion")["p_up"].iloc[0] == 0.55

    book = ledger.read_ledger(store, SYMBOL, "1h")
    assert len(book) == 6 and len(ledger.resolved(book)) == 5
    assert {"p_up", "q10", "q90", "vol", "model_version", "inputs_hash", "y_ret",
            "naive_vol"} <= set(book.columns)
    assert np.isnan(book["y_ret"].iloc[-1])
    assert ledger.read_ledger(store, SYMBOL, "1d") is None


def test_forecasts_from_inside_the_holdout_window_are_never_given_an_outcome(c):
    locked = c.model_copy(update={"evaluation": c.evaluation.model_copy(update={
        "holdout_start": "2021-06-01", "holdout_end": "2022-01-05"})})
    store = ParquetStore(locked.data.data_dir)
    bars = make_ohlcv(300)  # starts 2022-01-01: the first four days are "holdout"
    for i in (10, 50, 200):
        _forecast(store, "1h", bars.index[i])
    assert ledger.record_outcomes(locked, store, SYMBOL, bars["close"]) == 1
    out = store.read(ledger.outcome_dataset(SYMBOL, "1h", "champion"))
    assert list(out.index) == [bars.index[200]]


def test_record_all_reads_stored_bars_and_notes_the_access(c):
    from wintrader.store.base import dataset_id, stamp

    store = ParquetStore(c.data.data_dir)
    assert ledger.record_all(c, store) == 0  # no bars stored yet: nothing to do, no error
    bars = make_ohlcv(120)
    store.upsert(dataset_id("ohlcv", c.data.exchange, "1h", SYMBOL),
                 stamp(bars, bars.index + H1, c.data.exchange))
    _forecast(store, "1h", bars.index[50])
    assert ledger.record_all(c, store) == 1
    text = c.evaluation.holdout_log.read_text(encoding="utf-8")
    assert text.count(ledger.OUTCOME_PURPOSE) == 1  # once a day, however often it runs
