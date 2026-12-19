import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from wintrader import surge, watch


def test_boundary_labels_are_purged(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from surge_replay import split

    idx = pd.date_range("2024-10-29", "2025-12-31", tz="UTC")
    train, validation, test = split(
        pd.DataFrame({"target": idx + pd.Timedelta(days=1)}, index=idx), 2025
    )
    assert train.target.max() < validation.index.min() == pd.Timestamp("2024-11-01", tz="UTC")
    assert validation.target.max() < test.index.min() == pd.Timestamp("2025-01-01", tz="UTC")
    assert test.target.max() == pd.Timestamp("2025-12-31", tz="UTC")


def sample():
    idx = np.arange(80) * 60 + 1797260400
    prices = 100 + np.sin(np.arange(80))
    return pd.DataFrame(
        dict(high=prices + 1, low=prices - 1, close=prices, volume=40, buy=23), index=idx
    )


def test_trailing_features_and_gaps():
    bars = sample()
    before = surge.features(bars, "SOLUSDT")
    pd.testing.assert_series_equal(before.iloc[-1], surge.features(bars.tail(49), "SOLUSDT").iloc[-1])
    bars.iloc[-1] = np.nan
    pd.testing.assert_frame_equal(before.iloc[:-1], surge.features(bars, "SOLUSDT"))
    bars.iloc[-10] = np.nan
    assert bars.index[-2] not in surge.features(bars, "SOLUSDT").index


def test_inclusive_boundaries_and_abstention():
    assert surge.labels(pd.Series([-0.005, -0.004, 0, 0.005])).tolist() == [0, 1, 1, 2]
    p = np.array([[0.01, 0.97, 0.02], [0.5, 0.1, 0.4], [0.2, 0.2, 0.6], [0.45, 0.1, 0.45]])
    assert surge.classify(p, 0.5).tolist() == [1, 0, 2, 1]


def test_frozen_models_and_immutable_record(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    bars = sample()
    origin = int(bars.index[-1])
    monkeypatch.setattr(watch.time, "time", lambda: origin + 2)
    for h in ["1m", "5m", "15m", "1h", "4h"]:
        booster, gates = watch.model(h)
        for pair in surge.PAIRS:
            p = booster.predict(
                surge.features(bars, pair).tail(1), validate_features=True, num_threads=1
            )
            assert np.isclose(p.sum(), 1) and 0 < gates[pair]["model"] < 1
    watch.record(db, "SOLUSDT", "1m", bars)
    watch.record(db, "SOLUSDT", "1m", bars)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT count(*) FROM watches").fetchone()[0] == 1
        con.row_factory = sqlite3.Row
        con.execute("CREATE TABLE calls(version,pair,horizon,origin,target,outcome,price)")
        con.execute(
            "INSERT INTO calls VALUES('transition-1','SOLUSDT','1m',?,?,100.5,100)",
            (origin, origin + 60),
        )
        r = watch.read(con, "SOLUSDT", origin + 60, True)
        assert r["live"]["1m"]["events"] == 1 and "1m" not in r["current"]
