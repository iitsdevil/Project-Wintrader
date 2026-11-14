"""Gap handling and data quality checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.conftest import make_ohlcv
from wintrader.data.ohlcv import clean_ohlcv, load_ohlcv
from wintrader.quality import (
    check_dataset,
    find_bad_bars,
    find_gaps,
    find_outliers,
    quality_report,
)
from wintrader.store import ParquetStore, dataset_id, stamp

H = pd.Timedelta(hours=1)


def _stored(n: int = 200) -> pd.DataFrame:
    bars = make_ohlcv(n)
    return stamp(bars, bars.index + H, "fake")


def test_find_gaps_reports_location_and_size():
    idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    holed = idx.delete([10, 11, 12, 30])
    gaps = find_gaps(holed, H)
    assert gaps["missing"].tolist() == [3, 1]
    assert gaps["after"].iloc[0] == idx[9] and gaps["before"].iloc[0] == idx[13]
    assert find_gaps(idx, H).empty


def test_gap_check_tolerates_jitter_and_faster_than_nominal_feeds():
    base = pd.date_range("2024-01-01", periods=20, freq="8h", tz="UTC")
    jittered = base + pd.to_timedelta(np.arange(20) % 7, unit="ms")
    assert find_gaps(jittered, pd.Timedelta(hours=8)).empty
    four_hourly = pd.date_range("2024-01-01", periods=40, freq="4h", tz="UTC")
    assert find_gaps(four_hourly, pd.Timedelta(hours=8)).empty


def test_gaps_survive_storage_and_are_filled_only_at_load_time(tmp_path):
    """Raw store keeps the hole (so it stays visible); the model-ready frame fills it
    causally and flags it."""
    raw = _stored(100)
    holed = raw.drop(raw.index[[40, 41]])
    store = ParquetStore(tmp_path)
    store.upsert(dataset_id("ohlcv", "fake", "1h", "BTC/USDT"), holed)
    assert len(store.read("ohlcv/fake/BTC-USDT/1h")) == 98

    clean = load_ohlcv(store, "fake", "BTC/USDT", "1h")
    assert len(clean) == 100 and clean["is_gap"].sum() == 2
    assert clean["close"].iloc[41] == raw["close"].iloc[39]  # previous close, not a later one
    assert clean["volume"].iloc[40] == 0.0
    # the filled grid lines up bar-for-bar with the original timestamps
    assert clean.index.equals(raw.index)


def test_clean_drops_duplicate_bars():
    bars = make_ohlcv(10)
    doubled = pd.concat([bars, bars.iloc[[3, 4]]])
    assert len(clean_ohlcv(doubled, "1h")) == 10


def test_outliers_and_bad_bars_are_detected():
    bars = make_ohlcv(500)
    assert find_outliers(bars["close"], 25).empty
    assert find_bad_bars(bars).empty
    spiked = bars.copy()
    spiked.iloc[250, spiked.columns.get_loc("close")] *= 3  # fat-finger print
    hits = find_outliers(spiked["close"], 25)
    assert spiked.index[250] in hits.index
    broken = bars.copy()
    broken.iloc[5, broken.columns.get_loc("high")] = broken["low"].iloc[5] * 0.9
    broken.iloc[9, broken.columns.get_loc("close")] = -1.0
    assert set(find_bad_bars(broken).index) == {bars.index[5], bars.index[9]}


def test_stale_feed_is_flagged(cfg):
    frame = _stored(50)
    fresh_now = frame["available_time"].max() + pd.Timedelta(minutes=30)
    q = cfg.ingest.quality
    assert not check_dataset(frame, H, 3 * H, q, fresh_now)["stale"]
    report = check_dataset(frame, H, 3 * H, q, fresh_now + pd.Timedelta(hours=10))
    assert report["stale"] and report["age_hours"] == 10.5


def test_report_grades_each_dataset_and_flags_missing_ones(cfg, tmp_path):
    store = ParquetStore(tmp_path)
    good, holed = _stored(100), _stored(100).drop(_stored(100).index[[20, 21, 22]])
    store.upsert("ohlcv/fake/GOOD/1h", good)
    store.upsert("ohlcv/fake/HOLED/1h", holed)

    class J:
        group, frequency, stale_after = "ohlcv", H, 3 * H

        def __init__(self, dataset):
            self.dataset = dataset

    now = good["available_time"].max()
    report = quality_report(
        [J("ohlcv/fake/GOOD/1h"), J("ohlcv/fake/HOLED/1h"), J("ohlcv/fake/ABSENT/1h")],
        store, cfg.ingest.quality, now,
    )
    assert report["ohlcv/fake/GOOD/1h"]["status"] == "OK"
    holed_r = report["ohlcv/fake/HOLED/1h"]
    assert holed_r["status"] == "WARN" and holed_r["missing_points"] == 3
    assert report["ohlcv/fake/ABSENT/1h"]["status"] == "FAIL"
