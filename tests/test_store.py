"""Storage contract and point-in-time (availability-based) joins."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wintrader.store import ParquetStore, dataset_id, point_in_time_join, stamp

H = pd.Timedelta(hours=1)
D = pd.Timedelta(days=1)


def _series(start: str, values: list[float], freq: str = "D", lag: pd.Timedelta = D):
    idx = pd.date_range(start, periods=len(values), freq=freq, tz="UTC")
    return stamp(pd.DataFrame({"x": values}, index=idx), idx + lag, "test")


def test_dataset_id_is_path_safe():
    assert dataset_id("ohlcv", "binance", "1h", "BTC/USDT") == "ohlcv/binance/BTC-USDT/1h"
    assert dataset_id("series", "binanceusdm", "funding_rate", "BTC/USDT:USDT").count("/") == 3
    assert dataset_id("series", "defillama", "supply") == "series/defillama/GLOBAL/supply"


def test_round_trip_keeps_utc_timestamps_and_metadata(tmp_path):
    store = ParquetStore(tmp_path)
    frame = _series("2024-01-01", [1.0, 2.0, 3.0])
    assert store.upsert("series/test/GLOBAL/x", frame) == 3
    back = store.read("series/test/GLOBAL/x")
    assert str(back.index.tz) == "UTC" and str(back["available_time"].dt.tz) == "UTC"
    assert str(back["ingested_at"].dt.tz) == "UTC"
    assert (back["available_time"] - back.index == D).all()
    assert (back["source"] == "test").all()
    assert store.last_event_time("series/test/GLOBAL/x") == frame.index[-1]
    assert store.datasets() == ["series/test/GLOBAL/x"]
    assert store.last_event_time("nope") is None


def test_history_is_immutable_unless_overwrite_is_requested(tmp_path):
    store, ds = ParquetStore(tmp_path), "series/test/GLOBAL/x"
    store.upsert(ds, _series("2024-01-01", [1.0, 2.0]))
    revised = _series("2024-01-02", [99.0, 3.0])  # provider revised Jan 2, added Jan 3
    assert store.upsert(ds, revised) == 1
    assert store.read(ds)["x"].tolist() == [1.0, 2.0, 3.0]  # the revision did NOT leak back
    store.upsert(ds, revised, overwrite=True)
    assert store.read(ds)["x"].tolist() == [1.0, 99.0, 3.0]


def test_contract_violations_are_rejected(tmp_path):
    store = ParquetStore(tmp_path)
    idx = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
    with pytest.raises(ValueError, match="earlier than event_time"):
        stamp(pd.DataFrame({"x": [1.0, 2.0]}, index=idx), idx - H, "test")
    with pytest.raises(ValueError, match="timezone-aware"):
        stamp(pd.DataFrame({"x": [1.0, 2.0]}, index=idx.tz_localize(None)), idx, "test")
    with pytest.raises(ValueError, match="missing metadata"):
        store.upsert("series/test/GLOBAL/x", pd.DataFrame({"x": [1.0, 2.0]}, index=idx))


def test_non_utc_input_is_converted_not_shifted():
    idx = pd.date_range("2024-01-01 09:00", periods=2, freq="D", tz="Asia/Tokyo")
    out = stamp(pd.DataFrame({"x": [1.0, 2.0]}, index=idx), idx, "test")
    assert out.index[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")


def test_daily_value_is_invisible_until_its_available_time():
    # Day D's close, stamped D 00:00 UTC, only usable from D+1 00:00 UTC.
    macro = _series("2024-01-01", [10.0, 20.0, 30.0])
    decisions = pd.date_range("2024-01-01 22:00", periods=6, freq="h", tz="UTC")
    seen = point_in_time_join(decisions, macro, ["x"])["x"]
    assert seen.loc["2024-01-01 22:00":"2024-01-01 23:00"].isna().all()  # Jan 1 not known yet
    assert (seen.loc["2024-01-02 00:00":] == 10.0).all()  # exactly at availability: visible
    later = pd.DatetimeIndex([pd.Timestamp("2024-01-03 12:00", tz="UTC")])
    assert point_in_time_join(later, macro, ["x"])["x"].iloc[0] == 20.0  # never Jan 3's value


def test_join_uses_available_time_not_event_time():
    """A slow feed (event earlier, available later) must not beat a faster one."""
    idx = pd.DatetimeIndex(["2024-01-01", "2024-01-02"], tz="UTC")
    slow = stamp(pd.DataFrame({"x": [1.0, 2.0]}, index=idx), idx + pd.Timedelta(hours=60), "t")
    at = pd.DatetimeIndex([pd.Timestamp("2024-01-03 11:00", tz="UTC"),
                           pd.Timestamp("2024-01-03 12:00", tz="UTC"),
                           pd.Timestamp("2024-01-04 13:00", tz="UTC")])
    seen = point_in_time_join(at, slow, ["x"])["x"]
    assert np.isnan(seen.iloc[0]) and seen.iloc[1] == 1.0 and seen.iloc[2] == 2.0


def test_stale_values_expire_with_max_age():
    feed = _series("2024-01-01", [5.0])  # available Jan 2, then the feed dies
    at = pd.DatetimeIndex(["2024-01-03", "2024-01-20"], tz="UTC")
    seen = point_in_time_join(at, feed, ["x"], max_age=pd.Timedelta(days=3), prefix="m_")["m_x"]
    assert seen.iloc[0] == 5.0 and np.isnan(seen.iloc[1])


def test_join_is_truncation_invariant():
    rng = np.random.default_rng(0)
    feed = _series("2024-01-01", rng.normal(size=40).tolist(), lag=pd.Timedelta(hours=30))
    at = pd.date_range("2024-01-01", periods=40 * 24, freq="h", tz="UTC")
    full = point_in_time_join(at, feed, ["x"])
    for k in (7, 19, 33):
        cut = feed.index[k]  # drop everything the provider had not yet published
        part = point_in_time_join(at, feed[feed["available_time"] <= cut], ["x"])
        pd.testing.assert_frame_equal(part[at <= cut], full[at <= cut])
