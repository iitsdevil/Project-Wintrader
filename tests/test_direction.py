from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_published_comparison_matches_original_watch():
    root = Path(__file__).resolve().parents[1] / "results"
    keys = ["pair", "h", "period"]
    original = pd.read_csv(root / "surge.csv").set_index(keys).sort_index()
    data = pd.read_csv(root / "direction.csv")
    current = data[data.scope == "alerts"].set_index(keys).sort_index()
    assert current.index.is_unique and current.index.equals(original.index)
    assert current.n.equals(original.alerts)
    np.testing.assert_allclose(current.original_size_side, original.correct_side_and_size)


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import direction_replay

    return direction_replay


def test_month_end_and_future_data_do_not_enter_fit(replay):
    idx = pd.date_range("2025-01-29", periods=6, tz="UTC")
    x = pd.DataFrame({"x": np.ones(6)}, index=idx)
    b = pd.DataFrame({"close": [1, 2, 3, 2, 1, 0]}, index=idx)
    stats = {}
    replay.accumulate(stats, x, b, 86400)
    assert stats[pd.Timestamp("2025-01-01", tz="UTC")][2] == 2
    assert replay.weights(stats, idx[3])[0] == pytest.approx(1 / 1.005)
    # The recent comparison must freeze on February 1, 2026.
    feb = replay.FREEZE
    stats = {
        feb - pd.DateOffset(months=1): (np.eye(1), np.ones(1), 1),
        feb: (np.eye(1), np.array([-3]), 1),
    }
    now = pd.DatetimeIndex([replay.END - pd.Timedelta(minutes=1)])
    r = pd.DataFrame({"target": [replay.END]}, index=now)
    replay.score(r, pd.DataFrame({"x": [1]}, index=now), stats, True)
    assert r.score.iloc[0] > 0


def test_cross_asset_inputs_are_causal(replay):
    idx = pd.date_range("2025-01-01", periods=80, freq="min", tz="UTC")
    b = pd.DataFrame(
        dict(close=100 + np.sin(np.arange(80)), high=101, low=99, buy=3, volume=9), index=idx
    )
    local = replay.inputs(b)
    first = replay.design(local, {"BTC": local})
    b.loc[idx[65] :, "close"] = 50
    second = replay.design(local, {"BTC": replay.inputs(b)})
    pd.testing.assert_frame_equal(first.iloc[:65], second.iloc[:65])
    assert not first.equals(second)


def test_flat_direction_and_size_denominators(replay):
    r = pd.DataFrame(
        dict(
            ret=[0.005, -0.001, 0],
            score=[0.3, -0.2, 0.4],
            up=[0.1, 0.1, 0.1],
            down=[0.2, 0.2, 0.2],
            last=[-0.01, 0.01, 0.01],
        ),
        index=pd.date_range("2025-01-01", periods=3, tz="UTC"),
    )
    m = replay.metrics(r)
    assert (m["n"], m["flat"], m["accuracy"], m["original"]) == (3, 1, 1, 0.5)
    assert m["size_side"] == pytest.approx(1 / 3)
    assert m["net_bp"] == pytest.approx(5)
    assert np.isnan(replay.metrics(r.iloc[:0])["accuracy"])
