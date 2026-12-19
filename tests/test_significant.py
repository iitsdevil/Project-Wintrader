import numpy as np
import pandas as pd
import pytest

from scripts import magnitude_scores as scores
from wintrader import significant as sig


def synthetic():
    index = pd.date_range("2024-01-01", periods=1000, freq="15min", tz="UTC")
    rng = np.random.default_rng(89)
    market = pd.DataFrame(
        100 * np.exp(rng.normal(0, 0.005, (1000, 3)).cumsum(axis=0)),
        columns=scores.PAIRS,
        index=index,
    )
    c = market.BTCUSDT
    bars = pd.DataFrame(
        dict(close=c, high=c * 1.001, low=c * 0.999, volume=5.0, buy=3.0, quote=c * 5)
    )
    return bars, market


def test_event_labels_and_missing_outcome():
    c = pd.Series([100.0, 100.5, 100.0, 99.5, 99.5, np.nan])
    np.testing.assert_equal(sig.event(c).values, [1.0, 0.0, 1.0, 0.0, np.nan, np.nan])


def test_chronological_and_gaps():
    bars, market = synthetic()
    original = sig.features(bars, market, "BTCUSDT", 0)
    rate = sig.conditional(sig.event(bars.close), original.state)
    bars.iloc[800:] *= 2
    market.iloc[800:] *= 3
    changed = sig.features(bars, market, "BTCUSDT", 0)
    pd.testing.assert_frame_equal(original.iloc[:800], changed.iloc[:800])
    pd.testing.assert_series_equal(
        rate.iloc[:800], sig.conditional(sig.event(bars.close), changed.state).iloc[:800]
    )
    bars.iloc[599] = np.nan
    market.iloc[850, 1] = np.nan
    f = sig.features(bars, market, "BTCUSDT", 0)
    assert f.iloc[599:792].isna().all().all()
    assert f.peer_vol.iloc[850:863].isna().all()
    assert f.iloc[-1].notna().all()


def test_only_earlier_received_depth():
    depth = pd.DataFrame(dict(seen=np.arange(125, dtype=float), spread_bp=1.0, imbalance=0.0))
    depth.loc[122, "imbalance"] = 0.9
    calls = pd.DataFrame(dict(origin=[119.0, 122.0, 123.0, 190.0], surge=0.5))
    obs = sig.orderbook(calls, depth)
    assert obs.origin.tolist() == [122.0, 123.0]
    assert obs.book.tolist() == pytest.approx([0.5, 0.6])


def test_thresholds_and_ties():
    rows = pd.DataFrame(dict(evaluation=[False] * 20 + [True] * 10, p=np.arange(30) / 30))
    rules = scores.tail_policies(rows, "p")
    assert rules["p90"].all() and rules["p975"].all()
    assert rules["top10"].sum() == 1
    w = scores.budget(np.ones(20))
    assert w.sum() == pytest.approx(2)
    assert scores.alarms(np.array([1.0, 0.0] * 10), w)["precision"] == pytest.approx(0.5)


def test_bootstrap_and_ranking_share_clocks():
    bars, _ = synthetic()
    d = pd.concat(
        [
            pd.DataFrame(
                dict(coin=i, size=i * 0.01, event=int(i > 0), model=i, flat=1),
                index=bars.index[: 100 + i],
            )
            for i in range(3)
        ]
    )
    best, flat = scores.rankings(d, ["model", "flat"])
    assert best["n"] == 100 and best["largest"] == 1
    assert flat["largest"] == pytest.approx(1 / 3)
    frame = pd.DataFrame(dict(test=0.4, ref=0.2), index=bars.index)
    gain, low = scores.lower_bound(frame, np.ones(len(frame)), "test", "ref")
    assert gain == pytest.approx(low)
    assert gain == pytest.approx(1 - 0.6**2 / 0.8**2)


def test_breakout_uses_only_synchronized_closed_candles():
    bars, market = synthetic()
    frames = {}
    for pair in scores.PAIRS:
        b = bars.copy()
        b.index = b.index + pd.DateOffset(years=2)
        b.close = market[pair].to_numpy()
        b.low, b.high = b.close * 0.999, b.close * 1.001
        frames[pair] = b
    t = frames["BTCUSDT"].index[-3]
    saved = sig.predict_breakout(frames, "15m", t)
    assert len(saved) == 3
    for item in saved:
        assert item["low"] <= item["high"]
        assert 0 <= item["probability_outside"] <= 1
        assert not item["selective"] or item["standard"]
    frames["BTCUSDT"].iloc[-2:] *= 2
    assert sig.predict_breakout(frames, "15m", t) == saved
    frames["SOLUSDT"].loc[t, "close"] = np.nan
    with pytest.raises(ValueError, match="SOLUSDT"):
        sig.predict_breakout(frames, "15m", t)
    with pytest.raises(ValueError, match="aligned"):
        sig.predict_breakout(frames, "15m", t + pd.Timedelta(seconds=1))
