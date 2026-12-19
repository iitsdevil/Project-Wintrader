import numpy as np
import pandas as pd

from wintrader import projection, pulse


def test_projection_closed_only(tmp_path):
    c = 100 + np.sin(np.arange(723) / 9)
    bars = pd.DataFrame(dict(close=c, high=c + 1, low=c - 1, volume=50, time=np.arange(723) * 60))
    x = projection.features(bars)
    rows = bars.to_dict("records")
    db = tmp_path / "test.sqlite"
    a = pulse.snapshot(rows, "BTCUSDT", "1m", db, 722 * 60)["projection"]
    bars.loc[722, "close"] = 1000
    np.testing.assert_allclose(x[:-1], projection.features(bars)[:-1])
    assert a == pulse.snapshot(bars.to_dict("records"), "BTCUSDT", "1m", db, 722 * 60)["projection"]
    assert a["lower"] <= a["point"] <= a["upper"]
    assert a["error"] >= 0 and a["baseline"] > 0
    assert 0 <= a["covered"] <= 100
    assert 0 <= a["correct"] <= a["directional"] <= 100
    assert 0 <= a["reversal"] <= a["directional"]
    # Verify the last point against a scalar search with only resolved neighbors.
    distance = ((x[48:721] - x[721]) ** 2).sum(axis=1)
    sample = (c[49:722] / c[48:721] - 1)[np.argpartition(distance, 119)[:120]]
    expected = np.clip(sample, *np.quantile(sample, [0.05, 0.95])).mean() / 2
    np.testing.assert_allclose(a["point"], c[721] * (1 + expected))


def test_flat():
    p = projection.predict(
        pd.DataFrame(dict(high=1.0, low=1.0, close=1.0, volume=0.0), index=range(722))
    )
    assert p["point"] == p["lower"] == p["upper"] == 1
    assert p["error"] == p["baseline"] == 0
    assert p["directional"] == 0 and p["covered"] == 100


def test_reversal_comparison_uses_only_paired_moves():
    c = 100.0 + np.arange(722)
    # A strong uptrend, then a flat, up, down, flat, up. The last two
    # post-flat ups are model-only; the down is a win for reversal.
    c[-5:] = c[-6] + np.array([0, 1, 0, 0, 1])
    p = projection.predict(pd.DataFrame(dict(high=c + 1, low=c - 1, close=c, volume=1.0)))
    assert (p["model_directional"], p["model_correct"]) == (98, 97)
    assert (p["directional"], p["correct"], p["reversal"]) == (96, 95, 1)


def test_reversal_has_no_pairs_if_every_move_follows_a_flat():
    c = 100.0 + np.arange(722) // 2
    p = projection.predict(pd.DataFrame(dict(high=c + 1, low=c - 1, close=c, volume=1.0)))
    assert (p["model_directional"], p["model_correct"]) == (50, 50)
    assert (p["directional"], p["correct"], p["reversal"]) == (0, 0, 0)
