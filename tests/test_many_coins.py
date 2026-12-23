"""The many-coin check uses the same numbers as the live code and no future prices."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from wintrader import range_trial

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import many_coins as study  # noqa: E402


def walk(n: int, step: int) -> pd.Series:
    gen = np.random.default_rng(8)
    index = study.END - step * np.arange(n - 1, -1, -1)
    return pd.Series(np.exp(np.cumsum(gen.standard_t(3, n) * 0.002)), index=index)


def test_ranges_equal_the_live_code_and_ignore_later_prices():
    close = walk(1000, 300)
    changed = close.copy()
    changed.iloc[900:] *= 2
    a, b = study.ranges(close), study.ranges(changed)
    pd.testing.assert_frame_equal(a.iloc[:900], b.iloc[:900])
    low, high = range_trial.adaptive_range(close.iloc[899 - 721:900])
    price = close.iloc[899]
    np.testing.assert_allclose(a.iloc[899], [low / price - 1, high / price - 1])


def test_scores_are_near_80_percent_on_a_random_walk(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "CACHE", tmp_path)
    close = walk(60_000, 300)
    pd.DataFrame({"low": close, "close": close}).to_parquet(tmp_path / "TEST.parquet")
    rows = study.score("TEST")
    assert [r["horizon"] for r in rows] == ["5m", "15m", "1h", "4h"]
    for r in rows:
        assert 0.74 < r["inside"] < 0.86 and 0.74 < r["any_inside"] < 0.86
        # With no wicks, a one-candle dip is the close itself. Longer holds can only add dips.
        assert r["dips_below"] >= r["any_below"]
    assert rows[0]["dips_below"] == rows[0]["any_below"]


def test_the_coin_list_is_fixed_and_excludes_the_first_coins():
    coins = study.chosen()
    assert len(coins) == 60 and coins == study.chosen()
    assert not {"BTC", "ETH", "SOL", "JUP"} & set(coins)
    assert max(study.MONTHS) == "2026-01"
