"""Daily trend rules: past closes only, and in or out when they should be."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader.trend import PARTS, WARMUP, positions


def series(values):
    return pd.Series(values, index=pd.date_range("2020-01-01", periods=len(values), tz="UTC"),
                     dtype=float)


def test_later_prices_never_change_an_earlier_decision():
    gen = np.random.default_rng(1)
    a = series(100 * np.exp(np.cumsum(gen.normal(0, 0.03, 600))))
    b = a.copy()
    b.iloc[400:] *= gen.uniform(0.5, 2, 200)
    cut = a.index[399]
    pd.testing.assert_frame_equal(positions(a).loc[:cut], positions(b).loc[:cut])


def test_in_during_a_rise_and_out_during_a_fall():
    up = np.linspace(100, 300, 400)
    got = positions(series(np.concatenate([up, np.linspace(299, 80, 300)])))
    assert got.iloc[0].eq(1).all()
    assert got.iloc[-1].eq(0).all()


def test_vote_is_a_majority_and_needs_full_history():
    gen = np.random.default_rng(7)
    close = series(100 * np.exp(np.cumsum(gen.normal(0, 0.03, 500))))
    got = positions(close)
    assert len(got) == len(close) - WARMUP + 1
    assert got.vote.eq(got[list(PARTS)].sum(axis=1).ge(3)).all()
    assert 0 < got.vote.mean() < 1


def test_breakout_leaves_at_a_ten_day_low_and_stays_out():
    close = series([100.0] * 220 + [110, 111, 112] + [111] * 10 + [105] + [106] * 5)
    out = positions(close).breakout
    assert out.iloc[-17:-6].eq(1).all()
    assert out.iloc[-6:].eq(0).all()
