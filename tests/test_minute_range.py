"""The minute-volatility range never sees a price after its close."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import minute_range_model as mr  # noqa: E402

END = 1_760_400_000


def market(n_bars=900, step=900, seed=4):
    gen = np.random.default_rng(seed)
    n = n_bars * step // 60
    at = END - 60 * np.arange(n - 1, -1, -1)
    minute, btc = (pd.Series(np.exp(np.cumsum(gen.standard_t(4, n) * 0.0005)), index=at)
                   for _ in range(2))
    group = (at - 1) // step * step + step
    g = minute.groupby(group)
    bars = pd.DataFrame({"high": g.max() * 1.0001, "low": g.min() * 0.9999, "close": g.last(),
                         "quote": 100.0})
    return bars, minute, btc


def test_later_prices_change_nothing_before_them():
    bars, minute, btc = market()
    cut = int(bars.index[800])
    changed = [x.copy() for x in (bars, minute, btc)]
    for x in changed:
        x[x.index > cut] *= 1.7
    a = mr.features(bars, minute, btc, "SOLUSDT", "15m")
    b = mr.features(*changed, "SOLUSDT", "15m")
    pd.testing.assert_frame_equal(a[a.index <= cut], b[b.index <= cut])
    assert a.loc[cut].notna().all()

    def factor(f):
        return np.exp(f.minute60.to_numpy() / 5)

    x, y = mr.bounds(bars.close, a, factor), mr.bounds(changed[0].close, b, factor)
    pd.testing.assert_frame_equal(x[x.index <= cut], y[y.index <= cut])


def test_a_short_minute_window_gives_the_same_inputs():
    bars, minute, btc = market()
    full = mr.features(bars, minute, btc, "BTCUSDT", "15m").iloc[-1]
    live = mr.features(bars.tail(722), minute.tail(mr.MINUTES), btc.tail(mr.MINUTES), "BTCUSDT",
                       "15m").iloc[-1]
    np.testing.assert_allclose(full.to_numpy(dtype=float), live.to_numpy(dtype=float), atol=1e-6)


def test_a_missing_minute_gives_no_range_instead_of_a_guess():
    bars, minute, btc = market()
    minute.iloc[-30] = np.nan
    assert mr.features(bars, minute, btc, "BTCUSDT", "15m").iloc[-1].isna().all()
