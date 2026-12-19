import sqlite3

import numpy as np
import pandas as pd
import pytest

from wintrader import move_log, moves, pulse


def sample():
    rng = np.random.default_rng(81)
    return pd.DataFrame(
        {
            "close": rng.uniform(95, 105, 760),
            "volume": rng.uniform(10, 200, 760),
            "high": 106,
            "low": 94,
        },
        index=np.arange(760) * 60,
    )


def test_quiet_window_never_predicts_certainty():
    bars = sample()
    bars["close"] = 100.0
    f = moves.predict(bars)
    assert (f[list(moves.CLASSES)] > 0).all().all()
    assert (f.inside < 1).all()
    assert f.break_rate.iloc[-1] == pytest.approx(0.5 / 361)


def test_sync_and_causality():
    bars = sample()
    btc = bars.close * 100
    f = moves.predict(bars, btc)
    np.testing.assert_allclose(f[list(moves.CLASSES)].sum(axis=1), 1)
    np.testing.assert_allclose(f.filter(like="_weight").sum(axis=1), 1)
    pd.testing.assert_series_equal(f.iloc[-21], moves.predict(bars.iloc[:-20], btc).iloc[-1])
    assert moves.predict(bars, btc.iloc[:-1]).index[-1] < bars.index[-1]
    assert moves.labels(pd.Series([-0.005, -0.004, 0, 0.004, 0.005])).tolist() == [0, 1, 1, 1, 2]


def test_live_match(tmp_path, monkeypatch):
    bars = sample()
    end = int(bars.index[-1])
    db = tmp_path / "db"
    rows = [dict(time=int(t) - 60, close=p) for t, p in bars.close.items()]
    pulse.snapshot(rows, "SOLUSDT", "1m", db, end)
    monkeypatch.setattr(move_log.time, "time", lambda: end + 1)
    move_log.record(db, "SOLUSDT", "1m", bars, bars.close * 100)
    with pytest.raises(ValueError):
        move_log.record(db, "SOLUSDT", "1m", bars, None)
    with sqlite3.connect(db) as con:
        assert move_log.report(con, "SOLUSDT", end)["current"]["1m"]["price"] == bars.close.iloc[-1]
        pulse.snapshot(
            rows + [dict(time=end, close=bars.close.iloc[-1])], "SOLUSDT", "1m", db, end + 60
        )
        result = move_log.report(con, "SOLUSDT", end + 60)
        assert result["current"] == {}
        assert result["history"][0]["n"] == result["history"][0]["inside"] == 1
