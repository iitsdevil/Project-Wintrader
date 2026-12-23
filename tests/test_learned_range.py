"""The learned range: no future data, same numbers live and in the replay."""

from __future__ import annotations

import csv
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wintrader import learned_range as lr
from wintrader import pulse, range_trial
from wintrader.web import plain

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import learned_range as study  # noqa: E402

STEP = 3600


def candles(n: int = 1500, seed: int = 5) -> pd.DataFrame:
    gen = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(gen.standard_t(3, n) * 0.004))
    edge = np.abs(gen.normal(0, 0.002, (2, n)))
    return pd.DataFrame({"high": close * (1 + edge[0]), "low": close * (1 - edge[1]),
                         "close": close, "quote": gen.lognormal(10, 1, n)},
                        index=np.arange(1, n + 1) * STEP)


def factor(f: pd.DataFrame) -> np.ndarray:
    """Stands in for a trained model and uses every kind of input."""
    return np.exp(0.2 * f.size1 + 0.1 * f.span4 + 0.05 * f.volume1 + 0.01 * f.hour).to_numpy()


def test_later_candles_never_change_a_feature_or_a_range():
    a = candles()
    b = a.copy()
    b.iloc[1200:] *= 1.7
    for make in (lambda x: lr.features(x, "BTCUSDT", "1h"),
                 lambda x: lr.bounds(x, "BTCUSDT", "1h", factor)):
        pd.testing.assert_frame_equal(make(a).iloc[:1200], make(b).iloc[:1200])
        assert not make(a).iloc[1201:].equals(make(b).iloc[1201:])


def test_the_live_range_equals_the_replay():
    b = candles()
    replay = lr.bounds(b, "SOLUSDT", "1h", factor)
    for i in (800, 1100, 1499):
        live = lr.current(b.iloc[: i + 1], "SOLUSDT", "1h", factor)
        np.testing.assert_allclose(live, replay.iloc[i], rtol=1e-9)


def test_without_a_correction_it_is_the_old_range():
    b = candles()
    same = lr.current(b, "BTCUSDT", "1h", lambda f: np.ones(len(f)))
    np.testing.assert_allclose(same, range_trial.adaptive_range(b.close.tail(722)))


def test_a_gap_or_short_history_is_refused():
    b = candles()
    with pytest.raises(ValueError):
        lr.current(b.tail(721), "BTCUSDT", "1h", factor)
    with pytest.raises(ValueError):
        lr.current(b.drop(b.index[1000]), "BTCUSDT", "1h", factor)


def test_training_sees_nothing_at_or_after_its_end():
    a = {"BTCUSDT": candles()}
    end = int(a["BTCUSDT"].index[1200])
    b = {"BTCUSDT": a["BTCUSDT"].copy()}
    b["BTCUSDT"].iloc[1200:] *= 3
    (xa, ya), (xb, yb) = study.training(a, "1h", end), study.training(b, "1h", end)
    pd.testing.assert_frame_equal(xa, xb)
    pd.testing.assert_series_equal(ya, yb)
    assert xa.index.max() + STEP < end


@pytest.mark.parametrize("kind", ["linear", "trees"])
def test_a_saved_model_loads_and_learns_what_moves_next(tmp_path, kind):
    """Size alternates by hour of day, which only the clock columns can show."""
    b = candles(4000)
    hour = (b.index.to_numpy() - STEP) // STEP % 24
    gen = np.random.default_rng(3)
    move = gen.normal(0, 1, len(b)) * np.where(hour < 12, 0.002, 0.008)
    b["close"] = 100 * np.exp(np.cumsum(move))
    b["high"], b["low"] = b.close * 1.001, b.close * 0.999
    x, y = study.training({"BTCUSDT": b}, "1h", 10**12)
    study.fit(kind, x, y, "1h", tmp_path)
    got = pd.Series(lr.load("1h", tmp_path)(x), x.index)
    assert got[x.hour >= 12].mean() > 2 * got[x.hour < 12].mean()


def test_the_shipped_models_give_a_sane_range_and_are_saved_once(tmp_path):
    db, now = tmp_path / "p.sqlite", 1_800_000_000 // 14400 * 14400
    for h in range_trial.FRAMES:
        b = candles(722)
        b.index = now - pulse.STEPS[h] * np.arange(721, -1, -1)
        lr.record(db, "JUPUSDT", h, b, now)
        changed = b * 1.01
        lr.record(db, "JUPUSDT", h, changed, now)
        low, high = range_trial.adaptive_range(b.close)
        with sqlite3.connect(db) as con:
            (got,) = con.execute("SELECT low, high FROM ranges WHERE horizon=?", (h,)).fetchall()
        assert got[0] < b.close.iloc[-1] < got[1]
        assert 0.3 < (got[1] - got[0]) / (high - low) < 3
    lr.record(db, "DOGEUSDT", "1h", b, now)  # never trained on this coin
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT count(*) FROM ranges").fetchone() == (3,)


def test_card_shows_the_learned_range_and_falls_back_to_the_old_one(tmp_path):
    db, step = tmp_path / "p.sqlite", 3600
    now = 1_800_000_000 // step * step
    with sqlite3.connect(db) as con:
        con.execute(range_trial.TABLE)
        con.execute("""CREATE TABLE calls(version, pair, horizon, origin, price, outcome,
                    issued)""")
        for t, outcome in ((now - step, 100.0), (now, None)):
            con.execute("INSERT INTO calls VALUES(?,?,?,?,?,?,?)",
                        (pulse.VERSION, "BTCUSDT", "1h", t, 100.0, outcome, t))
            con.execute("INSERT INTO ranges VALUES(?,?,?,?,?,?,?)",
                        (range_trial.VERSION, "BTCUSDT", "1h", t, t + 1, 99.0, 101.0))
    old = plain._range(db, "BTCUSDT", "1h", now + 5)
    assert (old["range_version"], old["range"]["low"], old["live"]["n"]) == ("adaptive-1", 99.0, 1)
    with sqlite3.connect(db) as con:
        con.execute("INSERT INTO ranges VALUES(?,?,?,?,?,?,?)",
                    (lr.VERSION, "BTCUSDT", "1h", now, now + 1, 99.5, 100.5))
    new = plain._range(db, "BTCUSDT", "1h", now + 5)
    # Its live record starts from zero: the old range's results are never counted as its own.
    assert (new["range_version"], new["range"]["low"], new["live"]["n"]) == (lr.VERSION, 99.5, 0)


def test_the_page_claims_only_what_the_decision_test_showed():
    with Path("results/learned_range/decide.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert all(r["passed"] == "True" for r in rows)
    assert set(plain.tested_learned()) == set(plain.FRAMES)
    coins = [r for r in rows if r["any_minute_inside"]]
    assert len(coins) == 9
    for r in coins:
        assert 0.75 <= float(r["any_minute_inside"]) <= 0.85
        assert 0.075 <= float(r["any_minute_below"]) <= 0.125
