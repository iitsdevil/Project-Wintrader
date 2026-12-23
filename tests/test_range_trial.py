"""The live range trial: same formula as researched, first write wins, fixed rules."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wintrader import pulse
from wintrader import range_trial as trial

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import adaptive_check  # noqa: E402

PAIRS = ["BTCUSDT", "SOLUSDT", "JUPUSDT"]


def prices(n=trial.BARS + 1, seed=1, step=3600):
    gen = np.random.default_rng(seed)
    end = trial.START // step * step
    index = np.arange(end - (n - 1) * step, end + 1, step)
    return pd.Series(100 * np.exp(np.cumsum(gen.normal(0, 0.005, n))), index=index)


def test_formula_matches_the_researched_one():
    for seed in range(5):
        close = prices(trial.BARS, seed)
        assert trial.adaptive_range(close) == pytest.approx(adaptive_check.adaptive_range(close))


def test_range_widens_when_the_market_gets_wilder():
    close = prices(trial.BARS)
    wild = close.copy()
    wild.iloc[-8:] *= np.exp(np.cumsum([0.04, -0.05] * 4))
    width = [hi / lo - 1 for lo, hi in map(trial.adaptive_range, (close, wild))]
    assert width[1] > width[0] * 1.3


def test_first_range_is_final_and_only_for_the_bar_just_closed(tmp_path):
    db, close = tmp_path / "p.sqlite", prices()
    origin = int(close.index[-1])
    trial.record(db, "BTCUSDT", "1m", close, origin)  # not in the trial
    trial.record(db, "BTCUSDT", "1h", close, origin + 3600)  # bar not closed yet
    assert not db.exists()
    trial.record(db, "BTCUSDT", "1h", close, origin)
    trial.record(db, "BTCUSDT", "1h", close * 2, origin)
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT low, high FROM ranges").fetchall()
    assert rows == [pytest.approx(trial.adaptive_range(close.tail(trial.BARS)))]


def test_only_timely_finished_pairs_inside_the_window_count():
    con = sqlite3.connect(":memory:")
    con.execute(trial.TABLE)
    con.execute("""CREATE TABLE calls(version,pair,horizon,origin,issued,target,price,p,low,
        mid,high,outcome,resolved)""")
    t = trial.START
    cases = [(t, 2, 2, 101.0), (t + 3600, 11, 2, 101.0), (t + 7200, 2, 11, 101.0),
             (t + 10800, 2, 2, None), (t - 3600, 2, 2, 101.0), (trial.END, 2, 2, 101.0)]
    for origin, new_late, old_late, outcome in cases:
        con.execute("INSERT INTO ranges VALUES(?,?,?,?,?,?,?)",
                    (trial.VERSION, "BTCUSDT", "1h", origin, origin + new_late, 98.0, 102.0))
        con.execute("INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,?,?,?,?,NULL)",
                    (pulse.VERSION, "BTCUSDT", "1h", origin, origin + old_late, origin + 3600,
                     100.0, 0.5, -0.03, 0.0, 0.03, outcome))
    got = trial.paired(con)
    assert got.origin.tolist() == [t]
    assert got[["old_low", "old_high"]].to_numpy().tolist() == [[97.0, 103.0]]


def sample(new, share=1.0, hit=0.8):
    """Every 4h candle, 80% ending inside +-1 and the rest just outside the new range."""
    rows = []
    for i, origin in enumerate(range(trial.START, trial.END, 14400)):
        for p in PAIRS:
            inside = (i * 7 % 100) < hit * 100
            rows.append((p, "4h", origin, 100.0, 100.5 if inside else 100 + new + 0.2,
                         96.0, 104.0, 100 - new, 100 + new))
    d = pd.DataFrame(rows, columns=["pair", "horizon", "origin", "price", "outcome", "old_low",
                                    "old_high", "new_low", "new_high"])
    return d[d.origin < trial.START + share * (trial.END - trial.START)]


def test_rule_passes_a_better_range_and_rejects_the_rest():
    assert trial.judge(sample(1.0), "4h", PAIRS)["passed"]
    assert not trial.judge(sample(6.0), "4h", PAIRS)["passed"]  # too wide, worse score
    assert not trial.judge(sample(1.0, hit=1.0), "4h", PAIRS)["passed"]  # always inside
    short = trial.judge(sample(1.0, share=0.5), "4h", PAIRS)
    assert not short["passed"] and short["reason"] == "not enough recorded candles"
