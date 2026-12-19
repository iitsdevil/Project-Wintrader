"""Synthetic parity, missing-candle and chronology checks for the desktop replay."""

import json
import sqlite3
import time

import numpy as np
import pandas as pd
import pytest

from scripts import studio_history as replay
from wintrader import pulse, range_trial, studio


def candles():
    rng = np.random.default_rng(31)
    index = pd.date_range(replay.START - pd.Timedelta(days=43), periods=1200, freq="h")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, len(index))))
    return pd.DataFrame(dict(close=c, low=c * 0.998, high=c * 1.002, volume=20.0), index=index)


def test_live_equivalence(tmp_path, monkeypatch):
    b = candles()
    calc = replay.bounds(b)
    prob, _ = replay.studio_bins(b.close)
    _, touch = replay.range_metrics(b, pulse.estimate(b.close).reindex(b.index))
    i = 1100
    origin = studio.START + 2000 * 3600
    monkeypatch.setattr(time, "time", lambda: origin + 2)
    db = tmp_path / "test.sqlite"
    with sqlite3.connect(db) as con:
        con.execute(range_trial.TABLE)
        con.execute("""CREATE TABLE calls(version,pair,horizon,origin,issued,target,
                    outcome,resolved)""")
        for j in range(i - 250, i):
            t = origin - (i - j) * 3600
            low, high = range_trial.adaptive_range(b.close.iloc[j - 721 : j + 1])
            con.execute(
                "INSERT INTO ranges VALUES(?,?,?,?,?,?,?)",
                (range_trial.VERSION, "BTCUSDT", "1h", t, t + 1, low, high),
            )
            con.execute(
                "INSERT INTO calls VALUES(?,?,?,?,?,?,?,?)",
                (pulse.VERSION, "BTCUSDT", "1h", t, t + 1, t + 3600, b.close.iloc[j + 1], t + 3601),
            )
    live = b.iloc[i - 721 : i + 1].copy()
    live.index = np.arange(origin - 721 * 3600, origin + 1, 3600)
    studio.record(db, "BTCUSDT", "1h", live)
    x = json.loads(con.execute("select body from experiments").fetchone()[0])
    con.close()
    assert x["samples"] == 240
    np.testing.assert_allclose(calc.iloc[i][["v2_low", "v2_high"]], x["v2"])
    np.testing.assert_allclose(prob[i], x["probs"])
    low, high = range_trial.adaptive_range(live.close)
    for side, p, event in [
        ("lower", x["down_touch"], b.low.iloc[i + 1] <= low),
        ("upper", x["up_touch"], b.high.iloc[i + 1] >= high),
    ]:
        assert touch.iloc[i][side + "_studio_loss"] == pytest.approx((p - event) ** 2)


def test_chronology():
    b = candles()
    altered = b.copy()
    altered.iloc[1101:, :3] *= 1.5
    pd.testing.assert_frame_equal(replay.bounds(b).iloc[:1101], replay.bounds(altered).iloc[:1101])
    np.testing.assert_allclose(
        replay.studio_bins(b.close)[0][:1101], replay.studio_bins(altered.close)[0][:1101]
    )
    before = replay.analyze(b, None, "1h")
    after = replay.analyze(altered, None, "1h")
    for k in before:
        pd.testing.assert_frame_equal(before[k].loc[: b.index[1099]], after[k].loc[: b.index[1099]])


def test_gaps_and_cutoff():
    b = candles()
    b.index = pd.date_range(end=replay.STOP + pd.Timedelta(hours=2), periods=len(b), freq="h")
    b.iloc[390] = np.nan
    for df in replay.analyze(b, None, "1h").values():
        assert df.index.min() >= b.index[1112]
        assert df.index.max() == replay.STOP - pd.Timedelta(hours=1)
    m = b.iloc[:30].copy()
    m.index = pd.date_range(replay.START, periods=30, freq="min")
    agg = replay.aggregate(m.drop(m.index[3]), 900)
    assert agg.iloc[0].isna().all() and agg.iloc[1].close == m.iloc[-1].close


def test_baselines_use_only_settled_labels():
    b = candles()
    k = 1100
    r = b.close.pct_change(fill_method=None)
    threshold = r.abs().rolling(48).mean().clip(lower=pulse.COST)
    realized = r / threshold.shift()
    # Manual baseline for the forecast issued at k uses returns ending at k.
    past = np.searchsorted([-2, -1, 1, 2], realized.iloc[k - 359 : k + 1], side="right")
    base = (np.bincount(past, minlength=5) + 0.5) / 362.5
    observed = np.searchsorted([-2, -1, 1, 2], realized.iloc[k + 1], side="right")
    native, _ = replay.movement(b, None)
    assert native.base_loss.iloc[k] == pytest.approx(((base - np.eye(5)[observed]) ** 2).sum())
    bands = replay.bounds(b)
    _, touch = replay.range_metrics(b, pulse.estimate(b.close).reindex(b.index))
    prior = (b.low.shift(-1) <= bands.low).iloc[721:k].mean()
    assert touch.lower_base_loss.iloc[k] == pytest.approx(
        (prior - (b.low.iloc[k + 1] <= bands.low.iloc[k])) ** 2
    )


def test_joint_week_bootstrap_pairs_assets():
    dates = pd.date_range(replay.START, periods=10, freq="7D")
    a = pd.DataFrame({"base_loss": 1.0, "studio_loss": 0.8}, index=dates)
    b = pd.DataFrame({"base_loss": 1.0, "studio_loss": 1.2}, index=dates)
    a.iloc[0, 1] += 0.5
    b.iloc[0, 1] -= 0.5
    pooled = replay.summarize({"a": a, "b": b}, "1h", "five_bin")[-1]
    assert pooled["n"] == 20
    assert pooled["gain_q0.025"] == pytest.approx(0)
    assert pooled["gain_q0.975"] == pytest.approx(0)
