"""Regression checks for the desktop-only multi-stage replay."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import checkpoint_rules

    return checkpoint_rules


def slots(n):
    return pd.date_range("2025-01-01 23:30", periods=n, freq="15min", tz="UTC")


def test_reservation_release_and_reset(rules):
    n = 6
    ref = np.full((n, 4), rules.NEVER)
    ref[0] = 0
    raw = np.ones((n, 6), bool)
    raw[0] = False
    y = np.array([0, 0, 1, 0, 0, 0])
    s = rules.guard(slots(n), y, ref, raw)
    assert s.tolist() == [999, 999, 0, 999, 0, 999]
    assert (rules.guard(slots(n), y, ref, raw, True) == 999).all()
    ref[0, -1] = 999
    assert (rules.guard(slots(n), y, ref, raw) == 999).all()


def test_no_borrowing_from_later_reference(rules):
    ref = np.array([[0, 0, 60], [0, 0, 999]])
    raw = np.ones((2, 6), bool)
    y = np.array([1, 1])
    assert rules.guard(slots(2), y, ref, raw).tolist() == [60, 999]
    raw[:, 3:] = False
    assert rules.guard(slots(2), y, ref, raw).tolist() == [999, 999]
    with pytest.raises(ValueError):
        rules.guard(slots(2)[::-1], y, ref, raw)


def test_prefix_invariants_and_no_future_labels(rules):
    rng = np.random.default_rng(950)
    n = 400
    y = rng.integers(2, size=n)
    raw = rng.random((n, 6)) < 0.28
    ref = rng.choice([0, 60, 999], size=(n, 4))
    priority = rng.random((n, 6)) * 2
    for daily in [False, True]:
        s = rules.guard(slots(n), y, ref, raw, daily, priority)
        delta = ((s != 999)[:, None].astype(int) - (ref != 999)) * (1 - y[:, None])
        assert (delta.cumsum(axis=0) <= 0).all()
        if daily:
            assert (pd.DataFrame(delta).groupby(slots(n).normalize()).cumsum() <= 0).all().all()
        changed = y.copy()
        changed[147:] = 1 - y[147:]
        np.testing.assert_array_equal(
            s[:149], rules.guard(slots(n), changed, ref, raw, daily, priority)[:149]
        )


def test_no_lookahead_in_features_or_thresholds(rules):
    from checkpoint_models import features, levels, positions

    t = pd.date_range("2025-01-01", periods=90, tz="UTC", freq="min")
    d = pd.DataFrame(
        dict(close=100.0, high=100.0, low=100.0, volume=4.0, buy=2.0, quote=400.0), index=t
    )
    ix = t[70:71]
    for delay in (0, 2, 3):
        pos = positions(d, ix)
        a = features(d, ix, pos, delay)
        later = d.copy()
        later.iloc[71 + delay :] = 999.0
        pd.testing.assert_frame_equal(a, features(later, ix, pos, delay))
    s = pd.Series(np.ones(125))
    s.iloc[-1] = 90
    assert levels(s).iloc[-1].p90 == 1
    assert levels(s).iloc[119].isna().any()


def test_checkpoint_touch_and_depth_coverage(rules):
    x = pd.DataFrame(
        dict(
            range_standard=False,
            smooth=False,
            shock60=True,
            abs60=0.002,
            abs120=0.004,
            abs180=0.004,
            ok60=[True, False],
            ok120=False,
            ok180=False,
        )
    )
    raw = rules.proposals(x, rules.BTC, "reserve")
    assert np.flatnonzero(raw[0]).tolist() == [3]
    assert not raw[1].any()
    signal = pd.DataFrame(
        dict(
            bid20=[10] * 4 + [4, 4],
            ask20=10,
            flow=0.6,
            book=0.15,
            near=0.25,
            usable=[True] * 5 + [False],
        )
    )
    assert rules.depth_trigger(signal, pd.Series([1] * 6)).tolist() == [False] * 4 + [True, False]


def test_closed_seconds_and_rejected_gaps(rules):
    from checkpoint_data import validate

    start = np.arange(30) * 1000
    raw = pd.DataFrame(dict(timestamp=start, end=start + 999, close=2.0, high=3.0, low=1.0))
    x = validate(raw, 0, 30, 1000)
    assert x.index[14].timestamp() == 15 and x.index[-1].timestamp() == 30
    with pytest.raises(ValueError):
        validate(raw.drop(index=24), 0, 30, 1000)
    raw.loc[0, "high"] = 1
    with pytest.raises(ValueError):
        validate(raw, 0, 30, 1000)


def test_first_touch_disqualifies_all_later_checks(rules, monkeypatch):
    import checkpoint_inputs as source

    ts = pd.date_range("2025-01-01", periods=90, freq="min", tz="UTC")
    index = ts[70:71]
    bars = pd.DataFrame(dict(high=100.0, low=100.0, close=100.0), index=ts)
    bars.loc[ts[71], "high"] = 100.5
    second = {k: np.full((1, 30), 100.0) for k in ("high", "low", "close")}
    second["high"][0, 15] = 100.5
    monkeypatch.setattr(source, "seconds", lambda p, fold, index: second)
    frames = {
        p: pd.DataFrame(dict(base=100.0, future_return=0.0, event=0, shock60=False), index=index)
        for p in source.PAIRS
    }
    source.paths(dict.fromkeys(source.PAIRS, bars), frames, "recorded")
    for d in frames.values():
        assert d.ok15.iloc[0]
        assert d.first_touch_within_30s.iloc[0] == 16
        assert not d[["ok30", "ok60", "ok120", "ok180"]].to_numpy().any()


def test_only_earned_savings_lower_priority_cutoff(rules):
    n = 32
    raw = np.zeros((n, 6), dtype=bool)
    raw[[0, -1], 0] = True
    ref = np.zeros((n, 4), dtype=int)
    priority = np.ones_like(raw, dtype=float)
    quiet = np.zeros(n, dtype=int)
    guarded = rules.guard(slots(n), quiet, ref, raw, priority=priority)
    assert guarded[0] == rules.NEVER and guarded[-1] == 0
    all_moves = rules.guard(slots(n), 1 - quiet, ref, raw, priority=priority)
    assert (all_moves == rules.NEVER).all()
