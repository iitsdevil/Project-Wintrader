from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wintrader.focus_review import (
    checkpoint,
    constrained,
    cross_features,
    false_limit,
    minute_features,
)


def test_strict_negative_budget_preserves_ties():
    s = np.array([0.9, 0.8, 0.7, 0.7, 0.6])
    y = np.array([1, 0, 0, 0, 0])
    assert false_limit(s, y, 0) == 0.8
    assert false_limit(s, y, 2) == 0.7
    assert false_limit(s, y, 4) == -np.inf
    with pytest.raises(ValueError):
        false_limit(s, y, 5)


def test_no_spending_unresolved_savings_or_double_spending():
    index = pd.date_range("2025", periods=7, freq="15min", tz="UTC")
    y = np.array([0, 0, 1, 0, 0, 1, 0])
    base = np.zeros((7, 2), bool)
    base[0] = True
    out = constrained(index, y, base, ~base)
    assert out[:, 0].tolist() == [False, False, True, False, True, False, False]
    assert (out[:, 0] == out[:, 1]).all()
    base[0, 0] = False
    proposal = np.ones_like(base)
    proposal[0] = False
    assert not constrained(index, y, base, proposal)[:, 0].any()
    with pytest.raises(ValueError):
        constrained(index[::-1], y, base, proposal)
    base[0] = [True, False]
    with pytest.raises(ValueError):
        constrained(index, y, base, proposal)


@pytest.mark.parametrize("feedback", [True, False])
def test_prefix_budget_nesting_and_outcome_delay(feedback):
    rng = np.random.default_rng(46)
    n = 2000
    t = pd.date_range("2025", periods=n, freq="15min", tz="UTC")
    y = rng.integers(2, size=n)
    levels = np.array([0.8, 0.6])
    base = rng.random((n, 1)) > levels
    scores = rng.random(n)
    raw = scores[:, None] > levels
    control = (scores, levels) if feedback else None
    result = constrained(t, y, base, raw, feedback=control)
    assert not (result[:, 0] & ~result[:, 1]).any()
    assert (result & ~base).any()
    assert (np.cumsum((result.astype(int) - base) * (1 - y[:, None]), axis=0) <= 0).all()
    for i in [0, 9, 200, 504, 1700]:
        altered = y.copy()
        altered[i:] = 1 - y[i:]
        other = constrained(t, altered, base, raw, feedback=control)
        np.testing.assert_array_equal(other[: i + 2], result[: i + 2])


def test_origin_and_delayed_features_respect_distinct_cutoffs():
    times = pd.date_range("2025-03-09 02:00", periods=350, freq="min", tz="UTC")
    t = times[300:301]
    data = pd.DataFrame(
        dict(close=100.0, high=100.1, low=99.9, quote=100.0, volume=1.0, buy=0.7), index=times
    )
    original = minute_features(data, t)
    data.loc[times[303], "high"] = 100.5
    pd.testing.assert_frame_equal(original, minute_features(data, t))
    peers = {"BTCUSDT": original, "SOLUSDT": original, "JUPUSDT": original}
    assert cross_features(peers, "SOLUSDT").ny_slot.iat[0] == 12
    first = checkpoint(data, t)
    assert first.excursion.round(12).iat[0] == 0.005
    data.loc[times[306] :, "close"] = 150.0
    pd.testing.assert_frame_equal(first, checkpoint(data, t))
    assert checkpoint(data.iloc[:305], t).isna().all().all()
    with pytest.raises(ValueError):
        minute_features(data.drop(times[295]), t)


def test_selective_check_skips_touched_missing_and_high_score_windows(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from focus15_checkpoint import selective

    d = pd.DataFrame(
        dict(
            event=[0, 0, 1, 1, 1, 1, 1],
            ranges_standard=False,
            ranges_wide=False,
            focus_standard=[True] + [False] * 6,
            focus_wide=[True] + [False] * 6,
            focus=[0.6, 0.01, 0.02, 0.03, 0.1, 0.09, 0.03],
            excursion=[0, 0, 0.005, np.nan, 0.003, 0.004, 0.003],
            check_score=[0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
            check_limit_standard=0.5,
            check_limit_expanded=0.3,
        ),
        index=pd.date_range("2025", periods=7, freq="15min", tz="UTC"),
    )
    selective(d)
    assert d.selective_check_standard.tolist() == [False] * 5 + [True, False]
    assert not d.selective_early_wide.any()
    assert d.selective_check_wide.equals(d.selective_check_standard)


def test_hindsight_fractional_ties_match_exact_negative_count(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from focus15_review_scores import matched

    w = matched(np.array([0.9, 0.8, 0.8, 0.8, 0.5]), np.array([0, 1, 0, 0, 1]), 2)
    np.testing.assert_array_equal(w, [1, 0.5, 0.5, 0.5, 0])
