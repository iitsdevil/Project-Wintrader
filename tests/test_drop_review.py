from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def research(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import drop_features
    import drop_replay

    return drop_features, drop_replay


def test_causal_flow_and_one_minute_eligibility(research):
    features, replay = research
    grid = pd.date_range("2025", periods=345, freq="min", tz="UTC")
    t = grid[300:301]
    minutes = {
        p: pd.DataFrame(
            dict(close=100.0, high=100.01, low=99.9, volume=10.0, quote=1000.0, buy=2.0), index=grid
        )
        for p in replay.PAIRS
    }
    before, late = features.build(minutes, t)
    p = replay.PAIRS[0]
    assert before[p].taker1.iat[0] == pytest.approx(-0.6)
    assert not features.eligible(late[p], True).iat[0]
    for m in minutes.values():
        m.loc[grid[301], ["close", "low"]] = [99.8, 99.7]
    a, b = features.build(minutes, t)
    pd.testing.assert_frame_equal(a[p], before[p])
    assert features.eligible(b[p], True).iat[0]
    for m in minutes.values():
        m.loc[grid[302] :] = 500.0
    aa, bb = features.build(minutes, t)
    pd.testing.assert_frame_equal(a[p], aa[p])
    pd.testing.assert_frame_equal(b[p], bb[p])
    minutes[p].loc[grid[301], "low"] = 99.5
    _, touched = features.build(minutes, t)
    assert not features.eligible(touched[p], False).iat[0]
    minutes[p].loc[grid[301], "low"] = np.nan
    _, missing = features.build(minutes, t)
    assert not features.eligible(missing[p], False).iat[0]


def test_watch_controls_preserve_standard_and_only_spend_after_settlement(research):
    _, replay = research
    index = pd.date_range("2025", periods=150, freq="15min", tz="UTC")
    d = pd.DataFrame(dict(ranges=0.5), index=index)
    target = index[-6:]
    d.loc[target, "ranges"] = 0.01
    cap = np.zeros((6, 2), dtype=bool)
    cap[0, 1] = True
    cap[-1] = True
    z = pd.DataFrame(index=target)
    for i in range(3):
        z[f"coin{i}_step_next"] = -0.002
        z[f"coin{i}_tail60"] = 0.001
    t = pd.DataFrame(dict(event=[0, 1, 1, 0, 1, 1], minute_ok=True), index=target)
    t.loc[target[[0, 4]], "minute_ok"] = False
    replay.watch_control(t, d, z, cap)
    assert t.smooth_watch.tolist() == [False] * 5 + [True]
    assert t.consensus_watch.tolist() == [False, False, True, False, False, True]
    assert t.consensus_early_watch.tolist() == [False] * 5 + [True]
    assert t.smooth_level.iat[0] == pytest.approx(0.5)


def test_recheck_calibration_excludes_ineligible_and_does_not_charge_twice(research):
    _, replay = research
    cal = pd.DataFrame(dict(event=[0, 0, 0, 1, 0, 0]))
    ref = np.array([[1, 1], [0, 1], [0, 0], [0, 0], [0, 0], [0, 0]], bool)
    early = np.zeros_like(ref)
    eligible = np.array([1, 0, 1, 1, 1, 1], bool)
    score = np.array([0.3, 0.9, 0.6, 0.9, 0.5, 0.1])
    thresholds = replay.late_limits(cal, early, eligible, score, ref)
    np.testing.assert_allclose(thresholds, [0.5, 0.3])
    assert (eligible[:, None] & (score[:, None] > thresholds))[cal.event == 0].sum(
        axis=0
    ).tolist() == [1, 2]


def test_daily_limits_do_not_borrow_across_midnight_or_coins(research):
    from drop_scores import daily_control

    t = pd.date_range("2025-01-01 23:30", periods=6, freq="15min", tz="UTC")
    btc = pd.DataFrame(
        dict(
            pair="BTCUSDT",
            event=0,
            range_standard=False,
            range_watch=[True, False, False, True, False, False],
            smooth_raw_watch=False,
            consensus_raw_watch=[False, False, True, False, True, True],
        ),
        index=t,
    )
    sol = btc.assign(pair="SOLUSDT", range_watch=False)
    table = daily_control(pd.concat([btc, sol]))
    assert table.daily_watch.tolist() == [False] * 5 + [True] + [False] * 6
    assert not table.daily_early_watch.any()
