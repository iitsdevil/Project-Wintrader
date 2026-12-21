"""Offline regression checks for downside warnings and per-reference limits."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import downside_rules

    return downside_rules


def slots(n):
    return pd.date_range("2025-01-01 23:30", periods=n, freq="15min", tz="UTC")


def bars():
    return pd.DataFrame(
        dict(high=100.0, low=100.0, close=100.0, buy=1.0, volume=4.0, quote=400.0),
        index=pd.date_range("2025-01-01", periods=90, freq="min", tz="UTC"),
    )


def test_reserve_and_release(rules):
    refs = np.full((6, 7), rules.NEVER)
    refs[0] = 0
    scores = np.full((6, len(rules.STAGES)), 2.0)
    scores[0] = 0
    drop = np.array([0, 0, 1, 0, 0, 0], bool)
    sent, raw = rules.allocate(slots(6), drop, drop, refs, scores)
    assert raw.tolist() == [999, 0, 0, 0, 0, 0]
    assert sent.tolist() == [999, 999, 0, 999, 0, 999]
    assert (rules.allocate(slots(6), drop, drop, refs, scores, daily=True)[0] == 999).all()
    # A previous rally only earns credit for the non-drop limit.
    event = drop.copy()
    event[0] = True
    assert (rules.allocate(slots(6), event, drop, refs, scores)[0] == 999).all()
    refs[0, -1] = 999
    assert (rules.allocate(slots(6), drop, drop, refs, scores)[0] == 999).all()


def test_only_use_already_issued_calls(rules):
    refs = np.array([[0, 0, 90], [0, 0, 999]])
    scores = np.full((2, len(rules.STAGES)), 2.0)
    y = np.ones(2, bool)
    sent, raw = rules.allocate(slots(2), y, y, refs, scores, confidence=True)
    assert sent.tolist() == [90, 999]
    assert raw.tolist() == [0, 0]
    with pytest.raises(ValueError, match="Overlapping"):
        rules.allocate(slots(2)[::-1], y, y, refs, scores)
    with pytest.raises(ValueError, match="references"):
        rules.allocate(slots(2), y, y, refs * 7, scores)


@pytest.mark.parametrize("daily", [True, False])
def test_caps_and_future_invariance(rules, daily):
    n = 500
    rng = np.random.default_rng(381)
    y = rng.choice([-1, 0, 1], n)
    refs = rng.choice([0, 30, 90, 120, 999, 999], (n, 7))
    scores = rng.random((n, len(rules.STAGES))) * 2

    def run(a):
        return rules.allocate(slots(n), a != 0, a < 0, refs, scores, True, daily)[0]

    sent = run(y)
    for bad in (y == 0, y >= 0):
        delta = ((sent != 999)[:, None].astype(int) - (refs != 999)) * bad[:, None]
        assert (delta.cumsum(0) <= 0).all()
        if daily:
            assert (pd.DataFrame(delta).groupby(slots(n).normalize()).cumsum() <= 0).all().all()
    changed = y.copy()
    changed[189:] = 0
    np.testing.assert_array_equal(sent[:191], run(changed)[:191])


@pytest.mark.parametrize("delay", range(4))
def test_model_uses_only_closed_minutes(rules, delay):
    from downside_models import PAIRS, features

    d = bars()
    d[["volume", "quote", "buy"]] = 0.0
    origin = d.index[65:66]
    x = features(dict.fromkeys(PAIRS, d), origin, delay)
    d.iloc[66 + delay :] = 200.0
    later = features(dict.fromkeys(PAIRS, d), origin, delay)
    for p in PAIRS:
        pd.testing.assert_frame_equal(x[p], later[p])
        assert x[p].sell_share5.iloc[0] == 0.5


def test_jup_depth_fallback_and_gaps(rules):
    from downside_inputs import liquidity

    d = bars()
    d.loc[d.index[-1], "quote"] = 0
    ix = d.index[-3:]
    stream = pd.DataFrame(dict(usable=[True, False, False], book=1.0, near=-1.0, flow=1.0), index=ix)
    source, flow = liquidity(d, ix, stream)
    assert source.tolist() == ["depth_and_trades", "taker_5m", "none"]
    assert flow.tolist() == [0.5, -0.5, 0]
    stream.iloc[0, 1] = np.nan
    with pytest.raises(ValueError, match="book"):
        liquidity(d, ix, stream)
    d.loc[d.index[-7:-2], "quote"] = 0
    source, flow = liquidity(d, ix, pd.DataFrame({"usable": False}, index=ix))
    assert source.eq("none").all() and flow.eq(0).all()


def test_seconds_and_first_touch(rules):
    from downside_data import SPAN, checked
    from downside_inputs import path

    ts = np.arange(SPAN) * 1000
    x = pd.DataFrame(dict(timestamp=ts, end=ts + 999, high=100.0, low=100.0, close=100.0))
    x.loc[89, "low"] = 99.5
    with pytest.raises(ValueError, match="incomplete"):
        checked(x.drop(30), 0, SPAN, 1000)
    s = checked(x, 0, SPAN, 1000)
    assert s.index[0].timestamp() == 1
    d = bars()
    d.loc[d.index[67], "low"] = 99.5
    z = path(d, d.index[65:66], {k: s[k].to_numpy()[None, :] for k in s}).iloc[0]
    assert z.first_touch == 90 and z.ok45 and z.ok60 and not z.ok90 and not z.ok180


def test_subminute_requires_confirmation_and_no_touch(rules):
    d = pd.DataFrame(dict(flow=[0.0, 0.0, 0.0], anchor=1.0, risk0=0.0))
    for sec in rules.STAGES[1:]:
        d[f"risk{sec}"] = 0.0
        d[f"move{sec}"] = -0.003
        d[f"confirm{sec}"] = [True, False, True]
        d[f"ok{sec}"] = [True, True, False]
    for policy, stage in (("plus45", 45), ("plus90", 90)):
        values = rules.strengths(d, policy)
        assert np.argwhere(values > 1).tolist() == [[0, rules.STAGES.index(stage)]]


def test_metrics_distinguish_rallies_and_late_crossings(rules):
    from downside_replay import counts

    d = pd.DataFrame(
        dict(
            drop=[True, True, False, False],
            event=[True, True, True, False],
            adaptive=[999, 999, 0, 0],
            both=[45, 90, 0, 60],
            first_touch=[48, 94, 999, 999],
        ),
        index=slots(4),
    )
    stats = counts(d, "both")
    assert stats["drop_hits"] == stats["non_drop_alerts"] == 2
    assert stats["quiet_false"] == stats["rallies_flagged"] == 1
    assert stats["later_hits_surviving_3s"] == 1
    assert stats["movement_accuracy"] == 0.75 and stats["drop_accuracy"] == 0.5


@pytest.mark.parametrize(("sample", "n"), [("four", 120), ("seven", 27), ("followup", 102)])
def test_published_replay_matches_calls(rules, sample, n):
    from downside_inputs import ALL

    base = Path(__file__).resolve().parents[1] / "results" / "downside"
    calls = pd.read_csv(base / f"{sample}_calls.csv")
    summary = pd.read_csv(base / f"{sample}.csv").set_index(["pair", "method"])
    assert len(calls) == n and not calls.duplicated(["pair", "start_utc"]).any()
    assert (calls.future_return.le(-0.005) == calls["drop"]).all()
    candidates = rules.MINUTE_RULES + rules.EARLY_RULES
    assert len(ALL) == 7 and len(candidates) == 12
    for pair, group in calls.groupby("pair"):
        assert group.start_utc.is_monotonic_increasing
        quiet = group.future_return.abs().lt(0.005)
        down = group["drop"]
        for method in (*ALL, *candidates):
            row = summary.loc[(pair, method)]
            called = group[method].ge(0)
            assert row.drop_hits == (called & down).sum()
            assert row.missed_drops == (~called & down).sum()
            assert row.quiet_false == (called & quiet).sum()
            assert row.non_drop_alerts == (called & ~down).sum()
            if method in candidates:
                touched = group.first_touch.ge(0)
                assert (group.loc[touched, method] < group.loc[touched, "first_touch"]).all()
                for incorrect in (quiet, ~down):
                    for ref in ALL:
                        assert (
                            (called & incorrect).cumsum() <= (group[ref].ge(0) & incorrect).cumsum()
                        ).all()
