"""Look-ahead bias checks. If any of these fail, no reported metric can be trusted."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_inputs, make_ohlcv
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.features.build import (
    PRICE_GROUPS,
    align_to_base,
    build_feature_matrix,
    build_features,
    resample_ohlcv,
)
from wintrader.features.registry import FeatureSet
from wintrader.features.structure import confirmed_pivots
from wintrader.leakage import assert_causal
from wintrader.pipeline import evaluate_horizon, make_dataset
from wintrader.regime import regime_labels
from wintrader.targets import TARGET_PREFIX

CUTS = [1500, 2003, 2999, 3610, 4499]  # deliberately not aligned to 4h/1d/1w boundaries
LONG_CUTS = [5003, 8999, 10610, 11999]


@pytest.fixture(scope="module")
def inputs():
    """500 days of bars, so that even 200-day and 50-week features are populated and
    therefore genuinely covered by the truncation test (overrides the short fixture)."""
    return make_inputs(12000)


@pytest.fixture(scope="module")
def short_inputs():
    return make_inputs(4500)


@pytest.fixture(scope="module")
def full(inputs, cfg):
    return build_feature_matrix(inputs, cfg)


def test_every_feature_of_every_group_is_truncation_invariant(inputs, cfg, full):
    """Rebuild the matrix from only what was knowable at bar k: rows < k must be
    identical. Covers all groups, all higher timeframes and every point-in-time join."""
    x, registry = full
    groups = {s.group for s in registry}
    assert groups == set(cfg.features.groups), "a configured group produced no features"
    assert {s.timeframe for s in registry} >= {"1h", "4h", "1d", "1w"}
    for k in LONG_CUTS:
        part = build_features(inputs.truncated(k), cfg)
        pd.testing.assert_frame_equal(part, x.iloc[:k], check_exact=False, rtol=1e-9,
                                      check_freq=False, obj=f"features truncated at row {k}")


def test_the_truncation_test_actually_exercises_the_features(full):
    """Guard against a vacuous pass: (almost) every feature must carry real values."""
    x, _ = full
    filled = x.notna().mean()
    assert (filled > 0).all(), f"features that are always NaN: {list(filled[filled == 0].index)}"
    assert (filled > 0.5).mean() > 0.85


def test_features_ignore_a_future_shock(inputs, cfg, full):
    k = 9000
    cutoff = inputs.decision_times[k - 1]
    shocked_bars = inputs.ohlcv.copy()
    shocked_bars.iloc[k:, :4] *= 5.0  # every later bar changes violently
    shocked_series = {}
    for name, frame in inputs.series.items():
        frame = frame.copy()
        later = frame["available_time"] > cutoff
        values = [c for c in frame.columns if c not in ("available_time", "source", "ingested_at")]
        frame.loc[later, values] = frame.loc[later, values] * 3.0
        shocked_series[name] = frame
    shocked = replace(inputs, ohlcv=shocked_bars, series=shocked_series)
    pd.testing.assert_frame_equal(build_features(shocked, cfg).iloc[:k], full[0].iloc[:k])


def test_the_causality_check_catches_a_leaky_feature(ohlcv):
    """Negative control: a centred window peeks ahead and must be rejected."""
    leaky = lambda d: d[["close"]].rolling(5, center=True).mean()  # noqa: E731
    with pytest.raises(AssertionError):
        assert_causal(leaky, ohlcv, CUTS)


def test_regime_labels_are_truncation_invariant(ohlcv, cfg):
    assert_causal(lambda d: regime_labels(d["close"], cfg.regime).to_frame("regime"), ohlcv, CUTS)


# --- multi-timeframe ------------------------------------------------------------------
def test_higher_timeframe_bar_is_invisible_until_it_closes():
    idx = pd.date_range("2024-01-01", periods=12, freq="h", tz="UTC")
    base = pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": np.arange(12.0), "volume": 1.0}, index=idx
    )
    bars = resample_ohlcv(base, "1h", "4h")
    aligned = align_to_base(bars[["close"]], "4h", idx, "1h")["close"]
    # The 00:00-04:00 bar (close = 3.0) is complete only when the 03:00 base bar closes.
    assert aligned.iloc[:3].isna().all()
    assert aligned.iloc[3] == 3.0
    # Base bars 04:00-06:00 still see that bar, never the forming 04:00-08:00 one.
    assert (aligned.iloc[4:7] == 3.0).all()
    assert aligned.iloc[7] == 7.0


@pytest.mark.parametrize("tf", ["4h", "1d", "1w"])
def test_no_higher_timeframe_bar_leaks_before_its_close(inputs, cfg, full, tf):
    """Proof on the real feature matrix. For every base row, each htf feature must equal
    the value of the newest higher-TF bar whose CLOSE is <= the row's decision time,
    computed here independently of merge_asof (plain searchsorted)."""
    x, _ = full
    bars = resample_ohlcv(inputs.ohlcv, "1h", tf)
    fs = FeatureSet("momentum", bars.index, tf)
    PRICE_GROUPS["momentum"](bars, cfg.features, fs)
    htf = fs.frame()["roc_6"]
    delta = timeframe_to_timedelta(tf)
    close_times = bars.index + delta
    decision = inputs.decision_times

    pos = np.searchsorted(close_times, decision, side="right") - 1  # newest closed bar
    expected = np.where(pos >= 0, htf.to_numpy()[np.clip(pos, 0, None)], np.nan)
    got = x[f"htf{tf}_roc_6"].to_numpy()
    np.testing.assert_allclose(got, expected, rtol=1e-12, equal_nan=True)

    # Teeth: while a higher-TF bar is still forming, the feature must NOT already hold
    # that bar's final value. Compare against what a leaky join on the bar's open time
    # would have produced.
    forming = np.searchsorted(bars.index, inputs.ohlcv.index, side="right") - 1
    mid_bar = (decision < close_times[np.clip(forming, 0, None)]) & (forming >= 0)
    leaky = htf.to_numpy()[np.clip(forming, 0, None)]
    comparable = mid_bar & ~np.isnan(leaky) & ~np.isnan(got)
    assert comparable.sum() > 100
    assert (got[comparable] != leaky[comparable]).mean() > 0.99


def test_resample_drops_incomplete_higher_timeframe_bars():
    base = make_ohlcv(10)  # 00:00..09:00 -> the 08:00 4h bar has only 2 of 4 hours
    bars = resample_ohlcv(base, "1h", "4h")
    assert len(bars) == 2
    assert bars["close"].iloc[-1] == base["close"].iloc[7]


def test_weekly_bars_start_on_monday_and_need_all_168_hours():
    base = make_ohlcv(24 * 30, start="2024-01-03")  # starts on a Wednesday
    bars = resample_ohlcv(base, "1h", "1w")
    assert (bars.index.day_of_week == 0).all()
    assert bars.index[0] == pd.Timestamp("2024-01-08", tz="UTC")


# --- structure ------------------------------------------------------------------------
def test_swing_pivot_is_only_known_after_its_right_side_exists():
    high = pd.Series([1, 2, 3, 9, 3, 2, 1, 1, 1, 1], dtype=float)  # swing high at position 3
    level = confirmed_pivots(high, span=2, kind="high")
    assert level.iloc[:5].isna().all()  # at positions 3 and 4 the pivot is not confirmed yet
    assert (level.iloc[5:] == 9.0).all()  # confirmed 2 bars after it formed


# --- end-to-end canaries --------------------------------------------------------------
def test_targets_never_enter_the_feature_matrix(short_inputs, small_cfg):
    x, y = make_dataset(short_inputs, small_cfg)
    assert not [c for c in x.columns if c.startswith(TARGET_PREFIX)]
    assert all(c.startswith(TARGET_PREFIX) for c in y.columns)


def test_pipeline_finds_no_edge_in_pure_noise(short_inputs, small_cfg):
    """Canary: every input is random, so an honest pipeline must score ~50%."""
    x, y = make_dataset(short_inputs, small_cfg)
    for name in small_cfg.targets.horizons:
        m = evaluate_horizon(x, y, short_inputs.ohlcv["close"], name, small_cfg).metrics
        acc, se = m["direction"]["accuracy"], m["direction"]["accuracy_se"]
        assert abs(acc - 0.5) < 4 * se, f"{name}: accuracy {acc:.3f} on noise"
        assert not m["suspected_leakage"]


def test_leakage_alarm_fires_when_a_leak_is_planted(short_inputs, small_cfg):
    """Positive control: feed the target in as a feature; the alarm must go off."""
    x, y = make_dataset(short_inputs, small_cfg)
    x = x.assign(planted_leak=y["y_ret_1h"])
    m = evaluate_horizon(x, y, short_inputs.ohlcv["close"], "1h", small_cfg).metrics
    assert m["direction"]["accuracy"] > 0.9
    assert m["suspected_leakage"]
