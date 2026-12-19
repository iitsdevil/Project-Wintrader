"""The final-test holdout must be unreachable from development code."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pandas as pd
import pytest

from tests.conftest import make_inputs
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.holdout import (
    HoldoutAccessError,
    development_inputs,
    guard_development,
    holdout_access,
    holdout_start,
)
from wintrader.pipeline import evaluate_horizon, make_dataset, walk_forward_predictions
from wintrader.research.common import prepare
from wintrader.store import ParquetStore
from wintrader.store.base import stamp
from wintrader.targets import build_targets


@pytest.fixture(scope="module")
def hcfg(small_cfg, tmp_path_factory):
    """Holdout boundary placed inside the synthetic data; audit log in a temp folder."""
    log = tmp_path_factory.mktemp("audit") / "holdout_access.log"
    return small_cfg.model_copy(update={"evaluation": small_cfg.evaluation.model_copy(
        update={"holdout_start": "2022-05-01", "holdout_log": log})})


@pytest.fixture(scope="module")
def raw():
    return make_inputs(4500)  # 2022-01-01 .. 2022-07-07, so ~2 months fall in the holdout


def test_default_boundary_is_nine_months_before_the_data_end(cfg):
    assert holdout_start(cfg) == pd.Timestamp("2026-02-14", tz="UTC")


def test_development_code_raises_on_holdout_data(raw, hcfg):
    with pytest.raises(HoldoutAccessError, match="final-test holdout"):
        make_dataset(raw, hcfg)
    with pytest.raises(HoldoutAccessError):
        guard_development(raw.ohlcv.index, hcfg)


def test_evaluation_entry_point_is_guarded_independently(raw, hcfg):
    """Even if someone builds X/Y by hand, evaluating on holdout rows must fail."""
    with holdout_access(hcfg, "test: build only"):
        x, y = make_dataset(raw, hcfg)
    with pytest.raises(HoldoutAccessError):
        evaluate_horizon(x, y, raw.ohlcv["close"], "1h", hcfg)


def test_development_inputs_contain_no_holdout_information(raw, hcfg):
    dev = development_inputs(raw, hcfg)
    start = holdout_start(hcfg)
    assert dev.decision_times.max() < start
    assert dev.reference.index.max() < start and dev.perp.index.max() < start
    assert all(v.index.max() < start for v in dev.cross.values())
    # nothing that only became available during the holdout
    assert all((v["available_time"] < start).all() for v in dev.series.values())
    x, y = make_dataset(dev, hcfg)  # does not raise
    assert x.index.max() < start


def test_labels_cannot_reach_into_the_holdout(raw, hcfg):
    """A development label whose outcome lies in the holdout must be unknown (NaN),
    and holdout prices must not influence any development label."""
    dev = development_inputs(raw, hcfg)
    y_dev = build_targets(dev.ohlcv, hcfg.targets)
    for name, h in hcfg.targets.horizons.items():
        assert y_dev[f"y_ret_{name}"].iloc[-h:].isna().all()
    shocked = raw.ohlcv.copy()
    step = timeframe_to_timedelta(raw.base_tf)
    shocked.loc[shocked.index + step >= holdout_start(hcfg), ["open", "high", "low", "close"]] *= 3
    y_shocked = build_targets(development_inputs(replace(raw, ohlcv=shocked), hcfg).ohlcv,
                              hcfg.targets)
    pd.testing.assert_frame_equal(y_dev, y_shocked)


def test_close_at_cutoff_is_rejected_and_cannot_change_features(raw, hcfg):
    start = holdout_start(hcfg)
    step = timeframe_to_timedelta(raw.base_tf)
    assert start - step in raw.ohlcv.index
    just_open = raw.truncated(int((raw.ohlcv.index < start).sum()))
    assert just_open.decision_times[-1] == start
    with pytest.raises(HoldoutAccessError, match="feature inputs"):
        make_dataset(just_open, hcfg)
    with pytest.raises(HoldoutAccessError, match="research inputs"):
        prepare(just_open, hcfg, "synthetic")

    clean = development_inputs(raw, hcfg)
    assert clean.decision_times[-1] == start - step
    damaged = raw.ohlcv.copy()
    damaged.loc[start - step, ["open", "high", "low", "close"]] *= 7
    changed = development_inputs(replace(raw, ohlcv=damaged), hcfg)
    for before, after in zip(make_dataset(clean, hcfg), make_dataset(changed, hcfg), strict=True):
        pd.testing.assert_frame_equal(before, after)


def test_unlock_isolated_from_concurrent_development(hcfg):
    boundary = pd.DatetimeIndex([holdout_start(hcfg)])
    with ThreadPoolExecutor(max_workers=1) as pool, holdout_access(hcfg, "unit test: isolation"):
        guard_development(boundary, hcfg)
        future = pool.submit(guard_development, boundary, hcfg)
        with pytest.raises(HoldoutAccessError):
            future.result(timeout=5)
    with pytest.raises(HoldoutAccessError):
        guard_development(boundary, hcfg)


def test_direct_evaluation_rejects_outcome_at_cutoff(raw, hcfg):
    x, targets = make_dataset(development_inputs(raw, hcfg), hcfg)
    targets.loc[x.index[-1], "y_ret_1h"] = .01
    with pytest.raises(HoldoutAccessError, match="evaluation outcomes"):
        walk_forward_predictions(x, targets, "1h", hcfg)


def test_storage_applies_exclusive_publication_predicate(hcfg, tmp_path, monkeypatch):
    cutoff = holdout_start(hcfg)
    idx = pd.date_range(cutoff - pd.Timedelta(hours=4), periods=3, freq="h")
    availability = pd.DatetimeIndex([cutoff - pd.Timedelta(hours=1), cutoff,
                                    cutoff + pd.Timedelta(hours=1)])
    store = ParquetStore(tmp_path)
    store.upsert("series/synthetic/price", stamp(
        pd.DataFrame({"value": [1, 2, 3]}, index=idx), availability, "synthetic"))
    original = pd.read_parquet
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    read = store.read("series/synthetic/price", available_before=cutoff)
    assert calls == [{"engine": "pyarrow", "filters": [("available_time", "<", cutoff)]}]
    assert read["value"].tolist() == [1]


def test_deliberate_access_is_logged_and_relocks(raw, hcfg):
    log = hcfg.evaluation.holdout_log
    before = log.read_text(encoding="utf-8").count("\n") if log.exists() else 0
    with holdout_access(hcfg, "unit test: final evaluation"):
        make_dataset(raw, hcfg)  # allowed inside the context
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == before + 1 and lines[-1].endswith("unit test: final evaluation")
    with pytest.raises(HoldoutAccessError):  # locked again afterwards
        make_dataset(raw, hcfg)
