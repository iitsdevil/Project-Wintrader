"""The final-test holdout must be unreachable from development code."""

from __future__ import annotations

import pandas as pd
import pytest

from tests.conftest import make_inputs
from wintrader.holdout import (
    HoldoutAccessError,
    development_inputs,
    guard_development,
    holdout_access,
    holdout_start,
)
from wintrader.pipeline import evaluate_horizon, latest_forecast, make_dataset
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
        latest_forecast(raw, hcfg)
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
    assert dev.ohlcv.index.max() < start
    assert dev.reference.index.max() < start and dev.perp.index.max() < start
    assert all(v.index.max() < start for v in dev.cross.values())
    # nothing that only became available during the holdout
    assert all((v["available_time"] <= start).all() for v in dev.series.values())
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
    shocked.loc[shocked.index >= holdout_start(hcfg), ["open", "high", "low", "close"]] *= 3
    from dataclasses import replace
    y_shocked = build_targets(development_inputs(replace(raw, ohlcv=shocked), hcfg).ohlcv,
                              hcfg.targets)
    pd.testing.assert_frame_equal(y_dev, y_shocked)


def test_deliberate_access_is_logged_and_relocks(raw, hcfg):
    log = hcfg.evaluation.holdout_log
    before = log.read_text(encoding="utf-8").count("\n") if log.exists() else 0
    with holdout_access(hcfg, "unit test: final evaluation"):
        make_dataset(raw, hcfg)  # allowed inside the context
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == before + 1 and lines[-1].endswith("unit test: final evaluation")
    with pytest.raises(HoldoutAccessError):  # locked again afterwards
        make_dataset(raw, hcfg)
