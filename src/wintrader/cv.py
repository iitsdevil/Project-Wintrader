"""Purged, embargoed walk-forward splits.

A sample at row t with horizon h has a label that depends on rows t+1..t+h. To keep
any training label from overlapping the evaluation period, the last ``h + embargo``
rows before each boundary are purged. The training block is further split into a
*fit* slice and a later *calibration* slice (also purged from each other), so
probability calibration and conformal adjustment are fitted on data the base models
never saw - and still strictly before the test block.

    |---- fit ----|purge|-- calib --|purge+embargo|---- test ----|
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from wintrader.config import CVConfig


@dataclass(frozen=True)
class Fold:
    fit: np.ndarray
    calib: np.ndarray
    test: np.ndarray


def _split_train(
    train_end: int, horizon: int, calibration_fraction: float, max_train: int | None
) -> tuple[np.ndarray, np.ndarray]:
    train_start = 0 if max_train is None else max(0, train_end - max_train)
    calib_start = train_end - int((train_end - train_start) * calibration_fraction)
    fit_end = calib_start - horizon  # labels of fit rows end before calib starts
    if fit_end <= train_start:
        raise ValueError("training window too short for the horizon/calibration split")
    return np.arange(train_start, fit_end), np.arange(calib_start, train_end)


def window_config(cfg: CVConfig, window: str) -> CVConfig:
    """Same folds, different training window. ``expanding`` trains on all history before
    each test block; ``rolling`` on the last ``max_train_bars`` (which must be set)."""
    if window == "expanding":
        return cfg.model_copy(update={"max_train_bars": None})
    if window == "rolling":
        if cfg.max_train_bars is None:
            raise ValueError("a rolling window needs cv.max_train_bars")
        return cfg
    raise ValueError(f"unknown window: {window!r}")


def walk_forward_splits(n: int, horizon: int, cfg: CVConfig) -> Iterator[Fold]:
    """Yield folds over row positions ``0..n-1`` in chronological order."""
    gap = horizon + cfg.embargo_bars
    test_start = cfg.min_train_bars + gap
    while test_start < n:
        fit, calib = _split_train(
            test_start - gap, horizon, cfg.calibration_fraction, cfg.max_train_bars
        )
        yield Fold(fit, calib, np.arange(test_start, min(test_start + cfg.test_bars, n)))
        test_start += cfg.test_bars


def final_split(n: int, horizon: int, cfg: CVConfig) -> tuple[np.ndarray, np.ndarray]:
    """Fit/calibration rows for a live forecast: every row whose label is already known."""
    return _split_train(n - horizon, horizon, cfg.calibration_fraction, cfg.max_train_bars)
