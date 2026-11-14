"""Final-test holdout: the most recent months are locked away from all development.

Everything from ``evaluation.holdout_start`` onward is the final test set. Development
code only ever receives inputs cut off before that date (so no holdout price can reach
a feature OR a label), and every evaluation entry point calls ``guard_development``,
which raises if holdout rows are present.

The only way in is ``holdout_access(cfg, purpose)``, which appends a line to an audit
log. If that log is empty, the holdout has not been looked at.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

import pandas as pd

from wintrader.config import AppConfig
from wintrader.features.inputs import FeatureInputs

log = logging.getLogger(__name__)
_unlocked_for: list[str] = []


class HoldoutAccessError(RuntimeError):
    """Raised when development code touches the final-test period."""


def holdout_start(cfg: AppConfig) -> pd.Timestamp:
    return pd.Timestamp(cfg.evaluation.holdout_start, tz="UTC")


def development_inputs(inputs: FeatureInputs, cfg: AppConfig) -> FeatureInputs:
    """Inputs as they were known just before the holdout began. Labels whose outcome
    would fall inside the holdout become NaN because those prices are simply absent."""
    n_dev = int((inputs.ohlcv.index < holdout_start(cfg)).sum())
    if n_dev == 0:
        raise ValueError("no development data before the holdout start")
    return inputs.truncated(n_dev)


def guard_development(index: pd.Index, cfg: AppConfig, what: str = "data") -> None:
    """Raise unless ``index`` lies entirely before the holdout (or access is unlocked)."""
    if _unlocked_for or len(index) == 0:
        return
    start = holdout_start(cfg)
    last = pd.DatetimeIndex(index).max()
    if last >= start:
        raise HoldoutAccessError(
            f"{what} reaches {last}, inside the final-test holdout (from {start}). "
            "Development runs must use holdout.development_inputs(); the holdout may only "
            "be opened deliberately via holdout.holdout_access()."
        )


@contextmanager
def holdout_access(cfg: AppConfig, purpose: str) -> Iterator[None]:
    """Deliberately open the holdout. Every use is recorded in the audit log."""
    path = cfg.evaluation.holdout_log
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"{pd.Timestamp.now(tz='UTC').isoformat()}\t{purpose}\n")
    log.warning("FINAL-TEST HOLDOUT OPENED for: %s (logged to %s)", purpose, path)
    _unlocked_for.append(purpose)
    try:
        yield
    finally:
        _unlocked_for.pop()
