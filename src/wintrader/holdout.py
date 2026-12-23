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
from contextvars import ContextVar

import pandas as pd

from wintrader.config import AppConfig
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.features.inputs import FeatureInputs

log = logging.getLogger(__name__)
_unlocked_for: ContextVar[tuple[str, ...]] = ContextVar("holdout_access", default=())


class HoldoutAccessError(RuntimeError):
    """Raised when development code touches the final-test period."""


def holdout_start(cfg: AppConfig) -> pd.Timestamp:
    return pd.Timestamp(cfg.evaluation.holdout_start, tz="UTC")


def holdout_end(cfg: AppConfig) -> pd.Timestamp:
    return pd.Timestamp(cfg.evaluation.holdout_end, tz="UTC")


def live_only(frame: pd.DataFrame, cfg: AppConfig) -> pd.DataFrame:
    """Rows made after the holdout window closed. Monitoring scores these and nothing
    else, so live performance tracking can never back-score the locked months."""
    return frame[frame.index >= holdout_end(cfg)]


def development_inputs(inputs: FeatureInputs, cfg: AppConfig) -> FeatureInputs:
    """Inputs as they were known just before the holdout began. Labels whose outcome
    would fall inside the holdout become NaN because those prices are simply absent."""
    n_dev = int((inputs.decision_times < holdout_start(cfg)).sum())
    if n_dev == 0:
        raise ValueError("no development data before the holdout start")
    return inputs.truncated(n_dev)


def guard_feature_inputs(inputs: FeatureInputs, cfg: AppConfig, what: str) -> None:
    """Development availability clocks, not bar-open or publication event dates."""
    if _unlocked_for.get():
        return
    guard_development(inputs.decision_times, cfg, what)
    base = timeframe_to_timedelta(inputs.base_tf)
    for bars in (inputs.reference, inputs.perp, *inputs.cross.values()):
        if bars is not None:
            guard_development(pd.DatetimeIndex(bars.index) + base, cfg, what)
    for series in inputs.series.values():
        if not series.empty and "available_time" in series:
            guard_development(pd.DatetimeIndex(series["available_time"]), cfg, what)


def guard_development(index: pd.Index, cfg: AppConfig, what: str = "data") -> None:
    """Raise unless ``index`` lies entirely before the holdout (or access is unlocked)."""
    if _unlocked_for.get() or len(index) == 0:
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
def holdout_access(cfg: AppConfig, purpose: str, daily: bool = False) -> Iterator[None]:
    """Deliberately open the holdout. Every use is recorded in the audit log.

    ``daily``: for routine production jobs that run every bar (fitting on / computing
    features from the newest data, with no evaluation) the same purpose is written at
    most once per UTC day, so the log stays readable."""
    path = cfg.evaluation.holdout_log
    path.parent.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    seen = path.read_text(encoding="utf-8").splitlines() if daily and path.exists() else []
    if not any(line.startswith(f"{now:%Y-%m-%d}") and line.endswith(f"\t{purpose}")
               for line in seen):
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{now.isoformat()}\t{purpose}\n")
        log.warning("FINAL-TEST HOLDOUT OPENED for: %s (logged to %s)", purpose, path)
    token = _unlocked_for.set((*_unlocked_for.get(), purpose))
    try:
        yield
    finally:
        _unlocked_for.reset(token)
