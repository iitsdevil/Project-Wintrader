"""Calendar group, evaluated at the decision time (bar close), cyclically encoded."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader.config import FeatureConfig
from wintrader.features.inputs import FeatureInputs
from wintrader.features.registry import FeatureSet


def calendar(inputs: FeatureInputs, cfg: FeatureConfig, fs: FeatureSet) -> None:
    t = inputs.decision_times
    index = inputs.ohlcv.index
    hour = t.hour.to_numpy() + t.minute.to_numpy() / 60
    dow = t.day_of_week.to_numpy()

    def add(name: str, values: np.ndarray) -> None:
        fs.add(name, pd.Series(values, index=index), 0)

    add("hour_sin", np.sin(2 * np.pi * hour / 24))
    add("hour_cos", np.cos(2 * np.pi * hour / 24))
    add("dow_sin", np.sin(2 * np.pi * dow / 7))
    add("dow_cos", np.cos(2 * np.pi * dow / 7))
    # Fraction of a funding interval left until the next settlement (00:00 UTC anchored).
    interval = cfg.calendar.funding_interval_hours
    add("time_to_funding", ((interval - hour % interval) % interval) / interval)
