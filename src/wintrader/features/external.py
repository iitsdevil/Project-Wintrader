"""On-chain, sentiment and macro series: levels (if bounded), changes and z-scores.

Each series is transformed on its own daily grid and attached with a point-in-time
join, so a daily value is invisible until its ``available_time`` and expires after
``max_age`` if the feed stops.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from wintrader.config import FeatureConfig
from wintrader.data.ohlcv import timeframe_to_timedelta as td
from wintrader.features.indicators import zscore
from wintrader.features.inputs import FeatureInputs
from wintrader.features.registry import FeatureSet
from wintrader.store.pit import point_in_time_join

log = logging.getLogger(__name__)


def external(inputs: FeatureInputs, cfg: FeatureConfig, fs: FeatureSet) -> None:
    e = cfg.external
    for spec in e.series:
        stored = inputs.series.get(spec.name)
        if stored is None or stored.empty:
            log.warning("external series %s not available - features skipped", spec.name)
            continue
        raw = stored[spec.name]
        base = np.log(raw.where(raw > 0)) if spec.log else raw
        native: dict[str, pd.Series] = {}
        lookbacks: dict[str, int] = {}
        if spec.level_scale is not None:
            native[spec.name] = raw / spec.level_scale
            lookbacks[spec.name] = 1
        for w in spec.changes:
            native[f"{spec.name}_chg_{w}"] = base.diff(w)
            lookbacks[f"{spec.name}_chg_{w}"] = w
        for w in spec.z_windows:
            native[f"{spec.name}_z_{w}"] = zscore(base, w)
            lookbacks[f"{spec.name}_z_{w}"] = w
        frame = pd.DataFrame(native).assign(available_time=stored["available_time"])
        joined = point_in_time_join(inputs.decision_times, frame, list(native), td(e.max_age))
        joined.index = inputs.ohlcv.index
        for name, lookback in lookbacks.items():
            fs.add(name, joined[name], lookback)
