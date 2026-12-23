"""Derivatives group: funding, spot/perp basis, open interest, long/short ratio.

Series are transformed on their own native grid (trailing windows) and only then
attached to the bars with a point-in-time join on ``available_time``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader.config import FeatureConfig
from wintrader.data.ohlcv import timeframe_to_timedelta as td
from wintrader.features.indicators import zscore
from wintrader.features.inputs import FeatureInputs, observed_close
from wintrader.features.registry import FeatureSet
from wintrader.store.pit import point_in_time_join


def _join(fs: FeatureSet, inputs: FeatureInputs, native: pd.DataFrame, available: pd.Series,
          max_age: pd.Timedelta, lookbacks: dict[str, int]) -> pd.DataFrame:
    native = native.assign(available_time=available)
    joined = point_in_time_join(inputs.decision_times, native, list(lookbacks), max_age)
    joined.index = inputs.ohlcv.index
    for name, lookback in lookbacks.items():
        fs.add(name, joined[name], lookback)
    return joined


def derivatives(inputs: FeatureInputs, cfg: FeatureConfig, fs: FeatureSet) -> None:
    d = cfg.derivatives
    max_age = td(d.max_age)
    log_c = np.log(inputs.ohlcv["close"])

    funding = inputs.series.get("funding_rate")
    if funding is not None and len(funding):
        s = funding["funding_rate"]
        native, lookbacks = pd.DataFrame({"funding_rate": s}), {"funding_rate": 1}
        for span in d.funding_z_windows:  # durations such as "7d"
            roll = s.rolling(td(span), min_periods=5)  # time-based: robust to 4h/8h schedules
            native[f"funding_z_{span}"] = (s - roll.mean()) / roll.std()
            lookbacks[f"funding_z_{span}"] = int(td(span) / pd.Timedelta(hours=1))
        span = d.funding_sum_window
        native[f"funding_sum_{span}"] = s.rolling(td(span)).sum()
        lookbacks[f"funding_sum_{span}"] = int(td(span) / pd.Timedelta(hours=1))
        fs.timeframe = "1h"  # lookbacks above are in hours
        _join(fs, inputs, native, funding["available_time"], max_age, lookbacks)

    fs.timeframe = inputs.base_tf
    if inputs.perp is not None and len(inputs.perp):
        # The two candles close together, but neither synthetic gap is a quote.
        perp_close = observed_close(inputs.perp).reindex(inputs.ohlcv.index)
        basis = perp_close / observed_close(inputs.ohlcv) - 1
        fs.add("basis", basis, 1)
        for w in d.basis_z_windows:
            fs.add(f"basis_z_{w}", zscore(basis, w), w)

    if not d.use_open_interest:
        return
    oi = inputs.series.get("open_interest")
    if oi is not None and len(oi):
        log_oi = np.log(oi["oi_value_usd"])
        native = pd.DataFrame({f"oi_chg_{w}": log_oi.diff(w) for w in d.oi_windows})
        joined = _join(fs, inputs, native, oi["available_time"], max_age,
                       {f"oi_chg_{w}": w for w in d.oi_windows})
        for w in d.oi_windows:
            # positive: positioning grew faster than price (leverage building)
            fs.add(f"oi_price_div_{w}", joined[f"oi_chg_{w}"] - log_c.diff(w), w)
    ls = inputs.series.get("long_short_ratio")
    if ls is not None and len(ls):
        log_ls = np.log(ls["long_short_ratio"])
        w = max(d.oi_windows)
        native = pd.DataFrame({"ls_ratio": log_ls, f"ls_ratio_z_{w}": zscore(log_ls, w)})
        _join(fs, inputs, native, ls["available_time"], max_age,
              {"ls_ratio": 1, f"ls_ratio_z_{w}": w})
