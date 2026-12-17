"""Returns group: lagged log returns, higher moments, autocorrelation, fractional diff."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader.config import FeatureConfig
from wintrader.features.indicators import fracdiff, fracdiff_weights
from wintrader.features.registry import FeatureSet


def returns(bars: pd.DataFrame, cfg: FeatureConfig, fs: FeatureSet) -> None:
    r = cfg.returns
    log_c = np.log(bars["close"])
    r1 = log_c.diff()

    for lag in r.lags:
        fs.add(f"ret_{lag}", log_c.diff(lag), lag)
    for w in r.moment_windows:
        fs.add(f"ret_skew_{w}", r1.rolling(w).skew(), w)
        fs.add(f"ret_kurt_{w}", r1.rolling(w).kurt(), w)
        fs.add(f"ret_z_{w}", r1 / r1.rolling(w).std(), w)  # last move in units of recent vol
    for lag in r.autocorr_lags:
        fs.add(f"autocorr_{lag}", r1.rolling(r.autocorr_window).corr(r1.shift(lag)),
               r.autocorr_window + lag)

    f = cfg.fracdiff
    if f.enabled:
        n = len(fracdiff_weights(f.d, f.threshold, f.max_window))
        fs.add("fracdiff_close", fracdiff(log_c, f.d, f.threshold, f.max_window), n)
