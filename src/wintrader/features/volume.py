"""Volume group. Buy/sell imbalance is not included: the stored bars carry total volume
only (taker-side volume would need a different ingestion endpoint)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader.config import FeatureConfig
from wintrader.features.indicators import zscore
from wintrader.features.registry import FeatureSet


def volume(bars: pd.DataFrame, cfg: FeatureConfig, fs: FeatureSet) -> None:
    h, l, c, v = bars["high"], bars["low"], bars["close"], bars["volume"]  # noqa: E741
    g = cfg.volume
    tp = (h + l + c) / 3

    # OBV is a running total (non-stationary), so only its rolling z-score is exposed.
    obv = (np.sign(c.diff()).fillna(0.0) * v).cumsum()
    fs.add("obv_z", zscore(obv, g.obv_z_window), g.obv_z_window)

    for w in g.vwap_windows:
        vwap = (tp * v).rolling(w).sum() / v.rolling(w).sum()
        fs.add(f"vwap_dev_{w}", c / vwap - 1, w)

    w = g.mfi_window
    flow = tp * v
    up = flow.where(tp.diff() > 0, 0.0).rolling(w).sum()
    down = flow.where(tp.diff() < 0, 0.0).rolling(w).sum()
    fs.add("mfi", up / (up + down), w + 1)

    w = g.cmf_window
    multiplier = ((c - l) - (h - c)) / (h - l)
    fs.add("cmf", (multiplier.fillna(0.0) * v).rolling(w).sum() / v.rolling(w).sum(), w)

    log_v = np.log1p(v)
    for w in g.z_windows:
        fs.add(f"volume_z_{w}", zscore(log_v, w), w)
        fs.add(f"rel_volume_{w}", v / v.rolling(w).mean(), w)
