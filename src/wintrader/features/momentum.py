"""Momentum group. Oscillators are rescaled to roughly [-1, 1] or [0, 1]."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader.config import FeatureConfig
from wintrader.features.indicators import rsi, sma
from wintrader.features.registry import FeatureSet


def momentum(bars: pd.DataFrame, cfg: FeatureConfig, fs: FeatureSet) -> None:
    c, h, l = bars["close"], bars["high"], bars["low"]  # noqa: E741
    m = cfg.momentum

    for w in m.rsi_windows:
        fs.add(f"rsi_{w}", (rsi(c, w) - 50) / 50, w)

    w, s = m.stoch_rsi_window, m.stoch_rsi_smooth
    r = rsi(c, w)
    lo, hi = r.rolling(w).min(), r.rolling(w).max()
    k = sma((r - lo) / (hi - lo), s)
    fs.add("stoch_rsi_k", k, 2 * w + s)
    fs.add("stoch_rsi_d", sma(k, s), 2 * w + 2 * s)

    for w in m.roc_windows:
        fs.add(f"roc_{w}", c / c.shift(w) - 1, w)

    w = m.willr_window
    hh, ll = h.rolling(w).max(), l.rolling(w).min()
    fs.add("willr", -(hh - c) / (hh - ll), w)

    w = m.cci_window
    tp = (h + l + c) / 3
    mad = tp.rolling(w).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    fs.add("cci", (tp - sma(tp, w)) / (0.015 * mad) / 100, w)
