"""Volatility group: range-based and return-based estimators, band positions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader.config import FeatureConfig
from wintrader.features.indicators import atr, ema, sma
from wintrader.features.registry import FeatureSet


def volatility(bars: pd.DataFrame, cfg: FeatureConfig, fs: FeatureSet) -> None:
    o, h, l, c = bars["open"], bars["high"], bars["low"], bars["close"]  # noqa: E741
    v = cfg.volatility
    r1 = np.log(c).diff()

    for w in v.atr_windows:
        fs.add(f"atr_pct_{w}", atr(bars, w) / c, w)

    w = v.bb_window
    mid, sd = sma(c, w), c.rolling(w).std()
    bb_width = 2 * v.bb_std * sd / mid
    fs.add("bb_pctb", (c - (mid - v.bb_std * sd)) / (2 * v.bb_std * sd), w)
    fs.add("bb_width", bb_width, w)

    w = v.keltner_window
    kc_mid, band = ema(c, w), v.keltner_mult * atr(bars, w)
    fs.add("keltner_pos", (c - kc_mid) / band, w)
    # < 1 means Bollinger bands sit inside the Keltner channel (a volatility "squeeze")
    fs.add("squeeze_ratio", bb_width / (2 * band / kc_mid), max(w, v.bb_window))

    for w in v.rv_windows:
        fs.add(f"rv_{w}", r1.rolling(w).std(), w)
    if len(v.rv_windows) >= 2:
        short, long = v.rv_windows[0], v.rv_windows[-1]
        fs.add("rv_ratio", r1.rolling(short).std() / r1.rolling(long).std(), long)

    hl2, co2 = np.log(h / l) ** 2, np.log(c / o) ** 2
    for w in v.range_vol_windows:
        fs.add(f"parkinson_{w}", np.sqrt(hl2.rolling(w).mean() / (4 * np.log(2))), w)
        gk = (0.5 * hl2 - (2 * np.log(2) - 1) * co2).rolling(w).mean()
        fs.add(f"garman_klass_{w}", np.sqrt(gk.clip(lower=0)), w)
