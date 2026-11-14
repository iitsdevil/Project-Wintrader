"""Market-structure group: ranges, support/resistance distance, swing pivots, roughness."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader.config import FeatureConfig
from wintrader.features.indicators import atr, hurst, katz_fd
from wintrader.features.registry import FeatureSet


def confirmed_pivots(series: pd.Series, span: int, kind: str) -> pd.Series:
    """Level of the most recent CONFIRMED swing high/low, forward-filled.

    A bar is a swing high if it is the highest of the ``span`` bars on each side. The
    right-hand side only exists ``span`` bars later, so the pivot at bar t-span is
    first known at bar t. The window below therefore ends at the current bar and the
    candidate is the bar ``span`` back - never a centred window.
    """
    window = 2 * span + 1
    extreme = series.rolling(window).max() if kind == "high" else series.rolling(window).min()
    candidate = series.shift(span)
    return candidate.where(candidate == extreme).ffill()


def structure(bars: pd.DataFrame, cfg: FeatureConfig, fs: FeatureSet) -> None:
    h, l, c = bars["high"], bars["low"], bars["close"]  # noqa: E741
    s = cfg.structure
    a = atr(bars, cfg.atr_window)
    log_c = np.log(c)

    for w in s.range_windows:
        hh, ll = h.rolling(w).max(), l.rolling(w).min()
        fs.add(f"range_pos_{w}", (c - ll) / (hh - ll), w)
        fs.add(f"dist_high_{w}", (hh - c) / a, w)  # distance to resistance, in ATRs
        fs.add(f"dist_low_{w}", (c - ll) / a, w)  # distance to support
        fs.add(f"bars_since_high_{w}",
               (w - 1 - h.rolling(w).apply(np.argmax, raw=True)) / w, w)
        fs.add(f"bars_since_low_{w}",
               (w - 1 - l.rolling(w).apply(np.argmin, raw=True)) / w, w)

    k = s.pivot_span
    pivot_high, pivot_low = confirmed_pivots(h, k, "high"), confirmed_pivots(l, k, "low")
    fs.add("dist_pivot_high", (pivot_high - c) / a, 2 * k + 1)
    fs.add("dist_pivot_low", (c - pivot_low) / a, 2 * k + 1)
    fs.add("pivot_range", (pivot_high - pivot_low) / a, 2 * k + 1)

    step = log_c.diff().abs()
    for w in s.efficiency_windows:
        # Kaufman efficiency: 1 = straight-line move, 0 = pure chop
        fs.add(f"efficiency_{w}", log_c.diff(w).abs() / step.rolling(w).sum(), w)

    fs.add("katz_fd", log_c.rolling(s.katz_window).apply(katz_fd, raw=True), s.katz_window)
    fs.add("hurst", hurst(log_c, s.hurst_window, s.hurst_lags),
           s.hurst_window + max(s.hurst_lags))
