"""Trend group. Distances are expressed in ATRs, never as raw prices."""

from __future__ import annotations

import pandas as pd

from wintrader.config import FeatureConfig
from wintrader.features.indicators import atr, ema, sma, supertrend, wilder
from wintrader.features.registry import FeatureSet


def trend(bars: pd.DataFrame, cfg: FeatureConfig, fs: FeatureSet) -> None:
    c, h, l = bars["close"], bars["high"], bars["low"]  # noqa: E741
    t = cfg.trend
    a = atr(bars, cfg.atr_window)

    emas = {w: ema(c, w) for w in t.ma_windows}
    for w, e in emas.items():
        fs.add(f"ema_dist_{w}", (c - e) / a, w)
        fs.add(f"sma_dist_{w}", (c - sma(c, w)) / a, w)
    for fast, slow in zip(t.ma_windows[:-1], t.ma_windows[1:], strict=True):
        fs.add(f"ema_spread_{fast}_{slow}", (emas[fast] - emas[slow]) / a, slow)

    macd = ema(c, t.macd_fast) - ema(c, t.macd_slow)
    signal = macd.ewm(span=t.macd_signal, adjust=False, min_periods=t.macd_signal).mean()
    lb = t.macd_slow + t.macd_signal
    fs.add("macd", macd / a, t.macd_slow)
    fs.add("macd_signal", signal / a, lb)
    fs.add("macd_hist", (macd - signal) / a, lb)

    # ADX / directional movement (Wilder)
    up, down = h.diff(), -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0).where(up.notna())
    minus_dm = down.where((down > up) & (down > 0), 0.0).where(down.notna())
    a_adx = atr(bars, t.adx_window)
    plus_di = wilder(plus_dm, t.adx_window) / a_adx
    minus_di = wilder(minus_dm, t.adx_window) / a_adx
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di)
    fs.add("adx", wilder(dx, t.adx_window), 2 * t.adx_window)
    fs.add("di_diff", plus_di - minus_di, t.adx_window)

    # Ichimoku. The cloud drawn at bar t was computed `kijun` bars earlier, hence the
    # positive shift. The lagging span (close plotted backwards) is deliberately NOT
    # used: read at bar t it would be a future price.
    def mid(w: int) -> pd.Series:
        return (h.rolling(w).max() + l.rolling(w).min()) / 2

    tenkan, kijun = mid(t.ichimoku_tenkan), mid(t.ichimoku_kijun)
    span_a = ((tenkan + kijun) / 2).shift(t.ichimoku_kijun)
    span_b = mid(t.ichimoku_senkou).shift(t.ichimoku_kijun)
    cloud_lb = t.ichimoku_senkou + t.ichimoku_kijun
    fs.add("ichi_tenkan_dist", (c - tenkan) / a, t.ichimoku_tenkan)
    fs.add("ichi_kijun_dist", (c - kijun) / a, t.ichimoku_kijun)
    fs.add("ichi_tk_spread", (tenkan - kijun) / a, t.ichimoku_kijun)
    fs.add("ichi_cloud_dist", (c - (span_a + span_b) / 2) / a, cloud_lb)
    fs.add("ichi_cloud_thickness", (span_a - span_b) / a, cloud_lb)

    line, direction = supertrend(bars, atr(bars, t.supertrend_window), t.supertrend_mult)
    fs.add("supertrend_dir", direction, t.supertrend_window)
    fs.add("supertrend_dist", (c - line) / a, t.supertrend_window)
