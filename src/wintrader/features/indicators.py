"""Causal building blocks. Every function uses trailing windows / recursions only, so
the value at row t depends on rows <= t."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w).mean()


def ema(s: pd.Series, w: int) -> pd.Series:
    return s.ewm(span=w, adjust=False, min_periods=w).mean()


def wilder(s: pd.Series, w: int) -> pd.Series:
    return s.ewm(alpha=1 / w, adjust=False, min_periods=w).mean()


def zscore(s: pd.Series, w: int) -> pd.Series:
    return (s - s.rolling(w).mean()) / s.rolling(w).std()


def true_range(bars: pd.DataFrame) -> pd.Series:
    prev = bars["close"].shift(1)
    return pd.concat(
        [bars["high"] - bars["low"], (bars["high"] - prev).abs(), (bars["low"] - prev).abs()],
        axis=1,
    ).max(axis=1)


def atr(bars: pd.DataFrame, w: int) -> pd.Series:
    return wilder(true_range(bars), w)


def rsi(close: pd.Series, w: int) -> pd.Series:
    delta = close.diff()
    gain, loss = wilder(delta.clip(lower=0), w), wilder(-delta.clip(upper=0), w)
    return 100 - 100 / (1 + gain / loss)


def supertrend(bars: pd.DataFrame, atr_: pd.Series, mult: float) -> tuple[pd.Series, pd.Series]:
    """Return (line, direction). Recursive from the first bar, so strictly causal."""
    hl2 = ((bars["high"] + bars["low"]) / 2).to_numpy()
    close, a = bars["close"].to_numpy(), atr_.to_numpy()
    n = len(close)
    line, direction = np.full(n, np.nan), np.full(n, np.nan)
    upper = lower = np.nan
    d = 1.0
    for i in range(n):
        if np.isnan(a[i]):
            continue
        basic_up, basic_lo = hl2[i] + mult * a[i], hl2[i] - mult * a[i]
        if np.isnan(upper):
            upper, lower = basic_up, basic_lo
        else:
            upper = basic_up if (basic_up < upper or close[i - 1] > upper) else upper
            lower = basic_lo if (basic_lo > lower or close[i - 1] < lower) else lower
            if d > 0 and close[i] < lower:
                d = -1.0
            elif d < 0 and close[i] > upper:
                d = 1.0
        line[i] = lower if d > 0 else upper
        direction[i] = d
    return pd.Series(line, index=bars.index), pd.Series(direction, index=bars.index)


def fracdiff_weights(d: float, threshold: float, max_window: int) -> np.ndarray:
    """Fixed-width fractional differencing weights (Lopez de Prado, ch. 5), newest first."""
    w = [1.0]
    k = 1
    while k < max_window:
        nxt = -w[-1] * (d - k + 1) / k
        if abs(nxt) < threshold:
            break
        w.append(nxt)
        k += 1
    return np.array(w)


def fracdiff(s: pd.Series, d: float, threshold: float, max_window: int) -> pd.Series:
    """Fractionally differenced series: keeps long memory while removing most of the
    non-stationarity. Uses a fixed trailing window, so it is causal."""
    w = fracdiff_weights(d, threshold, max_window)
    values = s.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    if len(values) >= len(w):
        # np.convolve flips its second argument, so w[0] multiplies the newest value
        out[len(w) - 1:] = np.convolve(values, w, mode="valid")
    return pd.Series(out, index=s.index)


def hurst(log_price: pd.Series, window: int, lags: list[int]) -> pd.Series:
    """Rolling Hurst exponent from how the dispersion of lagged differences scales:
    std(x[t] - x[t-lag]) ~ lag^H. H<0.5 mean-reverting, H>0.5 trending."""
    x = np.log(np.array(lags, dtype=float))
    x = x - x.mean()
    num = sum(
        xi * np.log(log_price.diff(lag).rolling(window).std())
        for xi, lag in zip(x, lags, strict=True)
    )
    return num / float((x**2).sum())


def katz_fd(window_values: np.ndarray) -> float:
    """Katz fractal dimension of one window (1 = straight line, higher = rougher)."""
    steps = np.abs(np.diff(window_values)).sum()
    extent = np.abs(window_values - window_values[0]).max()
    if steps <= 0 or extent <= 0:
        return np.nan
    n = len(window_values) - 1
    return float(np.log10(n) / (np.log10(n) + np.log10(extent / steps)))
