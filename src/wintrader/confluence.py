"""One agreement score from many indicators on several timeframes.

The same code runs in scripts/confluence_study.py and on the site. Every indicator is
positive when it points up and negative when it points down, and uses closed bars only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Timeframes read for each forecast timeframe, in minutes (its own first).
PARENTS = {15: (15, 60, 240), 60: (60, 240, 1440), 240: (240, 1440)}
VOTERS = ("rsi", "macd", "ema20", "trend", "vwap", "flow")


def indicators(b: pd.DataFrame) -> pd.DataFrame:
    """Scale-free indicators, each using only bars closed by its own row."""
    c, move = b.c, b.c.diff()
    tr = pd.concat([b.hi - b.lo, (b.hi - c.shift()).abs(), (b.lo - c.shift()).abs()], axis=1)
    atr = tr.max(axis=1, skipna=False).rolling(14).mean()
    up, down = (move.clip(lower=0).rolling(14).mean(), (-move).clip(lower=0).rolling(14).mean())
    ema = {n: c.ewm(span=n, adjust=False, min_periods=n).mean() for n in (12, 20, 26, 50)}
    line = ema[12] - ema[26]
    typical = (b.hi + b.lo + c) / 3
    vwap = (typical * b.q).rolling(20).sum() / b.q.rolling(20).sum()
    r = np.log(c).diff()
    vol = r.rolling(24).std()
    flow = (2 * b.buy / b.q - 1).where(b.q > 0, 0.0).where(b.q.notna())
    low, high = b.lo.rolling(14).min(), b.hi.rolling(14).max()
    return pd.DataFrame({
        "rsi": (up / (up + down) - 0.5) * 4,
        "macd": (line - line.ewm(span=9, adjust=False, min_periods=9).mean()) / atr * 4,
        "ema20": (c - ema[20]) / atr,
        "trend": (ema[20] - ema[50]) / atr,
        "vwap": (c - vwap) / atr,
        "flow": flow.rolling(3).mean() * 5,
        "band": (c - c.rolling(20).mean()) / c.rolling(20).std(),
        "stoch": (c - low) / (high - low) - 0.5,
        "last": r / vol,
        "roc12": r.rolling(12).sum() / vol,
        "efficiency": r.rolling(20).sum() / r.abs().rolling(20).sum(),
        "relvol": np.log(vol / vol.rolling(24).mean()),
        "volume": np.log1p(b.q) - np.log1p(b.q).rolling(24).median(),
    }).replace([np.inf, -np.inf], np.nan)


def agreement(x: pd.DataFrame) -> np.ndarray:
    """Average of every voter on every timeframe, from -1 (all down) to +1 (all up).
    Columns are named '<timeframe>_<indicator>'. Nothing here is fitted to data."""
    use = [c for c in x.columns if not c.startswith("btc_") and c.partition("_")[2] in VOTERS]
    return np.asarray(np.tanh(x[use].to_numpy(dtype=float)).mean(axis=1))
