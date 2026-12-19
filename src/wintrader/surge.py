"""Point-in-time features and fixed rules for the pooled strong-move experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd

PAIRS = ("BTCUSDT", "SOLUSDT", "JUPUSDT")
VERSION = "surge-1"
LIMIT = 0.005


def features(bars: pd.DataFrame, pair: str) -> pd.DataFrame:
    """Every feature uses only the current and preceding 48 closed bars."""
    r = bars.close.pct_change(fill_method=None)
    width = (bars.high - bars.low) / bars.close
    vol = bars.volume
    flow = 2 * bars.buy / vol.replace(0, np.nan) - 1
    frame = pd.DataFrame(
        dict(
            asset=PAIRS.index(pair),
            last=r,
            prior=r.shift(),
            span=width,
            position=(bars.close - bars.low) / (bars.high - bars.low).replace(0, np.nan),
            imbalance=flow,
            activity=vol / vol.rolling(24).mean().replace(0, np.nan),
            pressure=flow.rolling(4, min_periods=1).mean(),
            gap_high=bars.close / bars.high.rolling(20).max() - 1,
            gap_low=bars.close / bars.low.rolling(20).min() - 1,
        ),
        index=bars.index,
    )
    for n in [4, 12, 48]:
        frame[f"trend{n}"] = bars.close.pct_change(n, fill_method=None)
        frame[f"risk{n}"] = r.abs().rolling(n).mean()
        frame[f"range{n}"] = width.rolling(n).mean()
    # Never bridge a missing candle. A zero-volume bar is a valid observation.
    valid = bars[["close", "volume", "buy", "high", "low"]].notna().all(axis=1)
    return frame.loc[valid.rolling(49).sum() == 49].astype("float32")


def labels(r: pd.Series) -> pd.Series:
    x = r.round(12)
    return (1 + (x >= LIMIT).astype(int) - (x <= -LIMIT).astype(int)).where(x.notna())


def classify(p: np.ndarray, threshold: float) -> np.ndarray:
    """0 = watch down, 1 = abstain, 2 = watch up. Abstain on ties."""
    return np.where(
        (p[:, 0] + p[:, 2] > threshold) & (p[:, 0] != p[:, 2]), np.where(p[:, 2] > p[:, 0], 2, 0), 1
    )
