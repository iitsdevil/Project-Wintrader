"""Trailing market states. Ratios use only fully closed candles."""

import numpy as np
import pandas as pd

NAMES = ("Range", "Uptrend", "Downtrend", "High volatility", "Liquidation pressure")


def detect(close: pd.Series) -> pd.DataFrame:
    move = close.diff()
    path = move.abs().rolling(20).sum()
    efficiency = close.diff(20) / path.where(path > 0, 1)
    r = close.pct_change(fill_method=None).abs()
    normal = r.shift(8).rolling(88).mean()
    fast = r.rolling(8).mean()
    ratio = fast / normal.clip(lower=1e-10)
    state = np.select([ratio >= 1.8, efficiency >= 0.35, efficiency <= -0.35], [3, 1, 2], default=0)
    return pd.DataFrame(
        dict(state=state, efficiency=efficiency, ratio=ratio), index=close.index
    ).dropna()


def current(close: pd.Series) -> dict[str, float | str]:
    row = detect(close).iloc[-1]
    return dict(name=NAMES[int(row.state)], efficiency=float(row.efficiency), ratio=float(row.ratio))
