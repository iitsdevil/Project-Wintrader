"""Textbook daily trend rules: in the market or in cash, decided at the daily close."""

from __future__ import annotations

import pandas as pd

WARMUP = 200
PARTS = ("sma50", "sma200", "cross", "mom28", "breakout")


def positions(close: pd.Series) -> pd.DataFrame:
    """1 for in, 0 for out, for every rule. Each row uses closes up to that row only."""
    fast, slow = close.rolling(50).mean(), close.rolling(200).mean()
    enter = close > close.shift().rolling(20).max()
    leave = close < close.shift().rolling(10).min()
    state = pd.Series(float("nan"), index=close.index).mask(enter, 1.0).mask(leave, 0.0)
    out = pd.DataFrame({
        "sma50": close > fast, "sma200": close > slow, "cross": fast > slow,
        "mom28": close > close.shift(28), "breakout": state.ffill().fillna(0.0) > 0,
    }).astype(float)
    out["vote"] = (out[list(PARTS)].sum(axis=1) >= 3).astype(float)
    return out.iloc[WARMUP - 1:]
