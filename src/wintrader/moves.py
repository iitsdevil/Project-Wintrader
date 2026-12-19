"""Fixed three-class next-close forecasts from synchronized, closed spot bars."""

from __future__ import annotations

import numpy as np
import pandas as pd

VERSION = "moves-2"
WINDOW = 360
SCORE = 144
HISTORY = WINDOW + SCORE + 48
LIMIT = 0.005
CLASSES = ("down", "inside", "up")
REGIMES = ("Range", "Rising", "Falling", "High volatility", "Low volume")


def labels(r: pd.Series) -> pd.Series:
    # Round only floating-point noise at the inclusive +/-50 bp boundaries.
    x = r.round(12)
    return ((x >= LIMIT).astype(int) - (x <= -LIMIT).astype(int) + 1).where(x.notna())


def predict(bars: pd.DataFrame, btc: pd.Series | None = None) -> pd.DataFrame:
    """Row t predicts t+1. Every model sees only outcomes through t."""
    r = bars.close.pct_change(fill_method=None)
    y = labels(r)
    vol = r.rolling(48).std()
    trend = r.rolling(12).sum()
    quiet = bars.volume.rolling(6).mean() < 0.5 * bars.volume.rolling(48).mean()
    state = pd.Series(
        np.select(
            [quiet, r.rolling(6).std() > 1.5 * vol, trend > 4 * vol, trend < -4 * vol],
            [4, 3, 1, 2],
            default=0,
        ),
        index=r.index,
    )
    valid = (r + bars.volume).rolling(48).count() == 48
    state = state.where(valid)
    outcomes = pd.DataFrame({k: (y == i).astype(float) for i, k in enumerate(CLASSES)})
    # Jeffreys prior keeps rare moves possible even in a quiet window.
    base = (outcomes.rolling(WINDOW).sum() + 0.5) / (WINDOW + 1.5)
    base["mean"] = r.rolling(WINDOW).mean()

    def conditional(group: pd.Series, size: int) -> pd.DataFrame:
        # Match the preceding bar's state to the realized return.
        prev = group.shift()
        out = base.copy()
        for i in range(size):
            match = prev.eq(i)
            count = match.rolling(WINDOW).sum()
            current = group.eq(i)
            for k in base:
                value = r if k == "mean" else outcomes[k]
                sums = value.where(match, 0).rolling(WINDOW).sum()
                out.loc[current, k] = (sums[current] + 40 * base.loc[current, k]) / (
                    count[current] + 40
                )
        return out.where(group.notna() & prev.rolling(WINDOW).count().eq(WINDOW))

    models = {"base": base, "regime": conditional(state, 5)}
    if btc is not None:
        leader = btc.reindex(r.index).pct_change(fill_method=None)
        # Last fully observed BTC move precedes the entire target period.
        direction = (leader > 0).astype(float).where(leader.notna())
        models["btc"] = conditional(2 * state + direction, 10)
    weights = {}
    for name, model in models.items():
        errors = model[list(CLASSES)].shift() - outcomes
        loss = errors.pow(2).sum(axis=1, skipna=False).rolling(SCORE).mean()
        weights[name] = np.exp(-8 * loss)
    total = sum(weights.values())
    blend = sum(model.mul(weights[name] / total, axis=0) for name, model in models.items())
    result = blend.copy()
    result["state"] = state
    result["price"] = bars.close
    top = bars.high.rolling(20).max()
    bottom = bars.low.rolling(20).min()
    outside = (bars.close > top.shift()) | (bars.close < bottom.shift())
    result["break_rate"] = (outside.rolling(WINDOW).sum() + 0.5) / (WINDOW + 1)
    result["ceiling"] = top
    result["floor"] = bottom
    for name, model in models.items():
        result[name + "_weight"] = weights[name] / total
        for k in CLASSES:
            result[name + "_" + k] = model[k]
    return result.dropna()
