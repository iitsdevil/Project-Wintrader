"""Closed-bar analogue forecasts. No future feature normalization."""

import numpy as np
import pandas as pd


def features(b: pd.DataFrame) -> np.ndarray:
    c, h, low, v = b.close, b.high, b.low, b.volume
    diff = c.diff()
    gain = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    vol = v.rolling(20).mean()
    vwap = (((h + low + c) / 3 * v).rolling(20).mean() / vol.replace(0, np.nan)).fillna(c)
    hi = h.shift().rolling(20).max()
    lo = low.shift().rolling(20).min()
    scale = (c * c.pct_change().rolling(48).std()).clip(lower=1e-10)
    band = c.rolling(20)
    x = pd.concat(
        [
            (gain - loss) / (gain + loss),
            hist / scale,
            (c - vwap) / (3 * scale),
            (c - band.mean()) / (2 * band.std(ddof=0)),
            (2 * c - hi - lo) / (hi - lo),
            v / vol - 1,
            diff / (2 * scale),
            (2 * c - h - low) / (h - low),
            c.pct_change().rolling(5).std() * c / scale - 1,
        ],
        axis=1,
    )
    return x.fillna(0).clip(-2, 2).to_numpy(dtype=float)


def predict(b: pd.DataFrame) -> dict[str, float]:
    """One-step predictions with 100 calibration and 100 evaluation origins."""
    x = features(b)
    c = b.close.to_numpy(dtype=float)
    r = c[1:] / c[:-1] - 1
    t = np.arange(len(c) - 201, len(c))
    # Squared distances to strictly earlier examples only.
    distances = np.zeros((len(t), len(c) - 1))
    for col in x.T:
        distances += (col[t, None] - col[None, :-1]) ** 2
    j = np.arange(len(r))
    distances[(j < 48) | (j >= t[:, None])] = np.inf
    neighbors = np.argpartition(distances, 119, axis=1)[:, :120]
    sample = r[neighbors]
    lo, hi = np.quantile(sample, [0.05, 0.95], axis=1)
    moves = np.clip(sample, lo[:, None], hi[:, None]).mean(axis=1) * 0.5
    # The volatility scale at t excludes the return from t to t+1.
    scale = pd.Series(np.abs(r)).rolling(48).mean()
    s = np.maximum(scale.to_numpy()[t - 1], 1e-8)
    residual = (r[t[:-1]] - moves[:-1]) / s[:-1]
    history = np.lib.stride_tricks.sliding_window_view(residual, 100)
    low, high = np.quantile(history, [0.1, 0.9], axis=1)
    lower = np.maximum(-0.999999, moves[100:] + s[100:] * np.minimum(low, 0))
    upper = moves[100:] + s[100:] * np.maximum(high, 0)
    actual = r[-100:]
    forecasts = moves[-101:-1]
    previous = r[-101:-1]
    model = (actual != 0) & (forecasts != 0)
    paired = model & (previous != 0)
    hits = actual * forecasts > 0
    return dict(
        point=float(c[-1] * (1 + moves[-1])),
        lower=float(c[-1] * (1 + lower[-1])),
        upper=float(c[-1] * (1 + upper[-1])),
        rise=float(((sample[-1] > 0).sum() + 20) / 160),
        fall=float(((sample[-1] < 0).sum() + 20) / 160),
        error=float(np.abs(actual - forecasts).mean()),
        baseline=float(np.abs(actual).mean()),
        covered=int(((actual >= lower[:-1]) & (actual <= upper[:-1])).sum()),
        model_directional=int(model.sum()),
        model_correct=int((hits & model).sum()),
        directional=int(paired.sum()),
        correct=int((hits & paired).sum()),
        reversal=int(((actual * previous < 0) & paired).sum()),
        version=2,
    )
