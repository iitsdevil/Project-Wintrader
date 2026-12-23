"""The price range with a learned measure of current volatility.

``adaptive-1`` divides past returns by an average of recent moves. Here that average is
multiplied by a model's estimate of how large the next move is relative to it. The rest of
the method is unchanged. Rules and results: docs/RESEARCH_LOG.md (2026-12-22).
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from wintrader import pulse, range_trial

VERSION = "learned-1"
FRAMES = ("5m", "15m", "1h", "4h")
PAIRS = ("BTCUSDT", "SOLUSDT", "JUPUSDT")
BARS, SAMPLE = 722, 529
FLOOR = 1e-8
Factor = Callable[[pd.DataFrame], np.ndarray]


def base_scale(close: pd.Series) -> pd.Series:
    """The volatility measure of ``adaptive-1``, known at each close."""
    size = close.pct_change(fill_method=None).abs()
    return (sum(size.rolling(n).mean() for n in (8, 48, 192)) / 3).clip(lower=FLOOR)


def features(bars: pd.DataFrame, pair: str, horizon: str) -> pd.DataFrame:
    """One row per close, from that candle and the 192 before it. ``bars`` is a regular grid
    indexed by close time in seconds, with high, low, close and quote volume. The clock
    columns describe the next candle, whose start time is known."""
    c = bars.close
    r = c.pct_change(fill_method=None)
    size, scale = r.abs(), base_scale(c)
    span = np.log(bars.high / bars.low)

    def ratio(x: pd.Series, y: pd.Series) -> pd.Series:
        return np.log((x / y).clip(0.02, 50))

    f = pd.DataFrame(index=c.index)
    f["coin"] = PAIRS.index(pair)
    f["level"] = np.log(scale)
    for n in (1, 2, 4, 12, 24, 96, 192):
        f[f"size{n}"] = ratio(size.rolling(n).mean(), scale)
    for n in (1, 4, 16, 48, 192):
        f[f"span{n}"] = ratio(span.rolling(n).mean(), scale)
    f["rough"] = ratio(np.sqrt((r**2).rolling(48).mean()), size.rolling(48).mean())
    f["trend4"] = (r.rolling(4).sum() / scale).clip(-20, 20)
    f["trend24"] = (r.rolling(24).sum() / scale).clip(-40, 40)
    f["trend_size"] = f.trend24.abs()
    long = bars.quote.rolling(192).mean().clip(lower=1e-9)
    for n in (1, 4, 24):
        f[f"volume{n}"] = ratio(bars.quote.rolling(n).mean(), long)
    # The next candle opens at this close.
    opens = pd.to_datetime(c.index.to_numpy(), unit="s", utc=True)
    f["hour"] = opens.hour + opens.minute / 60
    f["day"] = opens.day_of_week
    good = bars[["high", "low", "close", "quote"]].notna().all(axis=1) & (bars.close > 0)
    return f.where(good.rolling(193).sum().eq(193))


def ratio_target(close: pd.Series) -> pd.Series:
    """Size of the next return divided by the scale known before it. Future value."""
    return (close.pct_change(fill_method=None).abs().shift(-1) / base_scale(close)).clip(0.01, 10)


def design(f: pd.DataFrame, horizon: str) -> np.ndarray:
    """Linear model inputs: the numeric columns plus coin, time-of-day and day switches."""
    slots = 24 if pulse.STEPS[horizon] <= 3600 else 6
    hour = (f.hour * slots / 24).astype(int).to_numpy()
    parts = [f.drop(columns=["coin", "hour", "day"]).to_numpy(dtype=float)]
    for value, n in ((f.coin.astype(int).to_numpy(), 3), (hour, slots),
                     (f.day.astype(int).to_numpy(), 7)):
        parts.append((value[:, None] == np.arange(n)).astype(float))
    return np.hstack(parts)


@lru_cache(maxsize=16)
def load(horizon: str, folder: Path = Path("results/learned_range")) -> Factor:
    """The frozen model for one timeframe, as a function from features to the factor."""
    trees = folder / f"{horizon}.txt"
    if trees.exists():
        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(trees))
        return lambda f: np.asarray(booster.predict(f, num_threads=1, validate_features=True))
    saved = json.loads((folder / f"{horizon}.json").read_text(encoding="utf8"))
    weights, mean, std = (np.asarray(saved[k]) for k in ("weights", "mean", "std"))
    return lambda f: np.exp((design(f, horizon) - mean) / std @ weights + saved["intercept"])


def bounds(bars: pd.DataFrame, pair: str, horizon: str, factor: Factor) -> pd.DataFrame:
    """Low and high for the candle after each close, each from data up to that close."""
    f = features(bars, pair, horizon)
    ok = f.notna().all(axis=1)
    scale = pd.Series(np.nan, index=bars.index)
    if ok.any():
        scale[ok] = base_scale(bars.close)[ok] * factor(f[ok])
    scaled = (bars.close.pct_change(fill_method=None) / scale.shift()).rolling(SAMPLE)
    low = (scaled.quantile(0.1) * scale).clip(lower=-0.999999)
    return pd.DataFrame({"low": bars.close * (1 + low),
                         "high": bars.close * (1 + scaled.quantile(0.9) * scale)})


def current(bars: pd.DataFrame, pair: str, horizon: str, factor: Factor) -> tuple[float, float]:
    """The range for the candle that follows the latest close."""
    b = bars[["high", "low", "close", "quote"]].tail(BARS)
    if (len(b) != BARS or not np.isfinite(b.to_numpy()).all() or b.low.min() <= 0
            or not np.all(np.diff(b.index) == pulse.STEPS[horizon])):
        raise ValueError(f"Expected {BARS} valid closed candles")
    low, high = bounds(b, pair, horizon, factor).iloc[-1]
    if not 0 < low <= high < np.inf:
        raise ValueError("Invalid range")
    return float(low), float(high)


def record(db: Path, pair: str, horizon: str, bars: pd.DataFrame, origin: int) -> None:
    """Save the range for the bar that just closed. The first one saved is final."""
    if horizon not in FRAMES or pair not in PAIRS or int(bars.index[-1]) != origin:
        return
    low, high = current(bars, pair, horizon, load(horizon))
    with sqlite3.connect(db) as con:
        con.execute(range_trial.TABLE)
        con.execute("INSERT OR IGNORE INTO ranges VALUES(?,?,?,?,?,?,?)",
                    (VERSION, pair, horizon, origin, time.time(), low, high))
