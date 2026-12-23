"""The learned price range with minute-by-minute volatility as extra input.

Same method as ``learned_range``. The model also sees how much the coin and BTC moved per
minute, up to the close. Rules and results: docs/RESEARCH_LOG.md (2026-12-22).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from wintrader import learned_range as lr
from wintrader import pulse

VERSION = "learned-2"
MINUTES = 721  # one-minute closes needed: 720 moves
FOLDER = Path("results/minute_range")
Factor = Callable[[pd.DataFrame], np.ndarray]


def _moves(minute: pd.Series, n: int, at: pd.Index) -> pd.Series:
    """Mean one-minute move over the ``n`` minutes up to each close in ``at``."""
    size = minute.pct_change(fill_method=None).abs()
    return size.rolling(n).mean().reindex(at).clip(lower=lr.FLOOR)


def features(bars: pd.DataFrame, minute: pd.Series, btc: pd.Series, pair: str, horizon: str
             ) -> pd.DataFrame:
    """``minute`` and ``btc`` are one-minute closes on a regular grid, by close time."""
    f = lr.features(bars, pair, horizon)
    scale = lr.base_scale(bars.close) / np.sqrt(pulse.STEPS[horizon] / 60)
    for n in (15, 60, 240, 720):
        f[f"minute{n}"] = np.log((_moves(minute, n, bars.index) / scale).clip(0.01, 100))
    usual = _moves(btc, 720, bars.index)
    for n in (15, 60, 240):
        f[f"btc{n}"] = np.log((_moves(btc, n, bars.index) / usual).clip(0.01, 100))
    return f.where(f.notna().all(axis=1))


def bounds(close: pd.Series, f: pd.DataFrame, factor: Factor) -> pd.DataFrame:
    """Low and high for the candle after each close, each from data up to that close."""
    ok = f.notna().all(axis=1)
    scale = pd.Series(np.nan, index=close.index)
    if ok.any():
        scale[ok] = lr.base_scale(close)[ok] * factor(f[ok])
    scaled = (close.pct_change(fill_method=None) / scale.shift()).rolling(lr.SAMPLE)
    low = (scaled.quantile(0.1) * scale).clip(lower=-0.999999)
    return pd.DataFrame({"low": close * (1 + low),
                         "high": close * (1 + scaled.quantile(0.9) * scale)})


@lru_cache(maxsize=16)
def load(horizon: str, folder: Path = FOLDER) -> Factor:
    import lightgbm as lgb

    booster = lgb.Booster(model_file=str(folder / f"{horizon}.txt"))
    return lambda f: np.asarray(booster.predict(f, num_threads=1, validate_features=True))
