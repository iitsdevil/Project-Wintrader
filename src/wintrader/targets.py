"""Forward-looking targets. These are the ONLY place future data is touched.

Target columns are prefixed ``y_`` and live in a separate frame from the features; the
feature builders never receive them. Thresholds (dead zone, barriers) are sized with
the ATR known at the decision bar, so the label definition itself uses no future data
beyond the outcome it is meant to describe.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader.config import TargetConfig
from wintrader.features.indicators import atr
from wintrader.features.inputs import observed_close

TARGET_PREFIX = "y_"


def triple_barrier(
    log_close: pd.Series, width: pd.Series, horizon: int, upper: float, lower: float
) -> pd.DataFrame:
    """Triple-barrier labels (Lopez de Prado), evaluated on closes.

    From each bar, walk forward up to ``horizon`` bars. Label +1 if the cumulative log
    return first reaches ``+upper*width``, -1 if it first reaches ``-lower*width``, 0 if
    neither happens before the time limit. Also returns the realised return at exit
    and the number of bars held (always <= horizon, so the usual purge still covers it).
    Rows without ``horizon`` future bars are NaN.
    """
    x = log_close.to_numpy(dtype=float)
    n = len(x)
    if n <= horizon:
        return pd.DataFrame(np.nan, index=log_close.index, columns=["label", "ret", "bars"])
    up, down = (upper * width).to_numpy(dtype=float), (-lower * width).to_numpy(dtype=float)
    label, exit_ret = np.zeros(n), np.full(n, np.nan)
    bars_held = np.full(n, float(horizon))
    open_ = np.ones(n, dtype=bool)
    for j in range(1, horizon + 1):
        ret = np.full(n, np.nan)
        ret[: n - j] = x[j:] - x[: n - j]
        hit_up, hit_down = open_ & (ret >= up), open_ & (ret <= down)
        hit = hit_up | hit_down
        label[hit_up], label[hit_down] = 1.0, -1.0
        exit_ret[hit], bars_held[hit] = ret[hit], j
        open_ &= ~hit
        if j == horizon:
            exit_ret[open_] = ret[open_]
    unknown = np.isnan(up) | (np.arange(n) >= n - horizon)
    out = pd.DataFrame({"label": label, "ret": exit_ret, "bars": bars_held}, index=log_close.index)
    out[unknown] = np.nan
    return out


def horizon_width(ohlcv: pd.DataFrame, atr_window: int, horizon: int) -> pd.Series:
    """Typical move size over ``horizon`` bars as known at the decision bar:
    ATR% (1-bar range) scaled by sqrt(horizon)."""
    return atr(ohlcv, atr_window) / ohlcv["close"] * np.sqrt(horizon)


def dead_zone_labels(ret: pd.Series, width: pd.Series, k: float) -> pd.Series:
    """-1 / 0 / +1: neutral (0) when ``|ret| < k * width``. NaN where the outcome or the
    width is unknown."""
    direction = np.sign(ret).where(ret.abs() >= k * width, 0.0)
    return direction.where(ret.notna() & width.notna())


def build_targets(ohlcv: pd.DataFrame, cfg: TargetConfig) -> pd.DataFrame:
    """For each horizon ``name -> h`` bars, decided at the close of bar t:

    - ``y_ret_{name}``  log(close[t+h] / close[t])
    - ``y_up_{name}``   1.0 if that return is > 0 else 0.0
    - ``y_dir_{name}``  -1 / 0 / +1 with a dead zone: 0 ("neutral") when
                        |ret| < k * ATR%[t] * sqrt(h)
    - ``y_vol_{name}``  realised volatility over bars t+1..t+h
    - ``y_tb_{name}``, ``y_tb_ret_{name}``, ``y_tb_bars_{name}``  triple-barrier label,
                        exit return and holding time (if enabled)

    Unknown outcomes are NaN, including the last h rows and windows that cross a synthetic gap.
    """
    observed = observed_close(ohlcv)
    log_c = np.log(observed.where(observed.gt(0) & np.isfinite(observed)))
    r2 = log_c.diff() ** 2
    out: dict[str, pd.Series] = {}
    for name, h in cfg.horizons.items():
        # Retain the regular time grid. Incomplete paths must never count as
        # resolved forecasts, even if both observed endpoints happen to exist.
        complete = log_c.rolling(h + 1).count().shift(-h).eq(h + 1)
        ret = (log_c.shift(-h) - log_c).where(complete)
        width = horizon_width(ohlcv, cfg.atr_window, h)  # known at t
        out[f"{TARGET_PREFIX}ret_{name}"] = ret
        out[f"{TARGET_PREFIX}up_{name}"] = (ret > 0).astype(float).where(ret.notna())
        out[f"{TARGET_PREFIX}dir_{name}"] = dead_zone_labels(ret, width, cfg.dead_zone.k)
        out[f"{TARGET_PREFIX}vol_{name}"] = np.sqrt(r2.rolling(h).sum().shift(-h)).where(complete)
        if cfg.triple_barrier.enabled:
            tb = triple_barrier(log_c, width, h, cfg.triple_barrier.upper, cfg.triple_barrier.lower)
            tb = tb.where(complete, axis=0)
            out[f"{TARGET_PREFIX}tb_{name}"] = tb["label"]
            out[f"{TARGET_PREFIX}tb_ret_{name}"] = tb["ret"]
            out[f"{TARGET_PREFIX}tb_bars_{name}"] = tb["bars"]
    return pd.DataFrame(out, index=ohlcv.index)


def horizon_targets(targets: pd.DataFrame, name: str) -> pd.DataFrame:
    """Select one horizon's core targets as columns ``ret``, ``up``, ``vol``."""
    return pd.DataFrame(
        {k: targets[f"{TARGET_PREFIX}{k}_{name}"] for k in ("ret", "up", "vol")}
    )
