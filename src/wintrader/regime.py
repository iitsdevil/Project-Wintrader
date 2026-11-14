"""Causal market-regime state, labels and confidence.

Volatility regime = percentile rank of recent realised vol inside a trailing window.
Trend regime = relative gap between a fast and a slow EMA. Both use past data only and
need no fitting, so there is nothing to refit per fold (unlike an HMM).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader.config import RegimeConfig
from wintrader.features.indicators import ema


def regime_state(close: pd.Series, cfg: RegimeConfig) -> pd.DataFrame:
    """Numeric regime description: ``vol_rank`` in (0, 1], ``trend_gap`` (signed),
    plus integer codes ``vol_regime`` (0 low, 1 mid, 2 high) and ``trend_regime``
    (-1 down, 0 range, 1 up)."""
    rv = np.log(close).diff().rolling(cfg.vol_window).std()
    rank = rv.rolling(cfg.vol_rank_window, min_periods=cfg.vol_rank_window // 4).rank(pct=True)
    gap = ema(close, cfg.trend_fast) / ema(close, cfg.trend_slow) - 1
    vol_code = pd.Series(np.select([rank < 1 / 3, rank > 2 / 3], [0.0, 2.0], default=1.0),
                         index=close.index).where(rank.notna())
    thr = cfg.trend_threshold
    trend_code = pd.Series(np.select([gap > thr, gap < -thr], [1.0, -1.0], default=0.0),
                           index=close.index).where(gap.notna())
    return pd.DataFrame(
        {"vol_rank": rank, "trend_gap": gap, "vol_regime": vol_code, "trend_regime": trend_code}
    )


def regime_labels(close: pd.Series, cfg: RegimeConfig) -> pd.Series:
    """Label each bar ``{low|mid|high}_vol/{up|down|range}``, or ``unknown`` in warm-up."""
    state = regime_state(close, cfg)
    vol = state["vol_regime"].map({0.0: "low_vol", 1.0: "mid_vol", 2.0: "high_vol"})
    trend = state["trend_regime"].map({-1.0: "down", 0.0: "range", 1.0: "up"})
    return (vol + "/" + trend).fillna("unknown")


def confidence_label(p_up: float, cfg: RegimeConfig) -> str:
    edge = abs(p_up - 0.5)
    if edge >= cfg.confidence_high:
        return "high"
    return "medium" if edge >= cfg.confidence_medium else "low"
