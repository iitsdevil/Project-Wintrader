"""News group: how much of the news is about crypto, from the daily GDELT sample.

The input is one 15-minute slice of GDELT's English news per day (see
``research/news_history.py``): the share of articles about crypto, and their average
tone. It is a reading of *attention*, meant for the volatility forecast: busy news
periods tend to bring bigger price swings. A slice is known from 16:15 UTC on its day,
so every feature is attached to the bars with a point-in-time join on that time and
expires after ``max_age`` if the feed stops.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader.config import FeatureConfig
from wintrader.data.ohlcv import timeframe_to_timedelta as td
from wintrader.features.indicators import zscore
from wintrader.features.inputs import FeatureInputs
from wintrader.features.registry import FeatureSet
from wintrader.store.pit import point_in_time_join

SERIES = "crypto_news_sample"


def news(inputs: FeatureInputs, cfg: FeatureConfig, fs: FeatureSet) -> None:
    n = cfg.news
    stored = inputs.series.get(SERIES)
    if stored is None or stored.empty:
        return
    share = np.log(stored["news_crypto_share"].where(stored["news_crypto_share"] > 0))
    smooth = share.rolling(n.smooth_days, min_periods=1).mean()  # one slice a day is noisy
    native = pd.DataFrame({
        "news_attention": smooth,
        f"news_attention_z_{n.z_days}": zscore(smooth, n.z_days),
        f"news_attention_chg_{n.smooth_days}": share - share.shift(1).rolling(n.smooth_days).mean(),
        "news_tone": stored["news_crypto_tone"].rolling(n.smooth_days, min_periods=1).mean(),
        "available_time": stored["available_time"],
    })
    lookbacks = {"news_attention": n.smooth_days, f"news_attention_z_{n.z_days}": n.z_days,
                 f"news_attention_chg_{n.smooth_days}": n.smooth_days + 1,
                 "news_tone": n.smooth_days}
    joined = point_in_time_join(inputs.decision_times, native, list(lookbacks), td(n.max_age))
    joined.index = inputs.ohlcv.index
    fs.timeframe = "1d"  # lookbacks above are in days
    for name, lookback in lookbacks.items():
        fs.add(name, joined[name], lookback)
