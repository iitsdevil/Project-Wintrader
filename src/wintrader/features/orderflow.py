"""Order-flow group: who was the aggressor, buyers or sellers?

Every trade has a taker (the side that crossed the spread). The exchange reports, per
bar, how much of the volume was taker BUY volume; the rest was taker sell volume. The
imbalance between the two is information the price bar itself does not carry.

Like the derivatives group, everything is computed on the series' own grid with
trailing windows and only then attached to the bars with a point-in-time join on
``available_time`` (the bar's close), so a bar never sees flow from a later bar.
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


def imbalance(buy: pd.Series, total: pd.Series, window: int) -> pd.Series:
    """Volume-weighted taker imbalance over ``window`` bars, in [-1, 1]:
    (buy - sell) / (buy + sell). NaN where nothing traded."""
    b, v = buy.rolling(window).sum(), total.rolling(window).sum()
    return (2 * b / v.where(v > 0) - 1).clip(-1, 1)


def flow_features(flow: pd.DataFrame, windows: list[int], z_window: int,
                  prefix: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Features on the flow series' own grid, and each one's lookback in bars."""
    buy, vol = flow["taker_buy_base"], flow["volume"]
    out: dict[str, pd.Series] = {}
    lookbacks: dict[str, int] = {}

    def add(name: str, values: pd.Series, lookback: int) -> None:
        out[f"{prefix}{name}"], lookbacks[f"{prefix}{name}"] = values, lookback

    one = imbalance(buy, vol, 1)
    add("flow_imb_1", one, 1)
    for w in windows:
        add(f"flow_imb_{w}", imbalance(buy, vol, w), w)
    add(f"flow_imb_z_{z_window}", zscore(one, z_window), z_window)
    trades = flow["trades"].where(flow["trades"] > 0)
    add(f"flow_trade_size_z_{z_window}",
        zscore(np.log(flow["quote_volume"].where(flow["quote_volume"] > 0) / trades), z_window),
        z_window)
    add(f"flow_trades_z_{z_window}", zscore(np.log(trades), z_window), z_window)
    return pd.DataFrame(out), lookbacks


def orderflow(inputs: FeatureInputs, cfg: FeatureConfig, fs: FeatureSet) -> None:
    o = cfg.orderflow
    joined: dict[str, pd.DataFrame] = {}
    for prefix, key in (("", "taker_flow"), ("perp_", "perp_taker_flow")):
        flow = inputs.series.get(key)
        if flow is None or flow.empty:
            continue
        native, lookbacks = flow_features(flow, o.windows, o.z_window, prefix)
        native = native.assign(available_time=flow["available_time"])
        frame = point_in_time_join(inputs.decision_times, native, list(lookbacks), td(o.max_age))
        frame.index = inputs.ohlcv.index
        for name, lookback in lookbacks.items():
            fs.add(name, frame[name], lookback)
        joined[prefix] = frame
    if len(joined) == 2:
        # positive: spot buyers are more aggressive than perpetual (leveraged) buyers
        w = o.gap_window  # one of ``windows`` (checked by the config)
        gap = joined[""][f"flow_imb_{w}"] - joined["perp_"][f"perp_flow_imb_{w}"]
        fs.add(f"flow_spot_perp_gap_{w}", gap, w)
