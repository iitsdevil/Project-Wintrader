"""Feature matrix assembly, including leak-safe multi-timeframe alignment.

Row t (indexed by the base bar's open time) holds what is knowable at the CLOSE of
base bar t. Higher-timeframe features are joined on *availability time* (the HTF bar's
close), so a base bar only ever sees the last fully closed higher-timeframe bar.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from wintrader.config import AppConfig, FeatureConfig
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.features.calendar import calendar
from wintrader.features.cross_asset import cross_asset
from wintrader.features.derivatives import derivatives
from wintrader.features.external import external
from wintrader.features.inputs import FeatureInputs
from wintrader.features.momentum import momentum
from wintrader.features.orderflow import orderflow
from wintrader.features.registry import FeatureRegistry, FeatureSet
from wintrader.features.returns import returns
from wintrader.features.structure import structure
from wintrader.features.trend import trend
from wintrader.features.volatility import volatility
from wintrader.features.volume import volume
from wintrader.regime import regime_state

_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
_MONDAY = pd.Timestamp("1970-01-05", tz="UTC")  # anchor so weekly bars start on Monday

# Groups computed from one OHLCV frame; these can also run on higher timeframes.
PRICE_GROUPS: dict[str, Callable[[pd.DataFrame, FeatureConfig, FeatureSet], None]] = {
    "trend": trend, "momentum": momentum, "volatility": volatility,
    "volume": volume, "structure": structure, "returns": returns,
}
# Groups that need other datasets or the decision clock.
INPUT_GROUPS: dict[str, tuple[Callable[[FeatureInputs, FeatureConfig, FeatureSet], None], str]] = {
    "calendar": (calendar, "calendar"), "derivatives": (derivatives, "derivatives"),
    "external": (external, "external"), "cross_asset": (cross_asset, "cross_asset"),
    "orderflow": (orderflow, "orderflow"),
}


def resample_ohlcv(df: pd.DataFrame, base_tf: str, target_tf: str) -> pd.DataFrame:
    """Aggregate base bars to a higher timeframe, keeping only COMPLETE bars."""
    base, target = timeframe_to_timedelta(base_tf), timeframe_to_timedelta(target_tf)
    if target <= base or target % base != pd.Timedelta(0):
        raise ValueError(f"{target_tf} must be a whole multiple of {base_tf}")
    expected = target // base
    grouped = df.assign(_n=1).resample(target, origin=_MONDAY, closed="left", label="left")
    bars = grouped.agg({**_AGG, "_n": "sum"})
    return bars[bars["_n"] == expected].drop(columns="_n")


def align_to_base(
    htf: pd.DataFrame, htf_tf: str, base_index: pd.DatetimeIndex, base_tf: str
) -> pd.DataFrame:
    """Map HTF rows (indexed by open time) onto base bars without look-ahead.

    An HTF bar opened at T is available from T + htf_tf. A base bar opened at s is
    decided at s + base_tf, and receives the latest HTF bar with availability <= that.
    """
    if htf.empty:
        return pd.DataFrame(np.nan, index=base_index, columns=htf.columns)
    available = htf.copy()
    available.index = (htf.index + timeframe_to_timedelta(htf_tf)).rename("_avail")
    left = pd.DataFrame({"_decision": base_index + timeframe_to_timedelta(base_tf)})
    merged = pd.merge_asof(
        left, available.reset_index(), left_on="_decision", right_on="_avail",
        direction="backward", allow_exact_matches=True,
    )
    merged.index = base_index
    return merged.drop(columns=["_decision", "_avail"])


def build_feature_matrix(
    inputs: FeatureInputs, cfg: AppConfig
) -> tuple[pd.DataFrame, FeatureRegistry]:
    """Return (features, registry). One row per base bar, causal by construction."""
    f, base_tf = cfg.features, inputs.base_tf
    index = pd.DatetimeIndex(inputs.ohlcv.index)
    registry = FeatureRegistry()
    parts: list[pd.DataFrame] = []

    def collect(fs: FeatureSet, frame: pd.DataFrame) -> None:
        parts.append(frame)
        for spec in fs.specs:
            registry.register(spec)

    for group in f.groups:
        if group in PRICE_GROUPS:
            fs = FeatureSet(group, index, base_tf)
            PRICE_GROUPS[group](inputs.ohlcv, f, fs)
        elif group in INPUT_GROUPS:
            fn, source = INPUT_GROUPS[group]
            fs = FeatureSet(group, index, base_tf, source=source)
            fn(inputs, f, fs)
        elif group == "regime":
            fs = FeatureSet(group, index, base_tf)
            state = regime_state(inputs.ohlcv["close"], cfg.regime)
            lookbacks = {"vol_rank": cfg.regime.vol_rank_window, "trend_gap": cfg.regime.trend_slow,
                         "vol_regime": cfg.regime.vol_rank_window,
                         "trend_regime": cfg.regime.trend_slow}
            for name, lookback in lookbacks.items():
                fs.add(name, state[name], lookback)
        else:
            raise ValueError(f"unknown feature group: {group!r}")
        collect(fs, fs.frame())

    mtf = f.multi_timeframe
    for tf in mtf.timeframes:
        bars = resample_ohlcv(inputs.ohlcv, base_tf, tf)
        for group in mtf.groups:
            fs = FeatureSet(group, bars.index, tf, prefix=f"htf{tf}_",
                            max_window=mtf.max_window.get(tf))
            PRICE_GROUPS[group](bars, f, fs)
            collect(fs, align_to_base(fs.frame(), tf, index, base_tf))

    return pd.concat(parts, axis=1), registry


def build_features(inputs: FeatureInputs, cfg: AppConfig) -> pd.DataFrame:
    return build_feature_matrix(inputs, cfg)[0]
