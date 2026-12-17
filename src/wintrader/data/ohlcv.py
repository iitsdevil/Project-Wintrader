"""OHLCV conventions and model-ready loading.

A bar is indexed by its OPEN time (UTC). Its contents become known at
``open_time + timeframe`` (its close). Bars that have not closed are never stored.
Downloading lives in ``wintrader.ingest``; this module turns stored raw bars into the
complete, regular grid the feature code expects.
"""

from __future__ import annotations

import logging

import pandas as pd

from wintrader.store.base import Store, dataset_id

log = logging.getLogger(__name__)

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
_UNITS = {"m": "min", "h": "h", "d": "D", "w": "W"}


def timeframe_to_timedelta(timeframe: str) -> pd.Timedelta:
    try:
        return pd.Timedelta(int(timeframe[:-1]), unit=_UNITS[timeframe[-1]])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"unsupported timeframe: {timeframe!r}") from exc


def clean_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Deduplicate, sort and put bars on a complete regular grid.

    Missing bars are filled causally (flat bar at the previous close, zero volume) and
    marked in ``is_gap``. Forward-filling uses past data only, so it cannot leak.
    """
    delta = timeframe_to_timedelta(timeframe)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index = pd.DatetimeIndex(df.index).as_unit("ns")
    if df.empty:
        return df.assign(is_gap=pd.Series(dtype=bool))
    grid = pd.date_range(df.index[0], df.index[-1], freq=delta, name=df.index.name)
    out = df[OHLCV_COLUMNS].reindex(grid)
    is_gap = out["close"].isna()
    out["close"] = out["close"].ffill()
    for col in ("open", "high", "low"):
        out[col] = out[col].fillna(out["close"])
    out["volume"] = out["volume"].fillna(0.0)
    out["is_gap"] = is_gap
    if is_gap.any():
        log.warning("filled %d missing %s bars", int(is_gap.sum()), timeframe)
    return out


def load_ohlcv(store: Store, exchange_id: str, symbol: str, timeframe: str) -> pd.DataFrame:
    """Stored raw bars -> cleaned grid indexed by bar open time."""
    raw = store.read(dataset_id("ohlcv", exchange_id, timeframe, symbol))
    return clean_ohlcv(raw, timeframe)
