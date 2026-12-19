"""Everything a feature build may read, gathered in one object."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import pandas as pd

from wintrader.config import AppConfig
from wintrader.data.ohlcv import load_ohlcv, timeframe_to_timedelta
from wintrader.store.base import Store, dataset_id


@dataclass
class FeatureInputs:
    """``ohlcv``/``reference``/``perp``/``cross`` are cleaned bar grids indexed by bar open
    time. ``series`` holds stored frames (with ``available_time``) keyed by series name;
    they are only ever combined with the bars through a point-in-time join."""

    ohlcv: pd.DataFrame
    base_tf: str
    reference: pd.DataFrame | None = None
    perp: pd.DataFrame | None = None
    cross: dict[str, pd.DataFrame] = field(default_factory=dict)
    series: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def decision_times(self) -> pd.DatetimeIndex:
        """When each row's information is complete: the close of its base bar."""
        return pd.DatetimeIndex(self.ohlcv.index) + timeframe_to_timedelta(self.base_tf)

    def truncated(self, k: int) -> FeatureInputs:
        """What was knowable at the close of bar k-1: used by the leakage tests."""
        cutoff = self.decision_times[k - 1]
        last_open = self.ohlcv.index[k - 1]

        def bars(df: pd.DataFrame | None) -> pd.DataFrame | None:
            return None if df is None else df.loc[:last_open]

        return replace(
            self,
            ohlcv=self.ohlcv.iloc[:k],
            reference=bars(self.reference),
            perp=bars(self.perp),
            cross={k_: v.loc[:last_open] for k_, v in self.cross.items()},
            series={k_: v[v["available_time"] <= cutoff] for k_, v in self.series.items()},
        )


def observed_close(bars: pd.DataFrame) -> pd.Series:
    """Exclude the synthetic flat substitutes used to keep a regular price grid."""
    close = bars["close"]
    if "is_gap" in bars:
        return close.where(bars["is_gap"].eq(False))
    return close


def load_feature_inputs(
    store: Store, cfg: AppConfig, symbol: str, *, available_before: pd.Timestamp | None = None,
) -> FeatureInputs:
    """Read every dataset the configured feature groups can use. Missing optional
    datasets are skipped; the matching features are then simply absent."""
    d, f = cfg.data, cfg.features
    tf = d.base_timeframe
    limits = {} if available_before is None else {"available_before": available_before}

    def bars(exchange: str, sym: str) -> pd.DataFrame | None:
        try:
            return load_ohlcv(store, exchange, sym, tf, **limits)
        except FileNotFoundError:
            return None

    def stored(source: str, name: str, entity: str) -> pd.DataFrame | None:
        try:
            return store.read(dataset_id("series", source, name, entity), **limits)
        except FileNotFoundError:
            return None

    ohlcv = load_ohlcv(store, d.exchange, symbol, tf, **limits)
    series: dict[str, pd.DataFrame] = {}
    for name in ("funding_rate", "open_interest", "long_short_ratio"):
        series[name] = stored(f.derivatives.exchange, name, symbol)
    series["taker_flow"] = stored(f.orderflow.exchange, "taker_flow", symbol)
    series["perp_taker_flow"] = stored(f.orderflow.perp_exchange, "taker_flow", symbol)
    series["crypto_news_sample"] = stored("gdelt", "crypto_news_sample", "GLOBAL")
    for spec in f.external.series:
        series[spec.name] = stored(spec.source, spec.name, spec.entity)
    for name in f.cross_asset.macro:
        series.setdefault(name, stored("yfinance", name, "GLOBAL"))
    cross = {s: bars(d.exchange, s) for s in f.cross_asset.pair}
    ref = d.reference_symbol
    return FeatureInputs(
        ohlcv=ohlcv,
        base_tf=tf,
        reference=bars(d.exchange, ref) if ref and ref != symbol else None,
        perp=bars(f.derivatives.exchange, symbol),
        cross={k: v for k, v in cross.items() if v is not None},
        series={k: v for k, v in series.items() if v is not None},
    )
