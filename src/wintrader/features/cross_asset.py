"""Cross-asset group: relative strength / beta to the reference asset, cohesion of a
major pair, rolling correlation with macro series.

BTC dominance is not included: it needs total crypto market cap history, for which
there is no free keyless source.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader.config import FeatureConfig
from wintrader.data.ohlcv import timeframe_to_timedelta as td
from wintrader.features.inputs import FeatureInputs, observed_close
from wintrader.features.registry import FeatureSet
from wintrader.store.pit import point_in_time_join


def _complete_return(log_close: pd.Series, bars: int) -> pd.Series:
    """A reference return needs the current close and every close in its lookback."""
    complete = log_close.rolling(bars + 1).count().eq(bars + 1)
    return log_close.diff(bars).where(complete)


def cross_asset(inputs: FeatureInputs, cfg: FeatureConfig, fs: FeatureSet) -> None:
    x = cfg.cross_asset
    index = inputs.ohlcv.index
    log_c = np.log(observed_close(inputs.ohlcv))
    r1 = log_c.diff()

    if inputs.reference is not None:
        # Same exchange, same bar grid => same availability; reindex is leak-free.
        ref = np.log(observed_close(inputs.reference)).reindex(index)
        ref_r1 = ref.diff()
        for w in x.reference_return_windows:
            ref_ret = _complete_return(ref, w)
            fs.add(f"ref_ret_{w}", ref_ret, w)
            fs.add(f"rel_ret_{w}", _complete_return(log_c, w) - ref_ret, w)
        for w in x.beta_windows:
            fs.add(f"ref_beta_{w}", r1.rolling(w).cov(ref_r1) / ref_r1.rolling(w).var(), w)
            fs.add(f"ref_corr_{w}", r1.rolling(w).corr(ref_r1), w)

    if len(x.pair) == 2 and all(s in inputs.cross for s in x.pair):
        a, b = (np.log(observed_close(inputs.cross[s])).reindex(index) for s in x.pair)
        for w in x.pair_corr_windows:
            fs.add(f"pair_corr_{w}", a.diff().rolling(w).corr(b.diff()), w)
            fs.add(f"pair_rel_ret_{w}", _complete_return(b - a, w), w)

    # Macro correlation, computed on the macro series' own (session) grid. The asset
    # return is measured between the instants consecutive macro closes became available,
    # so both returns cover the same span, weekends included.
    asset_by_decision = pd.Series(log_c.to_numpy(), index=inputs.decision_times)
    fs.timeframe = "1d"
    for name in x.macro:
        stored = inputs.series.get(name)
        if stored is None or stored.empty:
            continue
        macro_ret = np.log(stored[name].where(stored[name] > 0)).diff()
        asset_then = asset_by_decision.reindex(
            pd.DatetimeIndex(stored["available_time"]), method="ffill"
        )
        asset_ret = pd.Series(asset_then.to_numpy(), index=stored.index).diff()
        native = pd.DataFrame(
            {f"corr_{name}_{w}": asset_ret.rolling(w).corr(macro_ret) for w in x.macro_corr_windows}
        ).assign(available_time=stored["available_time"])
        joined = point_in_time_join(
            inputs.decision_times, native, [c for c in native if c != "available_time"],
            td(x.macro_max_age),
        )
        joined.index = index
        for w in x.macro_corr_windows:
            fs.add(f"corr_{name}_{w}", joined[f"corr_{name}_{w}"], w)
    fs.timeframe = inputs.base_tf
