"""The prediction log and how live forecasts are scored once their outcome is known.

Predictions are written to the store when they are made. The store never overwrites an
existing event time, so a forecast cannot be edited after the fact: the log is an
honest record of what the system said at the time.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from wintrader import metrics as M
from wintrader.backtest import run_backtest
from wintrader.config import AppConfig
from wintrader.evaluation.engine import model_position
from wintrader.holdout import live_only
from wintrader.models.gbm import quantile_columns
from wintrader.store.base import Store, dataset_id, stamp


def prediction_dataset(symbol: str, horizon: str, role: str) -> str:
    return dataset_id("predictions", role, horizon, symbol)


def log_prediction(store: Store, symbol: str, horizon: str, role: str,
                   bar_open: pd.Timestamp, as_of: pd.Timestamp, values: dict[str, Any]) -> bool:
    """Record one forecast. Returns False if this bar already has one (kept as is)."""
    frame = pd.DataFrame([values], index=pd.DatetimeIndex([bar_open]))
    return store.upsert(prediction_dataset(symbol, horizon, role),
                        stamp(frame, pd.DatetimeIndex([as_of]), role)) > 0


def read_predictions(store: Store, symbol: str, horizon: str, role: str) -> pd.DataFrame | None:
    try:
        return store.read(prediction_dataset(symbol, horizon, role))
    except FileNotFoundError:
        return None


def resolve(preds: pd.DataFrame, close: pd.Series, h: int, cfg: AppConfig) -> pd.DataFrame:
    """Attach realised outcomes to LIVE predictions whose horizon has fully passed.
    Predictions stamped inside the holdout window are dropped, never scored."""
    live = live_only(preds, cfg)
    log_c = np.log(close)
    ret = (log_c.shift(-h) - log_c).reindex(live.index)
    vol = np.sqrt((log_c.diff() ** 2).rolling(h).sum().shift(-h)).reindex(live.index)
    out = live.assign(y_ret=ret, y_up=(ret > 0).astype(float), y_vol=vol)
    return out[ret.notna()]


def live_metrics(resolved: pd.DataFrame, h: int, cfg: AppConfig) -> dict[str, float]:
    """Forecast quality of resolved live predictions; same definitions as the backtest."""
    n = len(resolved)
    out: dict[str, float] = {"n": float(n), "n_effective": n / h}
    if n == 0:
        return out
    qs, qcols = cfg.targets.quantiles, quantile_columns(cfg.targets.quantiles)
    yu, yr = resolved["y_up"].to_numpy(), resolved["y_ret"].to_numpy()
    p = resolved["p_up"].to_numpy()
    out.update({
        "acc": M.accuracy(yu, p),
        "brier": M.brier(yu, p),
        "brier_base": M.brier(yu, resolved["base_p_up"].to_numpy()),
        "ece": M.expected_calibration_error(yu, p, min(cfg.modeling.reliability_bins, n)),
        "coverage": M.coverage(yr, resolved[qcols[0]].to_numpy(),
                               resolved[qcols[-1]].to_numpy()),
        "pinball": float(np.mean(
            [M.pinball(yr, resolved[c].to_numpy(), q) for q, c in zip(qs, qcols, strict=True)])),
        "vol_qlike": M.qlike(resolved["y_vol"].to_numpy(), resolved["vol"].to_numpy()),
    })
    return out


def paper_trading(preds: pd.DataFrame, close: pd.Series, h: int, cfg: AppConfig,
                  funding: pd.Series | None = None) -> dict[str, float]:
    """What the primary strategy would have earned on the live predictions, after
    costs. Bars without a logged prediction (a missed cycle) carry no new signal."""
    live = live_only(preds, cfg)
    if len(live) < 2:
        return {}
    span = close.loc[live.index[0]:].index
    grid = live[["p_up", "vol"]].reindex(span)
    grid["p_up"] = grid["p_up"].fillna(0.5)
    p = cfg.backtest.primary
    res = run_backtest(model_position(grid, h, p.entry_band, p.sizing, cfg), close, cfg.costs,
                       cfg.evaluation.bars_per_year, cfg.backtest.latency_bars, funding)
    return {"paper_bars": float(len(span)), "paper_return": res.stats["total_return"],
            "paper_sharpe": res.stats["sharpe"], "paper_max_drawdown": res.stats["max_drawdown"],
            "paper_buy_hold_return": float(close.loc[span[-1]] / close.loc[span[0]] - 1)}
